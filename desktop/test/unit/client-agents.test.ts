import * as fs from 'node:fs';
import { mkdtempSync, mkdirSync, rmSync, symlinkSync, writeFileSync, chmodSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildClientAgentEvent,
  buildClientAgentHello,
  buildClientAgentReceipt,
  CLIENT_AGENTS_FEATURE,
  detectClientAgents,
  parseClientAgentCommand,
  parseClientAgentHelloAck,
} from '@shared/client-agents';
import { buildSafeChildEnv } from '../../src/main/acp/env-allowlist';
import { clampConclusion, redactSecrets } from '../../src/main/acp/redact';
import { detectLocalAgents } from '../../src/main/acp/agent-detector';
import { isWorkspaceAllowed } from '../../src/main/acp/agent-host';

vi.mock('node:fs', { spy: true });

it.skipIf(process.platform === 'win32')('finds the ChatGPT Codex CLI when Finder omits it from PATH', () => {
  const cli = '/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex';
  const stat = fs.statSync(process.execPath);
  const access = vi.spyOn(fs, 'accessSync').mockImplementation(path => {
    if (path !== cli) throw Error('missing');
  });
  const file = vi.spyOn(fs, 'statSync').mockReturnValue(stat);
  try {
    const codex = detectLocalAgents({}, { PATH: '/usr/bin:/bin' }, 'darwin').find(a => a.name === 'codex');
    expect(codex).toMatchObject({ available: true, native: 'codex', argv: [cli] });
  } finally {
    file.mockRestore();
    access.mockRestore();
  }
});

describe('client_agents protocol v1', () => {
  it('detects feature only when advertised', () => {
    expect(detectClientAgents({ features: ['client_tools'] })).toBeNull();
    expect(detectClientAgents({ features: [CLIENT_AGENTS_FEATURE], client_agents: { version: 1, max_backends: 4 } })).toEqual({
      version: 1,
      max_backends: 4,
    });
  });

  it('parses valid commands and rejects malformed ones', () => {
    const ok = parseClientAgentCommand({
      type: 'client_agent.command',
      instance_id: 'srv-1',
      command_id: 'ca_1',
      idempotency_key: 'idem_1',
      op: 'prompt',
      backend: 'claude',
      session_id: 's1',
      text: 'hello',
      replace: true,
    });
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.command.op).toBe('prompt');
      expect(ok.command.replace).toBe(true);
      expect(ok.command.idempotency_key).toBe('idem_1');
    }

    const bad = parseClientAgentCommand({ type: 'client_agent.command', command_id: 'c2', op: 'permission_respond', backend: 'claude' });
    expect(bad.ok).toBe(false);
  });

  it('builds wire frames matching server schema including boot_id and parses hello_ack', () => {
    const h = buildClientAgentHello('srv-1', 'dev-1', [{ name: 'agy', available: true, workspaces: ['/w'] }], [], 0, 'boot-uuid-1');
    expect(h.type).toBe('client_agent.hello');
    expect(h.boot_id).toBe('boot-uuid-1');
    const r = buildClientAgentReceipt('srv-1', { command_id: 'c1', backend: 'agy', status: 'ok', session_id: 's1' });
    expect(r.type).toBe('client_agent.receipt');
    const e = buildClientAgentEvent('srv-1', { seq: 1, backend: 'agy', event_type: 'turn_complete', payload: { summary: 'done' } });
    expect(e.type).toBe('client_agent.event');
    const ack = parseClientAgentHelloAck({
      type: 'client_agent.hello_ack',
      instance_id: 'srv-1',
      device_id: 'dev-1',
      acked_seq: 7,
      backends: ['agy'],
      boot_id: 'boot-uuid-1',
    });
    expect(ack).toEqual({
      device_id: 'dev-1',
      acked_seq: 7,
      backends: ['agy'],
      boot_id: 'boot-uuid-1',
      instance_id: 'srv-1',
    });
    expect(parseClientAgentHelloAck({ type: 'other', device_id: 'dev-1' })).toBeNull();
  });
});

describe('ACP env allowlist & redaction', () => {
  it('strips host API keys and runtime hooks from child env', () => {
    const safe = buildSafeChildEnv(

      {
        HOME: '/home/u',
        PATH: '/usr/bin',
        OPENAI_API_KEY: 'sk-should-not-leak',
        ANTHROPIC_API_KEY: 'sk-ant-should-not-leak',
        GEMINI_API_KEY: 'AIzaShouldNotLeak',
        DEEPSEEK_API_KEY: 'sk-ds-nope',
        GH_TOKEN: 'ghp_nope',
        NODE_OPTIONS: '--require evil',
      },
    );
    expect(safe.HOME).toBe('/home/u');
    expect(safe.NO_BROWSER).toBe('1');
    expect(safe.NODE_OPTIONS).toBeUndefined();
    expect(safe.OPENAI_API_KEY).toBeUndefined();
    expect(safe.ANTHROPIC_API_KEY).toBeUndefined();
    expect(safe.GEMINI_API_KEY).toBeUndefined();
    expect(safe.DEEPSEEK_API_KEY).toBeUndefined();
    expect(safe.GH_TOKEN).toBeUndefined();

    if (process.platform === 'win32') expect(buildSafeChildEnv({ Path: 'folder' }).PATH).toBe('folder');

  });

  it('redacts secrets and preserves tail conclusion on clamp', () => {
    const scrubbed = redactSecrets('token is sk-proj-ABCDEF1234567890XYZ and Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig');
    expect(scrubbed).not.toContain('ABCDEF1234567890XYZ');
    expect(scrubbed).not.toContain('eyJhbGciOiJIUzI1NiJ9');
    expect(scrubbed).toContain('[REDACTED]');

    const longText = `${'Opening context. '.repeat(20)}${'Noise log line. '.repeat(120)}FINAL VERDICT: All checks passed.`;
    const clamped = clampConclusion(longText, 260);
    expect(clamped.length).toBeLessThanOrEqual(260);
    expect(clamped).toContain('FINAL VERDICT: All checks passed.');
  });
});

describe('workspace whitelist & local agent detection', () => {
  const dirs: string[] = [];
  afterEach(() => {
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
  });

  it('enforces symlink-safe workspace whitelist and fails closed when empty', () => {
    const root = mkdtempSync(join(tmpdir(), 'alice-ws-'));
    dirs.push(root);
    const allowed = join(root, 'approved');
    const sub = join(allowed, 'repo');
    const outside = join(root, 'secret');
    mkdirSync(sub, { recursive: true });
    mkdirSync(outside, { recursive: true });
    const escapeLink = join(allowed, 'escape');
    symlinkSync(outside, escapeLink);

    expect(isWorkspaceAllowed(allowed, [])).toBe(false);
    expect(isWorkspaceAllowed('relative/path', [allowed])).toBe(false);
    expect(isWorkspaceAllowed(allowed, [allowed])).toBe(true);
    expect(isWorkspaceAllowed(sub, [allowed])).toBe(true);
    expect(isWorkspaceAllowed(outside, [allowed])).toBe(false);
    expect(isWorkspaceAllowed(escapeLink, [allowed])).toBe(false);
  });

  it('resolves Windows npm shims without invoking a batch shell or accepting parent traversal', () => {
    const dir = mkdtempSync(join(tmpdir(), 'alice npm '));
    dirs.push(dir);
    const scriptDir = join(dir, 'node_modules', '@scope', 'codex-acp', 'bin');
    mkdirSync(scriptDir, { recursive: true });
    const script = join(scriptDir, 'index.js');
    const shim = join(dir, 'codex-acp.cmd');
    const node = join(dir, 'node.exe');
    const find = () => detectLocalAgents({}, { Path: dir }, 'win32').find(a => a.name === 'codex')!;
    writeFileSync(script, '');
    writeFileSync(shim, '"%_prog%" "%dp0%\\node_modules\\@scope\\codex-acp\\bin\\index.js" %*');
    expect(find().available).toBe(false);
    writeFileSync(node, '');
    expect(find().argv).toEqual([node, script]);
    writeFileSync(shim, '"%_prog%" "%dp0%\\node_modules\\..\\secret.js" %*');
    writeFileSync(join(dir,'secret.js'),'');
    expect(find().available).toBe(false);
    const buddy = join(dir, 'node_modules', '@tencent-ai', 'codebuddy-code', 'bin');
    mkdirSync(buddy, { recursive: true });
    writeFileSync(join(buddy, 'codebuddy'), '');
    writeFileSync(join(dir,'codebuddy.cmd'), '"%_prog%" "%dp0%/node_modules/@tencent-ai/codebuddy-code/bin/codebuddy" %*');
    const cli = detectLocalAgents({workbuddy: {enabled:true}}, {Path:dir}, 'win32').find(a => a.name === 'workbuddy');
    expect(cli?.argv).toEqual([node, join(buddy,'codebuddy'), '--acp']);
    writeFileSync(shim, 'echo hello');
    expect(find().available).toBe(false);
  });

  it('detects installed binaries on PATH including agy acp --stdio and rejects relative overrides', () => {
    const binDir = mkdtempSync(join(tmpdir(), 'alice-bin-'));
    dirs.push(binDir);
    for (const id of ['dsh', 'codebuddy']) {
      const file = join(binDir, id);
      writeFileSync(file, '#!/bin/sh\\nexit 0\\n');
      chmodSync(file, 0o755);
    }
    const env = { PATH: binDir };
    const off = detectLocalAgents({}, env, 'linux');
    expect(off.filter(d => ['deepseek', 'workbuddy', 'custom'].includes(d.name)).every(d => !d.available)).toBe(true);
    const active = detectLocalAgents({ deepseek: { enabled: true }, workbuddy: { enabled: true },
      custom: { enabled: true, command: process.execPath, args: ['client.mjs'] } }, env, 'linux');
    expect(active.find(a => a.name === 'deepseek')?.argv).toEqual([join(binDir, 'dsh'), 'acp']);
    expect(active.find(a => a.name === 'workbuddy')?.argv).toEqual([join(binDir, 'codebuddy'), '--acp']);
    expect(active.find(a => a.name === 'custom')?.argv).toEqual([process.execPath, 'client.mjs']);
    const agyBin = join(binDir, 'agy');
    writeFileSync(agyBin, '#!/bin/sh\nexit 0\n', 'utf8');
    chmodSync(agyBin, 0o755);

    const found = detectLocalAgents(
      { claude: { enabled: true, command: 'npx', args: ['-y', 'claude-agent-acp'] } },
      { PATH: binDir },
      'linux',
    );
    const claude = found.find((b) => b.name === 'claude')!;
    expect(claude.available).toBe(false);
    expect(claude.reason).toContain('absolute path');

    const agy = found.find((b) => b.name === 'agy')!;
    expect(agy.available).toBe(true);
    expect(agy.argv).toEqual([agyBin, 'acp', '--stdio']);
    expect(agy.sessionMode).toBe('default');
  });
});
