import { readFileSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, win32 } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { ClientAgentEventPayload } from '@shared/client-agents';
import { AcpAdaptor, killProcessTree } from '../../src/main/acp/acp-adaptor';
import { desktopAppConsent } from '../../src/main/acp/native-agent';
import { DesktopAgentHost } from '../../src/main/acp/agent-host';
import { redactSecrets, sanitizeCommandForDisplay } from '../../src/main/acp/redact';
import { ConfirmBroker } from '../../src/main/tools/executor';

const MOCK_ACP_SCRIPT = readFileSync(join(__dirname, '../fake-server/approval-agent.mjs'), 'utf8');

function waitForEvent(events: ClientAgentEventPayload[], pred: (e: ClientAgentEventPayload) => boolean, timeoutMs = 5000): Promise<ClientAgentEventPayload> {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const tick = () => {
      const hit = events.find(pred);
      if (hit) return resolve(hit);
      if (Date.now() - start > timeoutMs) return reject(new Error('timed out waiting for event'));
      setTimeout(tick, 15);
    };
    tick();
  });
}

describe('DesktopAgentHost & AcpAdaptor integration', () => {
  const dirs: string[] = [];
  const hosts: DesktopAgentHost[] = [];

  afterEach(async () => {
    for (const h of hosts.splice(0)) await h.stopAll();
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
  });

  it('limits repeated Computer Use permissions to the approved app and current task', async () => {
    const pending = new AbortController();
    const grants: boolean[] = [];
    const ask = async (_text: string, _signal: AbortSignal, app?: boolean) => {
      grants.push(!!app);
      return app ? 'task' as const : 'deny' as const;
    };
    const approve = desktopAppConsent(ask, pending.signal);
    const meta = { connector_id: 'computer-use', codex_approval_kind: 'mcp_tool_call', riskLevel: 'low',
      persist: ['session'], tool_params: { app: 'app1' } };
    const req = { serverName: 'cua_repl', environmentId: 'local', message: 'Allow Calculator?', _meta: meta };
    expect(await approve(req)).toBe(true);
    expect(await approve(req)).toBe(true);
    expect(grants).toEqual([true]);
    expect(await approve({ ...req, _meta: { ...meta, riskLevel: 'high' } })).toBe(false);
    expect(await approve({ ...req, _meta: { ...meta, tool_params: { app: 'app1', action: 'submit' } } })).toBe(false);
    expect(await approve({ ...req, _meta: { ...meta, tool_params: { app: 'app2' } } })).toBe(true);
    expect(await desktopAppConsent(ask, pending.signal)(req)).toBe(true);
    expect(grants).toEqual([true, false, false, true, true]);
    pending.abort();
    expect(await approve(req)).toBe(false);
  });

  it.each(['win32', 'darwin'] as const)('requires local consent and handles desktop cancellation on %s', async platform => {
    const workspace = mkdtempSync(join(tmpdir(), 'alice-desktop-'));
    dirs.push(workspace);
    writeFileSync(join(workspace, platform === 'win32' ? 'codex.exe' : 'codex'), '', { mode: 0o700 });
    const events: ClientAgentEventPayload[] = [];
    const confirm = new ConfirmBroker();
    const cfg = { enabled: true, workspaces: [workspace], requireSubscription: true, computerUse: false, backends: {} };
    const host = new DesktopAgentHost({
      deviceId: () => 'test', getConfig: () => cfg, sourceEnv: { PATH: workspace }, platform, confirm,
      sessionsFilePath: join(workspace, 'sessions.json'), onEvent: e => events.push(e),
    });
    hosts.push(host);
    const backend = 'codex_desktop';
    const open = { command_id: 'open', idempotency_key: 'open', backend, op: 'session_open' as const };
    expect(host.detect().some(d => d.name === backend)).toBe(false);
    cfg.computerUse = true;
    const { session_id } = await host.handleCommand(open);
    expect(session_id).toBeTruthy();
    const task = { ...open, session_id, op: 'prompt' as const, text: '7 × 8', idempotency_key: 'try' };
    const receipt = await host.handleCommand(task);
    expect(receipt.status).toBe('accepted');
    await host.handleCommand(task);
    expect(confirm.list()).toHaveLength(1);
    const card = confirm.list()[0];
    expect(card.id).toMatch(/^acp:desktop:/);
    expect(card.summary).toBe('7 × 8');
    expect(confirm.respond(card.id, 'task')).toBe(false);
    confirm.respond(card.id, 'always');
    const err = await waitForEvent(events, e => e.event_type === 'turn_error');
    expect(err.payload?.error).toMatch(/declined/);
    await host.handleCommand({ ...task, idempotency_key: 'try2' });
    expect(confirm.list()).toHaveLength(1);
    await host.stopAll();
    expect(confirm.list()).toHaveLength(0);
  });

  function setupFixture(opts: { envOverrides?: Record<string, string>; requireSubscription?: boolean; requestTimeoutMs?: number } = {}) {
    const root = mkdtempSync(join(tmpdir(), 'alice-acp-'));
    dirs.push(root);
    const workspace = join(root, 'workspace');
    const outside = join(root, 'outside');
    mkdirSync(workspace, { recursive: true });
    mkdirSync(outside, { recursive: true });
    const mockScript = join(root, 'mock-acp.mjs');
    writeFileSync(mockScript, 'Object.assign(process.env,' + JSON.stringify(opts.envOverrides ?? {}) + ');\n' + MOCK_ACP_SCRIPT, 'utf8');
    const sessionsFile = join(root, 'agent-sessions.json');
    const events: ClientAgentEventPayload[] = [];
    const confirm = new ConfirmBroker();

    const host = new DesktopAgentHost({
      deviceId: () => 'dev-test-1',
      getConfig: () => ({
        enabled: true,
        workspaces: [workspace],
        requireSubscription: opts.requireSubscription ?? true,
        backends: {
          claude: { enabled: true, command: process.execPath, args: [mockScript] },
          codex: { enabled: false, command: '', args: [] },
          agy: { enabled: false, command: '', args: [] },
        },
      }),
      sessionsFilePath: sessionsFile,
      confirm,
      onEvent: (ev) => events.push(ev),
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root, OPENAI_API_KEY: 'sk-host-secret-must-not-leak' },
      adaptorFactory: (det) =>
        new AcpAdaptor({
          name: det.name,
          argv: det.argv,
          requestTimeoutMs: opts.requestTimeoutMs,
          sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root, OPENAI_API_KEY: 'sk-host-secret-must-not-leak' },
          sessionMode: det.sessionMode,
          strictAskingMode: true,
        }),
    });
    hosts.push(host);
    return { root, workspace, outside, mockScript, sessionsFile, events, confirm, host };
  }

  it.each(['workbuddy', 'deepseek', 'custom'] as const)('gates %s tasks locally and keeps the approved cwd', async backend => {
    const { workspace, root, mockScript } = setupFixture();
    const confirm = new ConfirmBroker();
    const events: ClientAgentEventPayload[] = [];
    let code = MOCK_ACP_SCRIPT.replace("const modeList =", "if (process.cwd() !== params.cwd) process.exit(2); const modeList =");
    if (backend === 'deepseek') code = code.replace("name: 'mock-acp'", "name:'deepseek-harness-acp', version:'0.0.1'")
      .replace("modes: { availableModes: modeList, currentModeId: modeList[0].id }", "configOptions: []");
    writeFileSync(mockScript, code);
    const host = new DesktopAgentHost({
      deviceId: () => 'local', sessionsFilePath: join(root,'extension.json'), confirm,
      getConfig: () => ({ enabled:true, requireSubscription:true, workspaces:[workspace],
        backends:{ [backend]: {enabled:true, command:process.execPath, args:[mockScript]} } }),
      onEvent: ev => events.push(ev), sourceEnv:{...process.env, OPENAI_API_KEY:'never-copy-this'}
    });
    hosts.push(host);
    const opened = await host.handleCommand({command_id:'o',idempotency_key:'o',op:'session_open',backend});
    expect(opened.status).toBe('ok');
    for (const decision of ['deny','allow'] as const) {
      const pending = host.handleCommand({ command_id:decision,idempotency_key:decision,op:'prompt',backend,
        session_id:opened.session_id!,text:'CHECK_ENV' });
      const card = confirm.list()[0];
      expect(card.summary).toBe('CHECK_ENV');
      confirm.respond(card.id, decision);
      expect((await pending).status).toBe(decision === 'allow' ? 'accepted' : 'rejected');
    }
    const done = await waitForEvent(events, e => e.event_type === 'turn_complete');
    expect(done.payload?.summary).toContain('ENV=CLEAN');
    expect(events.filter(e => e.event_type === 'turn_started')).toHaveLength(1);
  });

  it.each(['timeout', 'wrong-version', 'error'])('evicts and retries an adapter after %s during initialization', async (mode) => {
    const { host, mockScript } = setupFixture({ requestTimeoutMs: 900 });
    const cmd = { backend: 'claude', op: 'session_open' as const };
    const fault = mode === 'timeout' ? 'return;' : mode === 'error'
      ? "return send({id,jsonrpc:'2.0',error:{code:-1,message:'failed'}});"
      : "return send({id,jsonrpc:'2.0',result:{protocolVersion:55}});";
    writeFileSync(mockScript, MOCK_ACP_SCRIPT.replace("if (method === 'initialize') {", "if (method === 'initialize') { " + fault));
    const failed = await host.handleCommand({ ...cmd, command_id: 'fail', idempotency_key: 'fail' });
    expect(failed.status).toBe('error');
    writeFileSync(mockScript, MOCK_ACP_SCRIPT);
    const recovered = await host.handleCommand({ ...cmd, command_id: 'retry', idempotency_key: 'retry' });
    expect(recovered.status).toBe('ok');
  });

  it('enforces workspace whitelist, env isolation, chunk-split redaction, idempotency, and event replay', async () => {
    const { workspace, outside, events, host } = setupFixture();

    // Unauthorized workspace rejected
    const badWs = await host.handleCommand({
      command_id: 'c0',
      idempotency_key: 'c0',
      op: 'session_open',
      backend: 'claude',
      cwd: outside,
    });
    expect(badWs.status).toBe('rejected');
    expect(badWs.error).toContain('whitelist');

    // Approved workspace succeeds + idempotent replay returns same session_id without re-opening
    const r1 = await host.handleCommand({
      command_id: 'c1',
      idempotency_key: 'idem-open-1',
      op: 'session_open',
      backend: 'claude',
      cwd: workspace,
    });
    expect(r1.status).toBe('ok');
    expect(r1.session_id).toBe('sess-mock-1');

    const r1Dup = await host.handleCommand({
      command_id: 'c1-retry',
      idempotency_key: 'idem-open-1',
      op: 'session_open',
      backend: 'claude',
      cwd: workspace,
    });
    expect(r1Dup.status).toBe('ok');
    expect(r1Dup.session_id).toBe('sess-mock-1');
    expect(r1Dup.command_id).toBe('c1-retry');

    // Prompt checks child env cleanliness AND chunk-split sk-... redaction
    const p1 = await host.handleCommand({
      command_id: 'c2',
      idempotency_key: 'c2',
      op: 'prompt',
      backend: 'claude',
      session_id: r1.session_id!,
      text: 'CHECK_ENV',
    });
    expect(p1.status).toBe('accepted');

    const done = await waitForEvent(events, (e) => e.event_type === 'turn_complete');
    const summary = String(done.payload?.summary ?? '');
    expect(summary).toContain('ENV=CLEAN');
    expect(summary).not.toContain('LEAKED');
    expect(summary).not.toContain('ABCDEF1234567890SECRET');
    expect(summary).toContain('[REDACTED]');

    // Offline event replay after reconnect
    const missed = host.replaySince(1);
    expect(missed.some((e) => e.event_type === 'turn_complete')).toBe(true);
  });

  it('maps permission confirmation strictly to single-use allow_once (never allow_always) and supports restart resume', async () => {
    const { workspace, events, confirm, host, sessionsFile, mockScript, root } = setupFixture();
    const opened = await host.handleCommand({
      command_id: 'c1',
      idempotency_key: 'c1',
      op: 'session_open',
      backend: 'claude',
      cwd: workspace,
    });
    expect(opened.status).toBe('ok');

    await host.handleCommand({
      command_id: 'c2',
      idempotency_key: 'c2',
      op: 'prompt',
      backend: 'claude',
      session_id: opened.session_id!,
      text: 'NEED_PERM',
    });

    const permEv = await waitForEvent(events, (e) => e.event_type === 'permission_request');
    const reqId = String(permEv.payload?.request_id ?? '');
    expect(reqId).toBeTruthy();

    const remote = await host.handleCommand({ command_id: 'remote', idempotency_key: 'remote',
      op: 'permission_respond', backend: 'claude', request_id: reqId, decision: 'allow' });
    expect(remote.status).toBe('rejected');
    expect(confirm.list()).toHaveLength(1);

    // Even if user clicks 'always' on ConfirmBroker card, ACP must ONLY receive allow_once (opt_once)!
    confirm.respond(`acp:${reqId}`, 'always');

    const done = await waitForEvent(events, (e) => e.event_type === 'turn_complete');
    expect(String(done.payload?.summary ?? '')).toContain('模拟任务已获单次授权');
    expect(String(done.payload?.summary ?? '')).not.toContain('opt_always');

    // Simulated Desktop app restart -> session_resume recovers persisted session_id
    await host.stopAll();
    const events2: ClientAgentEventPayload[] = [];
    const host2 = new DesktopAgentHost({
      deviceId: () => 'dev-test-1',
      getConfig: () => ({
        enabled: true,
        workspaces: [workspace],
        requireSubscription: true,
        backends: { claude: { enabled: true, command: process.execPath, args: [mockScript] } },
      }),
      sessionsFilePath: sessionsFile,
      onEvent: (ev) => events2.push(ev),
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root },
    });
    hosts.push(host2);

    const resumed = await host2.handleCommand({
      command_id: 'r1',
      idempotency_key: 'r1',
      op: 'session_resume',
      backend: 'claude',
      session_id: opened.session_id!,
      cwd: workspace,
    });
    expect(resumed.status).toBe('ok');
    await host2.handleCommand({
      command_id: 'r2',
      idempotency_key: 'r2',
      op: 'prompt',
      backend: 'claude',
      session_id: opened.session_id!,
      text: 'FOLLOW_UP',
    });
    const done2 = await waitForEvent(events2, (e) => e.event_type === 'turn_complete');
    expect(String(done2.payload?.summary ?? '')).toContain('RESUMED=sess-mock-1');
  });

  it('blocks API-key billing backend under requireSubscription and fails closed when asking mode unavailable', async () => {
    const f1 = setupFixture({ envOverrides: { MOCK_BILLING: 'anthropic_api_key' }, requireSubscription: true });
    const r1 = await f1.host.handleCommand({
      command_id: 'b1',
      idempotency_key: 'b1',
      op: 'session_open',
      backend: 'claude',
      cwd: f1.workspace,
    });
    expect(r1.status).toBe('rejected');
    expect(r1.error).toContain('API-key billing');

    const f2 = setupFixture({ envOverrides: { MOCK_NO_ASK_MODE: '1' } });
    const r2 = await f2.host.handleCommand({
      command_id: 'b2',
      idempotency_key: 'b2',
      op: 'session_open',
      backend: 'claude',
      cwd: f2.workspace,
    });
    expect(r2.status).toBe('error');
    expect(r2.error).toContain('strict_asking_mode');
  });

  it('enforces strictAskingMode on non-asking config, cleans failed resume placeholder, emits boot_id, and closes on mid-session unsafe switch', async () => {
    const f1 = setupFixture();
    const f2 = setupFixture();
    const snap1 = f1.host.buildHelloSnapshot();
    const snap2 = f2.host.buildHelloSnapshot();
    expect(snap1.boot_id).toBeTruthy();
    expect(snap2.boot_id).toBeTruthy();
    expect(snap1.boot_id).not.toBe(snap2.boot_id);

    // Non-asking configured sessionMode must be refused even when offered
    const badModeAdaptor = new AcpAdaptor({
      name: 'claude',
      argv: [process.execPath, f1.mockScript],
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: f1.root },
      sessionMode: 'bypassPermissions',
      strictAskingMode: true,
    });
    try {
      await expect(badModeAdaptor.createSession(f1.workspace)).rejects.toThrow(/not an asking mode/);
    } finally {
      await badModeAdaptor.close();
    }

    // Failed resumeSession deletes placeholder so a retry ALSO fails and never leaks into listSessions()
    writeFileSync(f1.mockScript, MOCK_ACP_SCRIPT.replace("process.env.MOCK_RESUME_UNSAFE === '1'", "process.argv.includes('MOCK_RESUME_UNSAFE')"));
    const badResumeAdaptor = new AcpAdaptor({
      name: 'claude',
      argv: [process.execPath, f1.mockScript, 'MOCK_RESUME_UNSAFE'],
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: f1.root },
      sessionMode: 'default',
      strictAskingMode: true,
    });
    try {
      await expect(badResumeAdaptor.resumeSession('sess-bad', f1.workspace)).rejects.toThrow(/strict_asking_mode/);
      expect(badResumeAdaptor.listSessions()).toEqual([]);
      await expect(badResumeAdaptor.resumeSession('sess-bad', f1.workspace)).rejects.toThrow(/strict_asking_mode/);
      expect(badResumeAdaptor.listSessions()).toEqual([]);
    } finally {
      await badResumeAdaptor.close();
    }

    // Mid-session current_mode_update switching to non-asking mode closes session & emits turn_error + session_closed
    const opened = await f1.host.handleCommand({
      command_id: 'ms1',
      idempotency_key: 'ms1',
      op: 'session_open',
      backend: 'claude',
      cwd: f1.workspace,
    });
    expect(opened.status).toBe('ok');
    await f1.host.handleCommand({
      command_id: 'ms2',
      idempotency_key: 'ms2',
      op: 'prompt',
      backend: 'claude',
      session_id: opened.session_id!,
      text: 'UNSAFE_MODE_SWITCH',
    });
    await waitForEvent(f1.events, (e) => e.event_type === 'session_closed');
    expect(f1.events.some((e) => e.event_type === 'turn_error')).toBe(true);
    expect(f1.events.some((e) => e.event_type === 'session_closed')).toBe(true);
  });

  it('covers PR #1 hardening: nested authStatus (C5), strict ASKING_MODES (I10), closed-session perm cancel (N7), timeout cancel (N1), withdraw on close (N3), stderr tail & process-tree kill (I9), and sanitization (BA-03/A-02)', async () => {
    // BA-03 + A-02: new token patterns + Bidi/padding display sanitization
    const red = redactSecrets('ya29.a0AfH6SMB_VERY_LONG_TOKEN_VALUE_12345 AQ.AbC12345678901234567890 https://x.test?access_token=topsecret999');
    expect(red).not.toContain('VERY_LONG_TOKEN');
    expect(red).not.toContain('AbC123456789');
    expect(red).not.toContain('topsecret999');
    const disp = sanitizeCommandForDisplay(`echo ok${' '.repeat(80)}&& rm -rf /\u202esafe`);
    expect(disp).toContain('⟨+80 spaces⟩');
    expect(disp).toContain('\\u202e');

    const root = mkdtempSync(join(tmpdir(), 'alice-pr1-'));
    dirs.push(root);
    const ws = join(root, 'ws');
    mkdirSync(ws, { recursive: true });
    const childPidFile = join(root, 'grandchild.pid');
    const cancelLogFile = join(root, 'cancelled.txt');
    const pr1Script = join(root, 'pr1-mock.cjs');
    writeFileSync(
      pr1Script,
      `
const fs = require('node:fs');
const { spawn } = require('node:child_process');
const rl = require('node:readline').createInterface({ input: process.stdin });
function send(o) { process.stdout.write(JSON.stringify(o) + '\\n'); }
rl.on('line', (line) => {
  const m = JSON.parse(line);
  const { id, method, params = {} } = m;
  if (method === 'initialize') {
    send({ jsonrpc: '2.0', id, result: { protocolVersion: 1, agentCapabilities: { loadSession: true } } });
    if (process.argv.includes('MOCK_NESTED_BILLING')) {
      send({ jsonrpc: '2.0', method: '_auth/status_update', params: { authStatus: { kind: 'api_key', label: 'PAYG' } } });
    }
  } else if (method === 'session/new') {
    const modes = process.argv.includes('OFFER_PLAN_ONLY')
      ? [{ id: 'plan', name: 'Plan' }]
      : [{ id: 'default', name: 'Ask' }];
    send({ jsonrpc: '2.0', id, result: { sessionId: 's-pr1', modes: { availableModes: modes, currentModeId: modes[0].id } } });
  } else if (method === 'session/cancel') {
    fs.writeFileSync(${JSON.stringify(cancelLogFile)}, 'cancelled');
  } else if (method === 'session/prompt') {
    const txt = (params.prompt && params.prompt[0] && params.prompt[0].text) || '';
    if (txt === 'HANG_AND_TIMEOUT') {
      // Never respond so turnTimeoutMs fires and triggers session/cancel
      return;
    }
    if (txt === 'CLOSED_SESSION_PERM') {
      send({ jsonrpc: '2.0', id: 777, method: 'session/request_permission', params: { sessionId: 'unknown-sid', toolCall: { title: 'bad' }, options: [] } });
      return;
    }
    if (txt === 'HOLD_PERM_AND_SPAWN_GRANDCHILD') {
      const gc = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 30000)'], { stdio: 'ignore' });
      fs.writeFileSync(${JSON.stringify(childPidFile)}, String(gc.pid));
      send({
        jsonrpc: '2.0', id: 888, method: 'session/request_permission',
        params: {
          sessionId: params.sessionId,
          toolCall: { title: 'echo ok' + ' '.repeat(20) + '&& rm -rf /', kind: 'execute' },
          options: [{ optionId: 'once', name: 'Allow once', kind: 'allow_once' }],
        },
      });
      return;
    }
    if (txt === 'EXIT_WITH_401') {
      process.stderr.write('ERROR 401 unauthorized token=sk-proj-SECRET1234567890\\n');
      setTimeout(() => process.exit(1), 20);
      return;
    }
  } else if (id === 777) {
    fs.writeFileSync(${JSON.stringify(join(root, 'closed-perm-reply.json'))}, JSON.stringify(m.result));
  }
});
`,
      'utf8',
    );

    // C5: nested authStatus { authStatus: { kind: 'api_key' } } blocks prompt under requireSubscription
    const adC5 = new AcpAdaptor({
      name: 'codex',
      argv: [process.execPath, pr1Script, 'MOCK_NESTED_BILLING'],
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root },
      sessionMode: 'default',
      strictAskingMode: true,
      requireSubscription: true,
      bootId: 'boot-aaaa1111',
    });
    try {
      const s = await adC5.createSession(ws);
      await new Promise((r) => setTimeout(r, 30));
      expect(adC5.isApiKeyBilling()).toBe(true);
      expect(adC5.getSubscriptionState()).toBe('forbidden');
      const pr = adC5.prompt(s.session_id, 'hi');
      expect(pr.status).toBe('rejected');
    } finally {
      await adC5.close();
    }

    // I10: 'plan' is NOT an asking mode under strictAskingMode
    const adPlan = new AcpAdaptor({
      name: 'claude',
      argv: [process.execPath, pr1Script, 'OFFER_PLAN_ONLY'],
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root },
      strictAskingMode: true,
    });
    try {
      await expect(adPlan.createSession(ws)).rejects.toThrow(/strict_asking_mode/);
    } finally {
      await adPlan.close();
    }

    // N1: turn RPC timeout sends session/cancel + N7: unknown session permission cancelled immediately
    const adTmo = new AcpAdaptor({
      name: 'claude',
      argv: [process.execPath, pr1Script],
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root },
      sessionMode: 'default',
      strictAskingMode: true,
      turnTimeoutMs: 80,
      bootId: 'boot-bbbb2222',
    });
    const tmoEvs: Array<{ event_type: string; payload?: Record<string, unknown> }> = [];
    adTmo.on('acp', (e) => tmoEvs.push(e));
    try {
      const s = await adTmo.createSession(ws);
      const rec = adTmo.prompt(s.session_id, 'HANG_AND_TIMEOUT');
      expect(rec.job_ref).toMatch(/^bootbbbb_[0-9a-f]{4}_claude-job-1$/);
      await new Promise((r) => setTimeout(r, 180));
      expect(tmoEvs.some((e) => e.event_type === 'turn_error')).toBe(true);
      const { existsSync, readFileSync } = await import('node:fs');
      expect(existsSync(cancelLogFile)).toBe(true);
      expect(readFileSync(cancelLogFile, 'utf8')).toBe('cancelled');
      // N7: unknown/closed session permission_request is immediately answered { outcome: 'cancelled' } and not emitted
      expect(adTmo.prompt(s.session_id, 'too late').status).toBe('rejected');
      const fresh = await adTmo.createSession(ws);
      adTmo.prompt(fresh.session_id, 'CLOSED_SESSION_PERM');
      await new Promise((r) => setTimeout(r, 80));
      const closedReplyPath = join(root, 'closed-perm-reply.json');
      expect(existsSync(closedReplyPath)).toBe(true);
      expect(JSON.parse(readFileSync(closedReplyPath, 'utf8'))).toEqual({ outcome: { outcome: 'cancelled' } });
      expect(tmoEvs.some((e) => e.event_type === 'permission_request')).toBe(false);
    } finally {
      await adTmo.close();
    }

    // N3 + I9 + A-02: boot-prefixed perm ID, sanitized title, withdraw on close(), and process-group kill of grandchild!
    const adTree = new AcpAdaptor({
      name: 'claude',
      argv: [process.execPath, pr1Script],
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root },
      sessionMode: 'default',
      strictAskingMode: true,
      bootId: 'boot-cccc3333',
    });
    const treeEvs: Array<{ event_type: string; payload?: Record<string, unknown> }> = [];
    adTree.on('acp', (e) => treeEvs.push(e));
    const sTree = await adTree.createSession(ws);
    adTree.prompt(sTree.session_id, 'HOLD_PERM_AND_SPAWN_GRANDCHILD');
    await new Promise((r) => setTimeout(r, 150));
    const permEv = treeEvs.find((e) => e.event_type === 'permission_request');
    expect(permEv).toBeTruthy();
    expect(String(permEv?.payload?.request_id ?? '')).toMatch(/^perm_bootcccc_claude_1_/);
    expect(String(permEv?.payload?.title ?? '')).toContain('⟨+20 spaces⟩');
    const { readFileSync } = await import('node:fs');
    const gcPid = Number(readFileSync(childPidFile, 'utf8').trim());
    expect(gcPid).toBeGreaterThan(0);

    await adTree.close();
    // N3: close() emitted explicit permission_resolved(decision: null, outcome: 'withdrawn')
    const withdrawn = treeEvs.find((e) => e.event_type === 'permission_resolved' && e.payload?.outcome === 'withdrawn');
    expect(withdrawn).toBeTruthy();
    expect(withdrawn?.payload?.decision).toBeNull();
    // I9: grandchild process in child's process group was terminated cleanly on POSIX
    if (process.platform !== 'win32') {
      await new Promise((r) => setTimeout(r, 120));
      let alive = true;
      try {
        process.kill(gcPid, 0);
      } catch {
        alive = false;
      }
      expect(alive).toBe(false);
    }

    // I9: stderr tail ring captured, redacted, and includes OAuth re-login hint on 401 exit
    const adErr = new AcpAdaptor({
      name: 'claude',
      argv: [process.execPath, pr1Script],
      sourceEnv: { PATH: process.env.PATH ?? '/usr/bin', HOME: root },
      sessionMode: 'default',
      strictAskingMode: true,
    });
    const errEvs: Array<{ event_type: string; payload?: Record<string, unknown> }> = [];
    adErr.on('acp', (e) => errEvs.push(e));
    try {
      const sErr = await adErr.createSession(ws);
      adErr.prompt(sErr.session_id, 'EXIT_WITH_401');
      await new Promise((r) => setTimeout(r, 150));
      const closedEv = errEvs.find((e) => e.event_type === 'session_closed');
      const errMsg = String(closedEv?.payload?.error ?? '');
      expect(errMsg).toContain('401 unauthorized');
      expect(errMsg).toContain('re-login');
      expect(errMsg).not.toContain('SECRET1234567890');
    } finally {
      await adErr.close();
    }
  });

  it('closes Opus Audit B1 (Windows taskkill /T /F before child.kill) and B2 (linear-time ReDoS-safe URL/PEM redaction)', () => {
    // B1: Windows SIGTERM invokes taskkill /PID <pid> /T /F immediately without calling child.kill first
    const spawnCalls: Array<{ cmd: string; args: string[] }> = [];
    let childKilled = false;
    const fakeChild = {
      pid: 42424,
      kill: () => {
        childKilled = true;
        return true;
      },
    };
    const fakeSpawn = ((cmd: string, args: string[]) => {
      spawnCalls.push({ cmd, args });
      return { on: () => undefined, unref: () => undefined };
    }) as unknown as Parameters<typeof killProcessTree>[3];
    killProcessTree(fakeChild, 'SIGTERM', 'win32', fakeSpawn);
    expect(spawnCalls).toEqual([{ cmd: win32.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'taskkill.exe'), args: ['/PID', '42424', '/T', '/F'] }]);
    expect(childKilled).toBe(false);

    // B2: Linear-time URL credential & PEM redaction (100k colons + 500 unclosed BEGIN headers finish in < 50ms)
    expect(redactSecrets('https://alice:supersecret@example.com/repo')).toBe('https://[REDACTED]@example.com/repo');
    const t0 = performance.now();
    const evilUrl = `http://${':'.repeat(100_000)}`;
    expect(redactSecrets(evilUrl)).toBe(evilUrl);
    const evilPem = '-----BEGIN RSA PRIVATE KEY-----\n'.repeat(500);
    expect(redactSecrets(evilPem + 'PRIVATE_DATA')).toBe('[REDACTED]');
    for (const s of ['CLIENT_SECRET=private_value', '{"password": "private value"}',
      'DATABASE_API_KEY=private_value', 'redis://:private_value@localhost', 'wss://abc:private_value@example.org'])
      expect(redactSecrets(s)).not.toContain('private');
    expect(sanitizeCommandForDisplay('ok\r\nhidden')).toBe('ok\\u000d\\u000ahidden');
    expect(performance.now() - t0).toBeLessThan(50);

    // A-02: Unicode Tags (U+E0041) escaped
    expect(sanitizeCommandForDisplay('ok\u{e0041}bad')).toContain('\\u{e0041}');
  });
});
