// Secrets written into config.json: imported into the (encrypted) secret store, removed from the file, has* markers
// set, a changed password drops the login cookie; logs/config-status.json reports it all without a secret value.
// Also the connection part of --check-config against the fake server.
import { spawn, type ChildProcess } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { SECRET_KEYS } from '@shared/config';
import { clearRegisteredSecrets, redactString } from '@shared/redact';
import { defaultPolicies } from '@shared/tools-spec';
import { dropForeignCookie, importConfigSecrets, reconcileSecretFlags, registerConfigSecrets } from '../../src/main/config-import';
import { alreadyRunningStatus, buildConfigStatus, connectionCheck, semanticChecks, writeConfigStatus } from '../../src/main/config-status';
import { ConfigStore } from '../../src/main/config-store';
import { nodeHttp } from '../../src/main/http';
import { SecretStore, type Cipher } from '../../src/main/secrets';
import { ServerClient } from '../../src/main/server-client';
import { tempDir, testPort } from './helpers';

const ROOT = resolve(__dirname, '..', '..');
const PW = 'pw-imported-9876';
const KEY = 'sk-unit-abcdefghijklmnop';

function cipher(available = true): Cipher {
  const x = (b: Buffer) => Buffer.from(b.map((c) => c ^ 0x5a));
  return { available: () => available, kind: () => 'os', encrypt: (s) => Buffer.concat([Buffer.from('E1'), x(Buffer.from(s, 'utf8'))]), decrypt: (b) => x(b.subarray(2)).toString('utf8') };
}

function setup(config: Record<string, unknown>, opts: { available?: boolean; checkOnly?: boolean; pre?: (s: SecretStore) => void } = {}) {
  const dir = tempDir();
  const path = join(dir, 'config.json');
  writeFileSync(path, JSON.stringify(config, null, 2));
  const notes: string[] = [];
  const store = new ConfigStore({ path, defaultPolicies: defaultPolicies(), checkOnly: opts.checkOnly, onNote: (n) => notes.push(n) });
  registerConfigSecrets(store.getRaw());
  const secrets = new SecretStore(join(dir, 'secrets.json'), cipher(opts.available ?? true));
  opts.pre?.(secrets);
  return { dir, path, store, secrets, notes, file: () => JSON.parse(readFileSync(path, 'utf8')) as Record<string, unknown> };
}

describe('importing secrets from config.json', () => {
  it('stores them encrypted, removes the block at once, sets the has* markers, keeps the rest as written', () => {
    clearRegisteredSecrets();
    const t = setup({ mode: 'server', setupComplete: true, server: { url: 'https://h.example' }, conversation: { replyLanguage: 'cn' }, secrets: { 'server.password': PW, 'api.llm.key': KEY } });
    expect(redactString(`login with ${PW} and ${KEY}`)).not.toMatch(/pw-imported|sk-unit/);
    const r = importConfigSecrets(t.store, t.secrets);
    const warn = reconcileSecretFlags(t.store, t.secrets);
    expect(r).toMatchObject({ imported: ['server.password', 'api.llm.key'], cleared: [], stripped: true, errors: [], warnings: [] });
    expect(warn).toEqual([]);
    const file = t.file();
    expect(file).not.toHaveProperty('secrets');
    expect(file.conversation).toEqual({ replyLanguage: 'cn' });
    expect(file.server).toEqual({ url: 'https://h.example', hasPassword: true });
    expect(file.api).toEqual({ llm: { hasKey: true } });
    expect(t.store.get().server.hasPassword).toBe(true);
    const enc = readFileSync(join(t.dir, 'secrets.json'), 'utf8');
    expect(Object.keys(JSON.parse(enc)).sort()).toEqual(['api.llm.key', 'server.password']);
    expect(enc).not.toContain(PW);
    expect(Buffer.from(enc).toString('base64')).not.toContain(Buffer.from(PW).toString('base64'));
    // a fresh store reads it back
    expect(new SecretStore(join(t.dir, 'secrets.json'), cipher()).get(SECRET_KEYS.serverPassword)).toBe(PW);
    expect(JSON.stringify(t.notes) + JSON.stringify(r)).not.toMatch(/pw-imported|sk-unit/);
  });

  it('a changed password drops the old login cookie; the same password keeps it', () => {
    const cookie = JSON.stringify({ header: 'c=1', names: ['c'], expiresAt: null, origin: 'https://h.example' });
    const t = setup({ server: { url: 'https://h.example' }, secrets: { 'server.password': PW } }, { pre: (s) => (s.set(SECRET_KEYS.serverPassword, 'old-password'), s.set(SECRET_KEYS.serverCookie, cookie)) });
    expect(importConfigSecrets(t.store, t.secrets).cookieDropped).toBe('password_changed');
    expect(t.secrets.has(SECRET_KEYS.serverCookie)).toBe(false);
    const u = setup({ server: { url: 'https://h.example' }, secrets: { 'server.password': PW } }, { pre: (s) => (s.set(SECRET_KEYS.serverPassword, PW), s.set(SECRET_KEYS.serverCookie, cookie)) });
    expect(importConfigSecrets(u.store, u.secrets).cookieDropped).toBeNull();
    expect(u.secrets.get(SECRET_KEYS.serverCookie)).toBe(cookie);
    expect(dropForeignCookie(u.store, u.secrets)).toBe(false);
  });

  it('a cookie for another server address (or of unknown origin) is dropped', () => {
    const t = setup({ server: { url: 'https://new.example' } }, { pre: (s) => s.set(SECRET_KEYS.serverCookie, JSON.stringify({ header: 'c=1', names: ['c'], expiresAt: null, origin: 'https://old.example' })) });
    expect(dropForeignCookie(t.store, t.secrets)).toBe(true);
    expect(t.secrets.has(SECRET_KEYS.serverCookie)).toBe(false);
    const u = setup({ server: { url: 'https://h.example' } }, { pre: (s) => s.set(SECRET_KEYS.serverCookie, JSON.stringify({ header: 'c=1', names: ['c'], expiresAt: null })) });
    expect(dropForeignCookie(u.store, u.secrets)).toBe(true);
  });

  it('bad entries stay in the file with an error; good ones are still imported', () => {
    const t = setup({ server: { url: 'https://h.example' }, secrets: { 'server.password': PW, 'server.pasword': 'typo-secret-value', 'models.hfToken': '<向用户要>' } });
    const r = importConfigSecrets(t.store, t.secrets);
    expect(r.imported).toEqual(['server.password']);
    expect(r.errors.map((e) => e.code).sort()).toEqual(['placeholder', 'unknown_secret']);
    expect(t.file().secrets).toEqual({ 'server.pasword': 'typo-secret-value', 'models.hfToken': '<向用户要>' });
    expect(JSON.stringify(r)).not.toContain('typo-secret-value');
  });

  it('null deletes a stored secret and the marker follows', () => {
    const t = setup({ server: { url: 'https://h.example', hasPassword: true }, secrets: { 'server.password': null } }, { pre: (s) => s.set(SECRET_KEYS.serverPassword, 'old-password') });
    const r = importConfigSecrets(t.store, t.secrets);
    reconcileSecretFlags(t.store, t.secrets);
    expect(r.cleared).toEqual(['server.password']);
    expect(t.secrets.has(SECRET_KEYS.serverPassword)).toBe(false);
    expect(t.file()).toEqual({ server: { url: 'https://h.example', hasPassword: false }, userId: t.store.get().userId });
  });

  it('a has* marker written by hand is corrected and reported', () => {
    const t = setup({ server: { url: 'https://h.example', hasPassword: true } });
    const w = reconcileSecretFlags(t.store, t.secrets);
    expect(w).toMatchObject([{ path: 'server.hasPassword', code: 'managed' }]);
    expect((t.file().server as Record<string, unknown>).hasPassword).toBe(false);
  });

  it('without OS encryption: used for this run only, the block is NOT removed, a warning says so', () => {
    const t = setup({ server: { url: 'https://h.example' }, secrets: { 'server.password': PW } }, { available: false });
    const r = importConfigSecrets(t.store, t.secrets);
    expect(r.stripped).toBe(false);
    expect(r.warnings.map((w) => w.code)).toEqual(['no_encryption']);
    expect(t.secrets.get(SECRET_KEYS.serverPassword)).toBe(PW);
    expect((t.file().secrets as Record<string, unknown>)['server.password']).toBe(PW);
  });

  it('`secrets` that is not an object is left alone with an error', () => {
    const t = setup({ secrets: 'just-a-password-string' });
    const r = importConfigSecrets(t.store, t.secrets);
    expect(r.errors.map((e) => e.code)).toEqual(['type']);
    expect(t.file().secrets).toBe('just-a-password-string');
  });
});

describe('config-status.json', () => {
  it('reports paths, effective settings and which secrets are set - never a value', () => {
    clearRegisteredSecrets();
    const t = setup({
      mode: 'server',
      setupComplete: true,
      server: { url: 'https://h.example/some/path' },
      conversation: { replyLanguage: 'cn', personaId: 'ayaka' },
      shortcuts: { toggleMute: 'M', interrupt: 'Alt+Shift+X' },
      password: 'also-a-secret-value',
      secrets: { 'server.password': PW, 'server.pasword': 'typo-secret-value' },
    });
    const imported = importConfigSecrets(t.store, t.secrets);
    const status = buildConfigStatus({ run: 'launch', appVersion: '0.1.1', configPath: t.path, cfg: t.store.get(), raw: t.store.getRaw(), info: t.store.info, secrets: t.secrets, imported, extraWarnings: reconcileSecretFlags(t.store, t.secrets) });
    expect(status.ok).toBe(false);
    expect(status.errors.map((e) => `${e.path}:${e.code}`).sort()).toEqual(['password:misplaced_secret', 'secrets["server.pasword"]:unknown_secret']);
    const w = Object.fromEntries(status.warnings.map((x) => [x.path, x.code]));
    expect(w).toMatchObject({ 'conversation.replyLanguage': 'enum', 'server.url': 'path_ignored', 'shortcuts.toggleMute': 'bad_shortcut', 'shortcuts.interrupt': 'duplicate_shortcut' });
    expect(status.effective).toMatchObject({ mode: 'server', serverOrigin: 'https://h.example', setupComplete: true, replyLanguage: '', personaId: 'ayaka', startup: '语言选择' });
    expect(status.secrets).toEqual({ 'server.password': '已设', 'api.llm.key': '没设', 'api.asr.key': '没设', 'api.tts.key': '没设', 'models.hfToken': '没设' });
    expect(status.secretsImported).toEqual(['server.password']);
    const path = writeConfigStatus(join(t.dir, 'logs'), status);
    const text = readFileSync(path, 'utf8');
    expect(text).not.toMatch(/pw-imported|typo-secret|also-a-secret/);
    expect(JSON.parse(text).summary).toContain('有 2 个错误');
  });

  it('semantic checks: placeholder / credentials / scheme / setupComplete without a mode / local mode', () => {
    const info = { exists: true, encoding: 'utf8' as const, parseError: null, movedTo: null, from: 3, notes: [], userIdAdded: false };
    const run = (raw: Record<string, unknown>) => {
      const t = setup(raw);
      const r = semanticChecks(t.store.get(), info, t.store.getRaw(), 'check-config');
      return [...r.errors.map((e) => `E ${e.path}:${e.code}`), ...r.warnings.map((e) => `W ${e.path}:${e.code}`)];
    };
    expect(run({ mode: 'server', setupComplete: true, server: { url: '<向用户要>' } })).toEqual(['E server.url:placeholder']);
    expect(run({ mode: 'server', setupComplete: true, server: { url: 'https://u:p@h.example' } })).toEqual(['E server.url:credentials_in_url']);
    expect(run({ mode: 'server', setupComplete: true, server: { url: 'alice.example.com' } })).toEqual(['W server.url:no_scheme']);
    expect(run({ mode: 'server', setupComplete: true, server: { url: '' } })).toEqual(['E server.url:no_url']);
    expect(run({ mode: null, setupComplete: true })).toEqual(['E mode:no_mode']);
    expect(run({ mode: 'api' })).toEqual(['W setupComplete:wizard', 'W api.llm:no_key']);
    const missing = semanticChecks(setup({}).store.get(), { ...info, exists: false }, null, 'check-config');
    expect(missing.errors.map((e) => e.code)).toEqual(['missing']);
    const broken = semanticChecks(setup({}).store.get(), { ...info, parseError: { line: 2, column: 5, hint: '最后一项后面不能有逗号' } }, null, 'check-config');
    expect(broken.errors[0].message).toContain('第 2 行第 5 列附近，最后一项后面不能有逗号');
  });

  it('already running', () => {
    const s = alreadyRunningStatus('0.1.1', 'C:/x/config.json');
    expect(s).toMatchObject({ ok: false, exitCode: 2, run: 'already-running', errors: [{ code: 'already_running' }] });
    expect(s.summary).toContain('先退出它');
  });
});

describe('--check-config connection test (fake server, no voice session)', () => {
  const NEW = testPort(1);
  const OLD = testPort(2);
  const procs: ChildProcess[] = [];
  const start = (port: number, extra: string[]) =>
    new Promise<void>((res, rej) => {
      const p = spawn(process.execPath, [join(ROOT, 'test/fake-server/server.mjs'), '--port', String(port), ...extra], { stdio: ['ignore', 'pipe', 'inherit'] });
      procs.push(p);
      p.stdout!.on('data', (d) => String(d).includes('fake server on') && res());
      p.on('exit', (c) => rej(new Error(`fake server exited ${c}`)));
    });
  beforeAll(async () => {
    await Promise.all([start(NEW, ['--password', PW]), start(OLD, ['--old', '--password', ''])]);
  });
  afterAll(() => procs.forEach((p) => p.kill('SIGTERM')));
  const client = new ServerClient(nodeHttp);

  it('right password: ok, the ws step is skipped, lists brains / personas, flags an unknown persona', async () => {
    const t = setup({ mode: 'server', setupComplete: true, server: { url: `http://127.0.0.1:${NEW}` }, conversation: { personaId: 'nobody' }, secrets: { 'server.password': PW } });
    importConfigSecrets(t.store, t.secrets);
    const r = await connectionCheck(client, t.store.get(), t.secrets);
    expect(r.errors).toEqual([]);
    expect(r.connection).toMatchObject({ tested: true, ok: true, clientTools: true, olderServer: false, brains: ['qwen38', 'moss8b'], personas: ['alice'] });
    expect(r.connection.steps!.map((s) => `${s.id}:${s.state}`)).toEqual(['health:ok', 'login:ok', 'info:ok', 'ws:skip']);
    expect(r.warnings.map((w) => `${w.path}:${w.code}`)).toEqual(['conversation.personaId:unknown_persona']);
  });

  it('wrong password: error on secrets["server.password"]; no password: password_required', async () => {
    const t = setup({ mode: 'server', server: { url: `http://127.0.0.1:${NEW}` }, secrets: { 'server.password': 'wrong-password' } });
    importConfigSecrets(t.store, t.secrets);
    const r = await connectionCheck(client, t.store.get(), t.secrets);
    expect(r.errors.map((e) => `${e.path}:${e.code}`)).toEqual(['secrets["server.password"]:bad_password']);
    const u = setup({ mode: 'server', server: { url: `http://127.0.0.1:${NEW}` } });
    expect((await connectionCheck(client, u.store.get(), u.secrets)).errors.map((e) => e.code)).toEqual(['password_required']);
  });

  it('older server (/api/info 404): ok with a warning; unreachable: error on server.url; not server mode: not tested', async () => {
    const t = setup({ mode: 'server', server: { url: `http://127.0.0.1:${OLD}` } });
    const r = await connectionCheck(client, t.store.get(), t.secrets);
    expect(r.errors).toEqual([]);
    expect(r.connection).toMatchObject({ ok: true, olderServer: true, clientTools: false });
    // (an older server has no /api/devlog either: the developer log stays on this machine)
    expect(r.warnings.map((w) => w.code)).toEqual(['older_server']);
    const dead = setup({ mode: 'server', server: { url: 'http://127.0.0.1:1' } });
    expect((await connectionCheck(client, dead.store.get(), dead.secrets)).errors.map((e) => `${e.path}:${e.code}`)).toEqual(['server.url:connect_network']);
    const local = setup({ mode: 'local' });
    expect((await connectionCheck(client, local.store.get(), local.secrets)).connection).toMatchObject({ tested: false });
  });
});
