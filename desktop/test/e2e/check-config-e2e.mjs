#!/usr/bin/env node
// `--check-config` in the real Electron app (headless ozone, no Xvfb) against the fake server - the flow an AI agent
// follows in docs/ai-setup.md: write config.json (with a `secrets` block) -> run `ALICE.exe --check-config` ->
// read logs/config-status.json + the exit code. Cases: good config (exit 0; password encrypted into secrets.json and
// removed from config.json; no voice session opened), the second run, wrong password (1), an older server (0 + a
// warning), invalid values and a misspelt secret (1), broken JSON (1, file left in place), UTF-16 with BOM, no OS
// encryption (secrets kept in the file + a warning), the app already running (2, nothing changed, no window popped
// up) and a normal start that imports the secrets and logs in with them.
//
//   npm run build && node test/e2e/check-config-e2e.mjs      (writes <run>/check-config-report.json)
//
// Linux test machines have no keyring: ALICE_TEST_BASIC_SAFESTORAGE=1 switches safeStorage to Chromium's basic backend
// so the encrypted path is exercised (Windows always has DPAPI).
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { electronPath, HEADLESS_ARGS, launchElectron, ROOT, startFakeServer, testPort, waitFor, windowByUrl, WORK } from './lib.mjs';

const PORT = Number(process.env.FAKE_PORT ?? testPort(4));
const OLD_PORT = Number(process.env.FAKE_OLD_PORT ?? testPort(5));
const PASSWORD = 'e2e-pass-7f3a91c2';
const WRONG = 'e2e-wrong-0b4d55aa';
const run = join(WORK, `check-config-${new Date().toISOString().replace(/[:.]/g, '-')}`);
mkdirSync(run, { recursive: true });

const checks = [];
function check(name, ok, detail = '') {
  checks.push({ name, ok: !!ok, detail: typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 400) });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  — ${typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 240)}` : ''}`);
}

/** `ALICE.exe --check-config` with its own userData; resolves with the exit code and the status file. */
function checkConfig(userData, { env = {}, encryption = true } = {}) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const p = spawn(electronPath(), [ROOT, ...HEADLESS_ARGS, '--check-config'], {
      cwd: ROOT,
      env: { ...process.env, ALICE_USER_DATA: userData, ALICE_NO_TRAY: '1', ALICE_LOG_CONSOLE: '', ...(encryption ? { ALICE_TEST_BASIC_SAFESTORAGE: '1' } : {}), ...env },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let err = '';
    p.stderr.on('data', (d) => (err += d));
    p.stdout.on('data', () => undefined);
    const timer = setTimeout(() => p.kill('SIGKILL'), 60000);
    p.on('exit', (code, signal) => {
      clearTimeout(timer);
      const sp = join(userData, 'logs', 'config-status.json');
      const status = existsSync(sp) ? JSON.parse(readFileSync(sp, 'utf8')) : null;
      resolve({ code, signal, ms: Date.now() - t0, status, stderr: err });
    });
  });
}

function writeConfig(userData, obj, encoding = 'utf8') {
  mkdirSync(userData, { recursive: true });
  const text = typeof obj === 'string' ? obj : JSON.stringify(obj, null, 2);
  const p = join(userData, 'config.json');
  if (encoding === 'utf16le-bom') writeFileSync(p, Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(text, 'utf16le')]));
  else writeFileSync(p, text, 'utf8');
}
const readConfig = (ud) => JSON.parse(readFileSync(join(ud, 'config.json'), 'utf8'));
const codes = (list) => (list ?? []).map((i) => `${i.path}:${i.code}`);
function allText(ud) {
  const out = [];
  const walk = (d) => {
    for (const f of readdirSync(d, { withFileTypes: true })) {
      const p = join(d, f.name);
      if (f.isDirectory()) {
        if (!/^(Cache|Code Cache|GPUCache|Dawn|blob_storage|Crashpad)/.test(f.name)) walk(p);
      } else if (/\.(json|jsonl|log|txt)$/.test(f.name)) out.push(readFileSync(p, 'utf8'));
    }
  };
  walk(ud);
  return out.join('\n');
}

const fake = await startFakeServer(PORT, ['--password', PASSWORD]);
const old = await startFakeServer(OLD_PORT, ['--old', '--password', '']);
const url = `http://127.0.0.1:${PORT}`;
const good = (extra = {}) => ({ mode: 'server', setupComplete: true, general: { language: 'zh' }, server: { url }, conversation: { replyLanguage: 'zh' }, secrets: { 'server.password': PASSWORD }, ...extra });

try {
  // ------------------------------------------------------------------ 1 good config
  const ud1 = join(run, 'ud-good');
  writeConfig(ud1, good());
  const r1 = await checkConfig(ud1);
  const s1 = r1.status;
  check('good config: exit code 0', r1.code === 0, `code=${r1.code} signal=${r1.signal} ${r1.ms} ms`);
  check('status: run check-config, ok, exitCode 0, no errors', s1?.run === 'check-config' && s1.ok === true && s1.exitCode === 0 && s1.errors.length === 0, { errors: codes(s1?.errors), warnings: codes(s1?.warnings) });
  check('status: connection tested ok, ws step skipped (no session), client tools announced', s1?.connection?.ok === true && s1.connection.steps.map((x) => `${x.id}:${x.state}`).join(',') === 'health:ok,login:ok,info:ok,ws:skip' && s1.connection.clientTools === true, s1?.connection);
  check('status: secrets 已设 / 没设, server.password imported', s1?.secrets?.['server.password'] === '已设' && s1.secrets['api.llm.key'] === '没设' && s1.secretsImported.join() === 'server.password', { secrets: s1?.secrets, imported: s1?.secretsImported, storage: s1?.secretsStorage });
  check('status: effective settings', s1?.effective?.mode === 'server' && s1.effective.serverOrigin === url && s1.effective.replyLanguage === 'zh' && s1.effective.setupComplete === true && s1.effective.startup === '桌宠', s1?.effective);
  const c1 = readConfig(ud1);
  check('config.json: secrets removed, hasPassword true, the rest as written + userId', !('secrets' in c1) && c1.server.hasPassword === true && c1.conversation.replyLanguage === 'zh' && /^desk-/.test(c1.userId), c1);
  const enc = existsSync(join(ud1, 'secrets.json')) ? readFileSync(join(ud1, 'secrets.json'), 'utf8') : '';
  check('secrets.json holds server.password, encrypted', Object.keys(JSON.parse(enc || '{}')).includes('server.password') && !enc.includes(PASSWORD));
  check('no password in any log / status / config file', !allText(ud1).includes(PASSWORD));
  const st1 = await fake.state();
  check('no voice session was opened on the server (no WebSocket handshake)', st1.handshakes.length === 0, `handshakes=${st1.handshakes.length}`);
  check('main.log records the check without the password', readFileSync(join(ud1, 'logs', 'main.log'), 'utf8').includes('check-config: ok=true'));

  // second run: password read back from secrets.json (decrypts), nothing to import
  const r1b = await checkConfig(ud1);
  check('second run: exit 0, logs in with the stored password, nothing imported', r1b.code === 0 && r1b.status?.connection?.ok === true && r1b.status.secretsImported.length === 0, { code: r1b.code, errors: codes(r1b.status?.errors) });

  // ------------------------------------------------------------------ 2 wrong password
  const ud2 = join(run, 'ud-wrong');
  writeConfig(ud2, good({ secrets: { 'server.password': WRONG } }));
  const r2 = await checkConfig(ud2);
  check('wrong password: exit code 1', r2.code === 1, `code=${r2.code}`);
  check('wrong password: error on secrets["server.password"] (bad_password)', codes(r2.status?.errors).join() === 'secrets["server.password"]:bad_password', codes(r2.status?.errors));
  check('wrong password: not in any file', !allText(ud2).includes(WRONG));

  // ------------------------------------------------------------------ 3 older server
  const ud3 = join(run, 'ud-old');
  writeConfig(ud3, { mode: 'server', setupComplete: true, general: { language: 'zh' }, server: { url: `http://127.0.0.1:${OLD_PORT}` } });
  const r3 = await checkConfig(ud3);
  check('older server (/api/info 404): exit code 0', r3.code === 0, `code=${r3.code}`);
  check('older server: warning older_server, connection ok, no client tools', codes(r3.status?.warnings).includes('server.url:older_server') && r3.status.connection.ok === true && r3.status.connection.olderServer === true && r3.status.connection.clientTools === false, codes(r3.status?.warnings));

  // ------------------------------------------------------------------ 4 invalid values, unknown fields, a misspelt secret
  const ud4 = join(run, 'ud-invalid');
  writeConfig(ud4, { mode: 'server', setupComplete: true, general: { language: 'zh' }, server: { url }, conversation: { replyLanguage: 'cn' }, petx: 1, secrets: { 'server.pasword': PASSWORD } });
  const r4 = await checkConfig(ud4);
  check('invalid config: exit code 1', r4.code === 1, `code=${r4.code}`);
  const rejected = codes(r4.status?.errors);
  check('invalid config: bad secret and missing login identified', rejected.includes('secrets["server.password"]:password_required') && rejected.includes('secrets["server.pasword"]:unknown_secret'), rejected);
  check('invalid config: invalid language and unknown field rejected as on a live reload', rejected.includes('conversation.replyLanguage:enum') && rejected.includes('petx:unknown_field'), rejected);
  const c4 = readConfig(ud4);
  check('invalid config: the misspelt secret stays in config.json for fixing; the invalid value is not rewritten', c4.secrets?.['server.pasword'] === PASSWORD && c4.conversation.replyLanguage === 'cn');
  check('invalid config: the misspelt secret value is not in the status or the logs', !readFileSync(join(ud4, 'logs', 'config-status.json'), 'utf8').includes(PASSWORD) && !readFileSync(join(ud4, 'logs', 'main.log'), 'utf8').includes(PASSWORD));

  // ------------------------------------------------------------------ 5 broken JSON
  const ud5 = join(run, 'ud-broken');
  const broken = `{\n  "mode": "server",\n  "secrets": {"server.password": "${PASSWORD}"},\n}\n`;
  writeConfig(ud5, broken);
  const r5 = await checkConfig(ud5);
  check('broken JSON: exit code 1, invalid_json with line / column', r5.code === 1 && r5.status?.errors?.[0]?.code === 'invalid_json' && /第 4 行第 1 列附近，最后一项后面不能有逗号/.test(r5.status.errors[0].message), r5.status?.errors?.[0]?.message);
  check('broken JSON: file left in place, nothing renamed, password not echoed', readFileSync(join(ud5, 'config.json'), 'utf8') === broken && !readdirSync(ud5).some((f) => f.includes('corrupt')) && !readFileSync(join(ud5, 'logs', 'config-status.json'), 'utf8').includes(PASSWORD));

  // ------------------------------------------------------------------ 6 UTF-16 with BOM (PowerShell 5 Out-File)
  const ud6 = join(run, 'ud-utf16');
  writeConfig(ud6, good(), 'utf16le-bom');
  const r6 = await checkConfig(ud6);
  check('UTF-16 LE + BOM config: exit 0, imported, rewritten as UTF-8 without the secrets', r6.code === 0 && r6.status?.secretsImported?.join() === 'server.password' && !('secrets' in readConfig(ud6)), { code: r6.code, notes: r6.status?.notes });

  // ------------------------------------------------------------------ 7 no OS encryption
  const ud7 = join(run, 'ud-noenc');
  writeConfig(ud7, good());
  const r7 = await checkConfig(ud7, { encryption: false });
  if (process.platform === 'win32') {
    check('Windows always uses DPAPI', r7.code === 0 && r7.status.secretsStorage === 'os' && r7.status.connection.ok);
    const stored = readFileSync(join(ud7, 'secrets.json'), 'utf8');
    check('Windows protects secrets without a test keyring', !readConfig(ud7).secrets && !stored.includes(PASSWORD) && !!JSON.parse(stored)['server.password']);
  } else {
    check('no OS encryption: exit 0 (password used for this run), warning no_encryption', r7.code === 0 && codes(r7.status?.warnings).includes('secrets:no_encryption') && r7.status.secretsStorage === 'unavailable' && r7.status.connection.ok === true, codes(r7.status?.warnings));
    check('no OS encryption: secrets stay in config.json, no secrets.json written with it', readConfig(ud7).secrets?.['server.password'] === PASSWORD && !(existsSync(join(ud7, 'secrets.json')) && readFileSync(join(ud7, 'secrets.json'), 'utf8').includes('server.password')));
  }

  // ------------------------------------------------------------------ 8 already running
  const ud8 = join(run, 'ud-running');
  writeConfig(ud8, { setupComplete: false });
  const app = await launchElectron({ userData: ud8, env: { ALICE_TEST_BASIC_SAFESTORAGE: '1' } });
  try {
    await windowByUrl(app, 'settings.html');
    const windowsBefore = app.windows().length;
    const before = readFileSync(join(ud8, 'config.json'), 'utf8');
    const r8 = await checkConfig(ud8);
    check('app already running: exit code 2', r8.code === 2, `code=${r8.code} signal=${r8.signal}`);
    check('app already running: status says to quit the running app first', r8.status?.run === 'already-running' && r8.status.exitCode === 2 && r8.status.errors[0].code === 'already_running' && r8.status.errors[0].message.includes('先退出正在运行的 ALICE'), r8.status?.summary);
    check('app already running: config.json untouched (secrets not imported by the check run)', readFileSync(join(ud8, 'config.json'), 'utf8') === before);
    await new Promise((r) => setTimeout(r, 800));
    check('app already running: the running app did not pop up another window', app.windows().length === windowsBefore, `${windowsBefore} -> ${app.windows().length}`);
  } finally {
    await app.close().catch(() => undefined);
  }

  // ------------------------------------------------------------------ 9 a normal start imports the secrets and logs in with them
  const ud9 = join(run, 'ud-launch');
  writeConfig(ud9, good());
  const before9 = (await fake.state()).handshakes.length;
  const app9 = await launchElectron({ userData: ud9, env: { ALICE_TEST_BASIC_SAFESTORAGE: '1' } });
  try {
    await windowByUrl(app9, 'pet.html', 30000);
    const st9 = await waitFor(async () => {
      const s = await fake.state();
      return s.handshakes.length > before9 ? s : null;
    }, { timeout: 30000, what: 'pet handshake' });
    check('normal start: straight to the pet, which logs in with the imported password (cookie in the handshake)', /alice_test_session=[0-9a-f]{32}/.test(st9.handshakes.at(-1)?.cookie ?? ''));
    const s9 = JSON.parse(readFileSync(join(ud9, 'logs', 'config-status.json'), 'utf8'));
    check('normal start: config-status.json written (run launch), secrets imported and removed from config.json', s9.run === 'launch' && s9.ok === true && s9.secretsImported.join() === 'server.password' && !('secrets' in readConfig(ud9)), { run: s9.run, ok: s9.ok, errors: codes(s9.errors) });
    check('normal start: no password in any file', !allText(ud9).includes(PASSWORD));
  } finally {
    await app9.close().catch(() => undefined);
  }
} catch (e) {
  check('check-config e2e run', false, e instanceof Error ? (e.stack ?? e.message) : String(e));
} finally {
  fake.stop();
  old.stop();
}

const failed = checks.filter((c) => !c.ok);
writeFileSync(join(run, 'check-config-report.json'), JSON.stringify({ checks, failed: failed.length, run }, null, 1));
console.log(`\n${checks.length - failed.length}/${checks.length} checks passed  (${run})`);
process.exit(failed.length ? 1 : 0);
