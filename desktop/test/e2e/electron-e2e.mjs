#!/usr/bin/env node
// End-to-end in the real Electron app (headless ozone + SwiftShader, no Xvfb) against the fake server:
//   wizard (server mode) -> wrong password fails at "登录" -> right password: 4 steps green -> self-test -> 开始 ->
//   pet connects (handshake carries the login cookie) -> declares client tools -> server calls a tool -> the
//   confirmation card appears -> 允许 -> the result reaches the server. Then: deny, cancel while asking (§4b),
//   cancel after the result, a tool this OS cannot run, an abnormal close + reconnect, the developer log upload
//   (logging.uploadToServer: the pet timeline reaches POST /api/devlog, nothing once switched off, the last events
//   are sent when the app quits), the diagnostics bundle.
//
//   npm run build && node test/e2e/electron-e2e.mjs        (writes out/test-work/e2e-report.json, screenshots)
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchElectron, sleep, startFakeServer, testPort, waitFor, windowByUrl, ROOT, WORK } from './lib.mjs';

const windows = process.platform === 'win32';
const PORT = Number(process.env.FAKE_PORT ?? testPort(4));
const run = join(WORK, `e2e-${new Date().toISOString().replace(/[:.]/g, '-')}`);
const userData = join(run, 'userData');
const shots = process.env.ALICE_SHOTS_DIR ?? join(run, 'shots');
mkdirSync(shots, { recursive: true });

const checks = [];
function check(name, ok, detail = '') {
  checks.push({ name, ok: !!ok, detail: typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 400) });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  — ${typeof detail === 'string' ? detail : JSON.stringify(detail).slice(0, 200)}` : ''}`);
}

const fake = await startFakeServer(PORT, ['--password', 'test-pass', '--auto-call', 'desktop_clipboard_write']);
const app = await launchElectron({ userData, env: { ALICE_DIAG_DIR: join(run, 'diag') } });
const stderr = [];
app.process().stderr.on('data', (d) => stderr.push(String(d)));
const pageErrors = [];
app.on('window', (w) => w.on('pageerror', (e) => pageErrors.push(`${w.url()}: ${e.message}`)));

try {
  // ---------------------------------------------------------------- wizard
  const settings = await windowByUrl(app, 'settings.html');
  settings.on('pageerror', (e) => pageErrors.push(`settings: ${e.message}`));
  await settings.getByTestId('language-zh').click();
  await settings.waitForSelector('[data-testid=step-welcome]');
  await settings.evaluate(() => window.alice.config.update({ logging: { uploadToServer: true } }));
  await settings.click('[data-testid=next]');
  await settings.waitForSelector('[data-testid=step-mode]');
  check('online mode is preselected on first launch', await settings.locator('[data-testid=next]').isEnabled());
  await settings.click('[data-testid=mode-server]');
  await settings.waitForSelector('[data-testid=next]:not([disabled])');
  await settings.click('[data-testid=next]');
  await settings.waitForSelector('[data-testid=step-server]');
  await settings.fill('[data-testid=server-url]', `http://127.0.0.1:${PORT}`);
  await settings.fill('[data-testid=server-password]', 'wrong-password');
  await settings.click('[data-testid=server-test]');
  await settings.waitForSelector('[data-step=login][data-state=fail]', { timeout: 15000 });
  check('wrong password fails at the login step', true, await settings.locator('[data-step=login]').innerText());
  check('next stays disabled after a failed test', await settings.locator('[data-testid=next]').isDisabled());
  await settings.fill('[data-testid=server-password]', 'test-pass');
  await settings.click('[data-testid=server-test]');
  await settings.waitForSelector('[data-step=ws][data-state=ok]', { timeout: 20000 });
  const states = await settings.$$eval('[data-step]', (els) => els.map((e) => `${e.getAttribute('data-step')}:${e.getAttribute('data-state')}`));
  check('connection test: health, login, info, ws all green', states.join(',') === 'health:ok,login:ok,info:ok,ws:ok', states.join(','));
  check('server announces computer control', (await settings.locator('[data-testid=server-client-tools]').innerText()).includes('支持'));
  await settings.screenshot({ path: join(shots, 'e2e-wizard-server-ok.png') });
  await settings.click('[data-testid=next]');
  await settings.waitForSelector('[data-testid=step-tools]');
  await settings.click('[data-testid=selftest-all]');
  await waitFor(async () => (await settings.locator('[data-testid=selftest-all]').isEnabled()) && (await settings.locator('[data-tool=desktop_system_info][data-state=ok]').count()) > 0, { timeout: 30000, what: 'self-test' });
  const unavailable = await settings.$$eval('[data-tool][data-state=unavailable]', (els) => els.map((e) => e.getAttribute('data-tool')));
  check('self-test matches the current platform', ['desktop_open_app', 'desktop_media', 'desktop_find_files'].every((n) => unavailable.includes(n) === !windows), unavailable.join(','));
  await settings.screenshot({ path: join(shots, 'e2e-wizard-tools.png') });
  await settings.click('[data-testid=next]');
  await settings.waitForSelector('[data-testid=step-done]');
  await settings.click('[data-testid=next]');

  // ---------------------------------------------------------------- pet + client tools
  const pet = await windowByUrl(app, 'pet.html', 30000);
  pet.on('console', (m) => m.type() === 'error' && pageErrors.push(`pet console: ${m.text()}`));
  const st1 = await waitFor(async () => {
    const s = await fake.state();
    return s.updates.some((u) => u.client_tools) ? s : null;
  }, { timeout: 30000, what: 'client_tools declaration' });
  const hs = st1.handshakes.at(-1);
  check('WebSocket handshake carries the login cookie (name taken from Set-Cookie)', /alice_test_session=[0-9a-f]{32}/.test(hs?.cookie ?? ''), hs?.cookie ? 'alice_test_session=***' : 'no cookie');
  const decl = st1.updates.find((u) => u.client_tools);
  const names = decl.client_tools.tools.map((t) => t.name);
  check('declared tools: version 1, desktop_ prefix, all ten', decl.client_tools.version === 1 && names.every((n) => /^desktop_[a-z0-9_]{1,48}$/.test(n)) && names.length === 10, names.join(','));
  const firstUpdate = st1.updates[0];
  check('first session.update carries user_id and translate', typeof firstUpdate.user_id === 'string' && firstUpdate.user_id.startsWith('desk-') && typeof firstUpdate.translate === 'object', { user_id: firstUpdate.user_id?.slice(0, 9), translate: firstUpdate.translate });

  const confirmWin = await windowByUrl(app, 'confirm.html', 20000);
  await confirmWin.waitForSelector('[data-testid=confirm-card]', { timeout: 20000 });
  check('ask policy: confirmation card shows "她想…"', (await confirmWin.locator('[data-testid=confirm-card]').innerText()).includes('她想'));
  await confirmWin.screenshot({ path: join(shots, 'e2e-confirm.png') });
  await confirmWin.click('[data-testid=confirm-allow]');
  const st2 = await waitFor(async () => {
    const s = await fake.state();
    return s.results.length >= 1 ? s : null;
  }, { timeout: 20000, what: 'tool result' });
  const r1 = st2.results[0];
  check('allowed call: result reaches the server for the same call_id', r1.known && r1.call_id === st2.calls[0].call_id && ['ok', 'error'].includes(r1.status), { status: r1.status, error: r1.error, data: r1.data });
  check('allowed clipboard write returned ok', r1.status === 'ok', { status: r1.status, error: r1.error });

  // deny
  const c2 = await fake.post('/__test/call?name=desktop_clipboard_read&args=%7B%7D');
  await confirmWin.waitForSelector(`[data-testid=confirm-card][data-id="${c2.call_id}"]`, { timeout: 15000 });
  await confirmWin.click(`[data-testid=confirm-card][data-id="${c2.call_id}"] [data-testid=confirm-deny]`);
  const r2 = (await waitFor(async () => (await fake.state()).results.find((r) => r.call_id === c2.call_id), { what: 'deny result' }));
  check('denied call: status denied, error "the user declined"', r2.status === 'denied' && r2.error === 'the user declined', r2);

  // cancel while asking (§4b): the card closes, the tool never runs, nothing is sent
  const c3 = await fake.post('/__test/call?name=desktop_clipboard_read&args=%7B%7D');
  await confirmWin.waitForSelector(`[data-testid=confirm-card][data-id="${c3.call_id}"]`, { timeout: 15000 });
  await fake.post(`/__test/cancel?call_id=${c3.call_id}&reason=reply_cancelled`);
  await waitFor(async () => (await confirmWin.locator(`[data-testid=confirm-card][data-id="${c3.call_id}"]`).count()) === 0, { timeout: 8000, what: 'card closed after cancel' });
  await sleep(1500);
  check('cancel while asking: card closed and no result sent', !(await fake.state()).results.some((r) => r.call_id === c3.call_id));

  // cancel after the result: ignored
  const c4 = await fake.post('/__test/call?name=desktop_system_info&args=%7B%7D');
  const r4 = await waitFor(async () => (await fake.state()).results.find((r) => r.call_id === c4.call_id), { what: 'system info result' });
  await fake.post(`/__test/cancel?call_id=${c4.call_id}&reason=timeout`);
  await sleep(800);
  check('allow policy runs without a card; system info ok', r4.status === 'ok' && typeof r4.data?.time_zone === 'string', { status: r4.status, keys: Object.keys(r4.data ?? {}) });
  check('cancel after the result is ignored (still exactly one result)', (await fake.state()).results.filter((r) => r.call_id === c4.call_id).length === 1);

  // Never advance the user's real media player on Windows.
  const args = encodeURIComponent(JSON.stringify({ action: windows ? 'invalid' : 'next' }));
  const c5 = await fake.post('/__test/call?name=desktop_media&args=' + args);
  const r5 = await waitFor(async () => (await fake.state()).results.find((r) => r.call_id === c5.call_id), { what: 'unavailable result' });
  check('unsupported call is rejected without a card', windows ? r5.status === 'error' && /bad arguments/.test(r5.error) : r5.status === 'unavailable', r5);

  // pet state + screenshot
  await pet.waitForSelector('[data-testid=status-ring]');
  const petStatus = await pet.getAttribute('[data-testid=pet]', 'data-status');
  check('pet shows a live status (listening / muted / user)', ['listening', 'user', 'muted', 'speaking', 'thinking'].includes(petStatus), petStatus);
  await pet.screenshot({ path: join(shots, 'e2e-pet-live.png') });

  // abnormal close -> reconnect with the cookie again
  const before = (await fake.state()).handshakes.length;
  await fake.post('/__test/close?code=1011&reason=test');
  await waitFor(async () => (await pet.getAttribute('[data-testid=pet]', 'data-status')) === 'offline', { timeout: 5000, what: 'offline status' });
  await pet.screenshot({ path: join(shots, 'e2e-pet-offline.png') });
  const st6 = await waitFor(async () => {
    const s = await fake.state();
    return s.handshakes.length > before && s.updates.filter((u) => u.client_tools).length >= 2 ? s : null;
  }, { timeout: 15000, what: 'reconnect' });
  check('abnormal close: reconnects, sends the cookie again and re-declares the tools', /alice_test_session=/.test(st6.handshakes.at(-1).cookie ?? ''));

  // ---------------------------------------------------------------- developer log (logging.uploadToServer, explicit opt-in)
  const interrupt = () =>
    app.evaluate(({ BrowserWindow }) => {
      for (const w of BrowserWindow.getAllWindows()) if (w.webContents.getURL().includes('pet.html')) w.webContents.send('alice:event', 'pet.command', { type: 'interrupt' });
    });
  // a few server events (what a real server sends during a turn), then the stop command
  for (const ev of [
    { type: 'input_audio_buffer.speech_started', at_sample: 16000 },
    { type: 'conversation.item.transcript', turn_id: 't0', text: '你好呀', status: 'done', revision: 1 },
  ]) {
    await fetch(`${fake.base}/__test/event`, { method: 'POST', body: JSON.stringify(ev) });
  }
  await interrupt();
  const want = [ 'main.engine.start', 'engine.start', 'session.created', 'mic.settings', 'server.event', 'ws.state', 'ws.close', 'user.stop', 'clock.sync'];
  const dl = await waitFor(async () => {
    const s = await fake.state();
    const kinds = new Set(s.devlog.map((e) => e.kind));
    return want.every((k) => kinds.has(k)) ? s : null;
  }, { timeout: 25000, what: 'developer log upload' }).catch(async (e) => {
    const s = await fake.state();
    check('developer log upload', false, `${e.message}; got ${[...new Set(s.devlog.map((x) => x.kind))].join(',')}`);
    return s;
  });
  check('developer log: the pet timeline reaches POST /api/devlog', want.every((k) => dl.devlog.some((e) => e.kind === k)), [...new Set(dl.devlog.map((e) => e.kind))].join(','));
  const mic = dl.devlog.find((e) => e.kind === 'mic.settings');
  check('developer log: mic settings asked for and actually applied', mic?.requested?.aec === true && typeof mic?.applied?.echoCancellation === 'boolean', { requested: mic?.requested, applied: mic?.applied, device: mic?.device });
  const srv = dl.devlog.filter((e) => e.kind === 'server.event').map((e) => e.type);
  const tr = dl.devlog.find((e) => e.kind === 'server.event' && e.type === 'conversation.item.transcript');
  check('developer log: arrival of server events, with the text', srv.includes('input_audio_buffer.speech_started') && tr?.text === '你好呀' && tr?.turn_id === 't0', [...new Set(srv)].join(','));
  const sids = [...new Set(dl.devlog.map((e) => e._session_id))];
  check('developer log: one request per server session (both sessions of this run, no orphans)', sids.length >= 2 && sids.every((x) => /^sess-[0-9a-f]+$/.test(x ?? '')), sids.join(','));
  const stop = dl.devlog.find((e) => e.kind === 'user.stop');
  check('developer log: the stop command is recorded with the session', stop?.source === 'command' && /^sess-/.test(stop?.session_id ?? ''), stop);
  check('developer log: client run id + app version on every upload', dl.devlog.every((e) => /^run-/.test(e._client_session) && e._app_version === JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8')).version));
  check('developer log: no password or cookie value uploaded', !JSON.stringify(dl.devlog).includes('test-pass') && !/alice_test_session=[0-9a-f]{8}/.test(JSON.stringify(dl.devlog)));
  const status = await pet.evaluate(() => window.alice.logs.devlogStatus());
  check('developer log status: supported, uploaded, nothing dropped', status.supported === true && status.uploaded > 0 && status.dropped === 0, status);
  // switched off: nothing more leaves the machine
  await pet.evaluate(() => window.alice.config.update({ logging: { uploadToServer: false } }));
  await sleep(1000);
  const n0 = (await fake.state()).devlog.length;
  await interrupt();
  await sleep(4500);
  check('developer log off: nothing more is uploaded', (await fake.state()).devlog.length === n0);
  await pet.evaluate(() => window.alice.config.update({ logging: { uploadToServer: true } }));

  // server error event bad_client_tools surfaces (bubble + errors.jsonl)
  await fetch(`${fake.base}/__test/event`, { method: 'POST', body: JSON.stringify({ type: 'error', code: 'bad_client_tools', message: 'tool limit exceeded' }) });
  await waitFor(async () => (await pet.locator('[data-testid=bubble]').innerText().catch(() => '')).includes('工具声明'), { timeout: 5000, what: 'bad_client_tools bubble' });
  check('bad_client_tools error is shown on the pet', true);

  // diagnostics bundle (through the real bridge from the pet window)
  const diag = await pet.evaluate(() => window.alice.logs.exportDiagnostics());
  const readZip = list => windows
    ? execFileSync('tar.exe', [list ? '-tf' : '-xOf', diag.path]).toString()
    : execFileSync('unzip', [list ? '-l' : '-p', diag.path]).toString();
  const list = diag.ok ? readZip(true) : '';
  check('diagnostics zip has logs, config, system, versions', diag.ok && ['logs/main.log', 'logs/errors.jsonl', 'logs/tools.jsonl', 'logs/config-status.json', 'config.json', 'system.json', 'versions.json', 'selftest.json'].every((f) => list.includes(f)), list.split('\n').filter((l) => /\.(log|json|jsonl|txt)$/.test(l.trim())).map((l) => l.trim().split(/\s+/).pop()).join(' '));
  if (diag.ok) {
    const txt = readZip(false);
    check('diagnostics zip contains no password / cookie value', !txt.includes('test-pass') && !/alice_test_session=[0-9a-f]{8}/.test(txt));
  }

  // log files
  const logs = join(userData, 'logs');
  const tools = readFileSync(join(logs, 'tools.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  check('tools.jsonl: one line per call with policy, decision, status, ms', tools.filter((t) => t.call_id && t.tool).length >= 4 && tools.every((t) => t.event === 'cancel' || (t.policy && t.decision && t.status && typeof t.ms === 'number')), tools.map((t) => `${t.tool ?? t.event}:${t.decision ?? t.state}:${t.status ?? t.reason}`).join(' '));
  check('tools.jsonl records the cancels (§4b)', tools.filter((t) => t.event === 'cancel').length >= 2 && tools.some((t) => t.call_id === c3.call_id && t.withdrawn === 'reply_cancelled'));
  const errs = readFileSync(join(logs, 'errors.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  check('errors.jsonl: login failure, abnormal ws close, server error event', errs.some((e) => e.source === 'login') && errs.some((e) => e.source === 'ws' && e.code === 'close_1011') && errs.some((e) => e.code === 'bad_client_tools'), errs.map((e) => `${e.source}:${e.code}`).join(' '));
  check('errors.jsonl fields', errs.every((e) => ['ts', 'level', 'source', 'code', 'message', 'stack', 'context', 'app_version', 'os', 'session_id'].every((k) => k in e)));
  const allLogs = readdirSync(logs).map((f) => readFileSync(join(logs, f), 'utf8')).join('\n');
  check('no password or cookie value in any log file', !allLogs.includes('test-pass') && !/alice_test_session=[0-9a-f]{8}/.test(allLogs));
  const sessionFile = readdirSync(logs).find((f) => f.startsWith('session-'));
  const sess = sessionFile ? readFileSync(join(logs, sessionFile), 'utf8') : '';
  check('session log: session.created, ws.close 1011, reconnect.scheduled', sess.includes('"session.created"') && sess.includes('"code":1011') && sess.includes('reconnect.scheduled'));
  check('renderer.log and main.log exist', existsSync(join(logs, 'main.log')) && existsSync(join(logs, 'renderer.log')));
  check('session log: the developer-log timeline is written locally too (mic.settings, server.event, clock.sync)', sess.includes('"mic.settings"') && sess.includes('"server.event"') && sess.includes('"clock.sync"'));
  check('no uncaught page errors', pageErrors.length === 0, pageErrors.slice(0, 3).join(' | '));
  // quitting sends the last events (app.quit) before the process exits
  const beforeQuit = (await fake.state()).devlog.length;
  await app.close();
  const quitState = await fake.state();
  check('developer log: the last events are sent when the app quits', quitState.devlog.slice(beforeQuit).some((e) => e.kind === 'app.quit'), quitState.devlog.slice(beforeQuit).map((e) => e.kind).join(','));
} catch (e) {
  check('e2e run', false, e instanceof Error ? e.stack ?? e.message : String(e));
} finally {
  await app.close().catch(() => undefined);
  fake.stop();
}

// API mode uses loopback fixtures and no external model downloads.
{
  const fake2 = await startFakeServer(PORT, ['--password', 'test-pass']);
  const ud2 = join(run, 'userData-api');
  const app2 = await launchElectron({ userData: ud2 });
  try {
    const w = await windowByUrl(app2, 'settings.html');
    await w.getByTestId('language-zh').click();
    await w.waitForSelector('[data-testid=step-welcome]');
    await w.click('[data-testid=next]');
    await w.click('[data-testid=mode-api]');
    await w.click('[data-testid=next]');
    await w.waitForSelector('[data-testid=step-api]');
    await w.locator('[data-testid=step-api] details > summary').click();
    for (const c of ['llm', 'asr', 'tts']) {
      await w.fill(`[data-testid=api-${c}-base]`, `http://127.0.0.1:${PORT}/v1`);
      await w.fill(`[data-testid=api-${c}-model]`, 'test-model');
      await w.fill(`[data-testid=api-${c}-key]`, c === 'asr' ? 'wrong-key' : 'test-key');
      await w.click(`[data-testid=api-${c}-test]`);
      await w.waitForFunction((id) => !document.querySelector(`[data-testid=api-${id}-test]`).disabled, c);
    }
    const asrFail = await w.locator('[data-testid=api-asr-result]').innerText();
    check('API mode: a wrong key fails with the HTTP status', /401/.test(asrFail), asrFail);
    check('API mode: optional ASR failure does not block text chat', await w.locator('[data-testid=next]').isEnabled());
    await w.fill('[data-testid=api-asr-key]', 'test-key');
    await w.click('[data-testid=api-asr-test]');
    await w.waitForSelector('[data-testid=api-asr-result] .text-success', { timeout: 15000 });
    const lat = await w.locator('[data-testid=api-llm-result]').innerText();
    check('API mode: LLM / ASR / TTS tests pass with latency shown', /用时 \d+ ms/.test(lat), lat);
    await w.click('[data-testid=next]');
    await w.waitForSelector('[data-testid=step-done]');
    await w.click('[data-testid=next]');
    await w.fill('[data-testid=chat-input]', '你好');
    await w.click('[data-testid=chat-send]');
    await w.waitForSelector('[data-testid=chat-timing]');
    check('API mode: chat works without downloads or voice server', await w.locator('[data-role=assistant]').count() === 1);
    await w.screenshot({ path: join(shots, 'e2e-api-chat.png') });
    const logs2 = join(ud2, 'logs');
    const all2 = readdirSync(logs2).map((f) => readFileSync(join(logs2, f), 'utf8')).join('\n');
    check('API mode: no API key in any log file', !all2.includes('test-key') && !all2.includes('wrong-key'));
    check('API mode: the key is not in config.json (safeStorage / memory only)', !readFileSync(join(ud2, 'config.json'), 'utf8').includes('test-key'));
  } catch (e) {
    check('API-mode e2e run', false, e instanceof Error ? e.stack ?? e.message : String(e));
  } finally {
    await app2.close().catch(() => undefined);
    fake2.stop();
  }
}

const failed = checks.filter((c) => !c.ok);
writeFileSync(join(run, 'e2e-report.json'), JSON.stringify({ checks, failed: failed.length, run }, null, 1));
writeFileSync(join(run, 'electron-stderr.log'), stderr.join(''));
console.log(`\n${checks.length - failed.length}/${checks.length} checks passed  (${run})`);
process.exit(failed.length ? 1 : 0);
