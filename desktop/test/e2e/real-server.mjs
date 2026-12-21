#!/usr/bin/env node
// Integration check against a REAL ALICE server (real ear / brain / TTS): the real Electron app (headless), set up
// for server mode, hears a recorded clip through Chromium's fake capture device (--use-file-for-fake-audio-capture),
// and we watch the whole chain for each turn: session.created features -> tool declaration -> client_tool.call ->
// executed here (tools.jsonl) -> client_tool.result -> her reply (text) -> her audio actually rendered in the pet.
// One app launch = one session = one turn (the clip has 3 s of silence in front so the session is up first).
//
//   npm run build
//   node test/e2e/real-server.mjs --url http://127.0.0.1:18963 --audio <dir with *.wav> --plan plan.json --out <dir>
//        [--server-logs <server session_log_dir>] [--live-health http://127.0.0.1:18880/health]
//        [--password-file <file>] [--devlog-dir <server devlog dir>] [--timeline "<python> <scripts/session_timeline.py>"]
//        [--user-prefix desk-it] (the memory user id of each turn: <prefix><turn id>)
//
// plan.json: [{"id": "ja_clip_allow", "wav": "ja_clip.wav", "lang": "ja", "confirm": "allow" | "deny" | "interrupt" |
//              "none", "policies": {"desktop_clipboard_read": "ask"}, "clipboard": "text put on the clipboard first", "wait_s": 45}]
//   "sequence": [{"wav": "a.wav"}, {"silence_s": 6}, {"wav": "b.wav"}] instead of "wav": the mic plays them in a row (a
//   barge-in while she answers); "stop_after_s": press the stop command that long after her voice is first rendered.
// --live-health: before each turn the given /health must report sessions == 0 (someone using a shared deployment).
// --password-file: the server's access password goes into config.json's secrets (imported to safeStorage at start).
// --devlog-dir / --timeline: the developer log (logging.uploadToServer, default on): the client log the app uploaded for
//   the session (<devlog-dir>/<day>/<session>.client.jsonl) is copied next to the result, and the per-turn table of
//   scripts/session_timeline.py (server + client logs) is written as timeline.md / timeline.json.
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { launchElectron, sleep, waitFor, windowByUrl } from './lib.mjs';

const args = process.argv.slice(2);
const opt = (n, d) => {
  const i = args.indexOf(n);
  return i >= 0 ? args[i + 1] : d;
};
const URL_ = opt('--url');
const AUDIO = opt('--audio');
const PLAN = JSON.parse(readFileSync(opt('--plan'), 'utf8'));
const OUT = opt('--out');
const SERVER_LOGS = opt('--server-logs', '');
const LIVE = opt('--live-health', '');
const PASSWORD_FILE = opt('--password-file', '');
const DEVLOG_DIR = opt('--devlog-dir', '');
const TIMELINE = opt('--timeline', '');
const USER_PREFIX = opt('--user-prefix', 'desk-it');
if (!URL_ || !AUDIO || !OUT) throw new Error('need --url --audio --plan --out');
mkdirSync(OUT, { recursive: true });

function readPcm(src) {
  const b = readFileSync(src);
  if (b.toString('ascii', 0, 4) !== 'RIFF') throw new Error(`${src}: not a WAV`);
  let o = 12;
  let fmt = null;
  let data = null;
  while (o < b.length - 8) {
    const id = b.toString('ascii', o, o + 4);
    const size = b.readUInt32LE(o + 4);
    if (id === 'fmt ') fmt = { channels: b.readUInt16LE(o + 10), rate: b.readUInt32LE(o + 12), bits: b.readUInt16LE(o + 22) };
    if (id === 'data') data = b.subarray(o + 8, o + 8 + size);
    o += 8 + size + (size & 1);
  }
  if (!fmt || !data || fmt.bits !== 16 || fmt.channels !== 1) throw new Error(`${src}: need 16-bit mono PCM`);
  return { fmt, data };
}

/**
 * 16-bit mono WAV: `lead` s of silence + the clips (and silences) of `parts` + `tail` s of silence (Chromium's file
 * device plays it once). parts: [{wav: path}, {silence_s: n}, ...], all clips at one sample rate.
 */
function buildWav(parts, dst, lead = 3, tail = 2) {
  const clips = parts.filter((p) => p.wav).map((p) => readPcm(p.wav));
  const fmt = clips[0].fmt;
  if (clips.some((c) => c.fmt.rate !== fmt.rate)) throw new Error('all clips of a sequence need the same sample rate');
  const pad = (s) => Buffer.alloc(Math.round(s * fmt.rate) * 2);
  let k = 0;
  const body = parts.map((p) => (p.wav ? clips[k++].data : pad(p.silence_s ?? 0)));
  const pcm = Buffer.concat([pad(lead), ...body, pad(tail)]);
  const h = Buffer.alloc(44);
  h.write('RIFF', 0);
  h.writeUInt32LE(36 + pcm.length, 4);
  h.write('WAVE', 8);
  h.write('fmt ', 12);
  h.writeUInt32LE(16, 16);
  h.writeUInt16LE(1, 20);
  h.writeUInt16LE(1, 22);
  h.writeUInt32LE(fmt.rate, 24);
  h.writeUInt32LE(fmt.rate * 2, 28);
  h.writeUInt16LE(2, 32);
  h.writeUInt16LE(16, 34);
  h.write('data', 36);
  h.writeUInt32LE(pcm.length, 40);
  writeFileSync(dst, Buffer.concat([h, pcm]));
  return (pcm.length / 2 / fmt.rate).toFixed(2);
}

const jsonl = (p) => (existsSync(p) ? readFileSync(p, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);

const results = [];
for (const turn of PLAN) {
  const dir = join(OUT, turn.id);
  mkdirSync(dir, { recursive: true });
  const rec = { id: turn.id, wav: turn.wav ?? turn.sequence?.map((p) => p.wav ?? `${p.silence_s}s`).join('+'), plan: turn.confirm ?? 'none', notes: [] };
  if (LIVE) {
    const h = await (await fetch(LIVE)).json().catch(() => null);
    rec.live_sessions_before = h?.sessions ?? null;
    if (!h || h.sessions !== 0) {
      rec.skipped = 'live deployment busy';
      results.push(rec);
      console.log(`SKIP ${turn.id}: live sessions = ${h?.sessions}`);
      continue;
    }
  }
  const wav = join(dir, 'mic.wav');
  const parts = turn.sequence ? turn.sequence.map((p) => (p.wav ? { wav: join(AUDIO, p.wav) } : p)) : [{ wav: join(AUDIO, turn.wav) }];
  rec.mic_s = buildWav(parts, wav, turn.lead_s ?? 3, turn.tail_s ?? 2);
  const userData = join(dir, 'userData');
  mkdirSync(userData, { recursive: true });
  writeFileSync(
    join(userData, 'config.json'),
    JSON.stringify({
      version: 3,
      setupComplete: true, general: { language: 'zh' },
      mode: 'server',
      userId: `${USER_PREFIX}${turn.id.replace(/[^a-z0-9]/gi, '').slice(0, 20)}`,
      server: { url: URL_, hasPassword: false },
      conversation: { replyLanguage: turn.lang ?? '', inputLanguage: 'auto', translate: false },
      tools: { policies: turn.policies ?? {} },
      ...(PASSWORD_FILE ? { secrets: { 'server.password': readFileSync(PASSWORD_FILE, 'utf8').trim() } } : {}),
    }),
  );
  const app = await launchElectron({
    userData,
    env: { ALICE_TEST_HOOKS: '1' },
    extraArgs: [`--use-file-for-fake-audio-capture=${wav}%noloop`],
  });
  const errs = [];
  app.on('window', (w) => w.on('pageerror', (e) => errs.push(e.message)));
  try {
    if (turn.clipboard !== undefined) await app.evaluate(async ({ clipboard }, t) => clipboard.writeText(t), turn.clipboard);
    const pet = await windowByUrl(app, 'pet.html', 30000);
    const sid = await waitFor(() => pet.evaluate(() => window.__alicePet?.sessionId?.() ?? null), { timeout: 20000, what: 'session' });
    rec.session_id = sid;
    const created = await pet.evaluate(() => window.__alicePet.createdEvent());
    rec.features = created?.features ?? created?.extra?.features ?? [];
    rec.client_tools_params = created?.client_tools ?? null;
    const t0 = Date.now();

    // the confirmation card, if this turn expects one
    if (turn.confirm && turn.confirm !== 'none') {
      const confirm = await windowByUrl(app, 'confirm.html', (turn.wait_s ?? 45) * 1000).catch(() => null);
      const card = confirm ? await confirm.waitForSelector('[data-testid=confirm-card]', { timeout: 30000 }).catch(() => null) : null;
      if (!card) rec.notes.push('no confirmation card appeared');
      else {
        rec.card_text = (await card.innerText()).replace(/\s+/g, ' ');
        await sleep(turn.confirm_delay_ms ?? 1200);
        await confirm.screenshot({ path: join(dir, 'confirm.png') });
        if (turn.confirm === 'allow') await confirm.click('[data-testid=confirm-allow]');
        else if (turn.confirm === 'deny') await confirm.click('[data-testid=confirm-deny]');
        else if (turn.confirm === 'interrupt') {
          // the same command the tray / global shortcut sends ("打断她说话")
          await app.evaluate(({ BrowserWindow }) => {
            for (const w of BrowserWindow.getAllWindows()) if (w.webContents.getURL().includes('pet.html')) w.webContents.send('alice:event', 'pet.command', { type: 'interrupt' });
          });
          const closed = await waitFor(async () => (await confirm.locator('[data-testid=confirm-card]').count()) === 0, { timeout: 15000, what: 'card closed' }).catch(() => false);
          rec.card_closed_by_cancel = !!closed;
        }
      }
    }

    // the stop command (tray / shortcut / toolbar all end in the same handler) some time into her answer
    if (turn.stop_after_s) {
      const heard = await waitFor(async () => (await pet.evaluate(() => window.__alicePet.records())).find((r) => r.rendered > 0) ?? null, {
        timeout: (turn.wait_s ?? 45) * 1000,
        what: 'her voice',
      }).catch(() => null);
      if (!heard) rec.notes.push('she never spoke: no stop pressed');
      else {
        await sleep(turn.stop_after_s * 1000);
        rec.stop_pressed_at = Date.now();
        await app.evaluate(({ BrowserWindow }) => {
          for (const w of BrowserWindow.getAllWindows()) if (w.webContents.getURL().includes('pet.html')) w.webContents.send('alice:event', 'pet.command', { type: 'interrupt' });
        });
      }
    }

    // wait until she has finished: every response final, nothing new for 4 s, or the turn time runs out
    let quietSince = 0;
    let last = '';
    while (Date.now() - t0 < (turn.wait_s ?? 45) * 1000) {
      const rs = await pet.evaluate(() => window.__alicePet.records());
      const sig = JSON.stringify(rs.map((r) => [r.id, r.finalSent, r.rendered]));
      const allFinal = rs.length > 0 && rs.every((r) => r.finalSent);
      if (sig === last && allFinal) {
        if (!quietSince) quietSince = Date.now();
        if (Date.now() - quietSince > 4000) break;
      } else quietSince = 0;
      last = sig;
      await sleep(500);
    }
    rec.records = await pet.evaluate(() => window.__alicePet.records());
    rec.users = await pet.evaluate(() => window.__alicePet.users().map((u) => ({ turnId: u.turnId, text: u.text, status: u.status })));
    const stats = await pet.evaluate(() => window.__alicePet.stats());
    rec.playback = { acksSent: stats.acksSent, renderedTotal: stats.renderedTotal, downlinkAccepted: stats.downlinkAccepted, uplinkSent: stats.uplinkSent };
    await pet.screenshot({ path: join(dir, 'pet.png') });
  } catch (e) {
    rec.notes.push(`error: ${e instanceof Error ? e.message : String(e)}`);
  } finally {
    await app.close().catch(() => undefined);
  }
  // client-side logs
  const logs = join(userData, 'logs');
  rec.tools_jsonl = jsonl(join(logs, 'tools.jsonl'));
  rec.errors_jsonl = jsonl(join(logs, 'errors.jsonl')).map((e) => ({ source: e.source, code: e.code, message: e.message }));
  const sess = existsSync(logs) ? readdirSync(logs).filter((f) => f.startsWith('session-')) : [];
  rec.client_session_log = sess.flatMap((f) => jsonl(join(logs, f))).map((r) => ({ event: r.event, ...(r.code ? { code: r.code } : {}), ...(r.count ? { count: r.count } : {}) }));
  rec.page_errors = errs;
  // the server's own session event log
  if (SERVER_LOGS && rec.session_id) {
    const p = join(SERVER_LOGS, `${rec.session_id}.jsonl`);
    if (existsSync(p)) {
      copyFileSync(p, join(dir, 'server-session.jsonl'));
      const ev = jsonl(p);
      const k = (r) => r.kind ?? r.type;
      rec.server = {
        declared: ev.filter((r) => k(r) === 'client_tools.declared').map((r) => r.names.length),
        rejected: ev.filter((r) => k(r) === 'client_tools.rejected').map((r) => r.error),
        calls: ev.filter((r) => k(r) === 'client_tool.call').map((r) => ({ call_id: r.call_id, name: r.name, arguments: r.arguments })),
        results: ev.filter((r) => k(r) === 'client_tool.result').map((r) => ({ call_id: r.call_id, name: r.name, source: r.source, status: r.status, ms: r.ms, reason: r.reason, late: r.late, error: r.error })),
        cancels: ev.filter((r) => k(r) === 'client_tool.cancel').map((r) => ({ call_id: r.call_id, reason: r.reason })),
        server_tool_calls: ev.filter((r) => k(r) === 'harness.tool_calls').flatMap((r) => (r.calls ?? []).map((c) => c.name ?? c)),
        text_done: ev.filter((r) => k(r) === 'response.text_done').map((r) => r.response_id),
        transcripts: ev.filter((r) => k(r) === 'conversation.item.transcript').map((r) => ({ turn_id: r.turn_id, lang: r.asr?.language, chars: r.asr?.chars })),
      };
    } else rec.notes.push(`no server session log ${p}`);
  }
  // the developer log: the client log the app uploaded for this session, and the per-turn table
  if (DEVLOG_DIR && rec.session_id) {
    const days = existsSync(DEVLOG_DIR) ? readdirSync(DEVLOG_DIR) : [];
    const found = days.map((d) => join(DEVLOG_DIR, d, `${rec.session_id}.client.jsonl`)).filter((p) => existsSync(p));
    const ev = found.flatMap((p) => jsonl(p));
    for (const p of found) copyFileSync(p, join(dir, 'client-devlog.jsonl'));
    const kinds = {};
    for (const e of ev) kinds[e.kind] = (kinds[e.kind] ?? 0) + 1;
    rec.devlog = { files: found, events: ev.length, kinds, app_version: ev.find((e) => e.app_version)?.app_version ?? null };
    if (!found.length) rec.notes.push(`no client devlog for ${rec.session_id} under ${DEVLOG_DIR}`);
  }
  if (TIMELINE && rec.session_id && SERVER_LOGS) {
    const [py, script] = TIMELINE.split(' ');
    const common = [rec.session_id, '--log-dir', SERVER_LOGS, ...(DEVLOG_DIR ? ['--devlog-dir', DEVLOG_DIR] : [])];
    try {
      writeFileSync(join(dir, 'timeline.md'), execFileSync(py, ['-B', '-I', script, ...common], { cwd: dirname(script) }));
      writeFileSync(join(dir, 'timeline.json'), execFileSync(py, ['-B', '-I', script, ...common, '--json'], { cwd: dirname(script) }));
    } catch (e) {
      rec.notes.push(`timeline failed: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  writeFileSync(join(dir, 'result.json'), JSON.stringify(rec, null, 1));
  results.push(rec);
  const said = rec.records?.filter((r) => r.rendered > 0).map((r) => r.finalText ?? r.text).join(' || ');
  console.log(`${turn.id}: heard=${JSON.stringify(rec.users?.map((u) => u.text))} server_calls=${JSON.stringify(rec.server?.calls?.map((c) => `${c.name}(${JSON.stringify(c.arguments)})`))} results=${JSON.stringify(rec.server?.results?.map((r) => `${r.source}:${r.status}`))} tools.jsonl=${rec.tools_jsonl.length} said=${said}`);
}
writeFileSync(join(OUT, 'results.jsonl'), results.map((r) => JSON.stringify(r)).join('\n') + '\n');
console.log(`wrote ${results.length} turns to ${OUT}`);
