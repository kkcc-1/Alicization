// debug.js - the diagnostic page (web/debug.html) built on DuplexEngine + Character.
// Everything protocol/audio lives in engine.js; this file only renders state and wires controls.
// `?test=1` exposes window.__alicizationTest for browser verification.

import { DuplexEngine, DOWNLINK_RATE } from './engine.js';
import { Character, resolveCharacterModelUrl } from './live2d.js';

const TEST_MODE = new URLSearchParams(location.search).get('test') === '1';
const $ = (id) => document.getElementById(id);
const now = () => performance.now();
const STYLE_TO_AUDIO_MS = 250;      // style.render fires when a clause is handed to TTS; its audio follows ~250 ms later
const EMOTION_LINGER_MS = 800;      // keep the last clause's emotion a little after playback ends

const readControls = () => ({
  wsPath: $('wsPath').value, persona: $('persona').value,
  aec: $('aec').checked, ns: $('ns').checked, agc: $('agc').checked,
  prebufferMs: Math.max(0, Number($('prebuffer').value) || 0),
});

const engine = new DuplexEngine(readControls());
const dirty = { conv: true, lat: true, log: true };
let character = null;
let characterError = null;
const emotionTimers = new Set();
const mouthSamples = [];
const t0 = now();

// ------------------------------------------------------------------ controls

$('startBtn').addEventListener('click', () => { engine.updateSettings(readControls()); engine.start(); });
$('stopBtn').addEventListener('click', () => { engine.stop(); });
$('cancelBtn').addEventListener('click', () => engine.cancelResponse());
for (const id of ['wsPath', 'persona', 'aec', 'ns', 'agc', 'prebuffer']) {
  $(id).addEventListener('change', () => engine.updateSettings(readControls()));
}
window.addEventListener('error', (e) => engine.addLog('err', 'window.error', e.message));
window.addEventListener('unhandledrejection', (e) => engine.addLog('err', 'unhandledrejection', (e.reason && e.reason.message) || String(e.reason)));

engine.addEventListener('running', (e) => {
  $('startBtn').disabled = e.detail.running;
  $('stopBtn').disabled = !e.detail.running;
});
engine.addEventListener('ws', (e) => {
  const b = $('wsBadge');
  b.className = 'badge ' + e.detail.state;
  b.textContent = 'ws: ' + e.detail.state + (e.detail.detail ? ' (' + e.detail.detail + ')' : '');
});
engine.addEventListener('audio', (e) => {
  // The playback worklet node is the lip-sync source; re-tap it on every start.
  if (character) {
    if (e.detail.playbackNode) character.attachAudio(e.detail.context, e.detail.playbackNode);
    else character.detachAudio();
  }
});
engine.addEventListener('level', (e) => {
  $('level').style.width = Math.max(0, Math.min(100, (e.detail.db + 60) / 60 * 100)).toFixed(0) + '%';
});
engine.addEventListener('user', () => { dirty.conv = true; });
engine.addEventListener('assistant', () => { dirty.conv = true; });
engine.addEventListener('latency', () => { dirty.lat = true; });
engine.addEventListener('log', () => { dirty.log = true; });
engine.addEventListener('style', (e) => {
  if (!character || !$('autoEmotion').checked) return;
  // Switch the face when the clause's audio is about to be heard, not when the text is queued.
  const timer = setTimeout(() => { emotionTimers.delete(timer); setEmotion(e.detail.emotion, 'auto'); }, STYLE_TO_AUDIO_MS);
  emotionTimers.add(timer);
});
engine.addEventListener('cancel', () => { clearEmotionTimers(); });
engine.addEventListener('playback.end', () => {
  clearEmotionTimers();
  if (!character || !$('autoEmotion').checked) return;
  const timer = setTimeout(() => { emotionTimers.delete(timer); setEmotion(null, 'auto'); }, EMOTION_LINGER_MS);
  emotionTimers.add(timer);
});

function clearEmotionTimers() { for (const t of emotionTimers) clearTimeout(t); emotionTimers.clear(); }

// ------------------------------------------------------------------ character

function setEmotion(emotion, source) {
  if (!character) return;
  character.setEmotion(emotion);
  const cur = character.emotion || '';
  for (const b of $('emotionBtns').querySelectorAll('button')) b.classList.toggle('active', b.dataset.emotion === cur);
  $('charEmotion').textContent = 'emotion: ' + (cur || 'neutral') + (source ? ' (' + source + ')' : '');
}

$('emotionBtns').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (b) setEmotion(b.dataset.emotion || null, 'manual');
});
$('lipSync').addEventListener('change', () => { if (character) character.setLipSync($('lipSync').checked); });
$('idleMotion').addEventListener('change', () => { if (character) character.setIdleMotion($('idleMotion').checked); });
$('charFocus').addEventListener('change', () => { if (character) character.setView({ focus: $('charFocus').value }); });

async function loadCharacter() {
  try {
    const charParam = new URLSearchParams(location.search).get('character');
    const modelUrl = resolveCharacterModelUrl(charParam, { allowCrossOrigin: true });
    character = await Character.load({ canvas: $('charCanvas'), modelUrl, focus: $('charFocus').value });
    if (charParam && charParam.trim() && charParam.trim().toLowerCase() !== 'kujira') {
      const creditEl = $('charCredit');
      if (creditEl) {
        const label = character.model?.name || charParam.trim();
        creditEl.textContent = `Character: ${label} (on-demand; see model UPSTREAM_CREDITS.md)`;
      }
    }
    character.setLipSync($('lipSync').checked);
    character.setIdleMotion($('idleMotion').checked);
    character.start();
    if (engine.audioContext && engine.playbackNode) character.attachAudio(engine.audioContext, engine.playbackNode);
    $('charStatus').textContent = character.sourceWidth + '×' + character.sourceHeight + ', ' + character.paramIds.length + ' params';
    engine.addLog('sys', 'character', 'loaded');
  } catch (e) {
    characterError = (e && e.message) || String(e);
    $('charStatus').textContent = 'failed: ' + characterError;
    engine.addLog('err', 'character', characterError);
  }
}

function renderMouth() {
  const m = character ? character.mouth : 0;
  $('mouthMeter').style.width = (m * 100).toFixed(0) + '%';
  $('mouthVal').textContent = m.toFixed(2);
  $('levelDb').textContent = character && character.tap ? character.level.db.toFixed(0) + ' dBFS' : 'no tap';
}

setInterval(() => {
  if (!TEST_MODE) return;
  mouthSamples.push({ t: now() - t0, mouth: character ? character.mouth : 0, db: character ? character.level.db : null, play: engine.state.play });
  if (mouthSamples.length > 12000) mouthSamples.splice(0, mouthSamples.length - 12000);
}, 50);

// ------------------------------------------------------------------ conversation

function renderConversation() {
  if (!dirty.conv) return;
  dirty.conv = false;
  const root = $('conversation');
  const atBottom = root.scrollTop + root.clientHeight >= root.scrollHeight - 8;
  // User items are rendered where their turn first appeared; assistant items follow their turn.
  const frag = document.createDocumentFragment();
  const records = engine.records;
  const byTurn = new Map();
  for (const rec of records) {
    if (rec.turnId) {
      if (!byTurn.has(rec.turnId)) byTurn.set(rec.turnId, []);
      byTurn.get(rec.turnId).push(rec);
    }
  }
  const placed = new Set();
  for (const item of engine.userItems) {
    frag.appendChild(userBubble(item));
    for (const rec of byTurn.get(item.turnId) || []) { frag.appendChild(assistantBubble(rec)); placed.add(rec.id); }
  }
  for (const rec of records) if (!placed.has(rec.id)) frag.appendChild(assistantBubble(rec));
  root.replaceChildren(frag);
  if (atBottom) root.scrollTop = root.scrollHeight;
}

function userBubble(item) {
  const div = document.createElement('div');
  div.className = 'msg user' + (item.status === 'pending' ? ' pending' : item.status === 'failed' ? ' failed' : '');
  const meta = document.createElement('span');
  meta.className = 'meta';
  meta.textContent = 'user  ' + item.turnId + '  [' + item.status + (item.revision >= 0 ? ' r' + item.revision : '') + ']';
  div.appendChild(meta);
  div.appendChild(document.createTextNode(item.text || (item.status === 'pending' ? '(transcribing…)' : item.status === 'unclear' ? '(unclear)' : '')));
  return div;
}

function assistantMeta(rec) {
  return 'assistant  ' + rec.id + '  e' + rec.epoch + '  [' + rec.status + (rec.finalSent ? ', played ' : ', rendered ') +
    (rec.rendered / DOWNLINK_RATE).toFixed(2) + 's' + (rec.cancelled ? ' interrupted' : '') + ']  ' + rec.clauses.length + ' clauses';
}

function assistantBubble(rec) {
  const div = document.createElement('div');
  div.className = 'msg assistant ' + (rec.status === 'cancelled' ? 'cancelled' : rec.status === 'failed' ? 'failed' : '');
  div.dataset.rid = rec.id;
  const meta = document.createElement('span');
  meta.className = 'meta';
  meta.textContent = assistantMeta(rec);
  div.appendChild(meta);
  div.appendChild(document.createTextNode(rec.text));
  if (rec.clauses.some((c) => c && c.emotion !== undefined)) {
    const em = document.createElement('span');
    em.className = 'emotions';
    em.textContent = 'style: ' + Array.from(rec.clauses, (c) => (c ? (c.emotion || '-') + (c.events && c.events.length ? '+' + c.events.join('+') : '') : '?')).join(' / ');
    div.appendChild(em);
  }
  return div;
}

function updateLiveMeta() {
  // Keep the rendered-seconds figure of the playing response current without rebuilding the list.
  const rec = engine.currentResponse;
  if (!rec || rec.finalSent) return;
  const el = $('conversation').querySelector('.msg[data-rid="' + CSS.escape(rec.id) + '"] .meta');
  if (el) el.textContent = assistantMeta(rec);
}

// ------------------------------------------------------------------ lights / stats / latency / log

const TONE = {
  silence: 'off', idle: 'off', onset_candidate: 'wait', endpoint_candidate: 'wait', requested: 'wait',
  draining: 'wait', speaking: 'on', streaming_text: 'on', body: 'on', cancelling: 'bad', fading: 'bad', failed: 'bad',
};

function renderLights() {
  const st = engine.state;
  let reported = false;
  for (const [k, id] of [['input', 'lightInput'], ['gen', 'lightGen'], ['play', 'lightPlay']]) {
    const el = $(id);
    const fromServer = st.source[k] === 'server';
    reported = reported || fromServer;
    el.dataset.tone = TONE[st[k]] || 'off';
    el.querySelector('.val').textContent = st[k] + (fromServer ? '' : '*');
  }
  const sv = engine.serverState;
  $('lightsNote').textContent = (reported ? 'state lights: input from the server (no *), gen / play derived on the client (*)'
    : 'state lights: derived on the client (*) until the server reports input_state') +
    (sv.gen || sv.play ? '  · last server-reported gen/play: ' + (sv.gen || '-') + ' / ' + (sv.play || '-') : '');
  $('cancelBtn').disabled = !engine.canCancel;
}

function fmtMs(ms) { return ms === null || ms === undefined || Number.isNaN(ms) ? '-' : ms.toFixed(1) + ' ms'; }
function fmtS(s) { return s === null || s === undefined || Number.isNaN(s) ? '-' : s.toFixed(3) + ' s'; }

function renderStats() {
  const st = engine.stats;
  const rows = [
    ['ws', st.ws + (st.connects ? ' (#' + st.connects + ')' : '')],
    ['session / instance', (st.sessionId || '-') + ' / ' + (st.instanceId || '-')],
    ['epoch / response / handle', st.epoch + ' / ' + (st.currentResponse || '-') + ' / ' + (st.currentHandle === null ? '-' : st.currentHandle)],
    ['device rate', st.deviceSampleRate ? st.deviceSampleRate + ' Hz (base ' + fmtMs((st.baseLatency || 0) * 1000) + ', out ' + fmtMs((st.outputLatency || 0) * 1000) + ')' : '-'],
    ['captured 16k / device', st.capturedSamples + ' (' + fmtS(st.capturedSeconds) + ') / ' + st.capturedDeviceSamples],
    ['capture wall / drift', fmtS(st.captureWallSeconds) + ' / ' + fmtMs(st.captureDriftMs), Math.abs(st.captureDriftMs || 0) > 50 ? 'warn' : ''],
    ['uplink packets sent / unsent', st.uplinkSent + ' / ' + st.uplinkDropped],
    ['downlink frames / samples', st.downlinkAccepted + ' / ' + st.downlinkAcceptedSamples],
    ['dropped frames (epoch/handle/kind/noResp/bad)', st.droppedFrames.epoch + ' / ' + st.droppedFrames.handle + ' / ' + st.droppedFrames.kind + ' / ' + st.droppedFrames.noResponse + ' / ' + st.droppedFrames.bad, st.droppedFrames.total ? 'warn' : ''],
    ['dropped events (instance/unknown/bad)', st.droppedEvents.instance + ' / ' + st.droppedEvents.unknown + ' / ' + st.droppedEvents.bad, st.droppedEvents.instance ? 'warn' : ''],
    ['queue depth', st.queueDepthSamples + ' smp (' + st.queueDepthMs.toFixed(0) + ' ms), ' + st.queueResponses + ' resp' + (st.headFading ? ', fading' : '')],
    ['underruns / silence frames / late / gaps', st.underruns + ' / ' + st.underrunFrames + ' / ' + st.lateFrames + ' / ' + st.frameGaps, st.underruns ? 'warn' : ''],
    ['rendered (current) / total', st.renderedSamples + ' (' + fmtS(st.renderedSeconds) + ') / ' + st.renderedTotal],
    ['output clock / wall / drift', fmtS(st.outputSeconds) + ' / ' + fmtS(st.playWallSeconds) + ' / ' + fmtMs(st.outputClockDriftMs), Math.abs(st.outputClockDriftMs || 0) > 50 ? 'warn' : ''],
    ['play drift (rendered vs wall)', fmtMs(st.playDriftMs)],
    ['acks sent / unsent / progress', st.acksSent + ' / ' + st.acksDropped + ' / ' + st.progressAcks],
    ['last ack', st.lastAck ? st.lastAck.reason + (st.lastAck.final ? ' final' : '') + ' ' + st.lastAck.response_id + ' @' + st.lastAck.rendered_samples : '-'],
    ['character', character ? (character.running ? 'running' : 'paused') + ', ' + character.frames + ' frames, mouth ' + character.mouth.toFixed(2) : (characterError ? 'error' : 'loading')],
  ];
  const frag = document.createDocumentFragment();
  for (const [k, v, cls] of rows) {
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = v; if (cls) dd.className = cls;
    frag.appendChild(dt); frag.appendChild(dd);
  }
  $('stats').replaceChildren(frag);
}

function renderLatency() {
  if (!dirty.lat) return;
  dirty.lat = false;
  const tbody = $('latency').querySelector('tbody');
  const frag = document.createDocumentFragment();
  for (const r of engine.latency.reverse()) {
    const tr = document.createElement('tr');
    const cells = [
      r.id, r.turnId || '-', fmtMs(r.createdToFirstFrameMs), fmtMs(r.firstFrameToRenderMs),
      fmtMs(r.speechStoppedToRenderMs), fmtMs(r.cancelToFinalAckMs),
      Object.keys(r.timing).length ? Object.entries(r.timing).map(([k, v]) => k + '=' + v).join(' ') : '-',
    ];
    for (const c of cells) { const td = document.createElement('td'); td.textContent = c; tr.appendChild(td); }
    frag.appendChild(tr);
  }
  tbody.replaceChildren(frag);
}

function renderLog() {
  if (!dirty.log) return;
  dirty.log = false;
  const el = $('log');
  const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 4;
  const frag = document.createDocumentFragment();
  for (const e of engine.log) {
    const line = document.createElement('div');
    line.className = e.dir;
    const arrow = e.dir === 'in' ? '<-' : e.dir === 'out' ? '->' : e.dir === 'err' ? '!!' : '--';
    line.textContent = (e.t / 1000).toFixed(3).padStart(9) + ' ' + arrow + ' ' + e.type + (e.detail ? '  ' + e.detail : '');
    frag.appendChild(line);
  }
  el.replaceChildren(frag);
  if (atBottom) el.scrollTop = el.scrollHeight;
}

function uiTick() {
  renderLights();
  renderStats();
  renderConversation();
  updateLiveMeta();
  renderLatency();
  renderLog();
  renderMouth();
}

setInterval(uiTick, 100);
engine.addLog('sys', 'ready', TEST_MODE ? 'test mode: window.__alicizationTest available' : 'click Start to open the microphone');
loadCharacter();

if (TEST_MODE) {
  window.__alicizationTest = {
    getStats: () => JSON.parse(JSON.stringify(engine.stats)),
    injectDownlink: (buf) => engine.injectDownlink(buf),
    injectEvent: (obj) => engine.injectEvent(obj),
    getRendered: (responseId) => engine.getRendered(responseId),
    query: () => engine.queryPlayback(),
    getLog: () => engine.log.map((e) => ({ t: e.t, dir: e.dir, type: e.type, detail: e.detail })),
    start: () => engine.start(),
    stop: () => engine.stop(),
    getMouthSamples: () => mouthSamples.slice(),
    getCharacter: () => ({ loaded: !!character, error: characterError, emotion: character ? character.emotion : null,
                           frames: character ? character.frames : 0, mouth: character ? character.mouth : 0 }),
    setEmotion: (e) => setEmotion(e, 'test'),
    getState: () => engine.state,
    getEngine: () => engine,
    getCharacterObject: () => character,
  };
}
