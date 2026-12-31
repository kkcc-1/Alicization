// Alicization — user-facing page. Thin UI over DuplexEngine (protocol/audio) and Character (LivLiv 2.5D).
// Everything here is presentation: state chips, bubbles, latency tiles,
// settings, and feeding the character its emotion + the playback audio for lip sync.
import { DuplexEngine, PROTOCOL } from './engine.js';
import { Character, resolveCharacterModelUrl } from './live2d.js';
import { KUJIRA_BUST } from './presets.js';
import { makeApi } from './api.js';
import { createPersonaAdmin, copyText } from './persona-admin.js';
import { createMemoryUi } from './memory.js';
import { createVoiceAdmin } from './voice-admin.js';
import { createLiveRoom } from './live-room.js';
import { createMemoryIdentity } from './memory-id.js';
import { createRecorder, buildExport, renderDebugText, normalizeMemory, personaVersionFromYaml, headerVersion } from './debug-export.js';
import { parseSuggestion, suggestLabel, doneLabel, parseSwitched, switchedLabel, undoLabel, undoneLabel } from './lang-switch.js';
import { createSettingsStore } from './settings-store.js';
import { createCanvasPanel } from './canvas.js';
import {
  DEFAULT_UI_LANG, normalizeUiLang, t as tr, applyDomTranslations,
  localizePersonaName, localizePersonaSummary, localizeVoiceName, localizeMemoryMode,
  localizeBrainNote, localizeBrainLabel, localizeVersionPiece,
} from './i18n.js';

const $ = (id) => document.getElementById(id);
const TEST_MODE = new URLSearchParams(location.search).get('test') === '1';
const EMOTION_AUDIO_LAG_MS = 250;   // a clause's audio reaches the speaker ~250 ms after its `style` event

// ---------------------------------------------------------------- settings
// Served by the backend itself (localhost or reverse proxy) -> same-origin /ws. Hosted elsewhere (static host,
// a static Space) -> the backend reached through the viewer's own SSH tunnel on loopback.
// The hosted build (scripts/build_hosted.py sets window.__ALICIZATION_HOSTED_BUILD; ?hosted=1 for local tests) is a
// static copy on another origin: the backend is reached through the viewer's own SSH tunnel on loopback. Any other
// deployment (the server itself, a Cloudflare tunnel in front of it) serves the page and WebSocket from one origin.
const HOSTED = new URLSearchParams(location.search).get('hosted') === '1' || window.__ALICIZATION_HOSTED_BUILD === true;
const LOOPBACK_SERVER = 'ws://127.0.0.1:18800/ws';
const _queryLangRaw = new URLSearchParams(location.search).get('lang');
const _queryLang = _queryLangRaw ? normalizeUiLang(_queryLangRaw) : null;
const defaults = { aec: true, ns: true, agc: false, prebufferMs: 400, lipSync: true, idle: true, persona: '', serverUrl: '',
                   uiLang: DEFAULT_UI_LANG, replyLanguage: _queryLang || 'en', inputLanguage: 'auto',
                   ttsEmotion: true,
                   spatialEnabled: false, spatialAzimuthDeg: 0, spatialDistanceM: 0.6, spatialOrbit: false,
                   showReplyText: true,
                   canvasLayout: 'main', canvasPalette: '',
                   showTranslation: true,   // default ON (Chinese translation under non-Chinese replies; skipped for Chinese)
                   proactiveMode: null, proactivePreset: null, proactiveIdleS: null, proactiveDailyCap: null,
                   proactiveQuietFrom: null, proactiveQuietUntil: null, proactiveCold: null, proactiveDnd: false };
function serverWsPath() { return settings.serverUrl?.trim() || (HOSTED ? LOOPBACK_SERVER : '/ws'); }
function serverHttpBase() {
  const u = settings.serverUrl?.trim() || (HOSTED ? LOOPBACK_SERVER : '');
  return u ? u.replace(/^ws/i, 'http').replace(/\/ws\/?$/, '') : '';
}
// Only the keys the user changed are stored (web/js/settings-store.js): any other key follows `defaults`, and the
// playback start gate follows the server's advertisement while the user has not set one (prebufferFromServer).
const prefs = createSettingsStore({ storage: () => window.localStorage, defaults });
const settings = prefs.values;
let activeUiLang = _queryLang || normalizeUiLang(settings.uiLang);
function uiLang() { return activeUiLang; }
function L(key, vars) { return tr(uiLang(), key, vars); }
// The memory library (session.update.user_id) of this page load: a new random id on every load, unless the memory
// dialog switches this load to an existing library (web/js/memory-id.js). Not a secret, not an account.
const memId = createMemoryIdentity({ storage: () => window.localStorage });
let userId = memId.userId;
// The memory dialog points this page load at another library (takes effect from the next session; not stored).
function setUserId(id) {
  if (!memId.adopt(id)) return false;
  userId = memId.userId;
  renderMemoryChip();
  canvasPanel?.userChanged(started);   // another user's canvases are not this one's (from the next session on)
  return true;
}
function renderMemoryChip() {
  const label = localizeMemoryMode(memId.mode, uiLang());
  $('memoryText').textContent = label;
  $('memoryChip').title = `${L('stage.chipMemory')}: ${label} (${L('stage.chipMemoryTitle')})`;
}
renderMemoryChip();
const bindings = [['setAec', 'aec', 'checked'], ['setNs', 'ns', 'checked'], ['setAgc', 'agc', 'checked'],
  ['setPrebuffer', 'prebufferMs', 'valueAsNumber'], ['setLipSync', 'lipSync', 'checked'], ['setIdle', 'idle', 'checked'],
  ['setSpatial', 'spatialEnabled', 'checked'], ['setSpatialAzimuth', 'spatialAzimuthDeg', 'valueAsNumber'],
  ['setSpatialDistance', 'spatialDistanceM', 'valueAsNumber'], ['setSpatialOrbit', 'spatialOrbit', 'checked'],
  ['setServer', 'serverUrl', 'value'], ['setReplyLanguage', 'replyLanguage', 'value'],
  ['setInputLanguage', 'inputLanguage', 'value'], ['setTtsEmotion', 'ttsEmotion', 'checked'],
  ['setShowReplyText', 'showReplyText', 'checked']];
function syncSpatialUi() {
  const box = $('spatialBox');
  if (box) box.hidden = !settings.spatialEnabled;
  const az = $('spatialAzLabel');
  if (az) az.textContent = `${Math.round(Number(settings.spatialAzimuthDeg) || 0)}°`;
  const dist = $('spatialDistLabel');
  if (dist) dist.textContent = `${(Number(settings.spatialDistanceM) || 0.6).toFixed(1)}m`;
}
for (const [id, key, prop] of bindings) {
  const el = $(id);
  if (!el) continue;
  if (prop === 'valueAsNumber') el.value = settings[key]; else el[prop] = settings[key];
  const onMutate = () => {
    if (prop === 'valueAsNumber' && !Number.isFinite(el.valueAsNumber)) {
      prefs.reset(key);              // a cleared number field: back to the default (the buffer: to the server's again)
      el.value = settings[key];
    } else {
      prefs.set(key, prop === 'valueAsNumber' ? el.valueAsNumber : el[prop]);
    }
    applyLiveSettings(key);
    if (key === 'prebufferMs') showPlaybackBuffer(engine);
  };
  el.addEventListener('change', onMutate);
  if (el.type === 'range') el.addEventListener('input', onMutate);
}
syncSpatialUi();
$('setServer').placeholder = HOSTED ? LOOPBACK_SERVER : L('settings.serverPlaceholder');
$('settingsBtn').addEventListener('click', () => {
  const open = $('settings').hidden;
  $('settings').hidden = !open;
  $('settingsBtn').setAttribute('aria-expanded', String(open));
});
let _langFlashTimer = null;
function openLanguageSettings(e) {
  e?.stopPropagation?.();
  $('settings').hidden = false;
  $('settingsBtn').setAttribute('aria-expanded', 'true');
  const inRow = $('setInputLangRow');
  const outRow = $('setReplyLangRow');
  inRow?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
  for (const row of [inRow, outRow]) {
    if (!row) continue;
    row.classList.remove('lang-row-flash');
    void row.offsetWidth;
    row.classList.add('lang-row-flash');
  }
  clearTimeout(_langFlashTimer);
  _langFlashTimer = setTimeout(() => {
    inRow?.classList.remove('lang-row-flash');
    outRow?.classList.remove('lang-row-flash');
  }, 1800);
  $('setInputLanguage')?.focus?.();
}
for (const btn of document.querySelectorAll('[data-open-lang-settings]')) {
  btn.addEventListener('click', openLanguageSettings);
}
document.addEventListener('click', (e) => {
  if (!$('settings').hidden && !$('settings').contains(e.target) && !$('settingsBtn').contains(e.target)) {
    $('settings').hidden = true; $('settingsBtn').setAttribute('aria-expanded', 'false');
  }
});
function applyLiveSettings(key) {
  if (character) {
    if (key === 'lipSync') character.setLipSync(settings.lipSync);
    if (key === 'idle') character.setIdleMotion(settings.idle);
  }
  if (key === 'spatialEnabled' || key === 'spatialAzimuthDeg' || key === 'spatialDistanceM' || key === 'spatialOrbit') {
    syncSpatialUi();
    if (engine) {
      engine.setSpatialPose({
        enabled: !!settings.spatialEnabled,
        azimuthDeg: Number(settings.spatialAzimuthDeg) || 0,
        distanceM: Number(settings.spatialDistanceM) || 0.6,
        orbitRpm: settings.spatialOrbit ? 2.0 : 0.0,
      });
    }
  }
  if (engine && key === 'prebufferMs') engine.updateSettings({ prebufferMs: settings.prebufferMs, prebufferFromServer: !prefs.isUserSet('prebufferMs') });
  if (engine && (key === 'replyLanguage' || key === 'inputLanguage')) engine.updateSettings({ [key]: settings[key] });
  if (engine && key === 'ttsEmotion') engine.updateSettings({ ttsEmotion: !!settings.ttsEmotion });
}
// While the user has not set a playback buffer, the field shows the one in effect (the server's advertisement, if any).
function showPlaybackBuffer(eng) {
  const el = $('setPrebuffer');
  if (el && eng && !prefs.isUserSet('prebufferMs')) el.value = eng.playbackBuffer.prebufferMs;
}

// ---------------------------------------------------------------- character
let character = null;
async function loadCharacter() {
  const fallback = $('stageFallback');
  fallback.hidden = false;
  try {
    const charParam = new URLSearchParams(location.search).get('character');
    const modelUrl = resolveCharacterModelUrl(charParam, { allowCrossOrigin: false });
    character = await Character.load({
      canvas: $('character'), modelUrl, focus: KUJIRA_BUST.focus, expressions: KUJIRA_BUST.expressions,
      idleMotion: settings.idle,
    });
    character.setLipSync(settings.lipSync);
    if (pipWin) {
      pipWin.document.title = `${character.model?.name || pageInfo?.character?.name || 'Kujira'} · Alicization`;
      character.setClockWindow(pipWin);
    }
    character.start();
    liveRoom?.onCharacterLoaded(character);
    fallback.hidden = true;
    if (charParam && charParam.trim() && charParam.trim().toLowerCase() !== 'kujira') {
      const creditEl = $('charCredit');
      if (creditEl) {
        const label = character.model?.name || charParam.trim();
        creditEl.textContent = `角色「${label}」（按需加载 · 署名见模型目录 UPSTREAM_CREDITS.md）`;
      }
    }
    if (engine?.audioContext && engine.playbackNode) character.attachAudio(engine.audioContext, engine.playbackNode);
  } catch (e) {
    console.error('character load failed', e);
    fallback.textContent = '无法显示角色（WebGL2 不可用，或模型加载失败）';
  }
}

// ---------------------------------------------------------------- engine / state
let engine = null;
let liveRoom = null;
let started = false;
let micMuted = false;
let sessionT0 = 0;
let uiState = 'idle';
const turns = new Map();      // turn_id -> { el, bubble, meta }
const responses = new Map();  // response_id -> { el, bubble, meta, clauses, spokenUpTo, phase, latencyMs, sinceOnsetMs, cancelReason }
const latest = { responseMs: null, audioMs: null, stopMs: null };
let turnCount = 0;
// 复制调试信息: what this page saw since it was loaded (one element per 「开始对话」); see js/debug-export.js
const recorder = createRecorder();

let connMeta = { state: 'connecting', key: 'nav.connDisconnected', suffix: '', raw: null };
let currentEmotion = null;
let rawVoiceLabel = 'Default Voice';

function setChip(state) {
  uiState = state;
  $('stateChip').dataset.state = state;
  $('stateText').textContent = L(`stage.state.${state}`);
  liveRoom?.onConnectionState({ started, uiState, micMuted });
  pipSync();
}
function setConn(state, text, { key = null, suffix = '' } = {}) {
  connMeta = { state, key, suffix, raw: key ? null : text };
  $('connChip').dataset.state = state;
  $('connText').textContent = key ? `${L(key)}${suffix}` : text;
}
function fmtClock(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
function fmtSec(ms) {
  return ms == null || !Number.isFinite(ms) ? '—' : `${(ms / 1000).toFixed(2)}<small>${L('common.secUnit')}</small>`;
}
// Engine state → one chip. gen: idle | streaming_text | cancelling; play: idle | body | draining | fading.
function deriveState(st) {
  if (!started) return 'idle';
  if (st.gen === 'cancelling' || st.play === 'fading') return 'stopping';
  if (st.play === 'body' || st.play === 'draining') return 'speaking';
  if (st.input === 'speaking') return 'listening';
  if (st.gen === 'streaming_text') return 'thinking';
  return 'listening';
}

// ---------------------------------------------------------------- agent harness panel
// Shown once the server sends its first harness snapshot (servers without the harness never do).
const TASK_STATUS_JA = { queued: '排队中', running: '进行中', waiting_permission: '等待许可', stopping: '停止中',
                         completed: '完成', failed: '失败', cancelled: '已取消' };
const TASK_KIND_JA = { search: '查询', agent: 'Agent' };
// what happened to the spoken report of a task's result (harness.notifications state per task)
// held: the user moved on to another request (stale_results); the result is kept here but not read out.
// waiting: the user cut the request's reply short; the result waits for their next sentence (at most cut_wait_s)
const NOTE_STATE_JA = { queued: '稍后告知', waiting: '有结果 · 等你下一句', held: '有结果 · 未播报', speaking: '正在告知',
                        delivered: '已告知', undelivered: '没能告知' };
const harnessState = { tasks: [], pending: [], notes: [] };
function el(tag, cls, text) { const x = document.createElement(tag); if (cls) x.className = cls; if (text != null) x.textContent = text; return x; }
let activeProactiveSuggestionId = '';
let proactiveReplayedForInstance = null;
function hideProactiveBanner() {
  activeProactiveSuggestionId = '';
  const b = $('proactiveBanner');
  if (b) b.hidden = true;
}

function savedProactivePatch() {
  const out = {};
  if (prefs.isUserSet('proactiveMode') && settings.proactiveMode) out.mode = settings.proactiveMode;
  if (prefs.isUserSet('proactivePreset') && settings.proactivePreset) out.frequency_preset = settings.proactivePreset;
  if (prefs.isUserSet('proactiveIdleS') && Number.isFinite(Number(settings.proactiveIdleS))) out.min_idle_s = Number(settings.proactiveIdleS);
  if (prefs.isUserSet('proactiveDailyCap') && Number.isFinite(Number(settings.proactiveDailyCap))) out.max_cross_persona_outreach_24h = Number(settings.proactiveDailyCap);
  if (prefs.isUserSet('proactiveQuietFrom') && prefs.isUserSet('proactiveQuietUntil')
      && Number(settings.proactiveQuietFrom) !== Number(settings.proactiveQuietUntil)) {
    out.quiet_from_hour = Number(settings.proactiveQuietFrom);
    out.quiet_until_hour = Number(settings.proactiveQuietUntil);
  }
  if (prefs.isUserSet('proactiveCold') && settings.proactiveCold !== null) out.allow_cold_greeting = Boolean(settings.proactiveCold);
  if (prefs.isUserSet('proactiveDnd')) out.dnd = Boolean(settings.proactiveDnd);
  return Object.keys(out).length ? out : null;
}

function showProactiveBanner(detail) {
  if (!detail || !detail.text) return;
  if (harnessState.pending.length > 0) return;  // ACP permissions strictly outrank proactive banner
  const b = $('proactiveBanner');
  if (!b) return;
  activeProactiveSuggestionId = detail.suggestionId || '';
  const tag = $('proactiveTag');
  const label = detail.spoken ? L('chat.proactiveSpoken') : L('chat.proactiveBanner');
  if (tag) tag.textContent = detail.personaId ? `${localizePersonaName(detail.personaId, detail.personaId, uiLang())} · ${label}` : label;
  const txt = $('proactiveText');
  if (txt) txt.textContent = detail.text;
  b.hidden = false;
}
$('proactiveDismiss')?.addEventListener('click', () => {
  const sid = activeProactiveSuggestionId;
  activeProactiveSuggestionId = '';
  hideProactiveBanner();
  engine?.sendProactiveDismiss(sid);
});

const PROACTIVE_PRESETS = {
  gentle: { min_idle_s: 300, poll_interval_s: 60, max_cross_persona_outreach_24h: 1, cold_greeting_cooldown_s: 1800 },
  balanced: { min_idle_s: 120, poll_interval_s: 30, max_cross_persona_outreach_24h: 3, cold_greeting_cooldown_s: 900 },
  active: { min_idle_s: 45, poll_interval_s: 15, max_cross_persona_outreach_24h: 6, cold_greeting_cooldown_s: 300 },
};
function syncProactiveUi(st) {
  const sec = $('proactiveSection');
  const modeEl = $('setProactiveMode');
  const box = $('proactiveBox');
  if (st && typeof st === 'object') {
    if (sec) sec.hidden = !st.enabled;
    if (modeEl && st.mode) modeEl.value = st.mode;
    if ($('setProactivePreset') && st.frequency_preset) $('setProactivePreset').value = st.frequency_preset;
    if ($('setProactiveIdleS') && st.min_idle_s != null) $('setProactiveIdleS').value = String(Math.round(Number(st.min_idle_s)));
    if ($('setProactiveDailyCap') && st.max_cross_persona_outreach_24h != null) $('setProactiveDailyCap').value = String(st.max_cross_persona_outreach_24h);
    if ($('setProactiveQuietFrom') && st.quiet_from_hour != null) $('setProactiveQuietFrom').value = String(st.quiet_from_hour);
    if ($('setProactiveQuietUntil') && st.quiet_until_hour != null) $('setProactiveQuietUntil').value = String(st.quiet_until_hour);
    if ($('setProactiveCold') && st.allow_cold_greeting != null) $('setProactiveCold').checked = Boolean(st.allow_cold_greeting);
    if ($('setProactiveDnd') && st.dnd != null) $('setProactiveDnd').checked = Boolean(st.dnd);
    // Replay user-persisted proactive preferences once per WS session so refresh/reconnect never resets 'off'/DND.
    const inst = st.instance_id || engine?.s?.instanceId || null;
    if (st.enabled && inst && proactiveReplayedForInstance !== inst) {
      proactiveReplayedForInstance = inst;
      const saved = savedProactivePatch();
      if (saved && Object.entries(saved).some(([k, v]) => st[k] !== v)) {
        engine?.sendProactiveConfig(saved);
      }
    }
  }
  if (box && modeEl) box.hidden = (modeEl.value === 'off');
}
function _numOr(elId, fallback) {
  const raw = $(elId)?.value;
  if (raw === '' || raw == null) return fallback;
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
}
function pushProactiveConfig(extra, persistKeys = null) {
  const mode = $('setProactiveMode')?.value || 'banner';
  const preset = $('setProactivePreset')?.value || 'balanced';
  const idleS = Math.max(10, _numOr('setProactiveIdleS', 120));
  const dailyCap = Math.min(24, Math.max(0, Math.round(_numOr('setProactiveDailyCap', 3))));
  const qFrom = Math.min(23, Math.max(0, Math.round(_numOr('setProactiveQuietFrom', 23))));
  const qUntil = Math.min(23, Math.max(0, Math.round(_numOr('setProactiveQuietUntil', 7))));
  const cold = Boolean($('setProactiveCold')?.checked);
  const dnd = Boolean($('setProactiveDnd')?.checked);
  const keyVals = {
    proactiveMode: mode,
    proactivePreset: preset,
    proactiveIdleS: idleS,
    proactiveDailyCap: dailyCap,
    proactiveQuietFrom: qFrom,
    proactiveQuietUntil: qUntil,
    proactiveCold: cold,
    proactiveDnd: dnd,
  };
  // Persist ONLY the key(s) the user actually touched so untouched keys continue following server defaults.
  const keys = Array.isArray(persistKeys) ? persistKeys : Object.keys(keyVals);
  for (const k of keys) {
    if ((k === 'proactiveQuietFrom' || k === 'proactiveQuietUntil') && qFrom === qUntil) continue;
    if (k === 'proactiveDnd' && !$('setProactiveDnd')) continue;
    if (k in keyVals) prefs.set(k, keyVals[k]);
  }
  syncProactiveUi();
  const patch = {
    mode,
    frequency_preset: preset,
    min_idle_s: idleS,
    max_cross_persona_outreach_24h: dailyCap,
    allow_cold_greeting: cold,
    ...($('setProactiveDnd') ? { dnd } : {}),
    ...(qFrom !== qUntil ? { quiet_from_hour: qFrom, quiet_until_hour: qUntil } : {}),
    ...(extra || {}),
  };
  engine?.sendProactiveConfig(patch);
}
$('setProactiveMode')?.addEventListener('change', () => pushProactiveConfig(null, ['proactiveMode']));
$('setProactivePreset')?.addEventListener('change', () => {
  const p = $('setProactivePreset')?.value;
  if (p && PROACTIVE_PRESETS[p]) {
    if ($('setProactiveIdleS')) $('setProactiveIdleS').value = String(PROACTIVE_PRESETS[p].min_idle_s);
    if ($('setProactiveDailyCap')) $('setProactiveDailyCap').value = String(PROACTIVE_PRESETS[p].max_cross_persona_outreach_24h);
    pushProactiveConfig({ ...PROACTIVE_PRESETS[p], frequency_preset: p }, ['proactivePreset', 'proactiveIdleS', 'proactiveDailyCap']);
  } else {
    pushProactiveConfig(null, ['proactivePreset']);
  }
});
const _PROACTIVE_FIELD_KEYS = {
  setProactiveIdleS: ['proactiveIdleS', 'proactivePreset'],
  setProactiveDailyCap: ['proactiveDailyCap', 'proactivePreset'],
  setProactiveQuietFrom: ['proactiveQuietFrom', 'proactiveQuietUntil', 'proactivePreset'],
  setProactiveQuietUntil: ['proactiveQuietFrom', 'proactiveQuietUntil', 'proactivePreset'],
  setProactiveCold: ['proactiveCold'],
  setProactiveDnd: ['proactiveDnd'],
};
for (const [id, pKeys] of Object.entries(_PROACTIVE_FIELD_KEYS)) {
  $(id)?.addEventListener('change', () => {
    if (id !== 'setProactiveCold' && id !== 'setProactiveDnd' && $('setProactivePreset')) $('setProactivePreset').value = 'custom';
    pushProactiveConfig(null, pKeys);
  });
}
syncProactiveUi();

// Live Canvas (web/js/canvas.js): pages a background task made. The panel stays hidden until a board with a
// finished page arrives, so a server without the feature changes nothing here.
const canvasPanel = $('canvasPanel') ? createCanvasPanel({
  root: $('canvasPanel'),
  send: (msg) => !!engine?.sendCanvas(msg),
  layout: settings.canvasLayout,
  onLayout: (name) => prefs.set('canvasLayout', name),
  palette: settings.canvasPalette,
  onPalette: (ref) => prefs.set('canvasPalette', ref),
  lang: () => uiLang(),
  label: (key, vars) => L(key, vars),
}) : null;
function onCanvas({ kind, data }) {
  canvasPanel?.onEvent(kind, data);
  if (kind === 'boards' && !$('harnessPanel').hidden) renderHarness();      // the task list shows page progress
}

function onHarness({ kind, data }) {
  if (kind === 'tasks') harnessState.tasks = Array.isArray(data.tasks) ? data.tasks : [];
  else if (kind === 'permissions') {
    harnessState.pending = Array.isArray(data.pending) ? data.pending : [];
    if (harnessState.pending.length > 0) hideProactiveBanner();
  }
  else if (kind === 'notifications') harnessState.notes = Array.isArray(data.notifications) ? data.notifications : [];
  else return;
  renderHarness();
}
function renderHarness() {
  $('harnessPanel').hidden = false;
  const perms = $('permList');
  perms.replaceChildren(...harnessState.pending.map((p) => {
    const card = el('div', 'perm');
    card.append(el('div', 'what', p.title || '后台任务请求许可'));
    const cmd = p.details && (p.details.command || (p.details.paths || []).join(' '));
    if (cmd) card.append(el('div', 'cmd', cmd));
    const row = el('div', 'row');
    row.append(el('span', 'who', `${p.backend || 'agent'} · 仅此一次的许可`));
    const allow = el('button', 'allow', '允许'); allow.type = 'button';
    const deny = el('button', 'deny', '拒绝'); deny.type = 'button';
    const answer = (d) => { allow.disabled = deny.disabled = true; engine?.respondPermission(p.request_id, d); };
    allow.addEventListener('click', () => answer('allow'));
    deny.addEventListener('click', () => answer('deny'));
    row.append(deny, allow);
    card.append(row);
    return card;
  }));
  const list = $('taskList');
  list.replaceChildren(...harnessState.tasks.slice(0, 12).map((t) => {
    const li = el('li', 'task');
    const body = el('div', 'body');
    body.append(el('span', 'title', `${TASK_KIND_JA[t.kind] || t.kind} · ${t.title || ''}`));
    if (t.summary) body.append(el('span', 'summary', t.summary));
    // the latest notification about this task (result or permission question) and whether it was heard
    // (an `offer` is a one-line mention of a held result, not the result itself: skipped)
    // (nor a progress line about a task that is still running, nor a point of a walkthrough of its pages: those come
    // and go, a withdrawn one is not a lost result)
    const note = harnessState.notes.find((n) => n.task_id === t.task_id && !n.offer
      && n.kind !== 'task_progress' && n.kind !== 'canvas_narration');   // snapshots are newest first
    // stopped by the user's 「停」「ストップ」 (stale_results.stop_phrases): the withdrawn result is not "没能告知"
    const userStop = t.reason === 'user_stop';
    if (note && NOTE_STATE_JA[note.state] && !userStop) {
      const n = el('span', 'note', NOTE_STATE_JA[note.state]); n.dataset.s = note.state;
      body.append(n);
    }
    // a task the agent gave up because the user declined one of its requests: cancelled, not failed
    const label = userStop ? (t.status === 'stopping' ? '停止中（你叫停的）' : '已取消（你叫停的）')
      : t.status === 'cancelled' && t.reason === 'permission_denied' ? '已拒绝，任务取消' : (TASK_STATUS_JA[t.status] || t.status);
    const st = el('span', 'status', label); st.dataset.s = userStop ? 'cancelled' : t.status;
    const cb = canvasPanel?.boardOfTask(t.task_id);
    if (cb && cb.pages.length) {
      const done = cb.pages.filter((p) => p.ready).length;
      const prog = el('span', 'canvas-progress');
      const fillEl = el('span', 'fill'); fillEl.style.width = `${Math.round((100 * done) / cb.pages.length)}%`;
      const bar = el('span', 'bar'); bar.append(fillEl);
      const open = el('button', 'open', L('canvas.open')); open.type = 'button'; open.disabled = done === 0;
      open.addEventListener('click', () => canvasPanel.open(cb.canvas_id));
      prog.append(bar, el('span', 'count', L('canvas.pages', { done, total: cb.pages.length })), open);
      body.append(prog);
    }
    li.append(body, st);
    if (['queued', 'running', 'waiting_permission'].includes(t.status)) {
      const stop = el('button', 'stop', '停止'); stop.type = 'button';
      stop.addEventListener('click', () => { stop.disabled = true; engine?.stopTask(t.task_id); });
      li.append(stop);
    }
    return li;
  }));
  const active = harnessState.tasks.filter((t) => !['completed', 'failed', 'cancelled'].includes(t.status)).length;
  $('harnessMeta').textContent = harnessState.pending.length ? `等待许可 ${harnessState.pending.length}` : (active ? `进行中 ${active}` : '');
  $('harnessEmpty').hidden = harnessState.tasks.length > 0 || harnessState.pending.length > 0;
}

function newEngine() {
  const e = new DuplexEngine({ wsPath: serverWsPath(), persona: personaText(), aec: settings.aec, ns: settings.ns,
                               agc: settings.agc, prebufferMs: settings.prebufferMs, micMuted,
                               prebufferFromServer: !prefs.isUserSet('prebufferMs'), rebufferFromServer: true,
                               spatialEnabled: !!settings.spatialEnabled,
                               spatialAzimuthDeg: Number(settings.spatialAzimuthDeg) || 0,
                               spatialDistanceM: Number(settings.spatialDistanceM) || 0.6,
                               spatialOrbitRpm: settings.spatialOrbit ? 2.0 : 0.0,
                               replyLanguage: settings.replyLanguage, inputLanguage: settings.inputLanguage,
                               ttsEmotion: !!settings.ttsEmotion, userId });
  watchEngine(e);
  e.addEventListener('session.info', (ev) => onSessionInfo(e, ev.detail));
  e.addEventListener('session.updated', (ev) => onSessionUpdated(ev.detail));
  e.addEventListener('ws', (ev) => {
    const { state } = ev.detail;
    if (state === 'connecting') setConn('connecting', '', { key: 'nav.connConnecting' });
    else if (state === 'reconnecting') setConn('connecting', '', { key: 'nav.connReconnecting' });
    else if (state === 'closed') { if (started) setConn('error', '', { key: 'nav.connClosed' }); }
    else if (state === 'error') setConn('error', '', { key: 'nav.connError' });
  });
  e.addEventListener('session', (ev) => {
    const suffix = ev.detail.instanceId ? ` · ${ev.detail.instanceId}` : '';
    setConn('connected', '', { key: 'nav.connConnected', suffix });
    showPlaybackBuffer(e);
    canvasPanel?.resendState();    // a new session has not heard what is on this screen
  });
  e.addEventListener('audio', (ev) => {
    const { context, playbackNode } = ev.detail;
    if (context && playbackNode) character?.attachAudio(context, playbackNode); else character?.detachAudio();
  });
  e.addEventListener('state', (ev) => {
    const st = deriveState(ev.detail);
    if (ev.detail?.input === 'speaking') hideProactiveBanner();
    setChip(st);
  });
  e.addEventListener('user', (ev) => { hideProactiveBanner(); upsertUser(ev.detail); });
  e.addEventListener('proactive.suggestion', (ev) => showProactiveBanner(ev.detail));
  e.addEventListener('proactive.state', (ev) => syncProactiveUi(ev.detail));
  e.addEventListener('live.danmaku.ack', (ev) => liveRoom?.onDanmakuAck(ev.detail));
  e.addEventListener('assistant', (ev) => upsertAssistant(ev.detail));
  e.addEventListener('style', (ev) => onStyle(ev.detail));
  e.addEventListener('cancel', (ev) => {
    const d = ev.detail;
    if (!d.silent) setChip('stopping');
    setEmotion(null, 0);
    const r = responses.get(d.responseId);
    if (r) {
      r.phase = d.silent ? 'dropped' : 'interrupted';
      r.cancelReason = d.reason || null;
      if (d.sinceOnsetMs != null) r.sinceOnsetMs = d.sinceOnsetMs;
      renderAssistant(r);
      syncLiveSubtitle(r);
    }
  });
  e.addEventListener('playback.end', (ev) => onPlaybackEnd(ev.detail));
  e.addEventListener('response.end', (ev) => onResponseEnd(ev.detail));
  e.addEventListener('latency', (ev) => onLatency(ev.detail));
  e.addEventListener('harness', (ev) => onHarness(ev.detail));
  e.addEventListener('canvas', (ev) => onCanvas(ev.detail));
  e.addEventListener('translation', (ev) => onTranslation(ev.detail));
  e.addEventListener('language.suggest', (ev) => onLanguageSuggest(ev.detail));
  e.addEventListener('language.switched', (ev) => onLanguageSwitched(ev.detail));
  e.addEventListener('error', (ev) => {
    console.warn('engine error', ev.detail);
    if (ev.detail?.source !== 'server') setConn('error', String(ev.detail?.message || '出错'));
    else onServerError(ev.detail);
  });
  return e;
}

// The debug recorder only watches the engine: every server event it accepts (before handling it), the frames that say
// what the user did (session.update, response.cancel, task.stop, permission.respond), and a few engine events. The
// engine's own behaviour is untouched; a recorder error is logged and ignored.
function watchEngine(e) {
  const safe = (fn) => { try { fn(); } catch (err) { console.warn('debug recorder', err); } };
  const handle = e.onServerEvent.bind(e);
  e.onServerEvent = (ev) => {
    // the engine drops events of another instance: so does the recorder
    if (ev && (ev.type === 'session.created' || (e.instanceId && ev.instance_id === e.instanceId))) safe(() => recorder.server(ev));
    return handle(ev);
  };
  const send = e.sendJson.bind(e);
  e.sendJson = (obj, quiet) => {
    const ok = send(obj, quiet);
    safe(() => recorder.client(obj, ok));
    return ok;
  };
  for (const kind of ['ws', 'error', 'assistant', 'playback.end', 'latency']) {
    e.addEventListener(kind, (ev) => safe(() => recorder.engine(kind, ev.detail)));
  }
  e.addEventListener('session', () => safe(() => {
    const st = e.stats;
    recorder.setAudioDevice({ track_settings: st.trackSettings, device_sample_rate: st.deviceSampleRate || null,
                              base_latency: st.baseLatency, output_latency: st.outputLatency,
                              playback_buffer: e.playbackBuffer });
  }));
}

async function start() {
  $('mainBtn').disabled = true;
  if ($('liveStartBtn')) $('liveStartBtn').disabled = true;
  if (micMuted) setMuted(false);
  try {
    engine = newEngine();
    recorder.startSession({ settings: debugSettings(null) });
    setConn('connecting', '', { key: 'nav.connConnecting' });
    await engine.start();
    started = true;
    memId.noteUsed(engine.options.userId);   // this browser has now used that library: keep it findable after a reload
    sessionT0 = performance.now();
    $('mainBtn').dataset.mode = 'active';
    $('mainBtn').setAttribute('aria-label', L('controls.end'));
    $('mainLabel').textContent = L('controls.end');
    $('cancelBtn').disabled = false;
    $('chatEmpty').hidden = true;
    setChip('listening');
  } catch (e) {
    console.error(e);
    const errMsg = e?.name === 'NotAllowedError' ? L('controls.noMicPerm') : `${L('controls.startFailed')}: ${e?.name || ''} ${e?.message || ''}`.trim();
    setConn('error', errMsg);
    toast(errMsg, 'error', 5000);
    recorder.note('client.error', { source: 'start', message: `${e?.name || ''} ${e?.message || ''}`.trim() });
    recorder.endSession();
    engine = null;
  } finally {
    $('mainBtn').disabled = false;
    if ($('liveStartBtn')) $('liveStartBtn').disabled = false;
  }
}
async function stop() {
  $('mainBtn').disabled = true;
  if ($('liveStartBtn')) $('liveStartBtn').disabled = true;
  try { await engine?.stop(); } finally {
    started = false; engine = null;
    if (micMuted) setMuted(false);
    $('mainBtn').dataset.mode = 'idle';
    $('mainBtn').setAttribute('aria-label', L('controls.start'));
    $('mainLabel').textContent = L('controls.start');
    $('cancelBtn').disabled = true;
    $('mainBtn').disabled = false;
    if ($('liveStartBtn')) $('liveStartBtn').disabled = false;
    setChip('idle');
    setConn('connecting', '', { key: 'nav.connDisconnected' });
    setEmotion(null, 0);
    character?.detachAudio();
    onSessionEnded();
    recorder.endSession();
  }
}
$('mainBtn').addEventListener('click', () => (started ? stop() : start()));
$('cancelBtn').addEventListener('click', () => engine?.cancelResponse());

// ---------------------------------------------------------------- conversation
function scrollChat() { const l = $('chatList'); l.scrollTop = l.scrollHeight; }
function updateMeta() { $('chatMeta').textContent = `${L('chat.turns', { n: turnCount })}${started ? ' · ' + fmtClock(performance.now() - sessionT0) : ''}`; }
setInterval(updateMeta, 1000);

function upsertUser(item) {
  // item: { turnId, text, status, revision, change }
  let t = turns.get(item.turnId);
  if (!t) {
    const el = document.createElement('div'); el.className = 'msg user';
    const bubble = document.createElement('div'); bubble.className = 'bubble pending'; bubble.textContent = L('chat.listening');
    const meta = document.createElement('span'); meta.className = 'meta';
    meta.textContent = `${L('chat.you')} · ${fmtClock(performance.now() - sessionT0)}`;
    el.append(bubble, meta); $('chatList').append(el);
    t = { el, bubble, meta }; turns.set(item.turnId, t); turnCount++; updateMeta();
  }
  if (item.status === 'not_addressed') {
    // the addressee gate judged it was not said to her: grey, one click asks her to answer it
    t.bubble.textContent = item.text || L('chat.unclear');
    t.bubble.classList.remove('pending', 'unclear'); t.bubble.classList.add('not-addressed');
    t.meta.textContent = L('chat.notAddressed');
    if (!t.answerBound) {
      t.answerBound = true;
      t.bubble.addEventListener('click', () => {
        if (!t.bubble.classList.contains('not-addressed') || !engine) return;
        engine.answerTurn(item.turnId);
        t.bubble.classList.remove('not-addressed');
        t.meta.textContent = L('chat.askedToAnswer');
      });
    }
  } else if (item.status === 'absorbed' || item.status === 'ignored') {
    // controller.resume: a backchannel she talked on over / speech not meant for her (no reply)
    t.bubble.textContent = item.text || '…';
    t.bubble.classList.remove('pending'); t.bubble.classList.add('unclear');
    t.meta.textContent = `${L('chat.you')} · ${item.status === 'absorbed' ? L('chat.absorbed') : L('chat.ignored')}`;
  } else if (item.status === 'unclear') {
    // the ASR could not transcribe this turn (a decoding loop twice): the assistant asked to say it again
    t.bubble.textContent = L('chat.unclear'); t.bubble.classList.remove('pending'); t.bubble.classList.add('unclear');
  } else if (item.text) { t.bubble.textContent = item.text; t.bubble.classList.remove('pending', 'unclear'); setLastLine('user', item.text); }
  scrollChat();
}

function upsertAssistant(rec) {
  // rec: engine record snapshot + { phase: generating|speaking|done|interrupted|dropped, change }
  let r = responses.get(rec.id);
  if (!r) {
    const row = document.createElement('div'); row.className = 'msg assistant';
    const bubble = document.createElement('div'); bubble.className = 'bubble';
    const meta = document.createElement('span'); meta.className = 'meta';
    meta.append(el('span', 'dot'), el('span', 't', assistantName()));
    row.append(bubble, meta); $('chatList').append(row);
    r = { el: row, bubble, meta, spokenUpTo: -1, clauses: [], phase: 'generating', latencyMs: null, sinceOnsetMs: null, cancelReason: null, brain: null,
          speaker: assistantName(),    // the persona that answered (kept when the persona changes later)
          translateOn: translationOn(), translation: null, textFinal: false, replyLanguage: null };
    responses.set(rec.id, r);
  }
  if (rec.replyLanguage) r.replyLanguage = rec.replyLanguage;
  if (rec.resumeOf) r.resumeOf = rec.resumeOf;
  if (rec.translation && !r.translation) r.translation = rec.translation;
  // the reply's text is final (the server translates it now): text_done, a cancel, or the end of the reply
  if (rec.finalText != null || rec.cancelled || (rec.status && rec.status !== 'streaming')) r.textFinal = true;
  if (rec.brain && rec.brain !== r.brain) { r.brain = rec.brain; renderBrainTag(r); }
  if (Array.isArray(rec.clauses)) r.clauses = rec.clauses;
  if (rec.phase) r.phase = rec.phase;
  if (rec.sinceOnsetMs != null) r.sinceOnsetMs = rec.sinceOnsetMs;
  if (rec.cancelReason) r.cancelReason = rec.cancelReason;
  if (r.phase === 'done') r.spokenUpTo = r.clauses.length;
  renderAssistant(r);
  syncLiveSubtitle(r);
  scrollChat();
}
function syncLiveSubtitle(r) {
  if (!r || !liveRoom) return;
  const full = settings.showReplyText !== false ? r.clauses.map((c) => (c && c.text) || '').join('').trim() : '';
  const tr = translationOn() && r.translation && r.translation.status === 'ok' ? (r.translation.text || '') : '';
  if (!full && !tr) return;
  const speaking = !r.failed && (r.phase === 'generating' || r.phase === 'speaking');
  liveRoom.onSubtitle({ speaker: r.speaker || assistantName(), text: full, translation: tr, speaking });
}
function renderAssistant(r) {
  r.bubble.replaceChildren();
  const failedEmpty = r.failed && !r.clauses.some((c) => c && c.text);
  r.el.classList.toggle('failed', !!r.failed);
  const showText = settings.showReplyText !== false;
  if (failedEmpty) {
    r.bubble.append(el('span', 'failed-note', L('chat.replyFailed')));
  } else if (showText) {
    if (!r.clauses.length) r.bubble.textContent = '…';
    for (const c of r.clauses) {
      const s = document.createElement('span');
      s.textContent = c.text;
      if (c.index > r.spokenUpTo && r.phase !== 'done') s.className = 'unspoken';
      r.bubble.append(s);
    }
  }
  const tr = translationNode(r);
  if (tr) r.bubble.append(tr);
  if (!failedEmpty && !showText && !tr) r.bubble.textContent = '…';
  const speaking = !failedEmpty && (r.phase === 'generating' || r.phase === 'speaking');
  const interrupted = r.phase === 'interrupted';
  const dropped = r.phase === 'dropped';
  // a reply the addressee gate withdrew before it made a sound: she did not answer, nothing to show
  r.el.hidden = dropped && (r.cancelReason || '').startsWith('addressee');
  r.el.classList.toggle('speaking', speaking);
  r.el.classList.toggle('interrupted', interrupted);
  r.el.classList.toggle('dropped', dropped);
  const t = r.meta.querySelector('.t');
  // the number is the server's: from the moment the user started talking to the cancel (playback.cancel.since_onset_ms)
  if (interrupted) t.textContent = `${L('chat.interrupted')}${r.sinceOnsetMs != null ? ` · ${L('chat.stoppedAfter', { s: (r.sinceOnsetMs / 1000).toFixed(1) })}` : ''}`;
  else if (dropped) t.textContent = droppedLabel(r.cancelReason);
  else if (speaking) t.textContent = `${L('chat.speaking')}${r.clauses.length ? ` · ${L('chat.clausesProgress', { cur: Math.max(0, Math.min(r.spokenUpTo + 1, r.clauses.length)), total: r.clauses.length })}` : ''}`;
  else t.textContent = r.resumeOf ? `${r.speaker} · ${L('chat.resumed')}` : `${r.speaker}${r.latencyMs != null ? ` · ${L('chat.repliedIn', { s: (r.latencyMs / 1000).toFixed(1) })}` : ''}`;
}
// A reply cancelled before any of it was played (response.cancelled_before_audio) was not interrupted: the user went on
// talking (user_resumed*, user_speech_before_announcement) or pressed stop (client_cancel).
function droppedLabel(reason) {
  return (reason || '').startsWith('user_') ? L('chat.droppedContinued') : L('chat.droppedCancelled');
}
// ---------------------------------------------------------------- reply language asked for in words
// language.switch_suggested: a button under her reply sets 回复的语言 (the same select, saved, sent to the live session
// at once like a change in the settings panel). Not clicked: nothing changes.
function setReplyLanguage(lang) {
  prefs.set('replyLanguage', lang);
  $('setReplyLanguage').value = lang;
  applyLiveSettings('replyLanguage');
}
function onLanguageSuggest(d) {
  const s = parseSuggestion(d);
  if (!s) return;
  const row = el('div', 'lang-suggest');
  const btn = el('button', 'mini-btn lang-switch-btn', suggestLabel(s.target));
  btn.type = 'button';
  btn.dataset.target = s.target;
  if (settings.replyLanguage === s.target) { btn.disabled = true; btn.textContent = doneLabel(s.target); }
  btn.addEventListener('click', () => {
    setReplyLanguage(s.target);
    btn.disabled = true;
    btn.textContent = doneLabel(s.target);
  });
  row.append(btn);
  const r = s.responseId ? responses.get(s.responseId) : null;
  (r ? r.el : $('chatList')).append(row);
  scrollChat();
}
// language.switched (language_switch_mode auto): the server switched the reply language on a spoken request. The select
// follows and is saved like a change by hand (the next visit starts in it; the engine already has it, nothing is sent);
// a line under her reply offers an undo (the select back + session.update, like a change in the settings panel).
function onLanguageSwitched(d) {
  const s = parseSwitched(d);
  if (!s) return;
  prefs.set('replyLanguage', s.to);
  $('setReplyLanguage').value = s.to;
  const row = el('div', 'lang-suggest lang-switched');
  const label = el('span', 'lang-switched-text', switchedLabel(s.to));
  const undo = el('button', 'mini-btn lang-undo-btn', undoLabel(s.to));
  undo.type = 'button';
  undo.dataset.from = s.from;
  undo.addEventListener('click', () => {
    setReplyLanguage(s.from);
    undo.remove();
    label.textContent = undoneLabel(s.to, s.from);
  });
  row.append(label, undo);
  const r = s.responseId ? responses.get(s.responseId) : null;
  (r ? r.el : $('chatList')).append(row);
  scrollChat();
}
// ---------------------------------------------------------------- Chinese translation under the reply
// session.created.translate {available, target, enabled} -> the 显示中文翻译 switch; response.translation per reply
// (display only, any order relative to response.done). The user's choice is remembered (settings.showTranslation)
// and sent as session.update.translate when it differs from the server's default; turning it off hides them all.
const TRANSLATION_WAIT_MS = 45000;   // a placeholder with no event after this long is dropped quietly
const translateUi = { available: true, serverEnabled: true };
function translationOn() {
  return translateUi.available && (typeof settings.showTranslation === 'boolean' ? settings.showTranslation : translateUi.serverEnabled !== false);
}
// Whether the server will send a translation for this reply: it skips Chinese replies and empty ones (the exact
// test is server-side; here: not a zh session and some kana or Latin letters). Only decides the placeholder.
function expectsTranslation(r) {
  if (r.replyLanguage === 'zh') return false;
  return /[\u3040-\u30ffA-Za-z]/.test(r.clauses.map((c) => (c && c.text) || '').join(''));
}
function translationNode(r) {
  if (!translationOn()) return null;
  const t = r.translation;
  if (t && t.status === 'ok' && t.text) {
    const n = el('span', 'trans', t.text);
    n.lang = 'zh-CN';
    if (t.truncated) n.append(el('span', 'cut', '…（只翻译了前一部分）'));
    return n;
  }
  if (t) return el('span', 'trans failed', '翻译失败');
  if (!r.translateOn || !r.textFinal || r.translationGaveUp || !expectsTranslation(r)) return null;
  if (!r.translationTimer) {
    r.translationTimer = setTimeout(() => { if (!r.translation) { r.translationGaveUp = true; renderKeepingScroll(r); } }, TRANSLATION_WAIT_MS);
  }
  return el('span', 'trans pending', '翻译中…');
}
// A bubble grows when its translation arrives: follow it only when the list was at the bottom (scroll anchoring
// keeps the reading position otherwise).
function renderKeepingScroll(r) {
  const l = $('chatList');
  const atBottom = l.scrollHeight - l.scrollTop - l.clientHeight < 48;
  renderAssistant(r);
  if (atBottom) scrollChat();
}
function onTranslation(d) {
  const r = responses.get(d.responseId);
  if (!r) return;
  r.translation = { status: d.status, text: d.text || '', truncated: !!d.truncated };
  clearTimeout(r.translationTimer);
  renderKeepingScroll(r);
  syncLiveSubtitle(r);
  pipSync();
}
function onTranslateInfo(eng, info) {
  translateUi.available = !!(info && info.available);
  translateUi.serverEnabled = info ? info.enabled !== false : null;
  $('setTranslateRow').hidden = !translateUi.available;
  $('setTranslate').checked = translationOn();
  // first session.update: only when the remembered choice differs from the server's default
  const want = translateUi.available && typeof settings.showTranslation === 'boolean' && settings.showTranslation !== translateUi.serverEnabled;
  eng.setSessionFields({ translate: want ? settings.showTranslation : null });
}
$('setTranslate').checked = settings.showTranslation !== false;
$('setTranslate').addEventListener('change', () => {
  prefs.set('showTranslation', $('setTranslate').checked);
  if (engine && translateUi.available) engine.setTranslate(settings.showTranslation);
  for (const r of responses.values()) renderAssistant(r);
  pipSync();
});
$('setShowReplyText')?.addEventListener('change', () => {
  for (const r of responses.values()) { renderAssistant(r); syncLiveSubtitle(r); }
  pipSync();
});

// which brain answered: a small tag after the meta text (response.created.brain)
function renderBrainTag(r) {
  let tag = r.meta.querySelector('.brain-tag');
  if (!tag) { tag = el('span', 'brain-tag'); r.meta.append(tag); }
  const item = brainItem(r.brain);
  tag.textContent = item?.label ? localizeBrainLabel(item.label, uiLang()) : r.brain;
  tag.dataset.arch = item?.arch || '';
  tag.title = item ? `${archLabel(item.arch)} · ${localizeBrainLabel(item.label, uiLang())}` : r.brain;
}

let emotionTimer = null;
function setEmotion(emotion, delayMs, opts = {}) {
  clearTimeout(emotionTimer);
  const apply = () => {
    currentEmotion = emotion || null;
    character?.setEmotion(currentEmotion);
    $('emotionChip').hidden = false;
    const emoKey = currentEmotion ? `stage.emotion.${currentEmotion}` : 'stage.emotion.neutral';
    $('emotionText').textContent = `${L('stage.emotionPrefix')} · ${L(emoKey)}`;
    liveRoom?.onEmotion(currentEmotion, { broadcast: opts.broadcast !== false });
  };
  if (delayMs > 0) emotionTimer = setTimeout(apply, delayMs); else apply();
}
function onStyle(d) {
  // d: { responseId, clauseIndex, emotion, events, text }
  const r = responses.get(d.responseId);
  if (r) { r.spokenUpTo = Math.max(r.spokenUpTo, d.clauseIndex); renderAssistant(r); }
  const said = d.text || r?.clauses.find((c) => c.index === d.clauseIndex)?.text;
  if (said) setLastLine('assistant', said, true);
  setEmotion(d.emotion || null, EMOTION_AUDIO_LAG_MS);
}
function onPlaybackEnd(d) {
  const r = responses.get(d.responseId);
  if (r && r.phase !== 'interrupted' && r.phase !== 'dropped') { r.phase = 'done'; r.spokenUpTo = r.clauses.length; renderAssistant(r); syncLiveSubtitle(r); }
  setEmotion(null, 1500);
}
// response.done: a failed reply that said nothing must not leave '…' behind. The bubble shows a failed line and one
// error toast names the brain; failed replies that already produced text / audio keep what was said (subtle style).
const REPLY_FAILED_JA = '（没有拿到回复）';
function onResponseEnd(d) {
  const rec = d.record;
  const r = responses.get(d.responseId);
  if (!rec || d.status !== 'failed' || rec.cancelled || !r || r.failed) return;
  r.failed = true;
  const said = (rec.clauses || []).some((c) => c && c.text) || !!rec.finalText || !!rec.firstFrameAt;
  if (!said) {
    r.phase = 'done';
    setEmotion(null, 0);
    const id = rec.brain || r.brain || brainUi.current;
    const name = brainItem(id)?.label || id || '模型';
    toast(`${name} 没有回复。请再说一次，或者换一个模型。`, 'error', 6000);
  }
  renderAssistant(r);
}
function onLatency(row) {
  const r = responses.get(row.responseId);
  if (row.speechStoppedToRenderMs != null) {
    latest.responseMs = row.speechStoppedToRenderMs;
    if (r) { r.latencyMs = row.speechStoppedToRenderMs; renderAssistant(r); }
    noteBrainLatency(row.brain || r?.brain, row.responseId, row.speechStoppedToRenderMs);
  }
  if (row.createdToFirstFrameMs != null) latest.audioMs = row.createdToFirstFrameMs;
  // 开口到停下: the server's onset -> cancel time (cancelToFinalAckMs is only the client's 15 ms fade)
  if (row.sinceOnsetMs != null) { latest.stopMs = row.sinceOnsetMs; if (r) { r.sinceOnsetMs = row.sinceOnsetMs; renderAssistant(r); } }
  $('latResponse').innerHTML = fmtSec(latest.responseMs);
  $('latAudio').innerHTML = fmtSec(latest.audioMs);
  $('latStop').innerHTML = fmtSec(latest.stopMs);
}

// ---------------------------------------------------------------- toasts (visible feedback for switches / errors)
const toastLog = [];   // test hook: every toast shown {kind, text}
function toast(text, kind = 'info', ms = 3600) {
  toastLog.push({ kind, text, t: Math.round(performance.now()) });
  const t = el('div', 'toast', text);
  t.dataset.kind = kind;
  t.setAttribute('role', kind === 'error' ? 'alert' : 'status');
  // a modal dialog sits in the top layer: show the toasts inside it while it is open
  const host = [$('personaDlg'), $('memoryDlg'), $('voiceDlg'), $('debugCopyDlg')].find((d) => d?.open) || document.body;
  if ($('toasts').parentNode !== host) host.append($('toasts'));
  $('toasts').append(t);
  while ($('toasts').children.length > 3) $('toasts').firstElementChild.remove();
  setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 300); }, ms);
}

// ---------------------------------------------------------------- brain registry + switch bar (PLAN desk §3.2)
// Registry shape (GET /api/brains, session.created.brains): {default, current, items: [{id, arch, label, note, available}]}.
// Every visit starts on the server's default brain: nothing of an earlier visit is read (an old stored `selected` /
// `byArch` is ignored) and nothing is written any more. Within a visit the choice is sent as session.update.brain
// (applies from the next reply) and each architecture button remembers the brain last used in it (byArch); the
// default brain's architecture starts on the default brain, the other one on its first available brain.
function archLabel(arch) {
  if (arch === 'audio') return L('switch.archAudio');
  if (arch === 'cascade') return L('switch.archCascade');
  return arch || '';
}
const brainUi = { registry: null, live: false, current: null, selected: null, byArch: {}, pending: null };
function brainItems() { return Array.isArray(brainUi.registry?.items) ? brainUi.registry.items : []; }
function brainItem(id) { return brainItems().find((b) => b.id === id) || null; }
function isAvailable(b) { return !!b && b.available !== false; }
function validRegistry(reg) { return reg && typeof reg === 'object' && Array.isArray(reg.items) && reg.items.length > 0; }

// A registry arrived (before a session from /api/brains, or from session.created). Keeps this visit's choice when
// the server still has it and it is reachable; otherwise the server's default brain (or its current one).
function applyBrainRegistry(reg, live) {
  if (!validRegistry(reg)) {
    if (live || !brainUi.live) { brainUi.registry = null; brainUi.live = !!live; }
    renderSwitchBar();
    return;
  }
  brainUi.registry = { default: reg.default, current: reg.current, items: reg.items.filter((b) => b && typeof b.id === 'string') };
  brainUi.live = !!live;
  brainUi.current = reg.current || reg.default || null;
  const want = brainItem(brainUi.selected);
  if (!isAvailable(want)) {
    const def = brainItem(reg.default);
    brainUi.selected = isAvailable(def) ? def.id : brainUi.current;
  }
  // the selected brain's architecture button leads back to it (until another brain of that architecture is picked)
  const sel = brainItem(brainUi.selected);
  if (sel && !brainUi.byArch[sel.arch]) brainUi.byArch[sel.arch] = sel.id;
  renderSwitchBar();
}

function renderSwitchBar() {
  const bar = $('switchBar');
  const items = brainItems();
  bar.hidden = items.length === 0;
  if (bar.hidden) { $('brainMenu').hidden = true; $('twsSeg').hidden = true; return; }
  const sel = brainItem(brainUi.selected) || brainItem(brainUi.current) || items[0];
  const arch = sel?.arch;
  for (const b of $('archSeg').querySelectorAll('button[data-arch]')) {
    const inArch = items.filter((x) => x.arch === b.dataset.arch);
    b.setAttribute('aria-checked', String(b.dataset.arch === arch));
    b.disabled = !inArch.some(isAvailable);
    b.title = inArch.length ? '' : L('switch.notOnServer');
  }
  // with the TWS switch showing the tier, the button names the model only ('Qwen3.8-27B · TWS Speak-First 120' -> 'Qwen3.8-27B')
  const fullLabel = sel?.label ? localizeBrainLabel(sel.label, uiLang()) : '—';
  const tierShown = sel && twsInfo(sel.id).tier !== 'off';
  $('brainBtnLabel').textContent = tierShown ? (fullLabel.split(' · ').filter((s) => !/^TWS\b/.test(s)).join(' · ') || fullLabel) : fullLabel;
  $('brainBtn').title = fullLabel;
  $('brainBtnNote').textContent = localizeBrainNote(sel?.note || '', uiLang());
  $('brainBtnDot').dataset.ok = isAvailable(sel) ? '1' : '0';
  const menu = $('brainMenu');
  menu.replaceChildren(...items.filter((b) => b.arch === arch).map((b) => {
    const li = el('li', 'brain-opt');
    li.setAttribute('role', 'option');
    li.dataset.id = b.id;
    li.setAttribute('aria-selected', String(b.id === sel?.id));
    li.setAttribute('aria-disabled', String(!isAvailable(b)));
    li.tabIndex = isAvailable(b) ? 0 : -1;
    const dot = el('span', 'avail'); dot.dataset.ok = isAvailable(b) ? '1' : '0';
    const text = el('span', 'brain-opt-text');
    const noteLoc = localizeBrainNote(b.note || '', uiLang());
    text.append(el('span', 'l', b.label ? localizeBrainLabel(b.label, uiLang()) : b.id), el('span', 'n', isAvailable(b) ? noteLoc : `${L('switch.unavailable')}${noteLoc ? ' · ' + noteLoc : ''}`));
    li.append(dot, text);
    if (b.id === brainUi.current && brainUi.live) li.append(el('span', 'cur', L('common.inUse')));
    const pick = () => { if (isAvailable(b)) { closeBrainMenu(); selectBrain(b.id); } };
    li.addEventListener('click', pick);
    li.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
    return li;
  }));
  let status = '';
  if (brainUi.pending) status = L('switch.switching');
  else if (brainUi.live && brainUi.current && brainUi.selected && brainUi.current !== brainUi.selected) status = L('switch.nextReply');
  else if (!brainUi.live) status = started ? '' : L('switch.afterStart');
  $('brainStatus').textContent = status;
  $('footStack').textContent = sel ? `Alice-TTS · ${localizeBrainLabel(sel.label, uiLang())} (${archLabel(sel.arch)})` : $('footStack').textContent;
  renderTwsSeg(sel);
}

function closeBrainMenu() { $('brainMenu').hidden = true; $('brainBtn').setAttribute('aria-expanded', 'false'); }
$('brainBtn').addEventListener('click', () => {
  const open = $('brainMenu').hidden;
  $('brainMenu').hidden = !open;
  $('brainBtn').setAttribute('aria-expanded', String(open));
  if (open) { $('brainMenu').querySelector('[aria-selected="true"]')?.focus(); refreshAvailability(); }
});
// Availability changes while the page is open (a worker stopped / restarted): refresh the dots from /api/brains
// when the menu opens and every 20 s while the tab is visible. Only `available` is taken over.
async function refreshAvailability() {
  if (!brainUi.registry) return;
  const reg = await fetchJson('/api/brains');
  if (!validRegistry(reg)) return;
  let changed = false;
  for (const fresh of reg.items) {
    const it = brainItem(fresh?.id);
    if (it && typeof fresh.available === 'boolean' && it.available !== fresh.available) { it.available = fresh.available; changed = true; }
  }
  if (changed) renderSwitchBar();
}
setInterval(() => { if (!document.hidden) refreshAvailability(); }, 20000);
document.addEventListener('click', (e) => {
  if (!$('brainMenu').hidden && !$('brainMenu').contains(e.target) && !$('brainBtn').contains(e.target)) closeBrainMenu();
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('brainMenu').hidden) { closeBrainMenu(); $('brainBtn').focus(); } });
for (const b of $('archSeg').querySelectorAll('button[data-arch]')) b.addEventListener('click', () => selectArch(b.dataset.arch));

// ---------------------------------------------------------------- TWS tier switch (front end only)
// Brain ids name the tier: `<family>_tws_spkfirst` = Speak-First, `<family>_tws` = Think-First, and the family's plain
// brain (`<family>`, else `<family>_native` / `<family>_native_think`) = TWS off. A tier button picks the brain of the
// same family and architecture through selectBrain, so in a live session it applies from the next reply, as the menu
// does. On a server without TWS brains (started without START_TWS=1) the switch still shows, sealed, with the two
// TWS tiers greyed out and a hint on how to enable them.
function twsInfo(id) {
  if (id.endsWith('_tws_spkfirst')) return { family: id.slice(0, -'_tws_spkfirst'.length), tier: 'spk' };
  if (id.endsWith('_tws')) return { family: id.slice(0, -'_tws'.length), tier: 'think' };
  return { family: id.replace(/_native(_think)?$/, ''), tier: 'off' };
}
function twsTiers(sel) {
  const fam = twsInfo(sel.id).family;
  const out = {};
  for (const b of brainItems()) {
    if (b.arch !== sel.arch) continue;
    const t = twsInfo(b.id);
    if (t.family === fam && (!out[t.tier] || b.id === fam)) out[t.tier] = b;
  }
  return out;
}
function renderTwsSeg(sel) {
  const seg = $('twsSeg');
  seg.hidden = false;
  $('twsCap').textContent = L('tws.cap');
  const serverTws = brainItems().some((b) => twsInfo(b.id).tier !== 'off');
  seg.title = serverTws ? '' : L('tws.serverOff');
  const tiers = sel ? twsTiers(sel) : {};
  const hasTws = !!(tiers.spk || tiers.think);
  const cur = hasTws ? twsInfo(sel.id).tier : (serverTws ? null : 'off');
  const def = brainUi.registry?.default;
  const defTier = def ? twsInfo(def).tier : null;
  for (const btn of seg.querySelectorAll('button[data-tws]')) {
    const tier = btn.dataset.tws;
    const b = tiers[tier];
    btn.setAttribute('aria-checked', String(tier === cur));
    btn.disabled = !serverTws ? tier !== 'off' : (!hasTws || !isAvailable(b));
    btn.querySelector('.seg-t').textContent = L(`tws.${tier}`);
    const sub = !serverTws && tier !== 'off' ? L('tws.notEnabled') : L(`tws.${tier}Sub`);
    btn.querySelector('small').textContent = tier === defTier && tier !== 'off' ? `${sub} · ${L('tws.default')}` : sub;
    btn.title = !serverTws ? L('tws.serverOff') : !hasTws ? L('tws.noTier') : !b ? L('switch.notOnServer') : !isAvailable(b) ? L('switch.unavailable') : L(`tws.${tier}Title`);
  }
}
for (const btn of $('twsSeg').querySelectorAll('button[data-tws]')) {
  btn.addEventListener('click', () => {
    const sel = brainItem(brainUi.selected) || brainItem(brainUi.current);
    const b = sel ? twsTiers(sel)[btn.dataset.tws] : null;
    if (b && isAvailable(b)) selectBrain(b.id);
  });
}

function selectArch(arch) {
  const items = brainItems().filter((b) => b.arch === arch);
  const remembered = items.find((b) => b.id === brainUi.byArch[arch] && isAvailable(b));
  const pick = remembered || items.find(isAvailable);
  if (!pick) { toast(`${archLabel(arch)} · ${L('switch.unavailable')}`, 'warn'); return; }
  selectBrain(pick.id);
}

function selectBrain(id) {
  const b = brainItem(id);
  if (!b || !isAvailable(b)) return;
  const changed = id !== brainUi.selected;
  brainUi.selected = id;
  brainUi.byArch[b.arch] = id;
  if (engine && brainUi.live) {
    if (id !== brainUi.current) {
      brainUi.pending = id;            // confirmed (toast) by session.updated.brain
      engine.updateSettings({ brain: id });
    } else if (changed) {
      engine.updateSettings({ brain: id });
    }
  } else if (changed) {
    toast(L('switch.selected', { name: localizeBrainLabel(b.label || b.id, uiLang()) }));
  }
  renderSwitchBar();
}

// ---------------------------------------------------------------- per-brain latency (end of speech -> first audio)
const brainLat = new Map();   // brain id -> [ms...] (one per response)
const brainLatSeen = new Set();
function noteBrainLatency(brain, responseId, ms) {
  if (!brain || brainLatSeen.has(responseId)) return;
  brainLatSeen.add(responseId);
  if (!brainLat.has(brain)) brainLat.set(brain, []);
  brainLat.get(brain).push(ms);
  renderBrainLat();
}
function renderBrainLat() {
  $('brainLat').hidden = brainLat.size === 0;
  $('brainLatBody').replaceChildren(...[...brainLat.entries()].map(([id, xs]) => {
    const item = brainItem(id);
    const sorted = [...xs].sort((a, b) => a - b);
    const med = sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
    const tr = el('tr');
    const name = el('td');
    const tag = el('span', 'brain-tag', item?.label ? localizeBrainLabel(item.label, uiLang()) : id); tag.dataset.arch = item?.arch || '';
    name.append(tag);
    const cell = (ms) => { const td = el('td', 'num'); td.innerHTML = fmtSec(ms); return td; };
    tr.dataset.brain = id;
    tr.append(name, cell(xs[xs.length - 1]), cell(med), el('td', 'num', String(xs.length)));
    return tr;
  }));
}

// ---------------------------------------------------------------- personas (built-in cards + custom personas)
// Built-in cards come from session.created.personas (or an optional `personas` block in GET /api/brains).
// Custom personas are composed from a small form and sent as session.update.persona (free text, <= 4000 chars).
const PERSONA_KEY = 'alicization.personas.v1';
const PERSONA_MAX = 4000;
const LENGTH_JA = { short: '返事は一、二文の短い話し言葉にしてください。', normal: '返事はふつうの長さ（二、三文）の話し言葉にしてください。',
                    long: '必要なら詳しく答えてかまいませんが、読み上げられることを意識した話し言葉にしてください。' };
const personaState = (() => {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(PERSONA_KEY) || '{}') || {}; } catch { /* storage blocked */ }
  // Every visit starts on the server's default persona: a remembered `active` is ignored (the custom list is kept).
  const st = { custom: Array.isArray(saved.custom) ? saved.custom.filter((p) => p && p.id && p.name) : [],
               active: { kind: 'default' }, builtin: null, live: false, serverLabel: null, pending: false };
  // migrate the old free-text override (settings.persona) into a custom persona once (listed, not selected)
  if (settings.persona && typeof settings.persona === 'string' && settings.persona.trim()) {
    const id = 'c-' + Date.now().toString(36);
    st.custom.push({ id, name: '以前的自定义', traits: settings.persona.trim(), style: '', call: '', length: 'normal', raw: true });
    prefs.reset('persona');
    try { localStorage.setItem(PERSONA_KEY, JSON.stringify({ custom: st.custom })); } catch { /* private mode */ }
  }
  return st;
})();
function savePersonas() {
  try { localStorage.setItem(PERSONA_KEY, JSON.stringify({ custom: personaState.custom })); } catch { /* private mode */ }
}
function composePersona(p) {
  if (!p) return '';
  if (p.raw) return String(p.traits || '').slice(0, PERSONA_MAX);
  // One labelled line per field. The server reads the character name from the `名前：` line (session.updated
  // .persona.label, per-turn reminder) and puts its own "this is a user-defined character" header above the text.
  const one = (x) => String(x || '').trim().replace(/\n{2,}/g, '\n');
  const lines = [`名前：${p.name.trim()}`];
  if (one(p.traits)) lines.push(`性格・設定：${one(p.traits)}`);
  if (one(p.style)) lines.push(`話し方：${one(p.style)}`);
  if (one(p.call)) lines.push(`ユーザーの呼び方：ユーザーのことは「${one(p.call)}」と呼んでください。`);
  lines.push(`返答の長さ：${LENGTH_JA[p.length] || LENGTH_JA.normal}`);
  return lines.join('\n').slice(0, PERSONA_MAX);
}
function customPersona(id) { return personaState.custom.find((p) => p.id === id) || null; }
function builtinItems() { return Array.isArray(personaState.builtin?.items) ? personaState.builtin.items : []; }
function personaText() {
  const a = personaState.active;
  return a.kind === 'custom' ? composePersona(customPersona(a.id)) : '';
}
function personaLabel() {
  const a = personaState.active;
  if (a.kind === 'custom') return customPersona(a.id)?.name || L('common.custom');
  if (a.kind === 'builtin') {
    const it = builtinItems().find((b) => b.id === a.id);
    return localizePersonaName(a.id, it?.label || a.id, uiLang());
  }
  const defId = personaState.builtin?.default || 'alice';
  const def = builtinItems().find((b) => b.id === personaState.builtin?.default);
  return localizePersonaName(defId, def ? def.label : 'Alice', uiLang());
}
function assistantName() {
  const activeId = personaState.active.kind === 'builtin' ? personaState.active.id : (personaState.builtin?.default || 'alice');
  if (personaState.serverLabel) {
    return personaState.active.kind === 'custom'
      ? personaState.serverLabel
      : localizePersonaName(activeId, personaState.serverLabel, uiLang());
  }
  return personaLabel();
}
// session.update fields for the current choice. Built-in: persona "" + persona_id (servers with cards only);
// custom: the composed text (older servers understand this too); default: persona "" + the server's default card.
// `initial` (the session's first session.update): the server's default card is not named at all (no persona_id,
// no persona ""), since the session already starts on it.
function personaFields(initial = false) {
  const a = personaState.active;
  const cards = personaState.builtin && personaState.live;
  const fields = { persona: personaText(), personaExplicit: !!cards && !initial, personaId: '' };
  if (cards) {
    const def = personaState.builtin.default;
    if (a.kind === 'builtin' && builtinItems().some((b) => b.id === a.id)) fields.personaId = initial && a.id === def ? '' : a.id;
    else if (a.kind === 'default' && def && !initial) fields.personaId = def;
  }
  return fields;
}
function isActivePersona(id) {
  const a = personaState.active;
  return (a.kind === 'builtin' && a.id === id) || (a.kind === 'default' && id === personaState.builtin?.default);
}
function renderPersonaChip() {
  const name = assistantName();
  $('personaText').textContent = name;
  $('setPersonaName').textContent = name;
  const subSpeaker = $('liveSubSpeaker');
  if (subSpeaker) subSpeaker.textContent = name;
  pipSync();
}
function usePersona(active) {
  personaState.active = active;
  savePersonas();
  personaState.serverLabel = null;
  if (engine && personaState.live) {
    personaState.pending = true;     // confirmed (toast) by session.updated.persona
    engine.updateSettings(personaFields());
  } else if (engine) {
    // older server: only a custom text can be announced; switching back cannot clear it until the next session
    const f = personaFields();
    engine.updateSettings({ persona: f.persona });
    toast(f.persona ? `人格已换成「${personaLabel()}」` : '这台服务器要到下次对话才能恢复默认', f.persona ? 'info' : 'warn');
  } else {
    toast(`人格「${personaLabel()}」 · 开始对话后生效`);
  }
  renderPersonaChip();
  renderPersonaList();
}

function renderPersonaList() {
  const a = personaState.active;
  const row = (label, sub, active, onUse, extra, badges) => {
    const r = el('div', 'persona-row' + (active ? ' active' : ''));
    const body = el('div', 'body');
    const head = el('span', 'head');
    head.append(el('span', 'name', label));
    if (badges?.length) { const bs = el('span', 'badges'); bs.append(...badges); head.append(bs); }
    body.append(head);
    if (sub) body.append(el('span', 'sub', sub));
    r.append(body);
    const btns = el('div', 'acts');
    if (extra) btns.append(...extra);
    const use = el('button', 'mini-btn use', active ? L('common.inUse') : L('common.use')); use.type = 'button'; use.disabled = active;
    use.addEventListener('click', onUse);
    btns.append(use);
    r.append(btns);
    return r;
  };
  const list = [];
  const items = builtinItems();
  if (!items.length) {
    list.push(row(localizePersonaName('alice', 'Alice', uiLang()), personaState.builtin ? '' : L('switch.afterStart'), a.kind === 'default', () => usePersona({ kind: 'default' })));
  }
  for (const b of items) {
    const isDefault = b.id === personaState.builtin?.default;
    const active = isActivePersona(b.id);
    const displayLabel = localizePersonaName(b.id, b.label || b.id, uiLang());
    const summary = localizePersonaSummary(b, uiLang());
    const r = row(displayLabel, admin.available ? summary : `${isDefault ? `${L('common.serverDefault')} · ` : ''}${summary}`,
      active, () => usePersona({ kind: 'builtin', id: b.id }), admin.rowActions(b), admin.available ? admin.badges(b) : null);
    r.dataset.id = b.id;
    list.push(r);
  }
  $('builtinList').replaceChildren(...list);
  const customs = personaState.custom.map((p) => {
    const mk = (cls, text, fn) => { const x = el('button', 'mini-btn ' + cls, text); x.type = 'button'; x.addEventListener('click', fn); return x; };
    return row(p.name, [p.call && `称呼「${p.call}」`, ({ short: '短', normal: '普通', long: '详细' })[p.length]].filter(Boolean).join(' · '),
      a.kind === 'custom' && a.id === p.id, () => usePersona({ kind: 'custom', id: p.id }), [
        mk('edit', '编辑', () => openPersonaForm(p.id)),
        mk('dup', '复制', () => duplicatePersona(p.id)),
        mk('del', '删除', () => deletePersona(p.id)),
      ], [el('span', 'badge local', '本机自定义')]);
  });
  if (!customs.length) customs.push(el('p', 'dlg-note', '还没有。点「新建」可以设定名字、性格和说话方式。'));
  $('customList').replaceChildren(...customs);
}

let editingId = null;
function openPersonaDialog() {
  admin.leaveEditor();
  renderPersonaList();
  admin.show('list');
  if (!$('personaDlg').open) { $('personaDlg').showModal(); admin.refresh({ probe: true }); }
}
// the list again (from the card view, the editor, the custom form); refreshes the server cards
function showPersonaList() { admin.leaveEditor(); renderPersonaList(); admin.show('list'); admin.refresh({ probe: true }); }
function openPersonaForm(id) {
  editingId = id || null;
  const p = id ? customPersona(id) : null;
  const f = $('personaForm');
  f.reset();
  field('name').value = p?.name || '';
  field('traits').value = p?.traits || '';
  field('style').value = p?.style || '';
  field('call').value = p?.call || '';
  field('length').value = p?.length || 'normal';
  $('personaFormTitle').textContent = p ? `编辑「${p.name}」` : '新人格';
  admin.show('form');
  updatePersonaPreview();
  field('name').focus();
}
// form controls by name ('length' / 'name' would hit HTMLFormControlsCollection's own properties)
function field(name) { return $('personaForm').elements.namedItem(name); }
function formPersona() {
  return { name: field('name').value.trim(), traits: field('traits').value, style: field('style').value,
           call: field('call').value.trim(), length: field('length').value };
}
function updatePersonaPreview() {
  const text = composePersona({ ...formPersona(), name: formPersona().name || '（名前）' });
  $('personaPreview').textContent = text;
  $('personaCount').textContent = ` · ${text.length} / ${PERSONA_MAX} 字`;
}
$('personaForm').addEventListener('input', updatePersonaPreview);
$('personaForm').addEventListener('submit', (e) => {
  e.preventDefault();
  const data = formPersona();
  if (!data.name) { field('name').focus(); return; }
  let id = editingId;
  if (id) Object.assign(customPersona(id), data, { raw: false });
  else { id = 'c-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6); personaState.custom.push({ id, ...data }); }
  savePersonas();
  const use = e.submitter?.value === 'use';
  const isActive = personaState.active.kind === 'custom' && personaState.active.id === id;
  if (use || isActive) usePersona({ kind: 'custom', id });   // editing the active one re-sends it
  else toast(`已保存「${data.name}」`);
  openPersonaDialog();
});
function duplicatePersona(id) {
  const p = customPersona(id);
  if (!p) return;
  const copy = { ...p, id: 'c-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6), name: `${p.name}（副本）`.slice(0, 40) };
  personaState.custom.splice(personaState.custom.indexOf(p) + 1, 0, copy);
  savePersonas(); renderPersonaList();
}
function deletePersona(id) {
  const p = customPersona(id);
  if (!p || !confirm(`要删除「${p.name}」吗？`)) return;
  personaState.custom = personaState.custom.filter((x) => x.id !== id);
  if (personaState.active.kind === 'custom' && personaState.active.id === id) usePersona({ kind: 'default' });
  savePersonas(); renderPersonaList();
}
$('personaNew').addEventListener('click', () => openPersonaForm(null));
$('personaCancel').addEventListener('click', openPersonaDialog);
function closePersonaDialog() { if (admin.canLeave()) { admin.leaveEditor(); $('personaDlg').close(); } }
$('personaClose').addEventListener('click', closePersonaDialog);
// Esc: the unsaved-changes guard of the card editor
$('personaDlg').addEventListener('cancel', (e) => { if (!admin.canLeave()) e.preventDefault(); else admin.leaveEditor(); });
$('personaChip').addEventListener('click', openPersonaDialog);
$('setPersonaEdit').addEventListener('click', () => { $('settings').hidden = true; $('settingsBtn').setAttribute('aria-expanded', 'false'); openPersonaDialog(); });
$('personaDlg').addEventListener('click', (e) => { if (e.target === $('personaDlg')) closePersonaDialog(); });   // backdrop

// ---------------------------------------------------------------- owner admin: persona cards + memory (desk-admin-api)
const api = makeApi(serverHttpBase);
// A fresh listing of the server cards (GET /api/personas, PUT /api/personas/default): source badges, the owner's
// default. A card that disappeared while selected falls back to the default; while a session is open on "the
// default", a new owner default only applies to the next session, so the page keeps naming the card in use.
function setCatalog(snap) {
  if (!snap || !Array.isArray(snap.items)) return;
  const prevDefault = personaState.builtin?.default;
  personaState.builtin = { ...snap, items: snap.items.filter((b) => b && typeof b.id === 'string') };
  const a = personaState.active;
  if (personaState.live && a.kind === 'default' && prevDefault && snap.default !== prevDefault && builtinItems().some((b) => b.id === prevDefault)) {
    personaState.active = { kind: 'builtin', id: prevDefault };
  }
  if (personaState.active.kind === 'builtin' && !builtinItems().some((b) => b.id === personaState.active.id)) {
    personaState.active = { kind: 'default' };
    personaState.serverLabel = null;
  }
  engine?.setSessionFields(personaFields());
  renderPersonaChip();
  renderPersonaList();
  admin.rerenderCard();
}
const admin = createPersonaAdmin({
  $, el, api, toast, dialog: $('personaDlg'), setCatalog, getCatalog: () => personaState.builtin,
  isActive: isActivePersona, use: (id) => usePersona({ kind: 'builtin', id }), renderList: renderPersonaList, showList: showPersonaList,
  // no WebSocket event follows a save: an open session on that card already uses it (desk-admin-api §4.1), so the
  // chip takes the saved card's name now (the next session.updated confirms it)
  onSaved: (id, d) => {
    if (personaState.live && isActivePersona(id) && personaState.active.kind !== 'custom' && d?.label) { personaState.serverLabel = d.label; renderPersonaChip(); }
  },
});
const memoryUi = createMemoryUi({ $, el, api, toast, getUserId: () => userId, setUserId, sessionOpen: () => started,
                                  memId });

function updateVoiceChip(label) {
  if (!label) return;
  rawVoiceLabel = label;
  const shown = localizeVoiceName(label, uiLang());
  $('voiceChip').hidden = false;
  $('voiceText').textContent = shown;
  const setLabel = $('setVoiceName');
  if (setLabel) setLabel.textContent = shown;
  if (pageInfo && typeof pageInfo === 'object') pageInfo.voice_name = shown;
}

const voiceAdmin = createVoiceAdmin({
  $, el, api, serverHttpBase, toast, dialog: $('voiceDlg'),
  getUiLang: uiLang,
  onVoicesUpdated: (snap) => {
    updateVoiceChip(snap.display_name || snap.default_voice_name || 'Default Voice');
  },
});
function preferredVoiceLang() {
  const rl = settings.replyLanguage;
  if (rl === 'ja' || rl === 'zh' || rl === 'en') return rl;
  const ul = uiLang();
  return (ul === 'ja' || ul === 'zh' || ul === 'en') ? ul : 'en';
}
$('voiceChip')?.addEventListener('click', () => voiceAdmin.open(preferredVoiceLang()));
$('setVoiceEdit')?.addEventListener('click', () => {
  $('settings').hidden = true;
  $('settingsBtn').setAttribute('aria-expanded', 'false');
  voiceAdmin.open(preferredVoiceLang());
});

liveRoom = createLiveRoom({
  $, el,
  getCharacter: () => character,
  getEngine: () => engine,
  isStarted: () => started,
  toggleStart: () => (started ? stop() : start()),
  toggleMute: () => setMuted(!micMuted),
  cancelResponse: () => engine?.cancelResponse(),
  openVoiceDialog: () => voiceAdmin.open(preferredVoiceLang()),
  setEmotionUi: setEmotion,
  toast,
  copyText,
  defaultNormalFocus: KUJIRA_BUST.focus,
  getUiLang: uiLang,
});
liveRoom.onConnectionState({ started, uiState, micMuted });

// ---------------------------------------------------------------- session registries / updates / errors
function onSessionInfo(eng, { brains, personas, translate, voices }) {
  applyBrainRegistry(brains, true);
  onTranslateInfo(eng, translate);
  if (voices?.display_name) updateVoiceChip(voices.display_name);
  const cards = personas && Array.isArray(personas.items) ? personas : null;
  personaState.builtin = cards || (personaState.live ? null : personaState.builtin);
  personaState.live = !!cards;
  personaState.serverLabel = null;
  // the remembered built-in card may be gone on this server: fall back to its default
  if (personaState.active.kind === 'builtin' && cards && !cards.items.some((b) => b.id === personaState.active.id)) personaState.active = { kind: 'default' };
  // fields of the first session.update (sent right after this listener returns)
  // the server's defaults are not named: only a choice that differs from them is sent
  const reg = brainUi.registry;
  eng.setSessionFields({ brain: reg && brainUi.selected && brainUi.selected !== reg.default ? brainUi.selected : '', ...personaFields(true) });
  brainUi.pending = null;
  brainUi.initial = true;   // the first session.updated just confirms the remembered choice: no toast
  renderPersonaChip();
  renderPersonaList();
}
function onSessionUpdated(ev) {
  const b = ev?.brain;
  if (b && typeof b === 'object' && b.id) {
    const was = brainUi.current;
    brainUi.current = b.id;
    const item = brainItem(b.id);
    if (item && b.status === 'ok') item.available = true;
    const name = b.label || item?.label || b.id;
    if (b.status === 'unavailable') {
      // a failed switch: the session stays on b.id (still in use); `requested` is the brain that could not be reached
      const req = typeof b.requested === 'string' ? b.requested : null;
      const reqItem = brainItem(req);
      if (reqItem) reqItem.available = false;
      else if (!req && item) item.available = false;
      toast(`${reqItem?.label || req || name}  现在不可用 · 继续使用 ${name}`, 'warn', 6000);
      brainUi.selected = b.id;
      if (item) brainUi.byArch[item.arch] = b.id;
      engine?.setSessionFields({ brain: b.id });
    } else if (brainUi.pending === b.id) toast(`已切换到 ${name} · 下一句回复起生效`, 'ok');
    else if (!brainUi.initial && was && was !== b.id) toast(`服务器把模型换成了 ${name}`, 'warn');
    brainUi.initial = false;
    if (brainUi.pending === b.id || b.status === 'unavailable') brainUi.pending = null;
    renderSwitchBar();
  }
  const p = ev?.persona;
  if (p && typeof p === 'object') {
    const label = p.label || (p.id === 'custom' ? customPersona(personaState.active.id)?.name : p.id);
    personaState.serverLabel = label || null;
    if (personaState.pending) toast(`${L('stage.chipPersona')}: ${assistantName()} · ${L('switch.nextReply')}`, 'ok');
    personaState.pending = false;
    renderPersonaChip();
  }
}
function onServerError(d) {
  if (d.code === 'unknown_brain') {
    toast(`服务器上没有这个模型（unknown_brain）${d.message ? '：' + d.message : ''}`, 'error', 6000);
    brainUi.pending = null;
    brainUi.selected = brainUi.current;
    if (brainUi.registry) { const cur = brainItem(brainUi.current); if (cur) brainUi.byArch[cur.arch] = cur.id; }
    engine?.setSessionFields({ brain: brainUi.current || '' });
    renderSwitchBar();
  } else if (d.code === 'unknown_persona') {
    toast(`服务器上没有这个人格（unknown_persona）${d.message ? '：' + d.message : ''}`, 'error', 6000);
    personaState.pending = false;
    personaState.active = { kind: 'default' };
    savePersonas();
    engine?.setSessionFields(personaFields());
    renderPersonaChip(); renderPersonaList();
  } else if (d.code) {
    toast(`服务器：${d.code}${d.message ? ' · ' + d.message : ''}`, 'error', 5000);
  }
}
function onSessionEnded() {
  brainUi.live = false; brainUi.pending = null;
  personaState.live = false; personaState.pending = false; personaState.serverLabel = null;
  renderSwitchBar(); renderPersonaChip();
  canvasPanel?.reset();          // the next session sends its own boards; nothing shown belongs to it
}
// Before a session: the switch bar and the built-in cards from the HTTP endpoints (older servers: 404 -> hidden).
async function fetchJson(path) {
  try {
    const r = await fetch(serverHttpBase() + path, { headers: { Accept: 'application/json' }, credentials: 'same-origin' });
    if (!r.ok || !(r.headers.get('content-type') || '').includes('json')) return null;
    return await r.json();
  } catch { return null; }
}
async function fetchRegistries() {
  const brains = await fetchJson('/api/brains');
  if (!brainUi.live) applyBrainRegistry(brains, false);
  const listed = await admin.refresh();   // GET /api/personas (with source badges on servers with the owner routes)
  const personas = brains?.personas;     // optional extension: the built-in cards before a session
  if (!listed && !personaState.live && personas && Array.isArray(personas.items)) { personaState.builtin = personas; renderPersonaList(); }
  renderPersonaChip();
  memoryUi.probe();
  voiceAdmin.refresh({ quiet: true });
}

// ---------------------------------------------------------------- mic mute (session stays open)
function setMuted(m) {
  const changed = micMuted !== !!m;
  micMuted = !!m;
  engine?.setMicMuted(micMuted);
  if (started && changed) recorder.note('client.mic', { muted: micMuted });
  $('muteBtn').setAttribute('aria-pressed', String(micMuted));
  $('muteText').textContent = micMuted ? L('controls.micMuted') : L('controls.micOn');
  $('mutedChip').hidden = !micMuted;
  liveRoom?.onConnectionState({ started, uiState, micMuted });
  pipSync();
}
$('muteBtn').addEventListener('click', () => setMuted(!micMuted));

// ---------------------------------------------------------------- 复制调试信息 (conversation panel header)
// One click: this page's sessions (every user turn and reply in the original text, turn-taking / tool / connection
// events), the current settings, the memory library of this browser and the server's version, as Markdown + JSON
// on the clipboard for an AI to debug with. Format: web/README.md and js/debug-export.js. Translations are left out.
const DEBUG_FETCH_MS = 3000;      // memory / server info: whatever has not answered by then is written as an error
const PERSONA_SOURCE_JA = { builtin: '内置', override: '网页改过的', user: '网页新建', local_custom: '本机自定义' };
let pageInfo = null;              // GET /info at load (voice, version)
let lastDebugText = null;         // test hook
let debugBusy = false;

async function fetchWithin(path, ms = DEBUG_FETCH_MS) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try {
    const r = await fetch(serverHttpBase() + path, { headers: { Accept: 'application/json' }, credentials: 'same-origin', signal: ctl.signal });
    let data = null;
    if ((r.headers.get('content-type') || '').includes('json')) { try { data = await r.json(); } catch { data = null; } }
    if (r.ok) return { ok: true, status: r.status, data, path };
    const err = data && typeof data.error === 'object' && data.error ? data.error : null;
    const code = r.status === 401 ? 'unauthorized' : (err?.code || (r.status === 404 ? 'not_found' : `http_${r.status}`));
    return { ok: false, status: r.status, data: null, code, message: err?.message || (typeof data?.error === 'string' ? data.error : '') || `服务器返回 ${r.status}` };
  } catch (e) {
    const timeout = e?.name === 'AbortError';
    return { ok: false, status: 0, data: null, code: timeout ? 'timeout' : 'network',
             message: timeout ? `${ms / 1000} 秒内没有回应` : `连不上服务器：${e?.message || e}` };
  } finally {
    clearTimeout(timer);
  }
}

// the built-in card in use (the server's default when nothing was picked); null for a custom persona
function debugPersonaId() {
  const a = personaState.active;
  if (a.kind === 'custom') return null;
  return a.kind === 'builtin' ? a.id : (personaState.builtin?.default || null);
}
function debugPersona(detail) {
  const a = personaState.active;
  if (a.kind === 'custom') {
    const p = customPersona(a.id);
    return { kind: 'custom', id: a.id, name: p?.name ?? null, version: null, source: 'local_custom', source_label: PERSONA_SOURCE_JA.local_custom,
             name_in_session: personaState.serverLabel,
             card: p ? { name: p.name, traits: p.traits || '', style: p.style || '', call: p.call || '', length: p.length || 'normal', raw: !!p.raw } : null,
             text: composePersona(p) };
  }
  const id = debugPersonaId();
  const item = builtinItems().find((b) => b.id === id) || null;
  const source = item?.source || detail?.source || null;
  return { kind: a.kind === 'builtin' ? 'builtin' : 'server_default', id, name: item?.label ?? personaLabel(),
           version: personaVersionFromYaml(detail?.yaml), source: source || 'unknown', source_label: PERSONA_SOURCE_JA[source] || '不明',
           name_in_session: personaState.serverLabel };
}
function debugBrain() {
  const b = brainItem(brainUi.selected) || brainItem(brainUi.current);
  const base = b ? { id: b.id, label: b.label ?? null, arch: b.arch ?? null, arch_label: archLabel(b.arch) || null, available: isAvailable(b), note: b.note || null }
    : { id: null };
  return { ...base, registry_default: brainUi.registry?.default ?? null, in_session: brainUi.live ? brainUi.current : null, has_registry: !!brainUi.registry };
}
function debugSettings(personaDetail) {
  return {
    brain: debugBrain(),
    persona: debugPersona(personaDetail),
    voice: pageInfo?.voice_name ?? null,
    reply_language: settings.replyLanguage, input_language: settings.inputLanguage,
    translate: { available: translateUi.available, enabled: translationOn() },   // the switch only, never the text
    mic_muted: micMuted,
    user_id: userId,
    audio: { aec: settings.aec, ns: settings.ns, agc: settings.agc, prebuffer_ms: settings.prebufferMs,
             prebuffer_user_set: prefs.isUserSet('prebufferMs') },
    connection: settings.serverUrl?.trim() ? 'custom' : (HOSTED ? 'loopback' : 'same-origin'),
  };
}
function debugServer(health, apiInfo, info) {
  const last = [...recorder.sessions].reverse().find((s) => s.instance_id) || null;
  const h = health?.ok ? health.data : null;
  const i = apiInfo?.ok ? apiInfo.data : (info?.ok ? info.data : null);
  const first = (...xs) => xs.find((x) => x != null) ?? null;
  return {
    version: first(h?.version, i?.version, pageInfo?.version),
    commit: first(h?.commit, i?.commit, pageInfo?.commit),
    updated_at: first(h?.updated_at, i?.updated_at, pageInfo?.updated_at),
    instance_id: first(h?.instance_id, i?.instance_id, last?.instance_id),
    protocol: first(i?.protocol, last?.protocol, pageInfo?.protocol),
    client_protocol: PROTOCOL,
    pipeline: first(i?.pipeline, pageInfo?.pipeline),
    voice_name: first(i?.voice_name, pageInfo?.voice_name),
    languages: first(i?.languages, pageInfo?.languages),
    features: first(Array.isArray(apiInfo?.data?.features) ? apiInfo.data.features : null, last?.features),
    sources: { health: health?.ok ? 'ok' : (health?.code || null), api_info: apiInfo?.ok ? 'ok' : (apiInfo?.code || null),
               info: info?.ok ? 'ok' : (info?.code || null) },
  };
}

async function copyDebugInfo() {
  if (debugBusy) return;
  debugBusy = true;
  const btn = $('copyDebugBtn');
  btn.setAttribute('aria-busy', 'true');
  try {
    const exportedAt = Date.now();
    const pid = debugPersonaId();
    const [mem, health, apiInfo, info, detail] = await Promise.all([
      userId ? fetchWithin(`/api/memory?user_id=${encodeURIComponent(userId)}`)
        : Promise.resolve({ ok: false, code: 'no_user_id', message: '这个浏览器没有记忆用的 user_id（本地存储被禁用）' }),
      fetchWithin('/health'), fetchWithin('/api/info'), fetchWithin('/info'),
      pid && admin.available ? fetchWithin(`/api/personas/${encodeURIComponent(pid)}`) : Promise.resolve(null),
    ]);
    const obj = buildExport(recorder, {
      exportedAt,
      client: { kind: 'web', user_agent: navigator.userAgent, page_path: location.pathname, desktop_mode: !!pipWin, hosted_build: HOSTED,
                timezone: (() => { try { return Intl.DateTimeFormat().resolvedOptions().timeZone || null; } catch { return null; } })() },
      server: debugServer(health, apiInfo, info),
      settings: debugSettings(detail?.ok ? detail.data : null),
      memory: normalizeMemory(mem, userId),
    });
    const out = renderDebugText(obj);
    lastDebugText = out.text;
    if (await copyText(out.text)) {
      toast(`已复制调试信息（${out.turns} 轮）${out.truncated ? ' · 太长，省略了最早的一部分事件' : ''}`, 'ok');
      btn.dataset.state = 'ok';
      setTimeout(() => { delete btn.dataset.state; }, 1600);
    } else {
      openDebugCopyDialog(out.text);
    }
  } catch (e) {
    console.error('debug export failed', e);
    toast(`没能生成调试信息：${e?.message || e}`, 'error', 6000);
  } finally {
    debugBusy = false;
    btn.removeAttribute('aria-busy');
  }
}
// The clipboard refused (plain http, permission denied): the same text in a read-only box to select by hand.
function openDebugCopyDialog(text) {
  const dlg = $('debugCopyDlg');
  const ta = $('debugCopyText');
  ta.value = text;
  if (!dlg.open) dlg.showModal();
  ta.focus();
  ta.select();
  ta.scrollTop = 0;   // select() scrolls to the end; show the title first
}
$('copyDebugBtn').addEventListener('click', copyDebugInfo);
$('debugCopySelect').addEventListener('click', () => { $('debugCopyText').focus(); $('debugCopyText').select(); });
$('debugCopyRetry').addEventListener('click', async () => {
  const text = $('debugCopyText').value;
  if (await copyText(text)) { $('debugCopyDlg').close(); toast('已复制调试信息', 'ok'); } else toast('还是复制不了，请手动全选复制', 'warn');
});
$('debugCopyClose').addEventListener('click', () => $('debugCopyDlg').close());
$('debugCopyDlg').addEventListener('click', (e) => { if (e.target === $('debugCopyDlg')) $('debugCopyDlg').close(); });   // backdrop

// ---------------------------------------------------------------- last line (desk window)
const lastLine = { who: null, text: '' };
function setLastLine(who, text, append) {
  if (append && lastLine.who === who && lastLine.who === 'assistant' && lastLine.rid === currentSpeaking()) lastLine.text = text;
  else { lastLine.who = who; lastLine.text = text; }
  lastLine.rid = who === 'assistant' ? currentSpeaking() : null;
  pipSync();
  // the canvas layout without the character shows her words under the page
  canvasPanel?.caption(lastLine.who === 'assistant' ? lastLine.text : '');
}
function currentSpeaking() { return engine?.currentResponse?.id || null; }

// ---------------------------------------------------------------- desk mode: Document Picture-in-Picture
// The canvas itself moves into an always-on-top window (same WebGL context), and the character's clock follows
// it, so she keeps animating while this tab is in the background. The engine has no visibility handling: the
// socket, the mic worklet and playback keep running in a hidden tab. Closing the window brings the canvas back.
const PIP_SUPPORTED = 'documentPictureInPicture' in window && window.top === window;
let pipWin = null;
let pipEls = null;
const canvasEl = $('character');   // lives in the desk window's document while it is open
$('pipBtn').hidden = !PIP_SUPPORTED;
async function openPip() {
  if (pipWin) { pipWin.focus?.(); return; }
  let w;
  try {
    w = await window.documentPictureInPicture.requestWindow({ width: 340, height: 440 });
  } catch (e) {
    toast(`无法打开悬浮窗：${e?.message || e}`, 'error');
    return;
  }
  pipWin = w;
  const d = w.document;
  d.title = `${character?.model?.name || pageInfo?.character?.name || 'Kujira'} · Alicization`;
  // Copy the page's CSS rules into the PiP document (a <link> to main.css did not apply there in headless
  // Chromium against the real server); cross-origin sheets (Google Fonts) cannot be read, so those stay links.
  for (const sheet of document.styleSheets) {
    try {
      const st = d.createElement('style');
      st.textContent = Array.from(sheet.cssRules, (r) => r.cssText).join('\n');
      d.head.append(st);
    } catch {
      if (sheet.href) { const n = d.createElement('link'); n.rel = 'stylesheet'; n.href = sheet.href; d.head.append(n); }
    }
  }
  // The web fonts the page already loaded (Zen Kaku Gothic New / Zen Maru Gothic): without a system CJK font the
  // PiP window would otherwise show tofu until (or if) the Google Fonts link loads there.
  for (const f of document.fonts) { try { d.fonts.add(f); } catch { /* not shareable here */ } }
  d.documentElement.lang = 'ja';
  d.body.className = 'pip-body';
  const root = d.createElement('div'); root.className = 'pip';
  const stage = d.createElement('div'); stage.className = 'pip-stage';
  const disc = d.createElement('div'); disc.className = 'stage-disc';
  stage.append(disc, canvasEl);
  const bar = d.createElement('div'); bar.className = 'pip-bar';
  const chip = d.createElement('span'); chip.className = 'chip'; chip.innerHTML = '<span class="dot"></span><span class="t"></span>';
  const persona = d.createElement('span'); persona.className = 'pip-persona';
  const mute = d.createElement('button'); mute.type = 'button'; mute.className = 'ghost-btn mute-btn pip-mute';
  mute.addEventListener('click', () => setMuted(!micMuted));
  bar.append(chip, persona, mute);
  const line = d.createElement('p'); line.className = 'pip-line';
  const trans = d.createElement('p'); trans.className = 'pip-trans'; trans.lang = 'zh-CN'; trans.hidden = true;
  root.append(stage, bar, line, trans);
  d.body.append(root);
  pipEls = { chip, mute, line, persona, trans };
  $('stageAway').hidden = false;
  $('pipBtnText').textContent = L('stage.pipClose');
  character?.setClockWindow(w);
  w.addEventListener('resize', () => character?.resize());
  w.addEventListener('pagehide', () => closePip(true), { once: true });
  pipSync();
}
function closePip(fromWindow) {
  if (!pipWin) return;
  const w = pipWin;
  pipWin = null; pipEls = null;
  $('stage').insertBefore(canvasEl, $('stageFallback'));
  character?.setClockWindow(window);
  $('stageAway').hidden = true;
  $('pipBtnText').textContent = L('stage.pipOpen');
  if (!fromWindow) { try { w.close(); } catch { /* already closed */ } }
}
// Glyph subsets of the web fonts are not fetched on demand for the PiP document that shares the page's FontFace
// objects: load the glyphs the PiP text needs through both documents' FontFaceSets, then lay the text out again.
const glyphsAsked = new Set();
function ensureGlyphs(text) {
  const missing = [...new Set(text)].filter((ch) => !glyphsAsked.has(ch)).join('');
  if (!missing || !document.fonts?.load) return;
  for (const ch of missing) glyphsAsked.add(ch);
  const sets = [document.fonts, pipWin?.document?.fonts].filter(Boolean);
  const loads = sets.flatMap((fs) => ['400', '500', '700'].map((w) => fs.load(`${w} 13px "Zen Kaku Gothic New"`, missing).catch(() => [])));
  // re-setting the text makes the PiP document lay out again with the newly loaded subsets
  Promise.all(loads).then(() => pipSync());
}
function pipSync() {
  if (!pipEls) return;
  pipEls.chip.dataset.state = uiState;
  pipEls.chip.querySelector('.t').textContent = L(`stage.state.${uiState}`);
  pipEls.mute.textContent = micMuted ? L('controls.micMuted') : L('controls.micOn');
  pipEls.mute.setAttribute('aria-pressed', String(micMuted));
  pipEls.persona.textContent = $('personaText').textContent;
  pipEls.line.textContent = lastLine.text ? `${lastLine.who === 'user' ? `${L('chat.you')}: ` : ''}${lastLine.text}` : L('pip.prompt');
  pipEls.line.dataset.who = lastLine.who || '';
  // the reply's Chinese translation under its subtitle (when it has one and translations are shown)
  const tr = lastLine.who === 'assistant' && translationOn() ? responses.get(lastLine.rid)?.translation : null;
  pipEls.trans.hidden = !(tr && tr.status === 'ok' && tr.text);
  pipEls.trans.textContent = pipEls.trans.hidden ? '' : tr.text;
  ensureGlyphs(pipEls.chip.textContent + pipEls.mute.textContent + pipEls.persona.textContent + pipEls.line.textContent + pipEls.trans.textContent);
}
$('pipBtn').addEventListener('click', () => (pipWin ? closePip(false) : openPip()));
$('pipReturn').addEventListener('click', () => closePip(false));

function setUiLanguage(lang, { syncReply = true, persist = true } = {}) {
  const next = normalizeUiLang(lang);
  activeUiLang = next;
  if (persist) prefs.set('uiLang', next);
  applyDomTranslations(next, document);
  canvasPanel?.relabel();
  const subEl = document.querySelector('.top .brand-sub');
  if (subEl) subEl.dataset.base = L('brand.sub');
  if (pageInfo) showVersion(pageInfo);
  $('setServer').placeholder = HOSTED ? LOOPBACK_SERVER : L('settings.serverPlaceholder');
  $('mainBtn').setAttribute('aria-label', started ? L('controls.end') : L('controls.start'));
  $('mainLabel').textContent = started ? L('controls.end') : L('controls.start');
  $('muteText').textContent = micMuted ? L('controls.micMuted') : L('controls.micOn');
  $('pipBtnText').textContent = pipWin ? L('stage.pipClose') : L('stage.pipOpen');
  if (connMeta.key) $('connText').textContent = `${L(connMeta.key)}${connMeta.suffix || ''}`;
  setChip(uiState);
  renderMemoryChip();
  renderPersonaChip();
  renderPersonaList();
  if (!$('voiceChip').hidden && rawVoiceLabel) updateVoiceChip(rawVoiceLabel);
  renderSwitchBar();
  updateMeta();
  if (!$('emotionChip').hidden) {
    const emoKey = currentEmotion ? `stage.emotion.${currentEmotion}` : 'stage.emotion.neutral';
    $('emotionText').textContent = `${L('stage.emotionPrefix')} · ${L(emoKey)}`;
  }
  liveRoom?.refreshI18n?.();
  voiceAdmin?.refreshI18n?.();
  pipSync();
  if (syncReply) setReplyLanguage(next);
}

for (const btn of document.querySelectorAll('#uiLangSeg button[data-ui-lang]')) {
  btn.addEventListener('click', () => setUiLanguage(btn.dataset.uiLang, { syncReply: true, persist: true }));
}

setUiLanguage(uiLang(), { syncReply: false, persist: false });

// ---------------------------------------------------------------- level meter (driven by the character's mouth value)
const meter = $('meter');
const BARS = 19;
for (let i = 0; i < BARS; i++) meter.append(document.createElement('span'));
const bars = [...meter.children];
function meterTick(t) {
  const level = character?.mouth ?? 0;
  for (let i = 0; i < BARS; i++) {
    const wobble = 0.5 + 0.5 * Math.abs(Math.sin(t / 180 + i * 0.9));
    bars[i].style.height = `${Math.round(4 + 16 * level * wobble)}px`;
  }
  liveRoom?.onMouth(level, t);
  requestAnimationFrame(meterTick);
}
requestAnimationFrame(meterTick);

// ---------------------------------------------------------------- server info + boot
// Release label (GET /info .version, e.g. "V16"; .commit the short commit id; .updated_at when this release went live,
// ISO UTC): "… · V20 · 11月19日 03:05 更新" in the header subtitle (browser zone), commit + full time in the hover title.
// Nothing usable (older server, request failed) -> the subtitle stays as index.html has it.
function showVersion(info) {
  const sub = document.querySelector('.top .brand-sub');
  if (!sub) return;
  const base = sub.dataset.base ?? sub.textContent;
  const hv = headerVersion(info, base);
  if (!hv) return;
  sub.dataset.base = base;
  sub.textContent = hv.parts[0] === base ? base : '';
  for (const piece of hv.parts.slice(hv.parts[0] === base ? 1 : 0)) {
    if (sub.textContent) sub.append(' · ');
    const span = document.createElement('span');
    span.className = 'nowrap';
    span.textContent = localizeVersionPiece(piece, uiLang());
    sub.append(span);
  }
  sub.title = hv.title;
}
fetch(serverHttpBase() + '/info').then((r) => (r.ok ? r.json() : null)).then((info) => {
  pageInfo = info && typeof info === 'object' ? info : null;
  if (info?.voice_name) updateVoiceChip(info.voice_name);
  showVersion(info);
}).catch(() => {});
loadCharacter();
fetchRegistries();

if (TEST_MODE) {
  const mouthSamples = [];
  setInterval(() => { if (character) mouthSamples.push({ t: performance.now(), mouth: character.mouth }); }, 50);
  window.__alicizationTest = {
    getStats: () => engine?.stats ?? {},
    getLog: () => engine?.log ?? [],
    getMouthSamples: () => mouthSamples,
    getCharacter: () => ({ loaded: !!character, error: $('stageFallback').hidden ? null : $('stageFallback').textContent }),
    getState: () => ({ ui: uiState, started, turns: turnCount, conn: $('connText').textContent, emotion: $('emotionText').textContent,
                       translate: { ...translateUi, on: translationOn(), saved: settings.showTranslation },
                       brain: { ...brainUi, registry: brainUi.registry }, persona: personaState.active, personaLabel: $('personaText').textContent,
                       micMuted, pip: !!pipWin, pipSupported: PIP_SUPPORTED, userId, memoryMode: memId.mode,
                       memoryHistory: memId.history(), memoryLast: memId.lastId(),
                       admin: { available: admin.available, writable: admin.writable, view: admin.st.view },
                       memory: { available: memoryUi.available, viewing: memoryUi.st.viewing },
                       voices: { available: voiceAdmin.available, writable: voiceAdmin.writable },
                       viewMode: liveRoom.mode, liveRoom: liveRoom.getState() }),
    getEngine: () => engine,
    getCharacterObject: () => character,
    toasts: () => toastLog.slice(),
    debugText: () => lastDebugText,
    debugSessions: () => recorder.sessions.length,
    getCanvas: () => canvasPanel,
  };
}

window.__alicizationReady = true;
