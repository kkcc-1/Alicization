// live-room.js - Dual mode switcher (Normal Mode <-> Live Room Mode) built on @livliv-dev/player (Apache-2.0).
//
// Protocols used:
//   1. Same-origin WebSocket /ws (`alicization.v0`) + optional `live.danmaku` control frame for live viewer text turns
//   2. Browser-native BroadcastChannel ('alicization-live-room') for multi-window / OBS Browser Source sync
//   3. URL query parameters (?mode=live&bg=transparent|green|blue|studio|daylight&hud=clean&framing=closeup|bust|full)

import { t as tr, DEFAULT_UI_LANG } from './i18n.js';

export const LIVE_STORAGE_KEY = 'alicization.liveRoom.v1';
export const LIVE_CHANNEL_NAME = 'alicization-live-room';
export const LIVE_BACKGROUNDS = Object.freeze(['studio', 'daylight', 'transparent', 'green', 'blue']);
export const LIVE_FRAMING_NAMES = Object.freeze(['closeup', 'bust', 'full']);
export const LIVE_FRAMINGS = Object.freeze({
  closeup: Object.freeze({ fit: 'frame', focus: Object.freeze({ x: 0, y: 0.08, zoom: 1.52, head: true }), zoom: 1.0 }),
  bust: Object.freeze({ fit: 'frame', focus: 'bust', zoom: 1.08 }),
  full: Object.freeze({ fit: 'whole', focus: 'full', zoom: 1.0 }),
});
export const LIVE_EXPRESSIONS = Object.freeze([
  { id: null, label: '平静' },
  { id: 'joy', label: '微笑' },
  { id: 'surprise', label: '惊讶' },
  { id: 'anger', label: '生气' },
  { id: 'sadness', label: '难过' },
]);
export const LIVE_ACTIONS = Object.freeze([
  { id: 'nod', label: '点头' },
  { id: 'shake', label: '摇头' },
  { id: 'tilt', label: '歪头' },
  { id: 'hop', label: '轻跳' },
  { id: 'shy', label: '害羞' },
]);

const CTRL_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g;
const BIDI_ZW_RE = /[\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]/g;
const MAX_DANMAKU_CHARS = 300;
const MAX_AUTHOR_CHARS = 32;
const DANMAKU_LANES = 5;

function parseBoolParam(raw) {
  if (raw == null) return null;
  const s = String(raw).trim().toLowerCase();
  if (s === '1' || s === 'true' || s === 'on' || s === 'yes') return true;
  if (s === '0' || s === 'false' || s === 'off' || s === 'no') return false;
  return null;
}

/** Parse URL search params for Live Room / OBS Browser Source launch. Pure function (no DOM). */
export function parseLiveQuery(search = '') {
  const q = new URLSearchParams(String(search || ''));
  const out = {};
  const mode = (q.get('mode') || '').trim().toLowerCase();
  if (mode === 'live' || mode === 'normal') out.mode = mode;
  const bg = (q.get('bg') || '').trim().toLowerCase();
  if (LIVE_BACKGROUNDS.includes(bg)) out.bg = bg;
  const framing = (q.get('framing') || '').trim().toLowerCase();
  if (LIVE_FRAMING_NAMES.includes(framing)) out.framing = framing;
  const hud = (q.get('hud') || '').trim().toLowerCase();
  if (hud === 'clean') out.cleanHud = true;
  else if (hud === 'full') out.cleanHud = false;
  const sub = parseBoolParam(q.get('sub'));
  if (sub !== null) out.showSubtitles = sub;
  const danmaku = parseBoolParam(q.get('danmaku'));
  if (danmaku !== null) out.showDanmaku = danmaku;
  const follow = parseBoolParam(q.get('follow'));
  if (follow !== null) out.followPointer = follow;
  return out;
}

/** Build a clean OBS Browser Source URL carrying only safe stage/character parameters. Pure function. */
export function buildObsUrl(baseHref, state = {}) {
  const u = new URL(String(baseHref || 'http://127.0.0.1/'));
  const charParam = u.searchParams.get('character');
  u.search = '';
  u.hash = '';
  u.searchParams.set('mode', 'live');
  const bg = LIVE_BACKGROUNDS.includes(state.bg) ? state.bg : 'transparent';
  u.searchParams.set('bg', bg === 'studio' || bg === 'daylight' ? 'transparent' : bg);
  u.searchParams.set('hud', 'clean');
  const framing = LIVE_FRAMING_NAMES.includes(state.framing) ? state.framing : 'bust';
  u.searchParams.set('framing', framing);
  u.searchParams.set('sub', state.showSubtitles === false ? '0' : '1');
  u.searchParams.set('danmaku', state.showDanmaku === false ? '0' : '1');
  if (charParam && charParam.trim()) u.searchParams.set('character', charParam.trim());
  return u.toString();
}

export function sanitizeDanmakuInput(rawText, rawAuthor = '') {
  const text = String(rawText || '').replace(BIDI_ZW_RE, '').replace(CTRL_RE, ' ').replace(/\s+/g, ' ').trim();
  if (!text) return { ok: false, code: 'empty', message: '请输入弹幕或消息内容' };
  if (text.length > MAX_DANMAKU_CHARS) {
    return { ok: false, code: 'too_long', message: `弹幕不能超过 ${MAX_DANMAKU_CHARS} 字` };
  }
  const author = String(rawAuthor || '').replace(BIDI_ZW_RE, '').replace(CTRL_RE, '').replace(/\s+/g, ' ').trim().slice(0, MAX_AUTHOR_CHARS);
  return { ok: true, text, author };
}

export function clampStageOffset(offsetX, offsetY, zoom) {
  const clamp = (v, lo, hi, fb) => {
    const n = Number(v);
    return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fb;
  };
  return {
    offsetX: Math.round(clamp(offsetX, -480, 480, 0)),
    offsetY: Math.round(clamp(offsetY, -480, 480, 0)),
    zoom: Math.round(clamp(zoom, 0.55, 2.4, 1.0) * 100) / 100,
  };
}

function loadStoredPrefs() {
  try {
    const raw = localStorage.getItem(LIVE_STORAGE_KEY);
    if (!raw) return {};
    const o = JSON.parse(raw);
    return o && typeof o === 'object' && !Array.isArray(o) ? o : {};
  } catch {
    return {};
  }
}

export function createLiveRoom({
  $, el, getCharacter, getEngine, isStarted, toggleStart, toggleMute, cancelResponse,
  openVoiceDialog, setEmotionUi, toast, copyText, defaultNormalFocus, getUiLang,
}) {
  const senderId = 'tab-' + Math.random().toString(36).slice(2, 10);
  const stored = loadStoredPrefs();
  const query = parseLiveQuery(typeof location !== 'undefined' ? location.search : '');
  const lang = () => (typeof getUiLang === 'function' ? getUiLang() : DEFAULT_UI_LANG);
  const L = (k, v) => tr(lang(), k, v);
  const lastConn = { started: false, uiState: 'idle', micMuted: false };
  const defaultAuthors = new Set(['Viewer', '观众', '視聴者']);

  const st = {
    mode: query.mode || (stored.mode === 'live' ? 'live' : 'normal'),
    bg: query.bg || (LIVE_BACKGROUNDS.includes(stored.bg) ? stored.bg : 'studio'),
    framing: query.framing || (LIVE_FRAMING_NAMES.includes(stored.framing) ? stored.framing : 'bust'),
    ...clampStageOffset(stored.offsetX ?? 0, stored.offsetY ?? 0, stored.zoom ?? 1.0),
    followPointer: query.followPointer ?? (typeof stored.followPointer === 'boolean' ? stored.followPointer : true),
    showSubtitles: query.showSubtitles ?? (typeof stored.showSubtitles === 'boolean' ? stored.showSubtitles : true),
    showDanmaku: query.showDanmaku ?? (typeof stored.showDanmaku === 'boolean' ? stored.showDanmaku : true),
    cleanHud: Boolean(query.cleanHud),
    author: typeof stored.author === 'string' && !defaultAuthors.has(stored.author) ? stored.author.slice(0, MAX_AUTHOR_CHARS) : L('live.authorDefault'),
    danmakuLane: 0,
    subtitle: { speaker: '', text: '', translation: '', speaking: false },
  };

  let channel = null;
  if (typeof BroadcastChannel === 'function') {
    try {
      channel = new BroadcastChannel(LIVE_CHANNEL_NAME);
      channel.onmessage = (ev) => onChannelMessage(ev.data);
      window.addEventListener('pagehide', () => { try { channel?.close(); } catch { /* ignore */ } }, { once: true });
    } catch {
      channel = null;
    }
  }

  function postChannel(kind, payload) {
    if (!channel || st.mode !== 'live') return;
    try { channel.postMessage({ senderId, kind, payload }); } catch { /* ignore */ }
  }

  function savePrefs() {
    if (query.cleanHud) return; // OBS Browser Source window never clobbers operator defaults
    try {
      localStorage.setItem(LIVE_STORAGE_KEY, JSON.stringify({
        mode: st.mode,
        bg: st.bg,
        framing: st.framing,
        offsetX: st.offsetX,
        offsetY: st.offsetY,
        zoom: st.zoom,
        followPointer: st.followPointer,
        showSubtitles: st.showSubtitles,
        showDanmaku: st.showDanmaku,
        author: st.author,
      }));
    } catch { /* private mode */ }
  }

  function applyCharacterView() {
    const ch = getCharacter();
    if (!ch) return;
    if (st.mode === 'live') {
      const preset = LIVE_FRAMINGS[st.framing] || LIVE_FRAMINGS.bust;
      ch.setView({
        fit: preset.fit,
        focus: preset.focus,
        zoom: preset.zoom * st.zoom,
        offsetX: st.offsetX,
        offsetY: st.offsetY,
      });
      if (ch.player) ch.player.followPointer = st.followPointer ? 'page' : false;
    } else {
      ch.setView({
        fit: 'frame',
        focus: defaultNormalFocus || 'bust',
        zoom: 1,
        offsetX: 0,
        offsetY: 0,
      });
      if (ch.player) ch.player.followPointer = false;
    }
    requestAnimationFrame(() => ch.resize());
  }

  function applyDom() {
    document.body.dataset.viewMode = st.mode;
    document.body.dataset.liveBg = st.bg;
    document.body.dataset.liveHud = st.mode === 'live' && st.cleanHud ? 'clean' : 'full';

    const normalBtn = $('modeNormalBtn');
    const liveBtn = $('modeLiveBtn');
    if (normalBtn) normalBtn.setAttribute('aria-checked', String(st.mode === 'normal'));
    if (liveBtn) liveBtn.setAttribute('aria-checked', String(st.mode === 'live'));

    const bgWrap = $('liveBgBtns');
    if (bgWrap) {
      for (const b of bgWrap.querySelectorAll('button[data-bg]')) {
        b.setAttribute('aria-pressed', String(b.dataset.bg === st.bg));
      }
    }
    const frameWrap = $('liveFrameBtns');
    if (frameWrap) {
      for (const b of frameWrap.querySelectorAll('button[data-framing]')) {
        b.setAttribute('aria-pressed', String(b.dataset.framing === st.framing));
      }
    }
    const followBtn = $('liveFollowBtn');
    if (followBtn) followBtn.setAttribute('aria-pressed', String(st.followPointer));
    const subBtn = $('liveSubToggle');
    if (subBtn) subBtn.setAttribute('aria-pressed', String(st.showSubtitles));
    const dmBtn = $('liveDanmakuToggle');
    if (dmBtn) dmBtn.setAttribute('aria-pressed', String(st.showDanmaku));
    const hudBtn = $('liveHudToggle');
    if (hudBtn) hudBtn.setAttribute('aria-pressed', String(st.cleanHud));

    const dmLayer = $('liveDanmakuLayer');
    if (dmLayer) dmLayer.hidden = st.mode !== 'live' || !st.showDanmaku;

    renderSubtitle();
    applyCharacterView();
  }

  function renderSubtitle() {
    const box = $('liveSubtitleBox');
    if (!box) return;
    const hasText = Boolean(st.subtitle.text);
    box.hidden = st.mode !== 'live' || !st.showSubtitles || !hasText;
    box.classList.toggle('speaking', Boolean(st.subtitle.speaking));
    const spk = $('liveSubSpeaker');
    const txt = $('liveSubText');
    const tr = $('liveSubTrans');
    if (spk) spk.textContent = st.subtitle.speaker || 'ALICE';
    if (txt) txt.textContent = st.subtitle.text || '';
    if (tr) {
      tr.textContent = st.subtitle.translation || '';
      tr.hidden = !st.subtitle.translation;
    }
  }

  function spawnDanmaku(text, author = '', { broadcast = false } = {}) {
    if (broadcast) postChannel('danmaku', { text, author });
    if (st.mode !== 'live' || !st.showDanmaku) return;
    const layer = $('liveDanmakuLayer');
    if (!layer) return;
    const pill = el('div', 'live-dm-item');
    const lane = st.danmakuLane % DANMAKU_LANES;
    st.danmakuLane++;
    pill.style.top = `${14 + lane * 42}px`;
    if (author) {
      pill.append(el('span', 'dm-author', author), el('span', 'dm-sep', '：'));
    }
    pill.append(el('span', 'dm-text', text));
    const remove = () => { if (pill.parentNode) pill.remove(); };
    pill.addEventListener('animationend', remove, { once: true });
    setTimeout(remove, 11000);
    layer.append(pill);
    while (layer.children.length > 24) layer.firstElementChild.remove();
  }

  function broadcastStagePatch() {
    postChannel('stage', {
      bg: st.bg,
      framing: st.framing,
      offsetX: st.offsetX,
      offsetY: st.offsetY,
      zoom: st.zoom,
      followPointer: st.followPointer,
      showSubtitles: st.showSubtitles,
      showDanmaku: st.showDanmaku,
    });
  }

  let lastMouthSentAt = 0;
  let lastMouthSentVal = 0;
  let remoteMouthTimer = null;

  function onChannelMessage(msg) {
    if (!msg || typeof msg !== 'object' || msg.senderId === senderId || st.mode !== 'live') return;
    const { kind, payload } = msg;
    if (kind === 'stage' && payload && typeof payload === 'object') {
      if (LIVE_BACKGROUNDS.includes(payload.bg) && !query.bg) st.bg = payload.bg;
      if (LIVE_FRAMING_NAMES.includes(payload.framing)) st.framing = payload.framing;
      Object.assign(st, clampStageOffset(payload.offsetX, payload.offsetY, payload.zoom));
      if (typeof payload.followPointer === 'boolean') st.followPointer = payload.followPointer;
      if (typeof payload.showSubtitles === 'boolean') st.showSubtitles = payload.showSubtitles;
      if (typeof payload.showDanmaku === 'boolean') st.showDanmaku = payload.showDanmaku;
      applyDom();
    } else if (kind === 'subtitle' && payload && typeof payload === 'object') {
      st.subtitle = {
        speaker: typeof payload.speaker === 'string' ? payload.speaker : '',
        text: typeof payload.text === 'string' ? payload.text : '',
        translation: typeof payload.translation === 'string' ? payload.translation : '',
        speaking: Boolean(payload.speaking),
      };
      renderSubtitle();
    } else if (kind === 'emotion' && payload && typeof payload === 'object') {
      setEmotionUi(payload.emotion || null, 0, { broadcast: false });
    } else if (kind === 'action' && payload && typeof payload.id === 'string') {
      triggerAction(payload.id, { broadcast: false });
    } else if (kind === 'danmaku' && payload && typeof payload.text === 'string') {
      spawnDanmaku(payload.text, payload.author || '', { broadcast: false });
    } else if (kind === 'mouth' && payload && typeof payload.level === 'number' && !isStarted()) {
      // Allow a headless OBS Browser Source tab (without its own audio session) to lip-sync with the controller tab.
      const ch = getCharacter();
      if (ch && typeof ch.setMouth === 'function') {
        const v = Math.min(1, Math.max(0, Number(payload.level) || 0));
        ch.setMouth(v > 0.005 ? v : null);
        clearTimeout(remoteMouthTimer);
        if (v > 0.005) {
          remoteMouthTimer = setTimeout(() => {
            if (!isStarted()) getCharacter()?.setMouth(null);
          }, 300);
        }
      }
    }
  }

  function onMouth(level, nowMs = performance.now()) {
    if (st.mode !== 'live' || !isStarted() || !channel) return;
    const v = Math.min(1, Math.max(0, Number(level) || 0));
    if (v <= 0.005 && lastMouthSentVal <= 0.005) return;
    if (nowMs - lastMouthSentAt < 50 && !(v <= 0.005 && lastMouthSentVal > 0.005)) return;
    lastMouthSentAt = nowMs;
    lastMouthSentVal = v;
    postChannel('mouth', { level: Math.round(v * 1000) / 1000 });
  }

  function triggerAction(actionId, { broadcast = true } = {}) {
    const ch = getCharacter();
    if (!ch?.player || typeof ch.player.act !== 'function') return;
    try {
      ch.player.act(actionId, 0.9);
      if (broadcast) postChannel('action', { id: actionId });
    } catch { /* ignore unsupported action */ }
  }

  function setMode(mode) {
    if (mode !== 'normal' && mode !== 'live') return;
    if (st.mode === mode) return;
    st.mode = mode;
    if (mode === 'normal') st.cleanHud = false;
    savePrefs();
    applyDom();
  }

  function onSubtitle({ speaker, text, translation = '', speaking = false } = {}) {
    st.subtitle = {
      speaker: speaker || 'ALICE',
      text: text || '',
      translation: translation || '',
      speaking: Boolean(speaking),
    };
    renderSubtitle();
    postChannel('subtitle', st.subtitle);
  }

  function onEmotion(emotion, { broadcast = true } = {}) {
    const wrap = $('liveExprBtns');
    if (wrap) {
      for (const b of wrap.querySelectorAll('button[data-emotion]')) {
        const key = b.dataset.emotion || '';
        b.setAttribute('aria-pressed', String((emotion || '') === key));
      }
    }
    if (broadcast) postChannel('emotion', { emotion: emotion || null });
  }

  function onConnectionState({ started, uiState, micMuted }) {
    lastConn.started = Boolean(started);
    lastConn.uiState = uiState || 'idle';
    lastConn.micMuted = Boolean(micMuted);
    const badge = $('liveBadge');
    if (badge) {
      badge.dataset.live = started ? '1' : '0';
      const label = $('liveBadgeText');
      if (label) label.textContent = started ? 'LIVE' : 'STANDBY';
    }
    const startBtn = $('liveStartBtn');
    if (startBtn) {
      startBtn.dataset.active = started ? '1' : '0';
      startBtn.textContent = started ? L('live.endChat') : L('live.startChat');
    }
    const muteBtn = $('liveMuteBtn');
    if (muteBtn) {
      muteBtn.disabled = !started;
      muteBtn.setAttribute('aria-pressed', String(Boolean(micMuted)));
      muteBtn.textContent = micMuted ? L('controls.micMuted') : L('controls.micOn');
    }
    const cancelBtn = $('liveCancelBtn');
    if (cancelBtn) cancelBtn.disabled = !started;
  }

  function onDanmakuAck(detail) {
    if (!detail) return;
    if (detail.accepted) return;
    if (detail.reason === 'busy') {
      toast('她正在听你说话或回复中，这条弹幕已展示在画面上（未插话打断）', 'info', 3000);
    } else if (detail.reason === 'rate_limited') {
      toast('弹幕回复触发太快了，请间隔 1 秒再发', 'warn', 2600);
    } else if (detail.reason === 'unavailable') {
      toast('当前会话模式不支持弹幕语音回复', 'warn', 3000);
    }
  }

  // Bind mode switcher
  $('modeNormalBtn')?.addEventListener('click', () => setMode('normal'));
  $('modeLiveBtn')?.addEventListener('click', () => setMode('live'));

  // Bind toolbar controls
  $('liveBgBtns')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-bg]');
    if (!btn || !LIVE_BACKGROUNDS.includes(btn.dataset.bg)) return;
    st.bg = btn.dataset.bg;
    savePrefs();
    applyDom();
    broadcastStagePatch();
  });

  $('liveFrameBtns')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-framing]');
    if (!btn || !LIVE_FRAMING_NAMES.includes(btn.dataset.framing)) return;
    st.framing = btn.dataset.framing;
    st.offsetX = 0;
    st.offsetY = 0;
    st.zoom = 1.0;
    savePrefs();
    applyDom();
    broadcastStagePatch();
  });

  $('liveResetCamBtn')?.addEventListener('click', () => {
    st.offsetX = 0;
    st.offsetY = 0;
    st.zoom = 1.0;
    savePrefs();
    applyDom();
    broadcastStagePatch();
  });

  $('liveFollowBtn')?.addEventListener('click', () => {
    st.followPointer = !st.followPointer;
    savePrefs();
    applyDom();
    broadcastStagePatch();
  });

  $('liveExprBtns')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-emotion]');
    if (!btn) return;
    const emo = btn.dataset.emotion || null;
    setEmotionUi(emo, 0);
  });

  $('liveActBtns')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;
    triggerAction(btn.dataset.action, { broadcast: true });
  });

  $('liveSubToggle')?.addEventListener('click', () => {
    st.showSubtitles = !st.showSubtitles;
    savePrefs();
    applyDom();
    broadcastStagePatch();
  });

  $('liveDanmakuToggle')?.addEventListener('click', () => {
    st.showDanmaku = !st.showDanmaku;
    savePrefs();
    applyDom();
    broadcastStagePatch();
  });

  function toggleCleanHud() {
    if (st.mode !== 'live') return;
    st.cleanHud = !st.cleanHud;
    applyDom();
    if (st.cleanHud) toast('已进入纯净画面模式（按 H 键或点击右上角按钮恢复工具栏）', 'info', 3000);
  }
  $('liveHudToggle')?.addEventListener('click', toggleCleanHud);
  $('liveHudRestoreBtn')?.addEventListener('click', () => { st.cleanHud = false; applyDom(); });

  $('liveObsCopyBtn')?.addEventListener('click', async () => {
    const url = buildObsUrl(location.href, st);
    if (await copyText(url)) {
      toast(L('live.obsCopied'), 'ok', 4200);
    } else {
      toast(`OBS URL: ${url}`, 'info', 6000);
    }
  });

  $('liveVoiceBtn')?.addEventListener('click', () => openVoiceDialog());
  $('liveStartBtn')?.addEventListener('click', () => toggleStart());
  $('liveMuteBtn')?.addEventListener('click', () => toggleMute());
  $('liveCancelBtn')?.addEventListener('click', () => cancelResponse());

  // Live composer (danmaku + text-to-voice trigger over /ws)
  const authorInp = $('liveAuthorInput');
  if (authorInp) authorInp.value = st.author;
  authorInp?.addEventListener('change', () => {
    st.author = authorInp.value.replace(CTRL_RE, '').trim().slice(0, MAX_AUTHOR_CHARS) || L('live.authorDefault');
    authorInp.value = st.author;
    savePrefs();
  });
  $('liveComposer')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const textInp = $('liveDanmakuInput');
    const replyChk = $('liveReplyCheck');
    const check = sanitizeDanmakuInput(textInp?.value, authorInp?.value);
    if (!check.ok) {
      toast(check.message, 'warn', 2400);
      return;
    }
    const wantReply = replyChk ? replyChk.checked : true;
    spawnDanmaku(check.text, check.author, { broadcast: true });
    const eng = getEngine();
    if (eng && isStarted()) {
      eng.sendDanmaku(check.text, { author: check.author, reply: wantReply });
    } else if (wantReply) {
      toast(L('live.danmakuQueued'), 'info', 3500);
    }
    if (textInp) { textInp.value = ''; textInp.focus(); }
  });

  // Interactive stage pan & wheel-zoom (Live Room mode only)
  const stageEl = $('stage');
  if (stageEl) {
    let dragging = false;
    let dragStart = null;
    stageEl.addEventListener('pointerdown', (e) => {
      if (st.mode !== 'live' || e.button !== 0) return;
      if (e.target.closest('button, input, textarea, select, a, .live-toolbar, .stage-tl, .stage-tr, .live-subtitle-box')) return;
      dragging = true;
      dragStart = { x: e.clientX, y: e.clientY, ox: st.offsetX, oy: st.offsetY };
      stageEl.classList.add('dragging');
      try { stageEl.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    });
    stageEl.addEventListener('pointermove', (e) => {
      if (!dragging || !dragStart) return;
      const next = clampStageOffset(dragStart.ox + (e.clientX - dragStart.x), dragStart.oy + (e.clientY - dragStart.y), st.zoom);
      st.offsetX = next.offsetX;
      st.offsetY = next.offsetY;
      applyCharacterView();
    });
    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      dragStart = null;
      stageEl.classList.remove('dragging');
      savePrefs();
      broadcastStagePatch();
    };
    stageEl.addEventListener('pointerup', endDrag);
    stageEl.addEventListener('pointercancel', endDrag);
    stageEl.addEventListener('dblclick', (e) => {
      if (st.mode !== 'live') return;
      if (e.target.closest('button, input, textarea, .live-toolbar, .stage-tl, .stage-tr')) return;
      st.offsetX = 0;
      st.offsetY = 0;
      st.zoom = 1.0;
      savePrefs();
      applyDom();
      broadcastStagePatch();
    });
    stageEl.addEventListener('wheel', (e) => {
      if (st.mode !== 'live') return;
      if (e.target.closest('.live-toolbar')) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.07 : 0.93;
      const next = clampStageOffset(st.offsetX, st.offsetY, st.zoom * factor);
      st.zoom = next.zoom;
      applyCharacterView();
      savePrefs();
      broadcastStagePatch();
    }, { passive: false });
  }

  // Hotkey H: toggle Clean OBS HUD in Live Room mode
  document.addEventListener('keydown', (e) => {
    if (st.mode !== 'live' || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key !== 'h' && e.key !== 'H') return;
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || document.activeElement?.isContentEditable) return;
    if (document.querySelector('dialog[open]')) return;
    e.preventDefault();
    toggleCleanHud();
  });

  function refreshI18n() {
    if (defaultAuthors.has(st.author)) {
      st.author = L('live.authorDefault');
      const inp = $('liveAuthorInput');
      if (inp && defaultAuthors.has(inp.value.trim())) inp.value = st.author;
    }
    onConnectionState(lastConn);
  }

  applyDom();

  return {
    get mode() { return st.mode; },
    getState: () => ({ ...st }),
    setMode,
    refreshI18n,
    onCharacterLoaded: () => applyCharacterView(),
    onSubtitle,
    onEmotion,
    onMouth,
    onConnectionState,
    onDanmakuAck,
    spawnDanmaku,
  };
}
