// Alicization — Live Canvas panel: the pages a background agent made, shown next to the character.
//
// Protocol (plain JSON on the conversation socket, see src/alicization/core/canvas_hooks.py):
//   server -> page   canvas.boards {boards: [{canvas_id, revision, status, title, pages: [{index, title, rev, ready}], ...}]}
//                    canvas.page   {canvas_id, page, rev, html} | {canvas_id, page, missing: true}
//                    canvas.view   {canvas_id, page, step?, reason, seq}
//                    canvas.draft  {canvas_id, id, page, seq, html}   (a page as far as it is written; see below)
//   page -> server   canvas.fetch  {canvas_id, page, rev}
//                    canvas.state  {canvas_id, page, rev, title, headings, selection, focus, mode, visible, view,
//                                   interacted, turned, seq}   (view: the `seq` of the newest canvas.view received
//                                                                in this session, 0 before the first)
//                    canvas.action {action, canvas_id, page?}
//
// A page is untrusted (an agent wrote it, possibly from text it found on the web). It is shown in
// <iframe sandbox="allow-scripts" srcdoc>: an opaque origin without cookies or storage, and the document the server
// sends starts with a policy that forbids every network fetch. Two things the frame's own policy cannot stop are
// handled here:
//   * a frame navigating itself (location, meta refresh, a link) would carry page content to another site. This
//     document forbids it with `frame-src 'none'` (srcdoc frames still load), added when the first page is shown;
//     the navigation is then never sent, but the frame's document is gone.
//   * so every shown frame is pinged; one that stops answering is rebuilt from the copy kept here, and a page that
//     keeps leaving is replaced by a notice.
// A draft is a page that is still being written, as far as it has come. The server sends it without scripts and
// with a policy that allows none; here it goes into <iframe sandbox=""> (nothing in it runs) over the place of a
// page that is not there yet, and is taken away when the page itself has loaded. A page that is already shown never
// gets one: it stays as it is until its new version is whole.
// Everything a frame reports (title, headings, selection, what was clicked) is data for display and for the server
// to quote; it is never trusted as a sign that the user did something. `interacted` (the user touched the panel)
// and `turned` (they turned the page with the panel's own buttons) come only from events this document saw itself.

export const CANVAS_LAYOUTS = Object.freeze(['main', 'float', 'solo']);
export const CANVAS_PAGE_W = 1280;
export const CANVAS_PAGE_H = 720;
export const CANVAS_FRAME_POLICY = "frame-src 'none'";

const READY_TIMEOUT_MS = 6000;      // a page that never reports in is shown as failed
const PING_MS = 2000;               // heartbeat of the shown frame
const MAX_MISSES = 2;               // unanswered pings before the frame counts as gone
const MAX_REBUILDS = 2;             // rebuilds of one page revision before it is replaced by a notice
const STATE_DEBOUNCE_MS = 300;
const MAX_FRAMES = 8;               // frames kept alive (least recently shown is dropped first)
const NARROW_QUERY = '(max-width: 760px)';
const WORKING = new Set(['queued', 'running', 'waiting_permission']);   // a task is on the canvas: drafts may come
// the block of a page document that holds its palette (the server writes it; harness/canvas/render.py)
const VARS_BLOCK = /(<style data-alice-theme-vars>)[^<]*(<\/style>)/;
const HEX = /^#[0-9A-Fa-f]{6}$/;
const VAR_NAME = /^[a-z0-9-]{1,24}$/;

const DEFAULT_LABELS = Object.freeze({
  'canvas.pages': '{done}/{total}',
  'canvas.layout.main': 'Canvas',
  'canvas.layout.float': 'Companion',
  'canvas.layout.solo': 'Canvas only',
  'canvas.close': 'Close',
  'canvas.theme': 'Colours',
  'canvas.prev': 'Previous page',
  'canvas.next': 'Next page',
  'canvas.building': 'This page is still being made…',
  'canvas.writing': 'Writing this page…',
  'canvas.loading': 'Loading…',
  'canvas.failed': 'This page could not be shown.',
  'canvas.blocked': 'This page tried to leave the canvas and was turned off.',
  'canvas.retry': 'Try again',
  'canvas.steering': 'Change queued',
  'canvas.status.queued': 'Getting ready',
  'canvas.status.running': 'In progress',
  'canvas.status.waiting_permission': 'Waiting for your OK',
  'canvas.status.stopping': 'Stopping…',
  'canvas.status.completed': 'Done',
  'canvas.status.failed': 'Stopped with an error',
  'canvas.status.cancelled': 'Stopped',
});

function fill(text, vars) {
  return String(text).replace(/\{(\w+)\}/g, (m, k) => (vars && vars[k] != null ? String(vars[k]) : m));
}
function clean(s, n) { return String(s == null ? '' : s).replace(/\s+/g, ' ').trim().slice(0, n); }
function h(doc, tag, cls, text) {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

/** Forbid frames of this document from navigating anywhere (idempotent). */
export function ensureFramePolicy(doc) {
  if (doc.querySelector('meta[data-alice-canvas-policy]')) return;
  const meta = doc.createElement('meta');
  meta.setAttribute('http-equiv', 'Content-Security-Policy');
  meta.setAttribute('content', CANVAS_FRAME_POLICY);
  meta.setAttribute('data-alice-canvas-policy', '');
  doc.head.appendChild(meta);
}

/**
 * root:      the empty <section> the panel lives in.
 * send(obj): put one JSON message on the socket; false when it could not be sent.
 * layout / onLayout: the stored layout and where a change by the user is saved.
 * label(key, vars): interface text; missing keys fall back to English.
 * palette / onPalette: the stored colours ("category/id") and where the user's choice of another is saved.
 * lang(): the interface language, for the names of the palettes.
 * timing: {pingMs, readyTimeoutMs} overrides, for tests.
 */
export function createCanvasPanel({ root, send, layout = 'main', onLayout = null, label = null, timing = null,
                                    palette = '', onPalette = null, lang = null,
                                    win = globalThis.window } = {}) {
  const doc = root.ownerDocument;
  const pingMs = (timing && timing.pingMs) || PING_MS;
  const readyTimeoutMs = (timing && timing.readyTimeoutMs) || READY_TIMEOUT_MS;
  const body = doc.body;
  const L = (key, vars) => {
    const got = label ? label(key, vars) : null;
    return got && got !== key ? got : fill(DEFAULT_LABELS[key] || key, vars);
  };

  // ---------------------------------------------------------------- DOM
  root.classList.add('canvas-panel');
  root.hidden = true;
  const head = h(doc, 'header', 'cv-head');
  const titleBox = h(doc, 'div', 'cv-title');
  const nameEl = h(doc, 'span', 'cv-name');
  const metaEl = h(doc, 'span', 'cv-meta');
  titleBox.append(nameEl, metaEl);
  const tools = h(doc, 'div', 'cv-tools');
  const seg = h(doc, 'div', 'cv-seg');
  seg.setAttribute('role', 'group');
  const layoutBtns = CANVAS_LAYOUTS.map((name) => {
    const b = h(doc, 'button', 'cv-seg-btn');
    b.type = 'button';
    b.dataset.layout = name;
    b.addEventListener('click', () => { touch(); setLayout(name, true); });
    seg.append(b);
    return b;
  });
  const closeBtn = h(doc, 'button', 'cv-close', '×');
  closeBtn.type = 'button';
  closeBtn.addEventListener('click', () => { touch(); close(true); });
  // the colours of the pages: a button that shows the ones in use, and a box with two steps to pick from
  // (a category, then a palette). Both stay away until the server has sent its palettes.
  const themeBtn = h(doc, 'button', 'cv-theme-btn');
  themeBtn.type = 'button';
  themeBtn.hidden = true;
  themeBtn.setAttribute('aria-haspopup', 'true');
  themeBtn.addEventListener('click', () => { touch(); themeBox.hidden = !themeBox.hidden; renderThemes(); });
  const themeBox = h(doc, 'div', 'cv-themes');
  themeBox.hidden = true;
  const themeCats = h(doc, 'div', 'cv-theme-cats');
  themeCats.setAttribute('role', 'tablist');
  const themeList = h(doc, 'ul', 'cv-theme-list');
  themeBox.append(themeCats, themeList);
  tools.append(seg, themeBtn, closeBtn);
  head.append(titleBox, tools);
  const bar = h(doc, 'div', 'cv-bar');
  const barFill = h(doc, 'span', 'cv-fill');
  bar.append(barFill);
  const view = h(doc, 'div', 'cv-view');
  const sheet = h(doc, 'div', 'cv-sheet');
  const card = h(doc, 'div', 'cv-card');
  const cardText = h(doc, 'p', 'cv-card-text');
  const retryBtn = h(doc, 'button', 'cv-retry');
  retryBtn.type = 'button';
  retryBtn.addEventListener('click', () => { touch(); retry(); });
  card.append(cardText, retryBtn);
  card.hidden = true;
  view.append(sheet, card);
  const foot = h(doc, 'footer', 'cv-foot');
  const prevBtn = h(doc, 'button', 'cv-nav cv-prev', '‹');
  const nextBtn = h(doc, 'button', 'cv-nav cv-next', '›');
  prevBtn.type = nextBtn.type = 'button';
  prevBtn.addEventListener('click', () => { touch(); goto(S.page - 1, 'user'); });
  nextBtn.addEventListener('click', () => { touch(); goto(S.page + 1, 'user'); });
  const dots = h(doc, 'ol', 'cv-dots');
  const noteEl = h(doc, 'span', 'cv-note');
  foot.append(prevBtn, dots, nextBtn, noteEl);
  const captionEl = h(doc, 'div', 'cv-caption');
  captionEl.hidden = true;
  root.replaceChildren(head, bar, view, foot, captionEl, themeBox);

  // ---------------------------------------------------------------- state
  const S = {
    boards: new Map(),        // canvas_id -> board (the newest revision seen)
    order: [],                // canvas ids, newest first (the server's order)
    seenReady: new Set(),     // canvases whose first finished page was already noticed
    dismissed: new Set(),     // canvases the user closed
    current: null,
    page: 0,
    layout: CANVAS_LAYOUTS.includes(layout) ? layout : 'main',
    frames: new Map(),        // `${canvas_id}:${page id}` -> frame record (the id stays with a page that moves)
    pending: new Set(),       // `${canvas_id}:${page id}:${rev}` fetches on their way
    cues: new Map(),          // frame key -> step to mark once the frame is ready
    drafts: new Map(),        // frame key -> the draft of a page that is being written {seq, el, loading, waiting}
    themes: null,             // the palettes the server offers {default, categories} (null: none, no button)
    palette: typeof palette === 'string' ? palette : '',     // the one the user chose ('' or unknown: the default)
    themeCat: '',             // the category the box shows
    interacted: false,
    turned: false,            // the user turned the page themselves since the last report
    viewSeq: 0,               // the number of the newest canvas.view this session's server sent (0: none yet)
    seq: 0,
    lastState: '',
    live: false,              // this session's server has spoken of the canvas (it is on there)
    hidden: false,            // the server asked to put the canvas away (canvas.view visible:false)
    stats: { fetches: 0, mounts: 0, rebuilds: 0, staleBoards: 0, blocked: 0, drafts: 0, draftsDropped: 0 },
  };
  let stateTimer = 0;
  let pingTimer = 0;
  let pingN = 0;
  let drag = null;

  const key = (cid, pid) => `${cid}:${pid}`;
  const board = () => (S.current ? S.boards.get(S.current) || null : null);
  const pageOf = (b, index) => (b ? b.pages.find((p) => p.index === index) || null : null);
  const keyAt = (cid, index) => { const p = pageOf(S.boards.get(cid), index); return p ? key(cid, p.id) : ''; };
  const curKey = () => (S.current ? keyAt(S.current, S.page) : '');
  const curFrame = () => S.frames.get(curKey()) || null;
  function touch() { S.interacted = true; scheduleState(); }

  // ---------------------------------------------------------------- colours
  // A page takes its colours from variables in one <style> block. The server fills in its default palette; here
  // the user's choice is put in its place: in the document before it is loaded, and in a page that is shown by
  // asking its bridge. Nothing is fetched or written again for it.
  function paletteOf(ref) {
    for (const c of S.themes ? S.themes.categories : []) for (const p of c.palettes) if (p.ref === ref) return p;
    return null;
  }
  const wanted = () => (S.themes ? paletteOf(S.palette) || paletteOf(S.themes.default) : null);
  function skin(html) {
    const p = wanted();
    return p && p.ref !== S.themes.default ? html.replace(VARS_BLOCK, (m, a, b) => a + p.css + b) : html;
  }
  function paint(fr) {
    const p = wanted();
    if (!p || !fr.ready || fr.blocked || fr.palette === p.ref) return;
    fr.palette = p.ref;
    tell(fr, { type: 'alice-canvas:theme', css: p.css, name: p.ref });
  }
  function applyPalette() {
    if (!wanted()) return;
    for (const fr of S.frames.values()) paint(fr);
    for (const [k, dr] of S.drafts) {                // nothing runs in a draft: it is loaded again
      if (typeof dr.html !== 'string') continue;
      if (dr.loading) { if (dr.waiting === null) dr.waiting = dr.html; } else loadDraft(k, dr, dr.html);
    }
  }
  function setPalette(ref, byUser) {
    if (!paletteOf(ref)) return false;
    S.palette = ref;
    if (byUser && onPalette) onPalette(ref);
    applyPalette();
    renderThemes();
    return true;
  }
  function onThemes(d) {
    const cats = [];
    for (const c of d && Array.isArray(d.categories) ? d.categories : []) {
      const rows = [];
      for (const p of c && Array.isArray(c.palettes) ? c.palettes : []) {
        const vars = p && p.vars && typeof p.vars === 'object' ? Object.entries(p.vars) : [];
        if (typeof p.ref !== 'string' || !vars.length || !vars.every(([k, v]) => VAR_NAME.test(k) && HEX.test(v))) continue;
        rows.push({ ref: p.ref, name: p.name && typeof p.name === 'object' ? p.name : {},
                    rating: Number.isFinite(p.rating) ? p.rating : 0,
                    dots: (Array.isArray(p.dots) ? p.dots : []).filter((x) => HEX.test(x)).slice(0, 5),
                    css: `:root{${vars.map(([k, v]) => `--${k}:${v};`).join('')}}` });
      }
      if (rows.length && typeof c.id === 'string') cats.push({ id: c.id, name: c.name && typeof c.name === 'object' ? c.name : {}, palettes: rows });
    }
    S.themes = cats.length ? { default: typeof d.default === 'string' ? d.default : cats[0].palettes[0].ref, categories: cats } : null;
    if (S.themes && !paletteOf(S.themes.default)) S.themes.default = cats[0].palettes[0].ref;
    applyPalette();
    renderThemes();
  }
  function dot(colour) {
    const e = h(doc, 'i', 'cv-swatch');
    e.style.background = colour;
    return e;
  }
  function renderThemes() {
    const p = wanted();
    themeBtn.hidden = !p;
    if (!p) { themeBox.hidden = true; return; }
    const lg = lang ? lang() : 'en';
    const nm = (o) => clean(o[lg] || o.en || '', 40);
    themeBtn.title = `${L('canvas.theme')}: ${nm(p.name)}`;
    themeBtn.setAttribute('aria-label', themeBtn.title);
    themeBtn.setAttribute('aria-expanded', String(!themeBox.hidden));
    themeBtn.replaceChildren(...p.dots.slice(0, 3).map(dot));
    if (themeBox.hidden) return;
    const cats = S.themes.categories;
    const cat = cats.find((c) => c.id === S.themeCat) || cats.find((c) => c.palettes.includes(p)) || cats[0];
    themeCats.replaceChildren(...cats.map((c) => {
      const b = h(doc, 'button', 'cv-theme-cat', nm(c.name));
      b.type = 'button';
      b.dataset.cat = c.id;
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', String(c === cat));
      b.addEventListener('click', () => { S.themeCat = c.id; renderThemes(); });
      return b;
    }));
    themeList.replaceChildren(...cat.palettes.map((q) => {
      const li = h(doc, 'li');
      const b = h(doc, 'button', 'cv-theme-item');
      b.type = 'button';
      b.dataset.palette = q.ref;
      b.setAttribute('aria-pressed', String(q === p));
      const dots = h(doc, 'span', 'cv-theme-dots');
      dots.append(...q.dots.map(dot));
      b.append(dots, h(doc, 'span', 'cv-theme-name', nm(q.name)), h(doc, 'span', 'cv-theme-rate', `★ ${q.rating.toFixed(1)}/5`));
      b.addEventListener('click', () => { touch(); setPalette(q.ref, true); });
      li.append(b);
      return li;
    }));
  }
  function awayFromThemes(ev) {                      // a press anywhere else, or Escape, puts the box away
    if (themeBox.hidden) return;
    if (ev.type === 'keydown' ? ev.key !== 'Escape' : themeBox.contains(ev.target) || themeBtn.contains(ev.target)) return;
    themeBox.hidden = true;
    renderThemes();
  }
  doc.addEventListener('pointerdown', awayFromThemes, true);
  doc.addEventListener('keydown', awayFromThemes, true);
  win.addEventListener('blur', () => { if (!themeBox.hidden) { themeBox.hidden = true; renderThemes(); } });   // (a press in a page)

  // ---------------------------------------------------------------- layout
  const narrow = win.matchMedia ? win.matchMedia(NARROW_QUERY) : null;
  function applyLayout() {
    const shown = !root.hidden;
    if (shown) body.dataset.canvas = S.layout; else delete body.dataset.canvas;
    if (narrow && narrow.matches) body.dataset.canvasNarrow = '1'; else delete body.dataset.canvasNarrow;
    layoutBtns.forEach((b) => {
      b.textContent = L(`canvas.layout.${b.dataset.layout}`);
      b.setAttribute('aria-pressed', String(b.dataset.layout === S.layout));
    });
    if (S.layout !== 'float') { root.style.left = ''; root.style.top = ''; root.style.right = ''; root.style.bottom = ''; }
    fit();
  }
  if (narrow && narrow.addEventListener) narrow.addEventListener('change', applyLayout);
  function setLayout(name, byUser) {
    if (!CANVAS_LAYOUTS.includes(name)) return false;
    S.layout = name;
    applyLayout();
    if (byUser && onLayout) onLayout(name);
    scheduleState();
    return true;
  }
  function fit() {
    const w = view.clientWidth;
    if (!w) return;
    const k = w / CANVAS_PAGE_W;
    sheet.style.transform = `scale(${k})`;
    view.style.height = `${Math.round(CANVAS_PAGE_H * k)}px`;
  }
  const ro = win.ResizeObserver ? new win.ResizeObserver(fit) : null;
  if (ro) ro.observe(view);

  // the floating card is moved by its header
  head.addEventListener('pointerdown', (ev) => {
    if (S.layout !== 'float' || ev.target.closest('button')) return;
    const r = root.getBoundingClientRect();
    drag = { dx: ev.clientX - r.left, dy: ev.clientY - r.top };
    head.setPointerCapture(ev.pointerId);
  });
  head.addEventListener('pointermove', (ev) => {
    if (!drag) return;
    const x = Math.max(0, Math.min(win.innerWidth - 80, ev.clientX - drag.dx));
    const y = Math.max(0, Math.min(win.innerHeight - 40, ev.clientY - drag.dy));
    root.style.left = `${x}px`; root.style.top = `${y}px`; root.style.right = 'auto'; root.style.bottom = 'auto';
  });
  const endDrag = () => { drag = null; };
  head.addEventListener('pointerup', endDrag);
  head.addEventListener('pointercancel', endDrag);
  // seen by this document, so it counts as the user being here (a frame cannot produce these)
  view.addEventListener('pointerenter', touch);

  // ---------------------------------------------------------------- frames
  function showCard(textKey, withRetry) {
    cardText.textContent = L(textKey);
    retryBtn.textContent = L('canvas.retry');
    retryBtn.hidden = !withRetry;
    card.hidden = false;
  }
  function dropFrame(k) {
    const fr = S.frames.get(k);
    if (!fr) return;
    win.clearTimeout(fr.readyTimer);
    fr.el.remove();
    S.frames.delete(k);
  }
  // ---------------------------------------------------------------- drafts (a page while it is written)
  function dropDraft(k) {
    const dr = S.drafts.get(k);
    if (!dr) return;
    for (const el of [dr.el, dr.loading]) if (el) el.remove();
    S.drafts.delete(k);
  }
  function loadDraft(k, dr, html) {
    // the next one loads behind the one that is shown and takes its place when it is there: no blank in between
    const el = doc.createElement('iframe');
    el.className = 'cv-frame cv-draft';
    el.setAttribute('sandbox', '');                  // nothing in a draft runs
    el.setAttribute('referrerpolicy', 'no-referrer');
    el.setAttribute('aria-hidden', 'true');
    el.tabIndex = -1;
    el.width = String(CANVAS_PAGE_W);
    el.height = String(CANVAS_PAGE_H);
    el.hidden = k !== curKey();
    el.style.visibility = 'hidden';
    dr.loading = el;
    el.addEventListener('load', () => {
      if (S.drafts.get(k) !== dr || dr.loading !== el) { el.remove(); return; }
      if (dr.el) dr.el.remove();
      dr.el = el;
      dr.loading = null;
      el.style.visibility = '';
      S.stats.drafts += 1;
      if (dr.waiting !== null) { const next = dr.waiting; dr.waiting = null; loadDraft(k, dr, next); }
      render();
    }, { once: true });
    el.srcdoc = skin(html);
    sheet.append(el);
  }
  function onDraft(d) {
    if (!d || typeof d.canvas_id !== 'string' || typeof d.id !== 'string' || typeof d.html !== 'string'
        || !Number.isInteger(d.seq)) return;
    const b = S.boards.get(d.canvas_id);
    const p = b ? b.pages.find((x) => x.id === d.id) || null : null;
    const k = key(d.canvas_id, d.id);
    const have = S.drafts.get(k);
    // only of a page that is listed and not there yet, on a canvas that is being worked on; and never an older one
    if (!p || p.ready || !WORKING.has(b.status) || (have && d.seq <= have.seq)) { S.stats.draftsDropped += 1; return; }
    ensureFramePolicy(doc);          // (a draft is a frame like a page's: it must not be able to leave either)
    const dr = have || { seq: 0, el: null, loading: null, waiting: null };
    S.drafts.set(k, dr);
    dr.seq = d.seq;
    dr.html = d.html;
    if (dr.loading) dr.waiting = d.html;             // one is on its way in: this one is next (a newer one replaces it)
    else loadDraft(k, dr, d.html);
    // a canvas that is being written comes to the front with its first draft, as it would with its first finished
    // page (unless the user closed it): at its first page, which is the first one asked for
    if (!S.seenReady.has(d.canvas_id)) {
      S.seenReady.add(d.canvas_id);
      if (!S.dismissed.has(d.canvas_id) && (!S.current || S.order.indexOf(d.canvas_id) <= S.order.indexOf(S.current))) {
        if (S.current !== d.canvas_id) S.turned = false;
        S.current = d.canvas_id;
        S.hidden = false;
        S.page = 0;
      }
    }
    render();
    scheduleState();
  }

  function mount(k, rev, html, carry) {
    ensureFramePolicy(doc);          // before the first frame exists; a page without a canvas is left as it was
    const old = S.frames.get(k);
    const el = doc.createElement('iframe');
    el.className = 'cv-frame';
    el.setAttribute('sandbox', 'allow-scripts');
    el.setAttribute('referrerpolicy', 'no-referrer');
    el.width = String(CANVAS_PAGE_W);
    el.height = String(CANVAS_PAGE_H);
    el.hidden = k !== curKey();
    el.srcdoc = skin(html);
    const now = wanted();
    const fr = { el, rev, html, token: `${k}:${rev}`, ready: false, failed: false, blocked: false, report: null,
                 palette: now ? now.ref : '',
                 misses: 0, awaiting: false, rebuilds: carry ? carry.rebuilds : 0, shownAt: Date.now(), readyTimer: 0 };
    fr.readyTimer = win.setTimeout(() => { if (!fr.ready && S.frames.get(k) === fr) { fr.failed = true; render(); } }, readyTimeoutMs);
    sheet.append(el);
    if (old) { win.clearTimeout(old.readyTimer); old.el.remove(); }
    S.frames.set(k, fr);
    S.stats.mounts += 1;
    if (S.frames.size > MAX_FRAMES) {
      const victims = [...S.frames.entries()].filter(([x]) => x !== curKey()).sort((a, b) => a[1].shownAt - b[1].shownAt);
      if (victims.length) dropFrame(victims[0][0]);
    }
    return fr;
  }
  function lost(k, fr) {
    if (S.frames.get(k) !== fr) return;
    if (fr.rebuilds >= MAX_REBUILDS) {
      fr.blocked = true;
      fr.el.remove();
      S.stats.blocked += 1;
    } else {
      S.stats.rebuilds += 1;
      mount(k, fr.rev, fr.html, { rebuilds: fr.rebuilds + 1 });
    }
    render();
  }
  function request(cid, p) {
    // (a session that has not spoken of the canvas yet is asked for nothing, as it is told nothing: reportState.
    // Its boards bring the page up again)
    if (!S.live) return;
    const pk = `${key(cid, p.id)}:${p.rev}`;
    if (S.pending.has(pk)) return;
    if (send({ type: 'canvas.fetch', canvas_id: cid, page: p.index, rev: p.rev, id: p.id })) {
      S.pending.add(pk);
      S.stats.fetches += 1;
    }
  }
  function retry() {
    const b = board();
    const p = pageOf(b, S.page);
    if (!b || !p || !p.ready) return;
    dropFrame(curKey());
    S.pending.delete(`${curKey()}:${p.rev}`);
    render();
  }
  // a message to the page in a frame; a frame that is not up yet, or was switched off and taken out of the
  // document (it has no window any more), is told nothing
  function tell(fr, msg) {
    const w = fr && fr.ready && !fr.blocked ? fr.el.contentWindow : null;
    if (w) w.postMessage(msg, '*');
  }
  function cue(k) {
    if (S.cues.has(k)) tell(S.frames.get(k), { type: 'alice-canvas:cue', step: S.cues.get(k) });
  }

  function onMessage(ev) {
    const d = ev.data;
    if (!d || typeof d !== 'object' || typeof d.type !== 'string' || !d.type.startsWith('alice-canvas:')) return;
    let k = '';
    let fr = null;
    for (const [x, f] of S.frames) if (f.el.contentWindow === ev.source) { k = x; fr = f; break; }
    if (!fr || d.token !== fr.token) return;
    if (d.type === 'alice-canvas:pong') { fr.awaiting = false; fr.misses = 0; return; }
    if (d.type !== 'alice-canvas:state') return;
    const first = !fr.ready;
    fr.ready = true;
    fr.failed = false;
    win.clearTimeout(fr.readyTimer);
    const f = d.focus && typeof d.focus === 'object' ? d.focus : null;
    fr.report = {
      title: clean(d.title, 80),
      headings: (Array.isArray(d.headings) ? d.headings : []).slice(0, 6).map((x) => clean(x, 60)).filter(Boolean),
      selection: clean(d.selection, 160),
      steps: Number.isInteger(d.steps) ? Math.max(0, Math.min(999, d.steps)) : 0,
      cue: Number.isInteger(d.cue) ? d.cue : 0,
      focus: f ? { step: Number.isInteger(f.step) ? f.step : 0, id: clean(f.id, 40), text: clean(f.text, 80) } : null,
      palette: clean(d.palette, 60),
      fit: typeof d.fit === 'number' && d.fit > 0 && d.fit <= 1 ? d.fit : 1,
      unseen: Number.isInteger(d.unseen) ? Math.max(0, Math.min(999, d.unseen)) : 0,
    };
    if (first) { paint(fr); cue(k); render(); }
    if (k === curKey()) scheduleState();
  }
  win.addEventListener('message', onMessage);

  function heartbeat() {
    const k = curKey();
    const fr = S.frames.get(k);
    if (root.hidden || !fr || !fr.ready || fr.blocked) return;
    if (fr.awaiting) {
      fr.misses += 1;
      if (fr.misses >= MAX_MISSES) { lost(k, fr); return; }
    }
    fr.awaiting = true;
    pingN += 1;
    try { fr.el.contentWindow.postMessage({ type: 'alice-canvas:ping', n: pingN }, '*'); } catch (e) { /* gone: counted as a miss */ }
  }
  pingTimer = win.setInterval(heartbeat, pingMs);

  // ---------------------------------------------------------------- what the server hears about the screen
  function scheduleState() {
    win.clearTimeout(stateTimer);
    stateTimer = win.setTimeout(reportState, STATE_DEBOUNCE_MS);
  }
  function reportState() {
    // a server where the canvas is off (or one from before it existed) never speaks of it and is told nothing
    // about it: there, the message would only come back as an error
    if (!S.live) return;
    const b = board();
    const p = pageOf(b, S.page);
    const fr = curFrame();
    const rep = fr && fr.ready && !fr.blocked ? fr.report : null;
    const msg = {
      type: 'canvas.state',
      canvas_id: b ? b.canvas_id : null,
      page: b ? S.page : null,
      rev: p ? p.rev : null,
      title: rep ? rep.title : '',
      headings: rep ? rep.headings : [],
      selection: rep ? rep.selection : '',
      focus: rep ? rep.focus : null,
      mode: S.layout,
      visible: !root.hidden && !doc.hidden,
      view: S.viewSeq,        // (so the server can tell a report made before its newest view arrived here)
    };
    const sig = JSON.stringify(msg);
    if (sig === S.lastState && !S.interacted) return;
    S.seq += 1;
    // not sent (the socket is down): nothing is remembered, so the next report goes out in full
    if (!send({ ...msg, interacted: S.interacted, turned: S.turned, seq: S.seq })) return;
    S.lastState = sig;
    S.interacted = false;
    S.turned = false;
  }
  doc.addEventListener('visibilitychange', scheduleState);

  // ---------------------------------------------------------------- render
  function render() {
    const b = board();
    if (!b || S.hidden) { root.hidden = true; applyLayout(); return; }
    const wasHidden = root.hidden;
    root.hidden = false;
    if (wasHidden) applyLayout();
    const total = b.pages.length;
    const done = b.pages.filter((p) => p.ready).length;
    if (S.page >= total) S.page = Math.max(0, total - 1);
    nameEl.textContent = b.title || '';
    // (a status there are no words for, one the server learned later, shows nothing rather than its key)
    const statusKey = `canvas.status.${b.status}`;
    const words = [total ? L('canvas.pages', { done, total }) : '', L(statusKey) === statusKey ? '' : L(statusKey)];
    metaEl.textContent = words.filter(Boolean).join(' · ');
    barFill.style.width = total ? `${Math.round((100 * done) / total)}%` : '0%';
    root.dataset.status = b.status;
    closeBtn.title = L('canvas.close');
    closeBtn.setAttribute('aria-label', L('canvas.close'));
    prevBtn.setAttribute('aria-label', L('canvas.prev'));
    nextBtn.setAttribute('aria-label', L('canvas.next'));
    prevBtn.disabled = S.page <= 0;
    nextBtn.disabled = S.page >= total - 1;
    dots.replaceChildren(...b.pages.map((p) => {
      const li = h(doc, 'li', 'cv-dot');
      const btn = h(doc, 'button', null, String(p.index + 1));
      btn.type = 'button';
      btn.title = p.title || '';
      btn.dataset.ready = p.ready ? '1' : '0';
      if (p.index === S.page) btn.setAttribute('aria-current', 'page');
      btn.addEventListener('click', () => { touch(); goto(p.index, 'user'); });
      li.append(btn);
      return li;
    }));
    const queued = (b.steers || []).filter((s) => s.state === 'pending').length;

    const p = pageOf(b, S.page);
    const k = curKey();
    let fr = S.frames.get(k) || null;
    if (p && p.ready && (!fr || fr.rev !== p.rev)) request(b.canvas_id, p);
    for (const [x, f] of S.frames) f.el.hidden = x !== k || f.blocked || f.failed;
    // the page itself is there (or will not come): its draft has done its part
    if (fr && (fr.ready || fr.failed || fr.blocked)) dropDraft(k);
    for (const [x, d] of S.drafts) for (const el of [d.el, d.loading]) if (el) el.hidden = x !== k;
    const dr = S.drafts.get(k) || null;
    const drafted = !!(dr && dr.el);
    noteEl.textContent = queued ? L('canvas.steering') : (drafted ? L('canvas.writing') : '');
    card.hidden = true;
    if (!p || !p.ready) { if (!fr && !drafted) showCard('canvas.building', false); }
    else if (!fr) { if (!drafted) showCard('canvas.loading', false); }
    else if (fr.blocked) showCard('canvas.blocked', false);
    else if (fr.failed) showCard('canvas.failed', true);
    if (fr) fr.shownAt = Date.now();
    fit();
  }

  // ---------------------------------------------------------------- server events
  function onBoards(data) {
    const list = Array.isArray(data && data.boards) ? data.boards : [];
    const ids = [];
    for (const raw of list) {
      if (!raw || typeof raw.canvas_id !== 'string') continue;
      ids.push(raw.canvas_id);
      const have = S.boards.get(raw.canvas_id);
      const revision = Number(raw.revision);
      if (!Number.isFinite(revision)) continue;                 // not a board this panel can order: keep what it has
      if (have && revision < have.revision) { S.stats.staleBoards += 1; continue; }
      const onPageId = have && raw.canvas_id === S.current ? (pageOf(have, S.page) || {}).id : null;
      const pages = (Array.isArray(raw.pages) ? raw.pages : [])
        .map((p) => ({ index: Number(p.index), id: clean(p.id, 40) || `i${Number(p.index)}`, title: clean(p.title, 80),
                       rev: Number.isInteger(p.rev) && p.rev > 0 ? p.rev : 0, ready: !!p.ready }))
        .filter((p) => Number.isInteger(p.index) && p.index >= 0);
      // a page that moved keeps its frame, a page that is gone loses it: frames follow the page id, not the position
      const live = new Set(pages.map((p) => key(raw.canvas_id, p.id)));
      for (const k of [...S.frames.keys()]) if (k.startsWith(`${raw.canvas_id}:`) && !live.has(k)) dropFrame(k);
      for (const k of [...S.cues.keys()]) if (k.startsWith(`${raw.canvas_id}:`) && !live.has(k)) S.cues.delete(k);
      // a draft goes with its page, and with the work: of a canvas nobody is writing any more nothing is "being written"
      const working = WORKING.has(String(raw.status || 'running'));
      for (const k of [...S.drafts.keys()]) if (k.startsWith(`${raw.canvas_id}:`) && (!live.has(k) || !working)) dropDraft(k);
      const moved = onPageId ? pages.find((p) => p.id === onPageId) : null;
      if (moved) S.page = moved.index;                          // the page the user is on moved: stay on it
      S.boards.set(raw.canvas_id, { canvas_id: raw.canvas_id, revision, status: String(raw.status || 'running'),
        title: clean(raw.title, 80), task_id: raw.task_id || null, pages, plan: Array.isArray(raw.plan) ? raw.plan : [],
        steers: Array.isArray(raw.steers) ? raw.steers : [], progress: raw.progress || { done: 0, total: 0 } });
    }
    // the snapshot is the server's whole list for this user: what is not in it is gone
    for (const cid of [...S.boards.keys()]) {
      if (ids.includes(cid)) continue;
      S.boards.delete(cid);
      for (const k of [...S.frames.keys()]) if (k.startsWith(`${cid}:`)) dropFrame(k);
      for (const k of [...S.drafts.keys()]) if (k.startsWith(`${cid}:`)) dropDraft(k);
      for (const k of [...S.cues.keys()]) if (k.startsWith(`${cid}:`)) S.cues.delete(k);   // (what was pointed at)
      // (a fetch of it that is on its way counts no more: should the canvas come back, its pages are asked for anew)
      for (const pk of [...S.pending]) if (pk.startsWith(`${cid}:`)) S.pending.delete(pk);
      // (... and it comes back as a canvas that arrives: shown by itself, unless the user had put it away)
      S.seenReady.delete(cid);
    }
    S.order = ids;
    // (before the next step: a canvas that is gone holds no place)
    if (S.current && !S.boards.has(S.current)) { S.current = null; S.turned = false; }
    // a canvas whose first page just finished comes to the front (unless the user closed it)
    for (const cid of S.order) {
      const b = S.boards.get(cid);
      if (!b || !b.pages.some((p) => p.ready) || S.seenReady.has(cid)) continue;
      S.seenReady.add(cid);
      if (!S.dismissed.has(cid) && (!S.current || S.order.indexOf(cid) <= S.order.indexOf(S.current))) {
        if (S.current !== cid) S.turned = false;
        S.current = cid;
        S.hidden = false;
        S.page = b.pages.findIndex((p) => p.ready);
      }
    }
    render();
    scheduleState();
  }
  function onPage(d) {
    if (!d || typeof d.canvas_id !== 'string' || !Number.isInteger(d.page)) return;
    const b = S.boards.get(d.canvas_id);
    // the answer names the page it is (id); the position it was asked at may belong to another page by now
    const p = b ? b.pages.find((x) => x.id === (typeof d.id === 'string' ? d.id : (pageOf(b, d.page) || {}).id)) || null : null;
    // (the key of the request it answers: by the id it carries, also when that page is not on the board any more)
    const k = key(d.canvas_id, p ? p.id : (typeof d.id === 'string' ? d.id : `?${d.page}`));
    if (d.missing || typeof d.html !== 'string') {
      // the request this answers is over; one for another revision of the page may still be on its way
      if (Number.isInteger(d.rev)) S.pending.delete(`${k}:${d.rev}`);
      else for (const pk of [...S.pending]) if (pk.startsWith(`${k}:`)) S.pending.delete(pk);
      // asked at a position, or for a revision, that is not the page's any more (a page before it was removed while
      // the request was on its way): the answer says nothing about the page as it is now, so it is asked for again
      if (p && p.ready && (d.page !== p.index || (Number.isInteger(d.rev) && d.rev !== p.rev))) { render(); return; }
      if (k === curKey() && !S.frames.has(k)) showCard('canvas.failed', true);
      return;
    }
    S.pending.delete(`${k}:${d.rev}`);
    if (!p || p.rev !== d.rev) { render(); return; }          // overtaken by a newer revision: ask again
    mount(k, d.rev, d.html, null);
    render();
  }
  function onView(d) {
    // (received counts, followed or not: what is reported from here on was made knowing of this view)
    if (d && Number.isInteger(d.seq)) { S.viewSeq = d.seq; scheduleState(); }
    if (!d || typeof d.canvas_id !== 'string' || !S.boards.has(d.canvas_id)) return;
    if (d.visible === false) {
      if (S.current === d.canvas_id) { S.hidden = true; render(); scheduleState(); }
      return;
    }
    S.hidden = false;
    S.dismissed.delete(d.canvas_id);
    if (S.current !== d.canvas_id) { S.current = d.canvas_id; S.page = 0; S.turned = false; }
    const k = keyAt(d.canvas_id, Number.isInteger(d.page) ? d.page : S.page);
    if (Number.isInteger(d.step) && d.step > 0) S.cues.set(k, d.step); else S.cues.delete(k);
    goto(Number.isInteger(d.page) ? d.page : S.page, d.reason || 'server');
    if (S.cues.has(k)) cue(k);
    else tell(S.frames.get(k), { type: 'alice-canvas:cue', step: 0 });
  }
  function goto(index, why) {
    const b = board();
    if (!b || !Number.isInteger(index) || index < 0 || index >= b.pages.length) return false;
    // (a page turn of the user's is reported once, with the page it led to. Sent elsewhere before that went out,
    // what is reported is where the panel was sent: of the turn nothing is left to tell)
    if (why !== 'user') S.turned = false;
    else if (index !== S.page) S.turned = true;
    S.page = index;
    render();
    scheduleState();
    return true;
  }
  function close(byUser) {
    if (S.current && byUser) {
      S.dismissed.add(S.current);
      if (S.live) send({ type: 'canvas.action', action: 'close', canvas_id: S.current, page: S.page });
    }
    S.current = null;
    S.hidden = false;
    S.turned = false;
    render();
    scheduleState();
  }
  function open(cid) {
    if (!S.boards.has(cid)) return false;
    S.hidden = false;
    S.dismissed.delete(cid);
    if (S.current !== cid) S.turned = false;
    S.current = cid;
    const b = S.boards.get(cid);
    S.page = Math.max(0, b.pages.findIndex((p) => p.ready));
    render();
    scheduleState();
    return true;
  }

  applyLayout();

  return {
    onEvent(kind, data) {
      S.live = true;
      if (kind === 'boards') onBoards(data);
      else if (kind === 'page') onPage(data);
      else if (kind === 'view') onView(data);
      else if (kind === 'draft') onDraft(data);
      else if (kind === 'themes') onThemes(data);
    },
    open, close, goto, setLayout,
    /** Show the pages in another palette ("category/id"); false when the server does not offer it. */
    setPalette(ref) { return setPalette(ref, false); },
    /** One line of what she is saying, for the layout without the character. */
    caption(text) { captionEl.textContent = clean(text, 200); captionEl.hidden = !captionEl.textContent; },
    /** The board of a background task, for the task list (progress, open button). */
    boardOfTask(taskId) {
      for (const b of S.boards.values()) if (b.task_id === taskId || b.canvas_id === taskId) return b;
      return null;
    },
    relabel() { applyLayout(); render(); renderThemes(); },
    /** The page was pointed at another user (the memory dialog). That holds from the next session on, and the
     *  server of a session that is on has heard nothing of it: what is shown is that session's and stays, with all
     *  that is known of what its server was told. The session's end clears it (``reset``); with none on, now. */
    userChanged(sessionOpen) { if (!sessionOpen) this.reset(); },
    /** The socket went away or the user changed: nothing shown belongs to the next session. */
    reset() {
      for (const k of [...S.frames.keys()]) dropFrame(k);
      for (const k of [...S.drafts.keys()]) dropDraft(k);
      S.boards.clear(); S.order = []; S.pending.clear(); S.cues.clear(); S.seenReady.clear(); S.dismissed.clear();
      S.current = null; S.page = 0; S.lastState = ''; S.hidden = false; S.interacted = false; S.live = false;
      S.turned = false; S.viewSeq = 0;
      captionEl.textContent = ''; captionEl.hidden = true;
      themeBox.hidden = true;        // (the palettes and the choice stay: they are the server's and the user's)
      render();
      renderThemes();
    },
    /** A new session is up: its server has not heard what is on this screen. It is told once it has sent the
     *  boards (which a server with the canvas on does once the session has named its user), and not before. Its
     *  views are counted from the start, and what was asked of the session before it gets no answer any more: a
     *  page that was on its way is asked for again when the boards come. */
    resendState() { S.lastState = ''; S.live = false; S.viewSeq = 0; S.turned = false; S.pending.clear(); },
    snapshot() {
      const fr = curFrame();
      const dr = S.drafts.get(curKey()) || null;
      return { current: S.current, page: S.page, layout: S.layout, shown: !root.hidden, frames: S.frames.size,
               stats: { ...S.stats }, title: nameEl.textContent, drafts: S.drafts.size,
               draft: dr ? { seq: dr.seq, shown: !!dr.el } : null,
               palette: wanted() ? wanted().ref : '', palettes: S.themes ? S.themes.categories.map((c) => c.palettes.length) : [],
               themesOpen: !themeBox.hidden,
               frame: fr ? { rev: fr.rev, ready: fr.ready, failed: fr.failed, blocked: fr.blocked, rebuilds: fr.rebuilds,
                             report: fr.report } : null };
    },
    frameElement(cid, index) { const fr = S.frames.get(keyAt(cid, index)); return fr ? fr.el : null; },
    draftElement(cid, index) { const dr = S.drafts.get(keyAt(cid, index)); return dr ? dr.el : null; },
    destroy() {
      win.clearInterval(pingTimer); win.clearTimeout(stateTimer);
      win.removeEventListener('message', onMessage);
      doc.removeEventListener('pointerdown', awayFromThemes, true);
      doc.removeEventListener('keydown', awayFromThemes, true);
      if (ro) ro.disconnect();
      for (const k of [...S.frames.keys()]) dropFrame(k);
      for (const k of [...S.drafts.keys()]) dropDraft(k);
      root.hidden = true; delete body.dataset.canvas; delete body.dataset.canvasNarrow;
    },
  };
}
