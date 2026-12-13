// Which long-term memory library (session.update.user_id) this page visit uses.
//
// Every page load starts with a NEW random id: by default she does not know you. Within one page load all
// conversations share that id. The memory dialog can switch this page load to an existing library ("改用这个记忆库" /
// "接着用上次的记忆"); the choice is not stored, the next load is new again.
//
// So that a reload never loses the way back, this browser keeps a short list of the libraries it has started a
// conversation with (HISTORY_KEY, newest first, at most HISTORY_MAX). The old key LEGACY_KEY (the fixed id of earlier
// pages) is read, never written or removed: its value joins the list once (and again whenever an older page changed
// it), so an existing user finds their old library as "上次用的".
//
// Pure logic (no DOM): browser checks.

export const LEGACY_KEY = 'alicization.user-id.v1';
export const HISTORY_KEY = 'alicization.memory-history.v1';
export const HISTORY_MAX = 10;
export const USER_ID_RE = /^[A-Za-z0-9_.-]{1,64}$/;

export function validId(id) { return typeof id === 'string' && USER_ID_RE.test(id); }

/** "u-" + 24 hex digits (the format of the earlier pages). */
export function newUserId(fill = (b) => crypto.getRandomValues(b)) {
  const b = new Uint8Array(12);
  fill(b);
  return 'u-' + Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');
}

/** Stored text -> { items: [{id, last_used}] newest first, legacy_seen }; anything malformed is dropped. */
export function parseHistory(raw) {
  let o = null;
  try { o = raw ? JSON.parse(raw) : null; } catch { o = null; }
  const items = [];
  for (const it of Array.isArray(o?.items) ? o.items : []) {
    if (!validId(it?.id) || items.some((x) => x.id === it.id)) continue;
    items.push({ id: it.id, last_used: Number.isFinite(it.last_used) ? it.last_used : 0 });
  }
  items.sort((a, b) => b.last_used - a.last_used);
  return { items: items.slice(0, HISTORY_MAX), legacy_seen: validId(o?.legacy_seen) ? o.legacy_seen : null };
}

export function serializeHistory(h) {
  return JSON.stringify({ v: 1, items: h.items, legacy_seen: h.legacy_seen ?? null });
}

/** `id` used at `now`: moved to the front, no duplicates, newest first, at most `max`. */
export function touch(items, id, now, max = HISTORY_MAX) {
  if (!validId(id)) return items.slice();
  const rest = items.filter((x) => x.id !== id);
  return [{ id, last_used: now }, ...rest].sort((a, b) => b.last_used - a.last_used).slice(0, max);
}

/** The old fixed id joins the list when it is new to us (first run, or an older page changed it since). */
export function mergeLegacy(hist, legacyId, now) {
  if (!validId(legacyId) || legacyId === hist.legacy_seen) return { hist, changed: false };
  return { hist: { items: touch(hist.items, legacyId, now), legacy_seen: legacyId }, changed: true };
}

export const MODE_LABEL = { new: '新的', resumed: '接着用上次的', manual: '手动选的' };

/**
 * opts.storage: () => Storage (may throw: storage blocked -> ids live in memory only, no list);
 * opts.now: () => ms; opts.fill: random bytes (tests).
 */
export function createMemoryIdentity({ storage = () => globalThis.localStorage, now = () => Date.now(), fill } = {}) {
  let ok = false;
  let hist = { items: [], legacy_seen: null };
  try {
    const s = storage();
    const m = mergeLegacy(parseHistory(s.getItem(HISTORY_KEY)), s.getItem(LEGACY_KEY), now());
    if (m.changed) s.setItem(HISTORY_KEY, serializeHistory(m.hist));
    hist = m.hist;
    ok = true;
  } catch { ok = false; hist = { items: [], legacy_seen: null }; }
  const lastAtLoad = hist.items[0]?.id ?? null;   // the library this browser used most recently before this load
  let userId = fill ? newUserId(fill) : newUserId();
  let mode = 'new';
  return {
    get userId() { return userId; },
    get mode() { return mode; },
    get modeLabel() { return MODE_LABEL[mode]; },
    get storageOk() { return ok; },
    /** "上次用的": the newest library of the list at load time, unless it is the one in use now. */
    lastId() { return lastAtLoad && lastAtLoad !== userId ? lastAtLoad : null; },
    lastAtLoad() { return lastAtLoad; },
    history() { return hist.items.slice(); },
    /** Use `id` for this page load (from the next conversation on). Never stored as a default. */
    adopt(id) {
      if (!validId(id)) return false;
      if (id !== userId) mode = id === lastAtLoad ? 'resumed' : 'manual';
      userId = id;
      return true;
    },
    /** A conversation was started with `id`: remember it in this browser's list (re-read first: other tabs). */
    noteUsed(id = userId) {
      if (!ok || !validId(id)) return;
      try {
        const s = storage();
        const cur = parseHistory(s.getItem(HISTORY_KEY));
        hist = { items: touch(cur.items, id, now()), legacy_seen: cur.legacy_seen ?? hist.legacy_seen };
        s.setItem(HISTORY_KEY, serializeHistory(hist));
      } catch { /* storage went away: the list is only a convenience */ }
    },
  };
}
