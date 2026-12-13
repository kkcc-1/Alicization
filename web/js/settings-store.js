// The page's settings in localStorage. Only the keys the user set are stored (SETTINGS_KEY), so for every key a
// returning user never touched the page uses its current default, and the playback start gate can follow the
// server's advertisement (session.created audio.output.prebuffer_ms, engine.js). A key counts as set once the user
// changes it (settings panel, a reply-language button, the translation switch), also when the new value equals the
// default; reset(key) forgets it.
//
// The v1 page (LEGACY_KEY) stored the whole merged object, defaults included, whenever any setting changed, so its
// users stayed pinned to the defaults of that day. On the first load without SETTINGS_KEY the v1 values are migrated
// once: values equal to the v1 page's defaults (V1_DEFAULTS) are dropped (they cannot be told apart from "never
// set"), every other value is kept as set by the user. LEGACY_KEY is read, never written or removed (an older page
// that is still open keeps working).
//
// Pure logic (no DOM): browser checks.

export const SETTINGS_KEY = 'alicization.settings.v2';
export const LEGACY_KEY = 'alicization.settings.v1';
// The defaults of the last page that wrote LEGACY_KEY (web/js/main.js before the v2 key). Frozen: later default
// changes go into the page's own defaults, never here.
export const V1_DEFAULTS = Object.freeze({
  aec: true, ns: true, agc: false, prebufferMs: 400, lipSync: true, idle: true, persona: '', serverUrl: '',
  replyLanguage: 'ja', inputLanguage: 'auto', spatialEnabled: false, spatialAzimuthDeg: 0, spatialDistanceM: 0.6,
  spatialOrbit: false, showTranslation: null,
});

const hasOwn = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

/** Stored text -> a plain object, or null (missing, malformed, not an object). */
export function parseStored(raw) {
  let o = null;
  try { o = raw ? JSON.parse(raw) : null; } catch { o = null; }
  return o && typeof o === 'object' && !Array.isArray(o) ? o : null;
}

/** A v1 object -> the entries to keep as set by the user: every value that differs from the v1 default of its key
 *  (keys v1 did not know are kept as they are). */
export function migrateV1(v1, oldDefaults = V1_DEFAULTS) {
  const out = {};
  for (const [k, v] of Object.entries(v1 || {})) {
    if (hasOwn(oldDefaults, k) && Object.is(v, oldDefaults[k])) continue;
    out[k] = v;
  }
  return out;
}

/**
 * opts.storage: () => Storage (may throw: storage blocked -> settings live in memory only for this load);
 * opts.defaults: the page's defaults.
 *
 * Returns { values, isUserSet(key), userSet, set(key, value), reset(key), save() }. `values` is the merged object
 * ({...defaults, ...stored}) the page reads; change it through set() / reset(), which save at once.
 */
export function createSettingsStore({ storage = () => globalThis.localStorage, defaults = {} } = {}) {
  let stored = {};
  try {
    const s = storage();
    const cur = parseStored(s.getItem(SETTINGS_KEY));
    if (cur) {
      stored = cur;
    } else {
      const legacy = parseStored(s.getItem(LEGACY_KEY));
      if (legacy) {
        stored = migrateV1(legacy);
        // Once: later loads read SETTINGS_KEY only. A failed write (quota full) keeps the migrated values for this
        // load; the migration simply runs again on the next one.
        try { s.setItem(SETTINGS_KEY, JSON.stringify(stored)); } catch { /* keep the migrated `stored` */ }
      }
    }
  } catch { stored = {}; }
  const userSet = new Set(Object.keys(stored));
  const values = { ...defaults, ...stored };

  function save() {
    const out = {};
    for (const k of userSet) out[k] = values[k];
    try { storage().setItem(SETTINGS_KEY, JSON.stringify(out)); return true; } catch { return false; }   // private mode
  }

  return {
    values,
    isUserSet: (key) => userSet.has(key),
    get userSet() { return Array.from(userSet); },
    /** The user chose `value` for `key` (stored even when it equals the default). */
    set(key, value) { values[key] = value; userSet.add(key); return save(); },
    /** Forget `key`: back to the page default, not stored. */
    reset(key) {
      if (hasOwn(defaults, key)) values[key] = defaults[key]; else delete values[key];
      userSet.delete(key);
      return save();
    },
    save,
  };
}
