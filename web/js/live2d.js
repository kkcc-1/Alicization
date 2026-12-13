// live2d.js - 2.5D character controller powered by @livliv-dev/player (Apache-2.0, WebGL2, zero external deps)
// with bundled default character Kujira (p01, CC BY-NC-SA 4.0). ES module, no bundler.
//
//   const ch = await Character.load({ canvas });                 // loads web/vendor/livliv/index.js on demand
//   ch.start();                                                  // page/PiP-owned rAF clock (pauses when hidden)
//   ch.attachAudio(engine.audioContext, engine.playbackNode);    // AnalyserNode tap -> mouthOpen driver
//   ch.setEmotion('joy');                                        // joy / anger / sadness / surprise / null
//
// Why Character drives its own clock via `player.draw(dt)` instead of `player.play()`:
//   1. `setClockWindow(win)` lets the canvas move into a Document Picture-in-Picture always-on-top window
//      and keep animating from that window's rAF even while the main browser tab is hidden.
//   2. `step(dtMs)` supports deterministic manual stepping in headless verification probes and tests.
//   3. Lip sync reuses the page's own AudioContext via `createLipSyncTap` (no second AudioContext / mic AGC).

function staticBase(name, fallback) {
  const m = typeof document !== 'undefined' ? document.querySelector(`meta[name="${name}"]`) : null;
  const c = m ? m.getAttribute('content') : '';
  return c ? new URL(c, document.baseURI) : new URL(fallback, import.meta.url);
}

const VENDOR_BASE = staticBase('alice-vendor-base', '../vendor/');
export const DEFAULT_MODEL_URL = new URL('kujira/model.json', staticBase('alice-assets-base', '../assets/')).href;
export const DEFAULT_EXPRESSIONS = { joy: 'smile', anger: 'angry', sadness: 'sad', surprise: 'surprised' };
export const FOCUS_PRESETS = {
  full: { x: 0, y: 0, zoom: 1.0, head: false },
  bust: { x: 0, y: 0, zoom: 1.08, head: false },
};
const DEFAULT_PARAM_IDS = [
  'angleX', 'angleY', 'angleZ',
  'eyeLOpen', 'eyeROpen', 'eyeBallX', 'eyeBallY',
  'browLY', 'browRY', 'mouthOpen', 'smile', 'vowel',
  'bodyX', 'bodyZ', 'breath',
];

let runtimePromise = null;

/** Load the vendored @livliv-dev/player ES module once (offline, no external CDN). */
export async function ensureRuntime() {
  if (!runtimePromise) {
    const url = new URL('livliv/index.js', VENDOR_BASE).href;
    runtimePromise = import(url).then((mod) => {
      if (!mod || typeof mod.Player !== 'function') {
        throw new Error('LivLiv vendor bundle did not export Player');
      }
      return mod;
    }).catch((err) => {
      runtimePromise = null;
      throw err;
    });
  }
  return runtimePromise;
}

/**
 * Tap an audio node with an AnalyserNode. The analyser's output stays unconnected, so the tap
 * never adds to what is heard; read() returns the time-domain RMS of the last fftSize samples.
 */
export function createLipSyncTap(audioContext, sourceNode, { fftSize = 1024 } = {}) {
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = fftSize;
  analyser.smoothingTimeConstant = 0;
  sourceNode.connect(analyser);
  const buf = new Float32Array(analyser.fftSize);
  return {
    analyser,
    read() {
      analyser.getFloatTimeDomainData(buf);
      let s = 0;
      for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
      const rms = Math.sqrt(s / buf.length);
      return { rms, db: rms > 0 ? 20 * Math.log10(rms) : -120 };
    },
    disconnect() { try { sourceNode.disconnect(analyser); } catch (e) { /* already gone */ } },
  };
}

/**
 * Resolve an optional character query override:
 *   - empty / 'kujira' -> bundled Kujira (p01) under the assets base
 *   - plain safe id (e.g. 'v05') -> local on-demand route `/characters/<id>/model.json`
 *   - relative or absolute URL -> validated scheme (`http:`, `https:`, `blob:`), same-origin by default
 */
export function resolveCharacterModelUrl(override, { allowCrossOrigin = false } = {}) {
  if (!override || typeof override !== 'string') return DEFAULT_MODEL_URL;
  const trimmed = override.trim();
  if (!trimmed) return DEFAULT_MODEL_URL;
  if (trimmed.toLowerCase() === 'kujira') return DEFAULT_MODEL_URL;
  const base = typeof document !== 'undefined' ? document.baseURI : import.meta.url;
  if (/^[a-zA-Z0-9_-]+$/.test(trimmed)) {
    return new URL(`/characters/${trimmed}/model.json`, base).href;
  }
  const resolved = new URL(trimmed, base);
  if (resolved.protocol !== 'http:' && resolved.protocol !== 'https:' && resolved.protocol !== 'blob:') {
    throw new Error(`Unsupported character model URL scheme: ${resolved.protocol}`);
  }
  if (
    !allowCrossOrigin
    && resolved.protocol !== 'blob:'
    && typeof location !== 'undefined'
    && location.origin
    && location.origin !== 'null'
    && resolved.origin !== location.origin
  ) {
    throw new Error(`Cross-origin character model URL is disabled on this page: ${resolved.origin}`);
  }
  return resolved.href;
}

export class Character extends EventTarget {
  /**
   * @param {object} o
   * @param {HTMLCanvasElement} o.canvas  sized by the page's CSS; backing store follows devicePixelRatio
   * @param {string|URL|Blob|FileList|Record<string,Blob>} [o.modelUrl]  folder, model.json, or .livliv package
   * @param {Record<string,string>} [o.expressions]  emotion -> LivLiv expression id
   * @param {'frame'|'whole'|'knee'|'contain'|'cover'} [o.fit]  LivLiv view.fit (contain->frame, cover->whole)
   * @param {'full'|'bust'|object} [o.focus]  preset name or { x, y, zoom, head, dx, dy }
   * @param {number} [o.zoom]  extra multiplier on the fitted scale
   * @param {boolean} [o.eyeBlink]  default true
   * @param {boolean} [o.idleMotion]  default true
   * @param {'page'|'canvas'|false} [o.followPointer]  default false
   * @param {object} [o.lipSync]  {minDb:-40, maxDb:-10, gamma:1.2, attackMs:30, releaseMs:120}
   * @param {object} [o.runtime]  optional injected runtime module (for unit tests)
   */
  static async load({
    canvas,
    modelUrl = DEFAULT_MODEL_URL,
    expressions = DEFAULT_EXPRESSIONS,
    fit = 'frame',
    focus = 'full',
    zoom = 1,
    eyeBlink = true,
    idleMotion = true,
    followPointer = false,
    lipSync = {},
    runtime = null,
  } = {}) {
    if (!canvas) throw new Error('Character.load: canvas is required');
    const mod = runtime || await ensureRuntime();
    const dpr = typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const player = new mod.Player(canvas, {
      autoplay: false,
      idle: idleMotion !== false,
      followPointer: followPointer === undefined ? false : followPointer,
      maxPixelRatio: dpr,
      renderWhenHidden: true,
    });
    let info;
    try {
      info = await player.load(modelUrl);
    } catch (err) {
      try { player.dispose(); } catch (e) { /* ignore */ }
      throw err;
    }
    const paramIds = mod.PARAM_RANGES ? Object.keys(mod.PARAM_RANGES) : DEFAULT_PARAM_IDS.slice();
    return new Character(mod, player, info, {
      canvas, expressions, fit, focus, zoom, eyeBlink, idleMotion, lipSync, paramIds,
    });
  }

  constructor(runtime, player, info, opts) {
    super();
    this.vendor = runtime;
    this.player = player;
    this.model = info;
    this.canvas = opts.canvas;
    this.destroyed = false;
    this.frames = 0;

    const size = Array.isArray(info?.size) && info.size.length >= 2 ? info.size : [1024, 1536];
    this.sourceWidth = size[0];
    this.sourceHeight = size[1];
    this.paramIds = opts.paramIds || DEFAULT_PARAM_IDS.slice();

    // Expressions: style-director emotion -> LivLiv expression id
    this.expressions = Object.assign({}, DEFAULT_EXPRESSIONS, opts.expressions || {});
    this.availableExpressions = new Set((info?.expressions || []).map((e) => e.id));
    this.emotion = null;

    // Lip sync. Measured on Alice-TTS output through the playback worklet: voiced 23 ms windows sit at
    // -18..-10 dBFS, inter-syllable dips at -35..-25, pauses below -60, so [-40, -10] maps cleanly to 0..1.
    this.lipSync = Object.assign({ minDb: -40, maxDb: -10, gamma: 1.2, attackMs: 30, releaseMs: 120 }, opts.lipSync || {});
    this.lipSyncEnabled = true;
    this.tap = null;
    this._mouth = 0;
    this._mouthOverride = null;
    this.level = { rms: 0, db: -120 };

    // Eye blink (LivLiv idle motion handles blinking automatically; when idleMotion is off, this fallback keeps
    // blinking alive if eyeBlinkEnabled is true).
    this.eyeBlinkEnabled = opts.eyeBlink !== false;
    this.idleMotionEnabled = opts.idleMotion !== false;
    this._blink = { phase: 'wait', t: 0, wait: 1500 + Math.random() * 2500, factor: 1 };

    // View.
    this.view = { fit: opts.fit || 'contain', focus: opts.focus || 'full', zoom: opts.zoom || 1, offsetX: 0, offsetY: 0 };
    this._dtMs = 16.7;

    // Register per-frame LivLiv driver for mouthOpen + fallback eyeBlink.
    this._removeDriver = this.player.use({
      order: 10,
      update: (frame) => {
        const P = frame.params;
        const m = this.mouth;
        if (m > 0 || this._mouthOverride !== null) {
          P.mouthOpen = this._mouthOverride !== null ? m : Math.max(P.mouthOpen || 0, m);
        }
        if (!this.eyeBlinkEnabled) {
          P.eyeLOpen = 1;
          P.eyeROpen = 1;
        } else if (!this.idleMotionEnabled && this._blink.factor < 1) {
          P.eyeLOpen = (P.eyeLOpen ?? 1) * this._blink.factor;
          P.eyeROpen = (P.eyeROpen ?? 1) * this._blink.factor;
        }
      },
    });

    this._running = false;
    this._raf = 0;
    this._lastTs = 0;
    this._frameBound = (ts) => this._frame(ts);
    this._clockWin = typeof window !== 'undefined' ? window : globalThis;
    this._onVisibility = () => {
      if (typeof window === 'undefined' || typeof document === 'undefined') return;
      if (this._clockWin !== window) return;
      if (document.hidden) this._pauseLoop(); else if (this._running) this._resumeLoop();
    };
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this._onVisibility);
    }
    this._ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => this.resize()) : null;
    if (this._ro && this.canvas) this._ro.observe(this.canvas);

    this.setEyeBlink(this.eyeBlinkEnabled);
    this.setIdleMotion(this.idleMotionEnabled);
    this._layout();
    this.resize();
  }

  // ------------------------------------------------------------------ status / lifecycle

  get status() {
    return { loaded: !this.destroyed, error: null, running: this._running, frames: this.frames, emotion: this.emotion };
  }
  get running() { return this._running; }
  /** Current mouth opening 0..1 (after smoothing / override). */
  get mouth() { return this._mouthOverride !== null ? this._mouthOverride : (this.lipSyncEnabled ? this._mouth : 0); }

  start() {
    if (this.destroyed || this._running) return;
    this._running = true;
    const isMainHidden = typeof window !== 'undefined' && typeof document !== 'undefined'
      && this._clockWin === window && document.hidden;
    if (!isMainHidden) this._resumeLoop();
  }

  /**
   * Drive the animation clock from another window (e.g. a Document Picture-in-Picture window that now
   * holds the canvas, so the character keeps animating while the page's tab is hidden). Pass `window`
   * (or null) to return to the page's own clock. Also re-fits the canvas to its new box.
   */
  setClockWindow(win) {
    const fallbackWin = typeof window !== 'undefined' ? window : globalThis;
    const next = win || fallbackWin;
    if (next === this._clockWin) { this.resize(); return; }
    this._pauseLoop();
    this._clockWin = next;
    const dpr = Math.min(next.devicePixelRatio || fallbackWin.devicePixelRatio || 1, 2);
    if ('maxPixelRatio' in this.player) this.player.maxPixelRatio = dpr;
    const isMainHidden = typeof window !== 'undefined' && typeof document !== 'undefined'
      && next === window && document.hidden;
    if (this._running && !isMainHidden) this._resumeLoop();
    this.resize();
  }

  stop() {
    this._running = false;
    this._pauseLoop();
  }

  destroy() {
    if (this.destroyed) return;
    this.stop();
    this.detachAudio();
    if (this._ro) this._ro.disconnect();
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this._onVisibility);
    }
    if (this._removeDriver) {
      try { this._removeDriver(); } catch (e) { /* ignore */ }
      this._removeDriver = null;
    }
    try { this.player.dispose({ release: true }); } catch (e) { /* ignore */ }
    this.destroyed = true;
  }

  _resumeLoop() {
    if (this._raf || typeof this._clockWin?.requestAnimationFrame !== 'function') return;
    this._lastTs = 0;
    this._raf = this._clockWin.requestAnimationFrame(this._frameBound);
  }

  _pauseLoop() {
    if (this._raf) {
      try { this._clockWin.cancelAnimationFrame(this._raf); } catch (e) { /* window closed */ }
      this._raf = 0;
    }
  }

  _frame(ts) {
    this._raf = 0;
    if (!this._running || this.destroyed) return;
    this._raf = this._clockWin.requestAnimationFrame(this._frameBound);
    let dt = this._lastTs ? ts - this._lastTs : 16.7;
    this._lastTs = ts;
    dt = Math.min(Math.max(dt, 0.001), 50);   // clamp after a hidden tab / long pause (matches LivLiv 0.05 s cap)
    this.step(dt);
  }

  /** Advance the character by dtMs and render one frame (called by the rAF loop; usable manually). */
  step(dtMs) {
    if (this.destroyed) return;
    const clamped = Math.min(Math.max(Number(dtMs) || 0, 0), 100);
    this._dtMs = clamped;
    this._updateMouth(clamped);
    if (!this.idleMotionEnabled) this._updateBlink(clamped);
    if (typeof this.player.draw === 'function') {
      this.player.draw(clamped / 1000);
    } else if (typeof this.player.resize === 'function') {
      this.player.resize();
    }
    this.frames++;
  }

  // ------------------------------------------------------------------ view

  resize() {
    if (this.destroyed) return;
    this._layout();
    if (!this._raf) this.step(0);
  }

  /** Change fit / focus / zoom / offset (CSS px) without reloading. */
  setView(partial) {
    Object.assign(this.view, partial || {});
    this._layout();
    if (!this._raf) this.step(0);
  }

  _layout() {
    const fo = this.view.focus;
    const preset = typeof fo === 'string' ? (FOCUS_PRESETS[fo] || FOCUS_PRESETS.full) : (fo || {});
    const rect = this.canvas && typeof this.canvas.getBoundingClientRect === 'function'
      ? this.canvas.getBoundingClientRect() : null;
    const cw = Math.max(1, (rect && rect.width) || this.canvas?.clientWidth || this.canvas?.width || 1);
    const ch = Math.max(1, (rect && rect.height) || this.canvas?.clientHeight || this.canvas?.height || 1);
    const x = (preset.x || 0) + (preset.dx || 0) + (this.view.offsetX || 0) / cw;
    // LivLiv view.y is y-up (positive moves character upward), whereas legacy dy/offsetY were CSS y-down.
    const y = (preset.y || 0) - (preset.dy || 0) - (this.view.offsetY || 0) / ch;
    const zoom = (preset.zoom || 1) * (this.view.zoom || 1);
    const head = Boolean(preset.head);
    const rawFit = this.view.fit;
    const fit = rawFit === 'whole' || rawFit === 'cover' ? 'whole'
      : rawFit === 'knee' ? 'knee'
      : 'frame';
    if (this.player && this.player.view) {
      this.player.view.x = x;
      this.player.view.y = y;
      this.player.view.zoom = zoom;
      this.player.view.head = head;
      this.player.view.fit = fit;
    }
  }

  // ------------------------------------------------------------------ emotion

  /** emotion: a key of `expressions` (joy / anger / sadness / surprise) or null for neutral. */
  setEmotion(emotion) {
    const e = emotion && (emotion in this.expressions) ? emotion : null;
    if (e === this.emotion) return;
    this.emotion = e;
    if (!e) {
      this.player.setExpression(null);
    } else {
      const targetId = this.expressions[e];
      const applied = this.player.setExpression(targetId);
      // Graceful fallback for on-demand characters that lack `surprised` (only Kujira p01 ships it natively):
      if (!applied) {
        this.player.setExpression(null);
        if (e === 'surprise' && typeof this.player.act === 'function') {
          try { this.player.act('hop', 0.65); } catch (err) { /* ignore */ }
        }
      }
    }
    this.dispatchEvent(new CustomEvent('emotion', { detail: { emotion: e } }));
  }

  // ------------------------------------------------------------------ lip sync

  /** Tap `sourceNode` (e.g. the engine's playback worklet node) for lip sync. */
  attachAudio(audioContext, sourceNode) {
    this.detachAudio();
    if (!audioContext || !sourceNode) return;
    this.tap = createLipSyncTap(audioContext, sourceNode, { fftSize: 1024 });
  }

  detachAudio() {
    if (this.tap) { this.tap.disconnect(); this.tap = null; }
    this.level = { rms: 0, db: -120 };
  }

  setLipSync(enabled) { this.lipSyncEnabled = !!enabled; }

  /** Manual mouth override 0..1 (tests / demos); null returns control to lip sync. */
  setMouth(value) {
    this._mouthOverride = value === null || value === undefined ? null : Math.min(1, Math.max(0, +value || 0));
  }

  _updateMouth(dtMs) {
    let target = 0;
    if (this.tap && this.lipSyncEnabled) {
      this.level = this.tap.read();
      const o = this.lipSync;
      target = Math.min(1, Math.max(0, (this.level.db - o.minDb) / (o.maxDb - o.minDb)));
      if (o.gamma && o.gamma !== 1) target = Math.pow(target, o.gamma);
    }
    const tau = target > this._mouth ? this.lipSync.attackMs : this.lipSync.releaseMs;
    const k = tau > 0 && dtMs > 0 ? 1 - Math.exp(-dtMs / tau) : (dtMs > 0 ? 1 : 0);
    this._mouth += (target - this._mouth) * k;
    if (this._mouth < 0.002) this._mouth = 0;
  }

  // ------------------------------------------------------------------ eye blink & idle motion

  setEyeBlink(enabled) {
    this.eyeBlinkEnabled = !!enabled;
    if (!enabled) this._blink.factor = 1;
    if (this.player && typeof this.player.setTuning === 'function') {
      try { this.player.setTuning({ blink: enabled ? null : 0 }); } catch (e) { /* ignore */ }
    }
  }

  _updateBlink(dtMs) {
    const b = this._blink;
    if (!this.eyeBlinkEnabled || dtMs <= 0) return;
    b.t += dtMs;
    switch (b.phase) {
      case 'wait':
        if (b.t >= b.wait) { b.phase = 'closing'; b.t = 0; }
        b.factor = 1;
        break;
      case 'closing':
        b.factor = Math.max(0, 1 - b.t / 70);
        if (b.t >= 70) { b.phase = 'closed'; b.t = 0; }
        break;
      case 'closed':
        b.factor = 0;
        if (b.t >= 40) { b.phase = 'opening'; b.t = 0; }
        break;
      default:
        b.factor = Math.min(1, b.t / 110);
        if (b.t >= 110) { b.phase = 'wait'; b.t = 0; b.wait = 2000 + Math.random() * 3500; }
        break;
    }
  }

  playIdle() { this.setIdleMotion(true); }
  stopIdle() { this.setIdleMotion(false); }

  setIdleMotion(enabled) {
    this.idleMotionEnabled = !!enabled;
    if (this.player) this.player.idle = this.idleMotionEnabled;
    if (!this.idleMotionEnabled) {
      this._blink.phase = 'wait';
      this._blink.t = 0;
      this._blink.factor = 1;
    }
  }
}
