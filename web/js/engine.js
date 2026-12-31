// engine.js - Alicization browser engine (protocol alicization.v0).
// ES module, no DOM access: everything the page needs is exposed through getters and events, so
// the same engine drives the debug page and the designed UI.
//
//   * WebSocket: JSON events in both directions, 20-byte-header PCM16 binary frames.
//   * Uplink: 80 ms / 1280-sample 16 kHz packets from the capture worklet -> kind=0 frames.
//   * Downlink: kind=1 frames are accepted only if epoch == current epoch AND audio_handle ==
//     the current response's handle; everything else is dropped and counted.
//   * Playback acks: progress every 200 ms while rendering, final ack after the 15 ms cancel
//     fade-out (reason=cancel) or when the queue drains after response.done (reason=ended,
//     followed by playback.ended). rendered_samples always comes from the playback worklet.
//
// Events (CustomEvent, payload in `detail`):
//   ws               {state, detail}            socket state: connecting / open / closed (detail = url / reason)
//   session.info     {brains, personas, translate, event}  session.created's optional blocks (null on older servers);
//                                              fired before the first session.update (see setSessionFields)
//   session          {sessionId, instanceId, resumedFrom}   session.created accepted
//   session.updated  raw session.updated event (brain / persona / user status on newer servers)
//   running          {running}                  start() / stop()
//   audio            {context, playbackNode}    AudioContext + playback worklet node created (null on stop)
//   state            {ws, input, gen, play, source}  effective state lights (server-reported or derived)
//   level            {rms, peak, db}            mic level, once per uplink packet (12.5 Hz)
//   user             {turnId, text, status, revision, change}   user transcript item created / updated
//   assistant        {...record, phase, change} response record snapshot (change: created/text/style/status/played)
//   style            {responseId, clauseIndex, emotion, events, text, reason}
//   response.start   {responseId, record}       response.created
//   response.audio   {responseId, record}       first accepted downlink frame
//   response.end     {responseId, record, status}  response.done (generation finished; audio may still play)
//   playback.start   {responseId, record}       worklet started rendering the response
//   playback.end     {responseId, record, reason, rendered}  final ack sent (reason ended / cancel)
//   cancel           {responseId, record, cancelId, cancelledEpoch, newEpoch, silent, reason, sinceOnsetMs}
//                    silent: response.cancelled_before_audio (nothing was played); sinceOnsetMs: playback.cancel's
//                    since_onset_ms (server: user speech onset -> cancel), null from servers without it
//   translation      {responseId, record, status, text, truncated, ms, model}   response.translation (servers with
//                                              a translate section; may come before or after response.done)
//   latency          {responseId, id, turnId, status, brain, createdToFirstFrameMs, firstFrameToRenderMs,
//                     speechStoppedToRenderMs, cancelToFinalAckMs, sinceOnsetMs, silentCancel, timing}   per-response
//                     timing row changed (cancelToFinalAckMs = the client-side fade, ~0; sinceOnsetMs = how long
//                     after the user started talking the server cancelled)
//   log              {t, dir, type, detail}
//   error            {source, message, code?, responseId?}
//
// Playback buffer (options prebufferMs / rebufferMs: the worklet's start gate and its rebuffer gate after an underrun):
//   a server may advertise its own in session.created.audio.output.prebuffer_ms / rebuffer_ms (serving.audio_*_ms).
//   With prebufferFromServer / rebufferFromServer (default false: the options always apply, as before) the session's
//   advertised value replaces the option while that session lasts; a page passes false for a value its user set.
//   playbackBuffer reports the values in effect and where they came from.
//
// Response record (engine.records / currentResponse / 'assistant' detail): {id, handle, epoch, turnId,
//   brain (response.created.brain, when the server has a brain registry), replyLanguage (response.created),
//   translation ({status, text, truncated} once response.translation arrived),
//   text, finalText, clauses: [{index, text, emotion, events}], status (streaming | completed | cancelled |
//   failed | truncated), cancelled, finalSent, finalReason, rendered (44.1 kHz samples), createdAt,
//   firstFrameAt, firstRenderWall, speechStoppedAt, cancelAt, finalAt, sinceOnsetMs, silentCancel, cancelReason, timing}.
//   phase (derived, on event snapshots): generating | speaking | done | interrupted | dropped (cancelled before any
//   audio: response.cancelled_before_audio).

export const PROTOCOL = 'alicization.v0';
export const UPLINK_RATE = 16000;
export const UPLINK_FRAME_MS = 80;
export const UPLINK_FRAME_SAMPLES = 1280;
export const DOWNLINK_RATE = 44100;
const HEADER_BYTES = 20;
const KIND_UPLINK = 0;
const KIND_DOWNLINK = 1;
const ACK_INTERVAL_MS = 200;
const CANCEL_FADE_MS = 15;
const LOG_MAX = 200;
const MAX_RESPONSE_RECORDS = 64;
const WORKLETS = new URL('../worklets/', import.meta.url);

// Non-protocol diagnostic events the server emits (protocol.md decision 13). They are logged and,
// where useful, folded into records; they are NOT counted as unknown.
const DIAGNOSTIC_EVENTS = new Set([
  'turn.end', 'input.revision', 'overlap.decision', 'turn.probe', 'turn.hold', 'turn.backchannel', 'response.first_token', 'response.text_done',
  'response.first_audio', 'response.audio_complete', 'response.cancelled_before_audio', 'tts.clause_done',
  'interrupt.settled', 'playback.settled', 'style.render', 'turn.d3_miss', 'turn.d3_disabled',
  // controller.resume (servers with it on): the turn-close decision and a dropped held reply
  'resume.decision', 'resume.decision_wait', 'resume.discarded',
  // agent harness diagnostics (servers with controller.harness.enabled)
  'harness.action', 'harness.tool_calls', 'harness.tool_result', 'harness.ack_suppressed',
  // the canvas panel's own actions, answered (servers with controller.harness.canvas.enabled)
  'canvas.action',
  // addressee gate diagnostics (servers with controller.addressee.enabled)
  'addressee.decision', 'addressee.timeout', 'addressee.wait', 'addressee.too_late', 'addressee.t0_check', 'turn.answer',
]);
// Agent-harness panel snapshots -> engine event 'harness' {kind, data}
const HARNESS_PANELS = { 'harness.tasks': 'tasks', 'harness.permissions': 'permissions', 'harness.notifications': 'notifications' };

const now = () => performance.now();

function parseHeader(buf) {
  if (!(buf instanceof ArrayBuffer) || buf.byteLength < HEADER_BYTES) return null;
  const dv = new DataView(buf);
  return {
    kind: dv.getUint8(0), reserved: dv.getUint8(1), epoch: dv.getUint16(2, true),
    handle: dv.getUint32(4, true), seq: dv.getUint32(8, true),
    startSample: dv.getUint32(12, true), nSamples: dv.getUint32(16, true),
  };
}

function writeHeader(dv, kind, epoch, handle, seq, startSample, nSamples) {
  dv.setUint8(0, kind);
  dv.setUint8(1, 0);
  dv.setUint16(2, epoch & 0xffff, true);
  dv.setUint32(4, handle >>> 0, true);
  dv.setUint32(8, seq >>> 0, true);
  dv.setUint32(12, startSample >>> 0, true);
  dv.setUint32(16, nSamples >>> 0, true);
}

function summarize(obj) {
  const parts = [];
  for (const k of Object.keys(obj)) {
    if (k === 'type' || k === 'instance_id') continue;
    const v = obj[k];
    if (v && typeof v === 'object') parts.push(k + '=' + JSON.stringify(v).slice(0, 80));
    else if (typeof v === 'string') parts.push(k + '=' + (v.length > 40 ? v.slice(0, 40) + '…' : v));
    else parts.push(k + '=' + v);
  }
  return parts.join(' ');
}

function pickSettings(ts) {
  const out = {};
  for (const k of ['echoCancellation', 'noiseSuppression', 'autoGainControl', 'sampleRate', 'sampleSize', 'channelCount', 'latency']) {
    if (ts && ts[k] !== undefined) out[k] = ts[k];
  }
  return out;
}

const MAX_BUFFER_MS = 2000;   // protocol.py AUDIO_BUFFER_MAX_MS (the settings field's max as well)

/** session.created audio.output -> {prebufferMs, rebufferMs} (ms, or null for a key it does not carry), or null when
 *  it advertises neither (servers without serving.audio_prebuffer_ms / audio_rebuffer_ms). Bad values are ignored. */
export function parseServerBuffer(output) {
  if (!output || typeof output !== 'object') return null;
  const ms = (v) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= MAX_BUFFER_MS ? v : null);
  const pre = ms(output.prebuffer_ms), re = ms(output.rebuffer_ms);
  return pre === null && re === null ? null : { prebufferMs: pre, rebufferMs: re };
}

export class DuplexEngine extends EventTarget {
  constructor(options = {}) {
    super();
    // brain / personaId: optional session.update fields of servers with a brain registry / persona cards
    // (PLAN desk §3.2); left empty for older servers. personaExplicit: send persona "" (= drop the custom
    // persona, back to persona_id) instead of omitting the field.
    this.options = Object.assign({ wsPath: '/ws', persona: '', replyLanguage: '', inputLanguage: '', aec: true, ns: true, agc: false, prebufferMs: 0, rebufferMs: 400,
                                   prebufferFromServer: false, rebufferFromServer: false,
                                   brain: '', personaId: '', personaExplicit: false, micMuted: false,
                                   spatialEnabled: false, spatialAzimuthDeg: 0, spatialDistanceM: 0.6, spatialOrbitRpm: 0,
                                   ttsEmotion: true,
                                   translate: null }, options);   // translate: null = leave the server's default
    this.s = {
      running: false,
      ctx: null, stream: null, source: null, captureNode: null, playNode: null,
      pannerNode: null, spatialConnected: false, spatialOrbitTimer: null, spatialAzimuthCur: 0,
      deviceRate: 0, trackSettings: null, requested: null,
      ws: null, wsState: 'closed', wsDetail: '', reconnectTimer: null, reconnectDelay: 1000, connects: 0,
      sessionId: null, instanceId: null, lastInstanceId: null, serverAudio: null, protoMismatch: null,
      serverBuffer: null,            // {prebufferMs, rebufferMs} advertised by the current session (null: none)
      playConfig: null,              // [prebufferSamples, rebufferSamples] the playback worklet was last given
      epoch: 0,
      current: null,                 // record of the response whose frames we accept
      responses: new Map(),          // response_id -> record (insertion order = creation order)
      userItems: new Map(),          // turn_id -> {turnId, text, status, revision}
      lastResponse: null,            // {id, epoch, rendered} for resume
      pendingTurn: null,             // {stoppedAt, atSample} from speech_stopped, consumed by response.created
      uplinkSeq: 0,
      captured: { outputSamples: 0, inputSamples: 0, packets: 0, sent: 0, dropped: 0, rms: 0, peak: 0,
                  startWall: 0, firstWall: 0, firstOut: 0, lastWall: 0, lastTime: 0 },
      downlink: { accepted: 0, acceptedSamples: 0, lastAt: 0,
                  dropped: { epoch: 0, handle: 0, kind: 0, noResponse: 0, bad: 0 } },
      eventsDropped: { instance: 0, unknown: 0, bad: 0 },
      snap: null, snapWall: 0, snapBase: null, playStartWall: 0,
      acks: { sent: 0, dropped: 0, progress: 0, last: null, lastEnded: null },
      renderedTotal: 0,
      renderedMirror: new Map(),     // response_id -> latest rendered_samples known on the main thread
      serverState: { input: null, gen: null, play: null },
      derived: { input: 'silence', gen: 'idle', play: 'idle' },
      log: [],
      ackTimer: null,
    };
    this._pendingQueries = new Map();
    this._lastState = null;
    this._onPlayMessage = (e) => this.onPlayMessage(e.data);
    this._onCaptureMessage = (e) => this.onCaptureMessage(e.data);
  }

  // ------------------------------------------------------------------ public surface

  get running() { return this.s.running; }
  get audioContext() { return this.s.ctx; }
  get playbackNode() { return this.s.playNode; }
  get captureNode() { return this.s.captureNode; }
  get log() { return this.s.log; }
  get records() { return Array.from(this.s.responses.values()); }
  get userItems() { return Array.from(this.s.userItems.values()); }
  get currentResponse() { return this.s.current; }
  get sessionId() { return this.s.sessionId; }
  get instanceId() { return this.s.instanceId; }
  get epoch() { return this.s.epoch; }
  /** The playback start / rebuffer gate in effect: {prebufferMs, rebufferMs, prebufferSource, rebufferSource}
   *  (source 'server': the session's advertisement, 'client': the options). */
  get playbackBuffer() {
    const pre = this._bufferMs('prebuffer'), re = this._bufferMs('rebuffer');
    return { prebufferMs: pre.ms, rebufferMs: re.ms, prebufferSource: pre.source, rebufferSource: re.source };
  }
  /** True while a response is in flight (generating or playing): response.cancel would do something. */
  get canCancel() { const c = this.s.current; return !!(c && !c.finalSent); }

  /**
   * Effective state lights. `input` is the server's VAD state when it has reported one (every
   * speech_started / speech_stopped carries it); `gen` and `play` are always client-derived: the
   * server only attaches its state fields to a handful of events, so between them its values are
   * stale (e.g. gen stays "requested" through the whole text stream), whereas the client sees every
   * response event and owns the playback worklet. The raw server fields stay in `serverState`.
   */
  get state() {
    const S = this.s;
    const out = { ws: S.wsState, source: { input: 'client', gen: 'client', play: 'client' } };
    for (const k of ['input', 'gen', 'play']) out[k] = S.derived[k] || '-';
    if (S.serverState.input) { out.input = S.serverState.input; out.source.input = 'server'; }
    return out;
  }

  /** Last server-reported {input, gen, play} (diagnostic; see `state`). */
  get serverState() { return Object.assign({}, this.s.serverState); }

  get latency() { return this.records.slice(-20).map((r) => this.latencyRow(r)); }

  // ------------------------------------------------------------------ opt-in client 360° HRTF spatial audio
  // Strictly default OFF: direct `playNode -> ctx.destination` keeps zero overhead and speaker AEC intact.
  // When opted in (headphones only), inserts a Web Audio PannerNode(panningModel='HRTF') without altering
  // mono PCM16 wire framing, playback ACK accounting, or Live2D lip-sync tapped directly off playNode.
  setSpatialPose(partial = {}) {
    const o = this.options;
    if (partial.enabled !== undefined) o.spatialEnabled = !!partial.enabled;
    if (partial.azimuthDeg !== undefined && Number.isFinite(Number(partial.azimuthDeg))) {
      o.spatialAzimuthDeg = ((Number(partial.azimuthDeg) + 180) % 360 + 360) % 360 - 180;
    }
    if (partial.distanceM !== undefined && Number.isFinite(Number(partial.distanceM))) {
      o.spatialDistanceM = Math.min(3.0, Math.max(0.25, Number(partial.distanceM)));
    }
    if (partial.orbitRpm !== undefined && Number.isFinite(Number(partial.orbitRpm))) {
      o.spatialOrbitRpm = Math.min(12.0, Math.max(0.0, Number(partial.orbitRpm)));
    }
    this.s.spatialAzimuthCur = o.spatialAzimuthDeg;
    this._applySpatialGraph();
    this._emit('spatial', {
      enabled: !!o.spatialEnabled,
      azimuthDeg: o.spatialAzimuthDeg,
      distanceM: o.spatialDistanceM,
      orbitRpm: o.spatialOrbitRpm,
    });
  }

  _updatePannerCoords(azimuthDeg, distanceM, smooth = true) {
    const S = this.s;
    const p = S.pannerNode;
    const ctx = S.ctx;
    if (!p || !ctx) return;
    const rad = (azimuthDeg * Math.PI) / 180;
    const x = distanceM * Math.sin(rad);
    const z = -distanceM * Math.cos(rad);
    const t = ctx.currentTime;
    if (p.positionX && typeof p.positionX.setTargetAtTime === 'function') {
      if (smooth) {
        p.positionX.setTargetAtTime(x, t, 0.03);
        p.positionY.setTargetAtTime(0, t, 0.03);
        p.positionZ.setTargetAtTime(z, t, 0.03);
      } else {
        p.positionX.setValueAtTime(x, t);
        p.positionY.setValueAtTime(0, t);
        p.positionZ.setValueAtTime(z, t);
      }
    } else if (typeof p.setPosition === 'function') {
      p.setPosition(x, 0, z);
    }
  }

  _syncSpatialOrbit() {
    const S = this.s;
    if (S.spatialOrbitTimer) { clearInterval(S.spatialOrbitTimer); S.spatialOrbitTimer = null; }
    const rpm = Number(this.options.spatialOrbitRpm) || 0;
    if (!this.options.spatialEnabled || !S.running || !S.pannerNode || rpm <= 0) return;
    const stepMs = 50;
    const degPerTick = (rpm * 360 * stepMs) / 60000;
    S.spatialOrbitTimer = setInterval(() => {
      if (!this.options.spatialEnabled || !S.pannerNode || !S.ctx) return;
      S.spatialAzimuthCur = ((S.spatialAzimuthCur + degPerTick + 180) % 360 + 360) % 360 - 180;
      this._updatePannerCoords(S.spatialAzimuthCur, this.options.spatialDistanceM, true);
    }, stepMs);
  }

  _applySpatialGraph() {
    const S = this.s;
    const ctx = S.ctx;
    const play = S.playNode;
    if (!ctx || !play) {
      if (S.spatialOrbitTimer) { clearInterval(S.spatialOrbitTimer); S.spatialOrbitTimer = null; }
      return;
    }
    const wantOn = !!this.options.spatialEnabled && typeof ctx.createPanner === 'function';
    if (wantOn) {
      if (!S.pannerNode) {
        const p = ctx.createPanner();
        p.panningModel = 'HRTF';
        p.distanceModel = 'inverse';
        p.refDistance = 0.5;
        p.maxDistance = 10;
        p.rolloffFactor = 1.0;
        p.coneInnerAngle = 360;
        const l = ctx.listener;
        if (l) {
          if (l.forwardX) {
            l.forwardX.value = 0; l.forwardY.value = 0; l.forwardZ.value = -1;
            l.upX.value = 0; l.upY.value = 1; l.upZ.value = 0;
          } else if (typeof l.setOrientation === 'function') {
            l.setOrientation(0, 0, -1, 0, 1, 0);
          }
        }
        S.pannerNode = p;
      }
      if (!S.spatialConnected) {
        // Disconnect only destination edge so Live2D lip-sync tap on playNode stays intact.
        try { play.disconnect(ctx.destination); } catch (e) { /* ignore */ }
        play.connect(S.pannerNode);
        S.pannerNode.connect(ctx.destination);
        S.spatialConnected = true;
      }
      this._updatePannerCoords(S.spatialAzimuthCur, this.options.spatialDistanceM, false);
      this._syncSpatialOrbit();
    } else {
      if (S.spatialOrbitTimer) { clearInterval(S.spatialOrbitTimer); S.spatialOrbitTimer = null; }
      if (S.spatialConnected && S.pannerNode) {
        try { play.disconnect(S.pannerNode); } catch (e) { /* ignore */ }
        try { S.pannerNode.disconnect(ctx.destination); } catch (e) { /* ignore */ }
        play.connect(ctx.destination);
        S.spatialConnected = false;
      }
    }
  }

  /**
   * Change settings. wsPath / aec / ns / agc apply at the next start (mic constraints are fixed
   * for the life of a track); persona is re-announced to a live session; prebufferMs reaches the
   * running playback worklet immediately.
   */
  updateSettings(partial) {
    const prev = Object.assign({}, this.options);
    Object.assign(this.options, partial || {});
    const S = this.s;
    if (S.running && S.playNode && partial && (partial.prebufferMs !== undefined || partial.rebufferMs !== undefined
        || partial.prebufferFromServer !== undefined || partial.rebufferFromServer !== undefined)) {
      this._postPlayConfig();
    }
    const changed = (k) => partial[k] !== undefined && partial[k] !== prev[k];
    const reannounce = partial && (changed('persona') || changed('personaId') || changed('brain') || changed('personaExplicit')
      || changed('replyLanguage') || changed('inputLanguage') || changed('ttsEmotion')
      || changed('prebufferMs') || changed('prebufferFromServer'));
    if (S.running && S.instanceId && reannounce) {
      this.sendSessionUpdate(null);
    }
  }

  /**
   * Set session.update fields without re-announcing (used from a 'session.info' listener, which runs
   * synchronously before the first session.update of a session is sent).
   */
  setSessionFields(partial) { Object.assign(this.options, partial || {}); }

  /**
   * Mic mute: the uplink keeps flowing at the same cadence but carries silence, so the server's clock,
   * VAD and endpointing see a quiet user instead of a stalled stream; the session stays open.
   */
  setMicMuted(muted) {
    this.options.micMuted = !!muted;
    const S = this.s;
    if (S.stream) for (const t of S.stream.getAudioTracks()) t.enabled = !muted;
    this.logEntry('sys', 'mic', muted ? 'muted (uplink carries silence)' : 'unmuted');
  }
  get micMuted() { return !!this.options.micMuted; }

  /**
   * Reply translation on / off (servers with a translate section; session.update.translate). Sent at once to a live
   * session as a session.update carrying only this field; kept for the session.update of a reconnect.
   */
  setTranslate(enabled) {
    this.options.translate = !!enabled;
    const S = this.s;
    if (S.running && S.instanceId) this.sendJson({ type: 'session.update', instance_id: S.instanceId, translate: { enabled: !!enabled } });
  }

  // Agent-harness panel actions (ignored by servers without the harness: they answer with an error event).
  stopTask(taskId) {
    return this.sendJson({ type: 'task.stop', instance_id: this.s.instanceId, task_id: String(taskId) });
  }

  // Addressee gate: answer an utterance it did not answer (turn.not_addressed). Older servers answer with an error.
  answerTurn(turnId) {
    return this.sendJson({ type: 'turn.answer', instance_id: this.s.instanceId, turn_id: String(turnId) });
  }

  respondPermission(requestId, decision) {
    if (decision !== 'allow' && decision !== 'deny') throw new Error('decision must be allow or deny');
    return this.sendJson({ type: 'permission.respond', instance_id: this.s.instanceId, request_id: String(requestId), decision: decision });
  }

  cancelResponse() {
    const S = this.s;
    const msg = { type: 'response.cancel', instance_id: S.instanceId };
    if (S.current && !S.current.finalSent) msg.response_id = S.current.id;
    this.sendJson(msg);
  }

  /** Append a page-level entry to the engine log (dir: 'sys' | 'err'). */
  addLog(dir, type, detail) { this.logEntry(dir, type, detail); }

  // Diagnostic / test helpers (used by window.__alicizationTest).
  injectDownlink(buf) {
    if (ArrayBuffer.isView(buf)) buf = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    this.onDownlink(buf);
  }
  injectEvent(obj) { this.onServerEvent(typeof obj === 'string' ? JSON.parse(obj) : obj); }
  getRendered(responseId) { const m = this.s.renderedMirror; return m.has(responseId) ? m.get(responseId) : 0; }
  queryPlayback() {
    return new Promise((resolve) => {
      if (!this.s.playNode) { resolve(null); return; }
      const tag = 'q' + Math.random().toString(36).slice(2);
      this._pendingQueries.set(tag, resolve);
      this.s.playNode.port.postMessage({ type: 'query', tag: tag });
    });
  }

  // ------------------------------------------------------------------ events / log

  _emit(name, detail) { this.dispatchEvent(new CustomEvent(name, { detail: detail })); }

  logEntry(dir, type, detail) {
    const e = { t: now(), dir: dir, type: type, detail: detail === undefined ? '' : String(detail) };
    const L = this.s.log;
    L.push(e);
    if (L.length > LOG_MAX) L.splice(0, L.length - LOG_MAX);
    if (dir === 'err') console.warn('[alice]', type, e.detail);
    this._emit('log', e);
  }

  _syncState() {
    const st = this.state;
    const p = this._lastState;
    if (!p || p.input !== st.input || p.gen !== st.gen || p.play !== st.play || p.ws !== st.ws) {
      this._lastState = st;
      this._emit('state', st);
    }
  }

  // ------------------------------------------------------------------ websocket

  wsUrl() {
    const p = (this.options.wsPath || '/ws').trim();
    // An absolute URL points at a server on another origin (page hosted elsewhere, backend on a tunnel).
    if (/^wss?:\/\//i.test(p)) return p;
    if (/^https?:\/\//i.test(p)) return p.replace(/^http/i, 'ws');
    if (/^wss?:\/\//.test(p)) return p;
    const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
    return scheme + '//' + location.host + (p.startsWith('/') ? p : '/' + p);
  }

  setWsState(st, detail) {
    this.s.wsState = st;
    this.s.wsDetail = detail || '';
    this._emit('ws', { state: st, detail: detail || '' });
    this._syncState();
  }

  connect() {
    const S = this.s;
    if (!S.running || S.ws) return;
    const url = this.wsUrl();
    let ws;
    try {
      ws = new WebSocket(url);
    } catch (e) {
      this.logEntry('err', 'ws.open', e.message || String(e));
      this.scheduleReconnect();
      return;
    }
    ws.binaryType = 'arraybuffer';
    S.ws = ws;
    S.connects++;
    this.setWsState('connecting', url);
    this.logEntry('sys', 'ws.connecting', url);
    ws.onopen = () => {
      S.reconnectDelay = 1000;
      this.setWsState('open', url);
      this.logEntry('sys', 'ws.open', 'waiting for session.created');
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        let obj;
        try { obj = JSON.parse(ev.data); } catch (e) {
          S.eventsDropped.bad++;
          this.logEntry('err', 'json.parse', e.message);
          return;
        }
        this.onServerEvent(obj);
      } else {
        this.onDownlink(ev.data);
      }
    };
    ws.onerror = () => {
      this.logEntry('err', 'ws.error', 'connection error (is the server running at ' + url + '?)');
      this._emit('error', { source: 'ws', message: 'connection error ' + url });
    };
    ws.onclose = (ev) => {
      if (S.ws === ws) S.ws = null;
      this.setWsState('closed', 'code ' + ev.code);
      this.logEntry('sys', 'ws.close', 'code=' + ev.code + (ev.reason ? ' reason=' + ev.reason : ''));
      if (S.instanceId) S.lastInstanceId = S.instanceId;
      S.instanceId = null;
      S.sessionId = null;
      S.derived.gen = 'idle';
      this.scheduleReconnect();
      this._syncState();
    };
  }

  scheduleReconnect() {
    const S = this.s;
    if (!S.running || S.reconnectTimer) return;
    const delay = S.reconnectDelay;
    S.reconnectDelay = Math.min(S.reconnectDelay * 2, 10000);
    this.setWsState('closed', 'retry in ' + (delay / 1000) + 's');
    S.reconnectTimer = setTimeout(() => { S.reconnectTimer = null; this.connect(); }, delay);
  }

  sendJson(obj, quiet) {
    const S = this.s;
    const ok = !!(S.ws && S.ws.readyState === WebSocket.OPEN);
    if (ok) {
      try { S.ws.send(JSON.stringify(obj)); } catch (e) { this.logEntry('err', 'ws.send', e.message); return false; }
    }
    if (!quiet) this.logEntry(ok ? 'out' : 'err', obj.type + (ok ? '' : ' (not sent: ws ' + S.wsState + ')'), summarize(obj));
    return ok;
  }

  sendProactiveDismiss(suggestionId) {
    const msg = { type: 'proactive.dismiss' };
    if (suggestionId) msg.suggestion_id = String(suggestionId);
    return this.sendJson(msg);
  }

  /** canvas.fetch / canvas.state / canvas.action (web/js/canvas.js). Not logged: canvas.state is frequent. */
  sendCanvas(msg) {
    return this.sendJson(msg, true);
  }

  sendProactiveConfig(patch) {
    return this.sendJson({ type: 'proactive.config', ...(patch || {}) });
  }

  sendDanmaku(text, { author = '', reply = true } = {}) {
    const msg = { type: 'live.danmaku', text: String(text || ''), reply: Boolean(reply) };
    if (author) msg.author = String(author);
    return this.sendJson(msg);
  }

  // ------------------------------------------------------------------ response records

  getRecord(id, create, seed) {
    const S = this.s;
    let r = S.responses.get(id);
    if (!r && create) {
      r = {
        id: id, handle: seed && seed.handle !== undefined ? seed.handle : null,
        epoch: seed && seed.epoch !== undefined ? seed.epoch : S.epoch,
        turnId: seed ? seed.turnId || null : null,
        text: '', finalText: null, clauses: [], status: 'streaming',
        createdAt: now(), firstFrameAt: 0, firstRenderWall: 0, firstRenderTime: -1,
        speechStoppedAt: S.pendingTurn ? S.pendingTurn.stoppedAt : 0,
        cancelAt: 0, finalAt: 0, cancelled: false, finalSent: false, finalReason: null, ackSeq: 0, rendered: 0,
        sinceOnsetMs: null, silentCancel: false, cancelReason: null,
        timing: {},
      };
      S.responses.set(id, r);
      if (S.responses.size > MAX_RESPONSE_RECORDS) {
        const oldest = S.responses.keys().next().value;
        S.responses.delete(oldest);
        S.renderedMirror.delete(oldest);
      }
      this._emitAssistant(r, 'created');
      this._touchLatency(r);
    }
    return r || null;
  }

  static phaseOf(r) {
    if (r.finalSent) return r.cancelled ? (r.silentCancel ? 'dropped' : 'interrupted') : 'done';
    return r.firstRenderWall ? 'speaking' : 'generating';
  }

  _emitAssistant(rec, change, extra) {
    this._emit('assistant', Object.assign({}, rec, { phase: DuplexEngine.phaseOf(rec), change: change }, extra || {}));
  }

  latencyRow(r) {
    return {
      responseId: r.id, id: r.id, turnId: r.turnId, status: r.status, brain: r.brain || null,
      createdToFirstFrameMs: r.firstFrameAt ? r.firstFrameAt - r.createdAt : null,
      firstFrameToRenderMs: r.firstFrameAt && r.firstRenderWall ? r.firstRenderWall - r.firstFrameAt : null,
      speechStoppedToRenderMs: r.speechStoppedAt && r.firstRenderWall ? r.firstRenderWall - r.speechStoppedAt : null,
      cancelToFinalAckMs: r.cancelAt && r.finalAt ? r.finalAt - r.cancelAt : null,
      sinceOnsetMs: r.sinceOnsetMs, silentCancel: !!r.silentCancel,
      timing: Object.assign({}, r.timing),
    };
  }

  _touchLatency(rec) { this._emit('latency', this.latencyRow(rec)); }

  ensureUserItem(turnId) {
    let item = this.s.userItems.get(turnId);
    if (!item) {
      item = { turnId: turnId, text: '', status: 'pending', revision: -1, createdAt: now() };
      this.s.userItems.set(turnId, item);
      this._emit('user', Object.assign({}, item, { change: 'created' }));
    }
    return item;
  }

  collectTiming(ev) {
    // Optional diagnostic fields: `state` {input,gen,play} or top-level `input_state` / `gen_state` /
    // `play_state` (what the controller actually sends), and any `t_*` number.
    const S = this.s;
    if (ev.state && typeof ev.state === 'object') {
      for (const k of ['input', 'gen', 'play']) {
        if (typeof ev.state[k] === 'string') S.serverState[k] = ev.state[k];
      }
    }
    for (const k of ['input', 'gen', 'play']) {
      if (typeof ev[k + '_state'] === 'string') S.serverState[k] = ev[k + '_state'];
    }
    const id = ev.response_id;
    let rec = id ? this.getRecord(id, false) : null;
    let changed = false;
    for (const k of Object.keys(ev)) {
      if (k.startsWith('t_') && typeof ev[k] === 'number') {
        if (!rec && id) rec = this.getRecord(id, true, { epoch: ev.epoch });
        if (rec) { rec.timing[k] = ev[k]; changed = true; }
        else this.logEntry('sys', 'timing', k + '=' + ev[k]);
      }
    }
    if (rec && changed) this._touchLatency(rec);
  }

  // ------------------------------------------------------------------ server events

  onServerEvent(ev) {
    const S = this.s;
    if (!ev || typeof ev !== 'object' || typeof ev.type !== 'string') {
      S.eventsDropped.bad++;
      this.logEntry('err', 'event.bad', JSON.stringify(ev).slice(0, 120));
      return;
    }
    if (ev.type === 'session.created') { this.onSessionCreated(ev); this._syncState(); return; }
    if (!S.instanceId || ev.instance_id !== S.instanceId) {
      S.eventsDropped.instance++;
      this.logEntry('err', ev.type + ' (dropped: instance ' + ev.instance_id + ' != ' + S.instanceId + ')', '');
      return;
    }
    this.logEntry('in', ev.type, summarize(ev));
    this.collectTiming(ev);
    switch (ev.type) {
      case 'session.updated':
        this._emit('session.updated', ev);
        break;
      case 'input_audio_buffer.speech_started':
        S.derived.input = 'speaking';
        break;
      case 'input_audio_buffer.speech_stopped':
        S.derived.input = 'silence';
        S.pendingTurn = { stoppedAt: now(), atSample: ev.at_sample };
        break;
      case 'response.created': {
        if (typeof ev.epoch === 'number') {
          if (ev.epoch < S.epoch) this.logEntry('err', 'epoch', 'response.created epoch ' + ev.epoch + ' < current ' + S.epoch);
          S.epoch = ev.epoch;
        }
        const rec = this.getRecord(ev.response_id, true, { handle: ev.audio_handle, epoch: ev.epoch, turnId: ev.turn_id });
        rec.handle = ev.audio_handle;
        rec.epoch = ev.epoch;
        rec.turnId = ev.turn_id || rec.turnId;
        if (typeof ev.brain === 'string' && ev.brain) rec.brain = ev.brain;   // which brain answered (desk servers)
        if (typeof ev.reply_language === 'string') rec.replyLanguage = ev.reply_language;
        if (typeof ev.resume_of === 'string') rec.resumeOf = ev.resume_of;   // controller.resume: the rest of a cut reply
        this.dropUnheard(rec.id);           // older replies that never got a frame can never be heard now
        S.current = rec;
        S.pendingTurn = null;
        S.derived.gen = 'streaming_text';
        S.lastResponse = { id: rec.id, epoch: rec.epoch, rendered: 0 };
        if (S.playNode) S.playNode.port.postMessage({ type: 'open', id: rec.id, handle: rec.handle, epoch: rec.epoch });
        // an injected announcement (harness notification) has a synthetic turn with no user utterance
        if (rec.turnId && !ev.injected) this.ensureUserItem(rec.turnId);
        this._emit('response.start', { responseId: rec.id, record: rec });
        break;
      }
      case 'response.text.delta': {
        const rec = this.getRecord(ev.response_id, true, { epoch: ev.epoch });
        rec.text += ev.text || '';
        const ci = ev.clause_index | 0;
        rec.clauses[ci] = Object.assign(rec.clauses[ci] || { index: ci, emotion: null, events: null }, { text: ev.text || '' });
        this._emitAssistant(rec, 'text', { clauseIndex: ci, delta: ev.text || '' });
        break;
      }
      case 'style.render': {
        // Emitted when a clause is handed to TTS; its audio follows ~250 ms later.
        const rec = this.getRecord(ev.response_id, false);
        const ci = ev.clause_index | 0;
        const emotion = typeof ev.emotion === 'string' ? ev.emotion : null;
        const events = Array.isArray(ev.events) ? ev.events : [];
        if (rec) {
          rec.clauses[ci] = Object.assign(rec.clauses[ci] || { index: ci, text: '' }, { emotion: emotion, events: events });
          this._emitAssistant(rec, 'style', { clauseIndex: ci });
        }
        this._emit('style', { responseId: ev.response_id, clauseIndex: ci, emotion: emotion, events: events,
                              text: ev.text || '', reason: ev.reason || null });
        break;
      }
      case 'playback.cancel': {
        if (typeof ev.new_epoch === 'number') S.epoch = ev.new_epoch;
        const rec = this.getRecord(ev.response_id, false);
        if (rec) {
          if (rec.finalSent) { this.logEntry('sys', 'playback.cancel', 'duplicate for finished response, ignored'); break; }
          rec.cancelled = true;
          rec.status = 'cancelled';
          rec.cancelAt = now();
          rec.cancelReason = ev.reason || null;
          if (typeof ev.since_onset_ms === 'number') rec.sinceOnsetMs = ev.since_onset_ms;
          S.derived.play = 'fading';
          S.derived.gen = 'cancelling';
          this._emitAssistant(rec, 'status');
        }
        this._emit('cancel', { responseId: ev.response_id, record: rec, cancelId: ev.cancel_id, cancelledEpoch: ev.cancelled_epoch, newEpoch: ev.new_epoch,
                               silent: false, reason: ev.reason || null,
                               sinceOnsetMs: typeof ev.since_onset_ms === 'number' ? ev.since_onset_ms : null });
        if (S.playNode) {
          S.playNode.port.postMessage({ type: 'cancel', id: ev.response_id, fadeMs: CANCEL_FADE_MS,
                                        epoch: ev.cancelled_epoch, handle: rec ? rec.handle : 0 });
        } else {
          this.sendAck({ id: ev.response_id, epoch: ev.cancelled_epoch, ackSeq: 0 }, true, 'cancel', 0, 0);
        }
        break;
      }
      case 'response.resumed':
      case 'turn.ignored': {
        // controller.resume: the user's turn that only got a backchannel (resumed) or was not meant for the assistant
        // (ignored) never gets a transcript event; show what was heard, greyed
        const ids = ev.type === 'turn.ignored' ? (ev.turn_ids || [ev.turn_id]) : (ev.swallowed || []);
        ids.forEach((tid, i) => {
          if (!tid) return;
          const item = this.ensureUserItem(tid);
          if (item.status === 'not_addressed') return;    // the addressee gate's line (clickable) stays
          item.status = ev.type === 'turn.ignored' ? 'ignored' : 'absorbed';
          item.text = i === ids.length - 1 ? (ev.type === 'turn.ignored' ? ev.text : ev.swallowed_text) || '' : '';
          this._emit('user', Object.assign({}, item, { change: 'transcript' }));
        });
        const rec = ev.response_id ? this.getRecord(ev.response_id, false) : null;
        if (rec && ev.type === 'response.resumed') { rec.resumeOf = ev.resume_of; this._emitAssistant(rec, 'status'); }
        break;
      }
      case 'response.withdrawn': {
        // turnfix D3 echo guard: a reply withdrawn as the user started talking turned out to be a false alarm (no
        // real turn followed); it was barely heard, so it is shown as dropped (没出声 · 已取消), not interrupted
        const rec = this.getRecord(ev.response_id, false);
        if (rec) {
          rec.silentCancel = true;
          rec.cancelReason = ev.reason || 'withdrawn';
          this._emitAssistant(rec, 'status');
        }
        break;
      }
      case 'response.cancelled_before_audio': {
        // The server bumped the epoch and settled the response itself (rendered_samples=0); no
        // playback.cancel follows, so finish the record here or it would stay "streaming" forever.
        if (typeof ev.new_epoch === 'number' && ev.new_epoch > S.epoch) S.epoch = ev.new_epoch;
        // servers since 2026-11-12 name the reply; older ones always meant the current one
        const rec = ev.response_id ? this.getRecord(ev.response_id, false) : S.current;
        if (rec && !rec.finalSent) {
          rec.cancelled = true;
          rec.status = 'cancelled';
          rec.cancelAt = rec.finalAt = now();
          rec.finalSent = true;              // the server already applied the final ack; none is owed
          rec.finalReason = 'cancel';
          rec.silentCancel = true;           // nothing was played: not an interruption
          rec.cancelReason = ev.reason || null;
          if (S.playNode) S.playNode.port.postMessage({ type: 'cancel', id: rec.id, fadeMs: 0, epoch: rec.epoch, handle: rec.handle });
          this._emitAssistant(rec, 'status');
          this._emit('cancel', { responseId: rec.id, record: rec, cancelId: null, cancelledEpoch: rec.epoch, newEpoch: ev.new_epoch,
                                 silent: true, reason: ev.reason || null, sinceOnsetMs: null });
          this._touchLatency(rec);
        }
        S.derived.gen = 'idle';
        S.derived.play = 'idle';
        break;
      }
      case 'response.done': {
        const rec = this.getRecord(ev.response_id, true, { epoch: ev.epoch });
        if (!rec.cancelled) rec.status = ev.status || 'completed';
        S.derived.gen = 'idle';
        if (S.playNode) S.playNode.port.postMessage({ type: 'done', id: rec.id, handle: rec.handle, epoch: rec.epoch });
        this._emitAssistant(rec, 'status');
        this._emit('response.end', { responseId: rec.id, record: rec, status: rec.status });
        break;
      }
      case 'conversation.item.transcript': {
        const item = this.ensureUserItem(ev.turn_id);
        if (typeof ev.revision !== 'number' || ev.revision >= item.revision) {
          item.revision = ev.revision | 0;
          item.text = ev.text || '';
          item.status = ev.status || 'done';
          this._emit('user', Object.assign({}, item, { change: 'transcript' }));
        }
        break;
      }
      case 'turn.not_addressed': {
        // controller.addressee: heard, judged not said to her, not answered (the page offers "answer this")
        const item = this.ensureUserItem(ev.turn_id);
        item.text = ev.text || '';
        item.status = 'not_addressed';
        this._emit('user', Object.assign({}, item, { change: 'not_addressed' }));
        break;
      }
      case 'turn.end':
        // The user's turn exists before its transcript and response: show it as pending now.
        if (ev.turn_id) this.ensureUserItem(ev.turn_id);
        break;
      case 'response.first_token':
      case 'response.first_audio': {
        const rec = this.getRecord(ev.response_id, false);
        if (rec && typeof ev.ms_since_turn_end === 'number') {
          rec.timing[ev.type === 'response.first_token' ? 'first_token_ms' : 'first_audio_ms'] = Math.round(ev.ms_since_turn_end);
          this._touchLatency(rec);
        }
        break;
      }
      case 'response.text_done': {
        const rec = this.getRecord(ev.response_id, false);
        if (rec && typeof ev.text === 'string') { rec.finalText = ev.text; this._emitAssistant(rec, 'text'); }
        break;
      }
      case 'response.translation': {
        // display-only translation of one reply; any order relative to response.done / the next turn
        const rec = this.getRecord(ev.response_id, false);
        const t = { status: ev.status === 'ok' ? 'ok' : 'failed', text: typeof ev.text === 'string' ? ev.text : '', truncated: !!ev.truncated };
        if (rec) rec.translation = t;
        this._emit('translation', Object.assign({ responseId: ev.response_id, record: rec || null, ms: ev.ms ?? null, model: ev.model || '' }, t));
        break;
      }
      case 'language.switch_suggested':
        // controller.language_switch_hint: she was asked for another reply language (main.js offers the switch)
        this._emit('language.suggest', { responseId: ev.response_id || null, turnId: ev.turn_id || null, target: ev.target,
                                         replyLanguage: ev.reply_language || null });
        break;
      case 'language.switched':
        // controller.language_switch_mode auto: the server switched the reply language on a spoken request; later
        // session.update frames carry the new one (main.js also updates the select and offers an undo)
        if (typeof ev.to === 'string' && ev.to) this.options.replyLanguage = ev.to;
        this._emit('language.switched', { responseId: ev.response_id || null, turnId: ev.turn_id || null, from: ev.from,
                                          to: ev.to, reason: ev.reason || null, requestKind: ev.request_kind || null });
        break;
      case 'harness.tasks':
      case 'harness.permissions':
      case 'harness.notifications':
        S.harness = Object.assign(S.harness || {}, { [HARNESS_PANELS[ev.type]]: ev });
        this._emit('harness', { kind: HARNESS_PANELS[ev.type], data: ev });
        break;
      case 'canvas.boards':
      case 'canvas.page':
      case 'canvas.view':
      case 'canvas.draft':
      case 'canvas.themes':
        this._emit('canvas', { kind: ev.type.slice('canvas.'.length), data: ev });
        break;
      case 'spatial.pose':
        // Server pose hint applies ONLY when the user explicitly opted into headphone HRTF mode.
        if (this.options.spatialEnabled) {
          this.setSpatialPose({
            azimuthDeg: ev.azimuth_deg,
            distanceM: ev.distance_m,
            orbitRpm: ev.orbit_rpm,
          });
        }
        break;
      case 'proactive.suggestion':
        this._emit('proactive.suggestion', {
          suggestionId: ev.suggestion_id || '',
          text: typeof ev.text === 'string' ? ev.text : '',
          personaId: ev.persona_id || '',
          language: ev.language || '',
          surface: ev.surface || 'passive_suggestion',
          spoken: Boolean(ev.spoken),
          threadId: ev.thread_id || '',
          clueId: ev.clue_id || '',
        });
        break;
      case 'proactive.state':
        this._emit('proactive.state', ev);
        break;
      case 'live.danmaku.ack':
        this._emit('live.danmaku.ack', {
          accepted: Boolean(ev.accepted),
          reply: ev.reply !== false,
          reason: ev.reason || null,
          turnId: ev.turn_id || null,
          text: typeof ev.text === 'string' ? ev.text : '',
          author: typeof ev.author === 'string' ? ev.author : '',
        });
        break;
      case 'error':
        this.logEntry('err', 'server.error', (ev.code || '?') + ': ' + (ev.message || '') + (ev.response_id ? ' [' + ev.response_id + ']' : ''));
        this._emit('error', { source: 'server', code: ev.code || null, message: ev.message || '', responseId: ev.response_id || null });
        break;
      default:
        if (!DIAGNOSTIC_EVENTS.has(ev.type)) S.eventsDropped.unknown++;
        break;
    }
    this._syncState();
  }

  onSessionCreated(ev) {
    const S = this.s;
    this.logEntry('in', 'session.created', summarize(ev));
    if (ev.protocol !== PROTOCOL) {
      S.protoMismatch = ev.protocol;
      this.logEntry('err', 'protocol', 'server speaks ' + ev.protocol + ', client speaks ' + PROTOCOL);
    } else {
      S.protoMismatch = null;
    }
    const prevInstance = S.instanceId || S.lastInstanceId;
    if (prevInstance && prevInstance !== ev.instance_id) this.logEntry('sys', 'instance', 'server instance changed ' + prevInstance + ' -> ' + ev.instance_id);
    S.instanceId = ev.instance_id;
    S.sessionId = ev.session_id;
    S.serverAudio = ev.audio || null;
    const a = ev.audio || {};
    const inRate = a.input && a.input.sample_rate, outRate = a.output && a.output.sample_rate;
    if ((inRate && inRate !== UPLINK_RATE) || (outRate && outRate !== DOWNLINK_RATE) ||
        (a.input && a.input.frame_ms && a.input.frame_ms !== UPLINK_FRAME_MS)) {
      this.logEntry('err', 'audio.format', 'server announced ' + JSON.stringify(a) + '; client is fixed at 16000/80ms up, 44100 down');
    }
    // New session: the local playback ledger is cleared (protocol: 客户端收到新的 session.created 后清空本地播放队列).
    S.epoch = 0;
    S.current = null;
    S.pendingTurn = null;
    S.derived.gen = 'idle';
    S.derived.play = 'idle';
    S.serverState = { input: null, gen: null, play: null };
    if (S.playNode) S.playNode.port.postMessage({ type: 'reset' });
    // Playback buffer advertisement: applies to this session's replies. Neither this session nor the previous one
    // advertising (every server without serving.audio_*_ms): nothing changes, no message to the worklet.
    const prevBuffer = S.serverBuffer;
    S.serverBuffer = parseServerBuffer(a.output);
    if (S.playNode && (S.serverBuffer || prevBuffer)) {
      const want = [this._prebufferSamples(), this._rebufferSamples()];
      if (!S.playConfig || want[0] !== S.playConfig[0] || want[1] !== S.playConfig[1]) this._postPlayConfig();
    }
    // Optional registries (brains / personas). Listeners run synchronously and may adjust the fields of the
    // session.update sent right below through setSessionFields().
    this._emit('session.info', { brains: ev.brains || null, personas: ev.personas || null, translate: ev.translate || null,
                                 voices: ev.voices || null, event: ev });
    this.sendSessionUpdate(prevInstance);
    this._emit('session', { sessionId: S.sessionId, instanceId: S.instanceId, resumedFrom: prevInstance || null });
  }

  sendSessionUpdate(prevInstance) {
    const S = this.s;
    const ts = S.trackSettings || {};
    const b = (v) => (typeof v === 'boolean' ? v : null);
    const msg = {
      type: 'session.update',
      instance_id: S.instanceId,
      audio: {
        input: { sample_rate: UPLINK_RATE, frame_ms: UPLINK_FRAME_MS, device_sample_rate: S.deviceRate || null },
        output: { sample_rate: DOWNLINK_RATE, device_sample_rate: S.deviceRate || null, prebuffer_ms: this.playbackBuffer.prebufferMs },
      },
      aec: b(ts.echoCancellation), ns: b(ts.noiseSuppression), agc: b(ts.autoGainControl),
      client: {
        user_agent: navigator.userAgent,
        requested: S.requested,
        track_settings: pickSettings(ts),
        base_latency: S.ctx ? S.ctx.baseLatency : null,
        output_latency: S.ctx && typeof S.ctx.outputLatency === 'number' ? S.ctx.outputLatency : null,
      },
    };
    const persona = (this.options.persona || '').trim();
    if (persona) msg.persona = persona;
    else if (this.options.personaExplicit) msg.persona = '';
    if (this.options.personaId) msg.persona_id = String(this.options.personaId);
    if (this.options.brain) msg.brain = String(this.options.brain);
    if (this.options.replyLanguage) msg.reply_language = this.options.replyLanguage;
    if (this.options.inputLanguage) msg.input_language = this.options.inputLanguage;
    if (this.options.userId) msg.user_id = String(this.options.userId);   // memory user (agent harness only)
    if (typeof this.options.ttsEmotion === 'boolean') msg.tts_emotion = this.options.ttsEmotion;
    if (typeof this.options.translate === 'boolean') msg.translate = { enabled: this.options.translate };
    if (prevInstance && S.lastResponse) {
      msg.resume = {
        instance_id: prevInstance, last_epoch: S.lastResponse.epoch,
        last_response_id: S.lastResponse.id, rendered_samples: S.lastResponse.rendered,
      };
    }
    this.sendJson(msg);
  }

  // ------------------------------------------------------------------ downlink audio

  onDownlink(buf) {
    const S = this.s;
    const h = parseHeader(buf);
    const d = S.downlink.dropped;
    if (!h || buf.byteLength !== HEADER_BYTES + 2 * h.nSamples) { d.bad++; return; }
    if (h.kind !== KIND_DOWNLINK) { d.kind++; return; }
    const cur = S.current;
    if (!cur) { d.noResponse++; return; }
    if (h.epoch !== S.epoch) { d.epoch++; return; }          // stale epoch (cancelled)
    if (h.handle !== cur.handle) { d.handle++; return; }      // not the current response
    S.downlink.accepted++;
    S.downlink.acceptedSamples += h.nSamples;
    S.downlink.lastAt = now();
    if (!cur.firstFrameAt) {
      cur.firstFrameAt = now();
      this.logEntry('in', 'response.audio.delta', 'first frame seq=' + h.seq + ' start=' + h.startSample + ' n=' + h.nSamples);
      this._emit('response.audio', { responseId: cur.id, record: cur });
      this._touchLatency(cur);
    }
    if (S.playNode) {
      S.playNode.port.postMessage({
        type: 'frame', id: cur.id, handle: h.handle, epoch: h.epoch, seq: h.seq,
        startSample: h.startSample, n: h.nSamples, buffer: buf, byteOffset: HEADER_BYTES,
      }, [buf]);
    }
  }

  // ------------------------------------------------------------------ playback worklet

  onPlayMessage(m) {
    const S = this.s;
    if (!m) return;
    switch (m.type) {
      case 'snapshot':
        S.snap = m;
        S.snapWall = now();
        if (!S.snapBase) S.snapBase = { outputFrames: m.outputFrames, wall: S.snapWall };
        if (m.head) {
          S.renderedMirror.set(m.head.id, m.head.rendered);
          const rec = this.getRecord(m.head.id, false);
          if (rec) {
            rec.rendered = m.head.rendered;
            if (S.lastResponse && S.lastResponse.id === rec.id) S.lastResponse.rendered = m.head.rendered;
            if (m.head.started && !rec.finalSent) S.derived.play = rec.cancelled ? 'fading' : (rec.status !== 'streaming' ? 'draining' : 'body');
          }
        }
        if (m.tag === 'ack') this.onAckSnapshot(m);
        else if (m.tag && this._pendingQueries.has(m.tag)) { this._pendingQueries.get(m.tag)(m); this._pendingQueries.delete(m.tag); }
        break;
      case 'started': {
        const rec = this.getRecord(m.id, false);
        if (rec) {
          rec.firstRenderWall = now();
          rec.firstRenderTime = m.time;
          this._touchLatency(rec);
        }
        S.derived.play = 'body';
        this.logEntry('sys', 'play.started', m.id + ' audioTime=' + m.time.toFixed(3));
        if (rec) this._emitAssistant(rec, 'status');
        this._emit('playback.start', { responseId: m.id, record: rec });
        break;
      }
      case 'cancelled': {
        const rec = this.getRecord(m.id, false);
        S.renderedMirror.set(m.id, m.rendered);
        if (rec && rec.finalSent) { this.logEntry('sys', 'play.cancelled', 'already final for ' + m.id); break; }
        this.sendAck(rec || { id: m.id, epoch: m.epoch, ackSeq: 0 }, true, 'cancel', m.rendered, m.time);
        if (rec) { rec.finalSent = true; rec.finalReason = 'cancel'; rec.finalAt = now(); rec.rendered = m.rendered; }
        if (!m.already) S.renderedTotal += m.rendered;
        S.derived.play = 'idle';
        S.derived.gen = 'idle';
        this.logEntry('sys', 'play.cancelled', m.id + ' rendered=' + m.rendered + '/' + m.queued);
        if (rec) { this._emitAssistant(rec, 'played'); this._touchLatency(rec); }
        this._emit('playback.end', { responseId: m.id, record: rec, reason: 'cancel', rendered: m.rendered });
        break;
      }
      case 'ended': {
        const rec = this.getRecord(m.id, false);
        S.renderedMirror.set(m.id, m.rendered);
        if (rec && rec.finalSent) break;
        this.sendAck(rec || { id: m.id, epoch: m.epoch, ackSeq: 0 }, true, 'ended', m.rendered, m.time);
        const ended = { type: 'playback.ended', instance_id: S.instanceId, response_id: m.id,
                        epoch: rec ? rec.epoch : m.epoch, rendered_samples: m.rendered };
        S.acks.lastEnded = ended;
        this.sendJson(ended);
        if (rec) { rec.finalSent = true; rec.finalReason = 'ended'; rec.finalAt = now(); rec.rendered = m.rendered; }
        S.renderedTotal += m.rendered;
        S.derived.play = 'idle';
        this.logEntry('sys', 'play.ended', m.id + ' rendered=' + m.rendered);
        if (rec) { this._emitAssistant(rec, 'played'); this._touchLatency(rec); }
        this._emit('playback.end', { responseId: m.id, record: rec, reason: 'ended', rendered: m.rendered });
        break;
      }
      case 'reset-done':
        this.logEntry('sys', 'play.reset', '');
        break;
      default:
        break;
    }
    this._syncState();
  }

  sendAck(rec, final, reason, rendered, audioTime) {
    const S = this.s;
    const ack = {
      type: 'playback.ack',
      instance_id: S.instanceId,
      response_id: rec.id,
      epoch: rec.epoch,                 // the response's epoch, not the (possibly newer) current epoch
      ack_seq: rec.ackSeq++,
      rendered_samples: rendered,       // SOURCE (44.1 kHz) samples actually rendered by the worklet
      sample_rate: DOWNLINK_RATE,
      client_audio_time: audioTime,     // AudioContext.currentTime at the worklet snapshot
      final: final,
      reason: reason,
    };
    S.acks.last = ack;
    if (!final) S.acks.progress++;
    if (this.sendJson(ack, !final)) S.acks.sent++; else S.acks.dropped++;
  }

  onAckSnapshot(m) {
    const h = m.head;
    if (!h || !h.started) return;
    const rec = this.getRecord(h.id, false);
    if (!rec || rec.finalSent) return;
    this.sendAck(rec, false, 'progress', h.rendered, m.time);
  }

  ackTick() {
    const S = this.s;
    if (!S.playNode) return;
    const snap = S.snap;
    if (!snap || !snap.head || !snap.head.started) return;
    const rec = this.getRecord(snap.head.id, false);
    if (!rec || rec.finalSent) return;
    S.playNode.port.postMessage({ type: 'query', tag: 'ack' });
  }

  /**
   * Finish every reply other than `exceptId` that is still open (no response.done, no cancel, no final ack) and has
   * not had a single frame accepted. Only the current response's frames are accepted, so once another response is
   * current such a reply can never be heard; left in the playback worklet it sits at the head of the FIFO, never
   * starts and never ends, and every later reply queues silently behind it (2026-11-12: a server that superseded a
   * harness announcement without closing it). Dropped like a cancel of a reply that never started (protocol
   * decision 9): final ack reason=cancel, rendered_samples=0, so the server can settle it too. Returns the ids.
   */
  dropUnheard(exceptId) {
    const S = this.s;
    const dropped = [];
    for (const r of S.responses.values()) {
      // (handle == null: a record made up from a stray event, never opened in the worklet)
      if (r.id === exceptId || r.handle == null || r.finalSent || r.cancelled || r.firstFrameAt || r.status !== 'streaming') continue;
      r.cancelled = true;
      r.status = 'cancelled';
      r.cancelAt = r.finalAt = now();
      r.finalSent = true;                  // before the worklet answers 'cancelled', which then sends nothing more
      r.finalReason = 'cancel';
      this.sendAck(r, true, 'cancel', 0, S.ctx ? S.ctx.currentTime : 0);
      if (S.playNode) S.playNode.port.postMessage({ type: 'cancel', id: r.id, fadeMs: 0, epoch: r.epoch, handle: r.handle });
      this.logEntry('sys', 'play.unheard', r.id + ' never got audio; dropped for ' + exceptId);
      this._emitAssistant(r, 'status');
      this._touchLatency(r);
      dropped.push(r.id);
    }
    return dropped;
  }

  // ------------------------------------------------------------------ capture worklet / uplink

  onCaptureMessage(m) {
    const S = this.s;
    if (!m || m.type !== 'packet') return;
    const c = S.captured;
    const t = now();
    if (!c.firstWall) { c.firstWall = t; c.firstOut = m.outputSamples; }
    c.lastWall = t;
    c.outputSamples = m.outputSamples;
    c.inputSamples = m.inputSamples;
    c.packets++;
    c.rms = m.rms;
    c.peak = m.peak;
    c.lastTime = m.time;
    const pcm = new Int16Array(m.buffer);
    if (this.options.micMuted) pcm.fill(0);   // muted: silence keeps the uplink clock running
    if (S.ws && S.ws.readyState === WebSocket.OPEN && S.instanceId) {
      const frame = new ArrayBuffer(HEADER_BYTES + pcm.byteLength);
      writeHeader(new DataView(frame), KIND_UPLINK, S.epoch, 0, S.uplinkSeq++, m.startSample, m.nSamples);
      new Int16Array(frame, HEADER_BYTES, pcm.length).set(pcm);
      try { S.ws.send(frame); c.sent++; } catch (err) { c.dropped++; }
    } else {
      c.dropped++;   // no session: audio is not buffered (the capture clock keeps counting)
    }
    // Hand the packet buffer back to the worklet so process() stays allocation-free.
    if (S.captureNode) S.captureNode.port.postMessage({ type: 'recycle', buffer: m.buffer }, [m.buffer]);
    this._emit('level', { rms: m.rms, peak: m.peak, db: m.rms > 0 ? 20 * Math.log10(m.rms) : -100 });
  }

  // ------------------------------------------------------------------ start / stop

  /** kind 'prebuffer' | 'rebuffer' -> {ms, source}: the session's advertisement when the options follow it, else the option. */
  _bufferMs(kind) {
    const adv = this.s.serverBuffer;
    const v = adv ? adv[kind + 'Ms'] : null;
    if (this.options[kind + 'FromServer'] && v !== null && v !== undefined) return { ms: v, source: 'server' };
    return { ms: Math.max(0, Number(this.options[kind + 'Ms']) || 0), source: 'client' };
  }

  _rebufferSamples() {
    const ms = this._bufferMs('rebuffer').ms;
    return Math.round(DOWNLINK_RATE * ms / 1000);
  }

  _prebufferSamples() {
    const ms = this._bufferMs('prebuffer').ms;
    return Math.round(ms * DOWNLINK_RATE / 1000);
  }

  _postPlayConfig() {
    const S = this.s;
    S.playConfig = [this._prebufferSamples(), this._rebufferSamples()];
    S.playNode.port.postMessage({ type: 'config', prebufferSamples: S.playConfig[0], rebufferSamples: S.playConfig[1] });
  }

  async start() {
    const S = this.s;
    if (S.running) return;
    S.running = true;
    this._emit('running', { running: true });
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx({ latencyHint: 'interactive' });
      S.ctx = ctx;
      await ctx.resume();
      S.deviceRate = ctx.sampleRate;
      this.logEntry('sys', 'audio.context', 'sampleRate=' + ctx.sampleRate + ' baseLatency=' + ctx.baseLatency);
      await ctx.audioWorklet.addModule(new URL('capture.js', WORKLETS).href);
      await ctx.audioWorklet.addModule(new URL('playback.js', WORKLETS).href);

      S.playConfig = [this._prebufferSamples(), this._rebufferSamples()];
      S.playNode = new AudioWorkletNode(ctx, 'alice-playback', {
        numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1],
        processorOptions: { srcRate: DOWNLINK_RATE, prebufferSamples: S.playConfig[0], rebufferSamples: S.playConfig[1] },
      });
      S.playNode.port.onmessage = this._onPlayMessage;
      S.playNode.connect(ctx.destination);
      S.spatialConnected = false;
      S.spatialAzimuthCur = this.options.spatialAzimuthDeg;
      if (this.options.spatialEnabled) this._applySpatialGraph();
      S.playStartWall = now();
      S.snapBase = null;
      this._emit('audio', { context: ctx, playbackNode: S.playNode });

      const o = this.options;
      S.requested = { aec: !!o.aec, ns: !!o.ns, agc: !!o.agc };
      const constraints = {
        audio: {
          echoCancellation: S.requested.aec, noiseSuppression: S.requested.ns,
          autoGainControl: S.requested.agc, channelCount: 1,
        },
        video: false,
      };
      S.stream = await navigator.mediaDevices.getUserMedia(constraints);
      const track = S.stream.getAudioTracks()[0];
      S.trackSettings = track ? track.getSettings() : {};
      if (track && this.options.micMuted) track.enabled = false;
      this.logEntry('sys', 'mic', JSON.stringify(pickSettings(S.trackSettings)));
      if (track) track.onended = () => { this.logEntry('err', 'mic', 'track ended'); this._emit('error', { source: 'mic', message: 'track ended' }); };

      S.source = ctx.createMediaStreamSource(S.stream);
      S.captureNode = new AudioWorkletNode(ctx, 'alice-capture', {
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
        channelCount: 1, channelCountMode: 'explicit', channelInterpretation: 'speakers',
        processorOptions: { outRate: UPLINK_RATE, packetSamples: UPLINK_FRAME_SAMPLES },
      });
      S.captureNode.port.onmessage = this._onCaptureMessage;
      S.source.connect(S.captureNode);
      S.captureNode.connect(ctx.destination);   // output is silent; the connection keeps the node pulled
      S.captured.startWall = now();

      S.ackTimer = setInterval(() => this.ackTick(), ACK_INTERVAL_MS);
      this.connect();
    } catch (e) {
      this.logEntry('err', 'start', (e && e.message) || String(e));
      this._emit('error', { source: 'start', message: (e && e.message) || String(e) });
      await this.stop();
    }
  }

  async stop() {
    const S = this.s;
    S.running = false;
    if (S.reconnectTimer) { clearTimeout(S.reconnectTimer); S.reconnectTimer = null; }
    if (S.ackTimer) { clearInterval(S.ackTimer); S.ackTimer = null; }
    if (S.ws) { try { S.ws.close(1000, 'client stop'); } catch (e) { /* ignore */ } S.ws = null; }
    if (S.stream) { for (const t of S.stream.getTracks()) t.stop(); S.stream = null; }
    if (S.source) { try { S.source.disconnect(); } catch (e) { /* ignore */ } S.source = null; }
    if (S.captureNode) { try { S.captureNode.disconnect(); } catch (e) { /* ignore */ } S.captureNode = null; }
    if (S.spatialOrbitTimer) { clearInterval(S.spatialOrbitTimer); S.spatialOrbitTimer = null; }
    if (S.pannerNode) { try { S.pannerNode.disconnect(); } catch (e) { /* ignore */ } S.pannerNode = null; }
    S.spatialConnected = false;
    if (S.playNode) { try { S.playNode.disconnect(); } catch (e) { /* ignore */ } S.playNode = null; }
    S.playConfig = null;
    S.serverBuffer = null;        // the next start's session advertises its own
    if (S.ctx) { try { await S.ctx.close(); } catch (e) { /* ignore */ } S.ctx = null; }
    if (S.instanceId) S.lastInstanceId = S.instanceId;
    S.instanceId = null;
    S.sessionId = null;
    S.current = null;
    S.derived.gen = 'idle';
    S.derived.play = 'idle';
    S.serverState = { input: null, gen: null, play: null };
    this.setWsState('closed');
    this.logEntry('sys', 'stopped', '');
    this._emit('audio', { context: null, playbackNode: null });
    this._emit('running', { running: false });
    this._syncState();
  }

  // ------------------------------------------------------------------ stats

  get stats() {
    const S = this.s;
    const t = now();
    const c = S.captured;
    const snap = S.snap;
    const rate = S.deviceRate || 0;
    const capturedSeconds = c.outputSamples / UPLINK_RATE;
    const captureWallSeconds = c.startWall ? (t - c.startWall) / 1000 : 0;
    // Drift estimates compare an audio clock with the wall clock *at the moment the audio-thread
    // message arrived* (packet / snapshot), so the up-to-80 ms staleness of the latest counter does
    // not bias them; the fixed offset at the first packet / snapshot is removed.
    const captureDriftMs = c.firstWall && c.lastWall > c.firstWall
      ? ((c.outputSamples - c.firstOut) / UPLINK_RATE * 1000) - (c.lastWall - c.firstWall) : null;
    const outputFrames = snap ? snap.outputFrames : 0;
    const outputSeconds = rate ? outputFrames / rate : 0;
    const playWallSeconds = S.playStartWall ? (t - S.playStartWall) / 1000 : 0;
    const outputClockDriftMs = (snap && S.snapBase && rate && S.snapWall > S.snapBase.wall)
      ? ((outputFrames - S.snapBase.outputFrames) / rate * 1000) - (S.snapWall - S.snapBase.wall) : null;
    const head = snap && snap.head ? snap.head : null;
    const cur = head ? this.getRecord(head.id, false) : null;
    let playDriftMs = null;
    if (head && head.started && cur && cur.firstRenderWall && !cur.finalSent) {
      // Rendered source seconds vs wall seconds since this response started rendering.
      playDriftMs = (head.rendered / DOWNLINK_RATE * 1000) - (S.snapWall - cur.firstRenderWall);
    }
    const d = S.downlink.dropped;
    return {
      ws: S.wsState, connects: S.connects, protocol: PROTOCOL, protoMismatch: S.protoMismatch,
      sessionId: S.sessionId, instanceId: S.instanceId, epoch: S.epoch,
      currentResponse: S.current ? S.current.id : null, currentHandle: S.current ? S.current.handle : null,
      deviceSampleRate: rate, baseLatency: S.ctx ? S.ctx.baseLatency : null,
      outputLatency: S.ctx && typeof S.ctx.outputLatency === 'number' ? S.ctx.outputLatency : null,
      trackSettings: pickSettings(S.trackSettings),
      capturedSamples: c.outputSamples, capturedDeviceSamples: c.inputSamples, capturedSeconds: capturedSeconds,
      captureWallSeconds: captureWallSeconds, captureDriftMs: captureDriftMs,
      uplinkPackets: c.packets, uplinkSent: c.sent, uplinkDropped: c.dropped, micRms: c.rms, micPeak: c.peak,
      downlinkAccepted: S.downlink.accepted, downlinkAcceptedSamples: S.downlink.acceptedSamples,
      droppedFrames: { epoch: d.epoch, handle: d.handle, kind: d.kind, noResponse: d.noResponse, bad: d.bad,
                       total: d.epoch + d.handle + d.kind + d.noResponse + d.bad },
      droppedEvents: Object.assign({}, S.eventsDropped),
      queueDepthSamples: snap ? snap.queuedSamples : 0, queueDepthMs: snap ? snap.queuedSamples / DOWNLINK_RATE * 1000 : 0,
      queueResponses: snap ? snap.depth : 0,
      underruns: snap ? snap.underruns : 0, underrunFrames: snap ? snap.underrunFrames : 0,
      stalls: snap ? (snap.stalls || 0) : 0,
      playbackBuffer: this.playbackBuffer,
      lateFrames: snap ? snap.lateFrames : 0, frameGaps: snap ? snap.gaps : 0,
      renderedSamples: head ? head.rendered : 0, renderedSeconds: head ? head.rendered / DOWNLINK_RATE : 0,
      renderedTotal: S.renderedTotal, headStarted: head ? head.started : false, headFading: head ? head.fading : false,
      outputFrames: outputFrames, outputSeconds: outputSeconds, playWallSeconds: playWallSeconds,
      outputClockDriftMs: outputClockDriftMs, playDriftMs: playDriftMs,
      acksSent: S.acks.sent, acksDropped: S.acks.dropped, progressAcks: S.acks.progress,
      lastAck: S.acks.last, lastEnded: S.acks.lastEnded,
      logEntries: S.log.length,
      running: S.running,
    };
  }
}
