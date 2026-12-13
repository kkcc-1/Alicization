// playback.js - AudioWorkletProcessor: downlink PCM16 at the source rate (44.1 kHz) -> device
// rate, one FIFO of responses, continuous rendering, fade-out on cancel, exact rendered-sample
// accounting (protocol alicization.v0, binary kind=1).
//
// Sample-position bookkeeping (this is what playback.ack reports, so it has to be exact):
//   Each response is one continuous SOURCE stream: its frames are concatenated in arrival order
//   (the main thread forwards frames in seq order; gaps in start_sample are only counted).
//   For the response at the head of the FIFO:
//     base   : source samples contained in frames already advanced past (integer)
//     fi     : index of the frame being read
//     off    : fractional read position inside frames[fi], in source samples; off in [-1, 0)
//              means "between prev (last sample of the previous frame) and frames[fi][0]"
//     srcPos = base + off is the absolute read position of the resampler
//     rendered_samples = min(queued, ceil(srcPos)): the number of source samples that have
//              contributed to output written to the device. Samples at indices >= rendered have
//              never been heard. During a fade-out the read head keeps advancing at normal speed
//              while the gain ramps to zero; the value reported with 'cancelled' is the position
//              when the gain reached zero (the server maps it to clause ranges).
//   outputFrames : continuous device-rate output clock since the processor was created (includes
//              silence) - compared with wall time to estimate playback clock drift.
//   The resampler phase (off / prev) is carried across frames and across process() calls, so a
//   response's audio is rendered as one continuous signal.
//
// process() does not allocate: frames arrive as transferred ArrayBuffers and are released by
// nulling their slot once consumed.

const MAX_FINISHED = 64;

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.srcRate = o.srcRate || 44100;
    this.ratio = this.srcRate / sampleRate;      // source samples per output sample
    this.prebuffer = Math.max(0, o.prebufferSamples | 0); // source samples required before a response starts
    // Mid-response underrun: pause until this many source samples are queued again (one audible pause
    // instead of a burst of 128-frame gaps, which sounds like a robotic buzz). 0 disables.
    this.rebuffer = Math.max(0, (o.rebufferSamples === undefined ? Math.round(this.srcRate * 0.4) : o.rebufferSamples) | 0);
    this.stalls = 0;          // rebuffer pauses entered
    this.snapshotEvery = Math.max(1, Math.round(sampleRate * 0.1 / 128)); // ~100 ms

    this.responses = [];      // FIFO; responses[0] is rendering
    this.finished = new Map(); // responseId -> {rendered, reason}; also blocks late frames
    this.outputFrames = 0;
    this.underruns = 0;       // process() calls that substituted silence while a started response waited for data
    this.underrunFrames = 0;  // device frames of substituted silence
    this.lateFrames = 0;      // frames for finished (cancelled/ended) responses
    this.gaps = 0;            // frames whose start_sample != queued (diagnostic only)
    this.blocks = 0;
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  // ---- response entries -------------------------------------------------------------------

  find(id) {
    const rs = this.responses;
    for (let i = 0; i < rs.length; i++) if (rs[i].id === id) return rs[i];
    return null;
  }

  open(id, handle, epoch) {
    let r = this.find(id);
    if (r) return r;
    r = {
      id: id, handle: handle | 0, epoch: epoch | 0,
      frames: [], queued: 0, nFrames: 0,
      base: 0, fi: 0, off: 0, prev: 0,
      started: false, done: false,
      fading: false, fadeTotal: 0, fadeDone: 0,
      firstRenderTime: -1, firstRenderOutputFrame: -1,
    };
    this.responses.push(r);
    return r;
  }

  rendered(r) {
    if (!r.started) return 0;
    const pos = Math.ceil(r.base + r.off);
    return pos < 0 ? 0 : (pos > r.queued ? r.queued : pos);
  }

  remaining(r) {
    // Source samples queued but not yet rendered.
    const v = r.queued - this.rendered(r);
    return v < 0 ? 0 : v;
  }

  finish(r, reason) {
    const rendered = reason === 'ended' ? r.queued : this.rendered(r);
    if (this.finished.size >= MAX_FINISHED) {
      this.finished.delete(this.finished.keys().next().value);
    }
    this.finished.set(r.id, { rendered: rendered, reason: reason });
    const i = this.responses.indexOf(r);
    if (i >= 0) this.responses.splice(i, 1);
    r.frames.length = 0;
    this.port.postMessage({
      type: reason, id: r.id, epoch: r.epoch, handle: r.handle,
      rendered: rendered, queued: r.queued, time: currentTime, outputFrames: this.outputFrames,
      firstRenderTime: r.firstRenderTime,
    });
    this.snapshot(undefined);   // keep the main thread's view (queue depth, head) current
    return rendered;
  }

  // ---- messages -----------------------------------------------------------------------------

  onMessage(m) {
    if (!m) return;
    switch (m.type) {
      case 'open':
        this.open(m.id, m.handle, m.epoch);
        break;
      case 'frame': {
        if (this.finished.has(m.id)) { this.lateFrames++; break; }
        const r = this.open(m.id, m.handle, m.epoch);
        const n = m.n | 0;
        if (n <= 0) break;
        const pcm = new Int16Array(m.buffer, m.byteOffset | 0, n);
        if (m.startSample !== undefined && m.startSample !== r.queued) this.gaps++;
        r.frames.push(pcm);
        r.nFrames++;
        r.queued += n;
        break;
      }
      case 'done': {
        if (this.finished.has(m.id)) break;
        const r = this.open(m.id, m.handle, m.epoch);
        r.done = true;
        break;
      }
      case 'cancel': {
        const fadeMs = m.fadeMs === undefined ? 15 : m.fadeMs;
        const r = this.find(m.id);
        if (!r) {
          // Unknown or already finished: answer idempotently with what we know.
          const f = this.finished.get(m.id);
          this.port.postMessage({
            type: 'cancelled', id: m.id, epoch: m.epoch | 0, handle: m.handle | 0,
            rendered: f ? f.rendered : 0, queued: 0, time: currentTime,
            outputFrames: this.outputFrames, already: true, firstRenderTime: -1,
          });
          break;
        }
        if (r === this.responses[0] && r.started && !r.fading) {
          // Fade out over fadeMs of DEVICE output, then report. The fade runs on the output
          // clock even if the queue underruns, so the final ack is never delayed by missing data.
          r.fading = true;
          r.fadeTotal = Math.max(1, Math.round(fadeMs * sampleRate / 1000));
          r.fadeDone = 0;
        } else if (!r.fading) {
          // Not rendering yet (queued behind another response or still prebuffering): nothing
          // has been heard, drop immediately.
          this.finish(r, 'cancelled');
        }
        break;
      }
      case 'reset':
        this.responses.length = 0;
        this.finished.clear();
        this.port.postMessage({ type: 'reset-done', time: currentTime });
        break;
      case 'config':
        // Runtime settings (added for the engine's updateSettings; older main threads never send
        // it). The prebuffer applies to responses that have not started rendering yet.
        if (typeof m.prebufferSamples === 'number') this.prebuffer = Math.max(0, m.prebufferSamples | 0);
        if (typeof m.rebufferSamples === 'number') this.rebuffer = Math.max(0, m.rebufferSamples | 0);
        break;
      case 'query':
        this.snapshot(m.tag);
        break;
      default:
        break;
    }
  }

  snapshot(tag) {
    const r = this.responses[0] || null;
    let queuedTotal = 0;
    for (let i = 0; i < this.responses.length; i++) queuedTotal += this.remaining(this.responses[i]);
    this.port.postMessage({
      type: 'snapshot',
      tag: tag,
      time: currentTime,
      outputFrames: this.outputFrames,
      underruns: this.underruns,
      stalls: this.stalls,
      underrunFrames: this.underrunFrames,
      lateFrames: this.lateFrames,
      gaps: this.gaps,
      depth: this.responses.length,
      queuedSamples: queuedTotal,
      head: r ? {
        id: r.id, epoch: r.epoch, handle: r.handle,
        rendered: this.rendered(r), queued: r.queued, nFrames: r.nFrames,
        started: r.started, fading: r.fading, done: r.done,
        firstRenderTime: r.firstRenderTime,
      } : null,
    });
  }

  // ---- rendering ----------------------------------------------------------------------------

  process(inputs, outputs) {
    const out = outputs[0];
    const y = out && out.length ? out[0] : null;
    const n = y ? y.length : 128;
    this.blocks++;
    if (!y) { this.outputFrames += n; return true; }

    let k = 0;
    const ratio = this.ratio;
    let r = this.responses[0];

    // Start gate: wait for the prebuffer unless the response is already complete (done).
    if (r && !r.started && (r.done || r.queued >= this.prebuffer)) {
      if (r.queued > 0) {
        r.started = true;
        r.firstRenderTime = currentTime;
        r.firstRenderOutputFrame = this.outputFrames;
        this.port.postMessage({ type: 'started', id: r.id, epoch: r.epoch, handle: r.handle,
                                time: currentTime, outputFrames: this.outputFrames });
      } else if (r.done) {
        // Finished without any audio (e.g. failed before TTS): report ended with 0 rendered.
        this.finish(r, 'ended');
        r = this.responses[0];
      }
    }

    // Rebuffer gate: after an underrun, hold the whole block silent until enough audio is queued again
    // (or the response is complete / being cancelled, which must drain or fade immediately).
    if (r && r.started && r.stalled && !r.done && !r.fading) {
      const available = r.queued - (r.base + Math.floor(r.off));
      if (available >= this.rebuffer) r.stalled = false;
      else { for (; k < n; k++) y[k] = 0; for (let c = 1; c < out.length; c++) out[c].set(y); this.outputFrames += n;
             if (this.blocks % this.snapshotEvery === 0) this.snapshot(undefined); return true; }
    }

    if (r && r.started) {
      let fi = r.fi;
      let off = r.off;
      let frame = r.frames[fi];
      let underrunHere = 0;
      while (k < n) {
        // Advance to the frame that holds both x[i0] and x[i0+1].
        let i0 = Math.floor(off);
        while (frame && i0 + 1 >= frame.length) {
          r.prev = frame[frame.length - 1];
          off -= frame.length;
          r.base += frame.length;
          r.frames[fi] = null;      // release the consumed frame
          fi++;
          frame = r.frames[fi];
          i0 = Math.floor(off);
        }
        if (!frame) {
          // No data: silence. Underrun only if more audio is still expected.
          if (!r.done) {
            underrunHere++;
            if (this.rebuffer > 0 && !r.fading && !r.stalled) { r.stalled = true; this.stalls++; }
          }
          y[k] = 0;
          k++;
          if (r.fading) { if (++r.fadeDone >= r.fadeTotal) break; }
          if (r.done) break;      // drained: finished below
          continue;
        }
        const frac = off - i0;
        const s0 = i0 < 0 ? r.prev : frame[i0];
        const s1 = frame[i0 + 1];
        let v = (s0 + (s1 - s0) * frac) * (1 / 32768);
        if (r.fading) {
          v *= 1 - r.fadeDone / r.fadeTotal;
          r.fadeDone++;
        }
        y[k] = v;
        k++;
        off += ratio;
        if (r.fading && r.fadeDone >= r.fadeTotal) break;
      }
      r.fi = fi;
      r.off = off;
      if (underrunHere > 0) { this.underruns++; this.underrunFrames += underrunHere; }

      if (r.fading && r.fadeDone >= r.fadeTotal) {
        this.finish(r, 'cancelled');
      } else if (r.done && !r.frames[r.fi]) {
        // Everything queued has been rendered (or the read head sits on the final sample, which
        // can never be interpolated past): the response has ended. rendered := queued.
        this.finish(r, 'ended');
      }
    }

    // Remainder of the block (no response, prebuffering, or just finished): silence.
    for (; k < n; k++) y[k] = 0;
    for (let c = 1; c < out.length; c++) out[c].set(y);

    this.outputFrames += n;
    if (this.blocks % this.snapshotEvery === 0) this.snapshot(undefined);
    return true;
  }
}

registerProcessor('alice-playback', PlaybackProcessor);
