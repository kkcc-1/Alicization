// capture.js - AudioWorkletProcessor: microphone at the device rate -> 16 kHz PCM16 in fixed
// 1280-sample (80 ms) packets for the uplink (protocol alicization.v0, binary kind=0).
//
// Sample-position bookkeeping (used by the server for turn boundaries and by the interruption
// metrics, so it must be exact and monotonic):
//   * `inputSamples`  : device-rate samples seen since the processor was created (continuous
//                        capture clock, silence included).
//   * `outputSamples` : 16 kHz samples emitted so far; the packet that starts at that position
//                        carries `startSample = outputSamples` before it is incremented, i.e.
//                        start_sample on the wire is the cumulative 16 kHz sample count.
//   * Resampler phase is carried across process() calls (`pos` / `prev`), so the 16 kHz stream is
//     one continuous signal with no per-block drift: outputSamples ~= inputSamples * 16000 / rate.
//
// process() is allocation-free in steady state: packet buffers are transferred to the main
// thread and come back through 'recycle' messages (a new one is allocated only if the pool is
// empty).

class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.outRate = o.outRate || 16000;
    this.packetSamples = o.packetSamples || 1280;
    // Input samples per output sample (3.0 for a 48 kHz device, 2.75625 for 44.1 kHz).
    this.ratio = sampleRate / this.outRate;

    // Linear resampler state. `pos` is the position of the next output sample measured in input
    // samples relative to index 0 of the *current* block; a value in [-1, 0) means it lies between
    // `prev` (last sample of the previous block, position -1) and x[0].
    this.pos = 0;
    this.prev = 0;

    // Packet assembly.
    this.pool = [];
    this.packet = new Int16Array(this.packetSamples);
    this.fill = 0;

    // Counters / level meter.
    this.inputSamples = 0;
    this.outputSamples = 0;
    this.sumSq = 0;
    this.sumN = 0;
    this.peak = 0;
    this.blocks = 0;

    this.port.onmessage = (e) => {
      const m = e.data;
      if (!m) return;
      if (m.type === 'recycle' && m.buffer && m.buffer.byteLength === this.packetSamples * 2) {
        if (this.pool.length < 8) this.pool.push(new Int16Array(m.buffer));
      } else if (m.type === 'query') {
        this.port.postMessage({
          type: 'capture-stats', inputSamples: this.inputSamples, outputSamples: this.outputSamples,
          sampleRate: sampleRate, time: currentTime, blocks: this.blocks,
        });
      }
    };
  }

  emit() {
    // Hand the full packet to the main thread. startSample is the cumulative 16 kHz position of
    // the packet's first sample.
    const buf = this.packet;
    const startSample = this.outputSamples;
    this.outputSamples += this.packetSamples;
    const rms = this.sumN > 0 ? Math.sqrt(this.sumSq / this.sumN) : 0;
    this.port.postMessage({
      type: 'packet',
      buffer: buf.buffer,
      startSample: startSample,
      nSamples: this.packetSamples,
      rms: rms,
      peak: this.peak,
      inputSamples: this.inputSamples,
      outputSamples: this.outputSamples,
      time: currentTime,
    }, [buf.buffer]);
    this.sumSq = 0;
    this.sumN = 0;
    this.peak = 0;
    this.packet = this.pool.length > 0 ? this.pool.pop() : new Int16Array(this.packetSamples);
    this.fill = 0;
  }

  process(inputs) {
    const input = inputs[0];
    this.blocks++;
    if (!input || input.length === 0) return true;  // mic not connected yet
    const x = input[0];
    const n = x.length;
    if (n === 0) return true;

    // Level meter over the raw input block.
    let sq = 0;
    let peak = this.peak;
    for (let i = 0; i < n; i++) {
      const v = x[i];
      sq += v * v;
      const a = v < 0 ? -v : v;
      if (a > peak) peak = a;
    }
    this.sumSq += sq;
    this.sumN += n;
    this.peak = peak;
    this.inputSamples += n;   // counted before emitting so a packet reports the input it was made from

    // Resample: an output sample at position pos needs x[floor(pos)] and x[floor(pos)+1], so we
    // can only produce while pos < n-1; the remainder is carried to the next block.
    const ratio = this.ratio;
    const limit = n - 1;
    let pos = this.pos;
    let pkt = this.packet;
    let fill = this.fill;
    const cap = this.packetSamples;
    while (pos < limit) {
      const i0 = Math.floor(pos);
      const frac = pos - i0;
      const s0 = i0 < 0 ? this.prev : x[i0];
      const s1 = x[i0 + 1];
      let v = s0 + (s1 - s0) * frac;
      if (v > 1) v = 1; else if (v < -1) v = -1;
      pkt[fill++] = v < 0 ? (v * 32768) | 0 : (v * 32767) | 0;
      pos += ratio;
      if (fill === cap) {
        this.fill = fill;
        this.emit();          // transfers pkt.buffer; this.packet is now a fresh buffer
        pkt = this.packet;
        fill = 0;
      }
    }
    this.fill = fill;
    this.pos = pos - n;       // carry the fractional phase (in [-1, ratio)) into the next block
    this.prev = x[n - 1];
    return true;
  }
}

registerProcessor('alice-capture', CaptureProcessor);
