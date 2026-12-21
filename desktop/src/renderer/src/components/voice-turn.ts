// One microphone turn. Both meters use the same Web Audio render clock, before the OS mixer.
export async function openVoiceTurn(constraints: MediaTrackConstraints, signal: AbortSignal,
  onSound: (ms: number) => void, recognize: (pcm: Uint8Array) => Promise<string>) {
  const ctx = new AudioContext({ latencyHint: 'interactive' });
  let stream: MediaStream | undefined;
  let end = 0, heard = false;
  const release = () => stream?.getTracks().forEach(track => track.stop());
  const close = () => {
    release();
    if (ctx.state !== 'closed') void ctx.close();
  };
  signal.addEventListener('abort', close, { once: true });
  try {
    await ctx.resume();
    await ctx.audioWorklet.addModule(new URL('./web/worklets/capture.js', location.href).href);
    signal.throwIfAborted();
    stream = await navigator.mediaDevices.getUserMedia({ audio: constraints });
    signal.throwIfAborted();
    const meter = (outRate: number) => new AudioWorkletNode(ctx, 'alice-capture', {
      numberOfOutputs: 0, processorOptions: { outRate, packetSamples: outRate / 100 },
    });
    const mic = ctx.createMediaStreamSource(stream);
    const input = meter(16000);
    const frames: Int16Array[] = [];
    let last = 0, count = 0;
    // Decode during the pause, but send nothing to the cloud until the speaker has finished.
    // If speech resumes, discard this local candidate and decode the longer recording.
    function decode() {
      const samples = new Int16Array(Math.min(last + 10, frames.length) * 160);
      frames.slice(0, last + 10).forEach((frame, i) => samples.set(frame, i * 160));
      const start = performance.now();
      return recognize(new Uint8Array(samples.buffer)).then(
        prompt => ({ prompt, ms: Math.round(performance.now() - start) }),
        (error: unknown) => ({ error }),
      );
    }
    let candidate: ReturnType<typeof decode> | undefined;
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('麦克风超时，请检查输入设备。')), 32000);
      const abort = () => { clearTimeout(timer); reject(signal.reason); };
      signal.addEventListener('abort', abort, { once: true });
      input.port.onmessage = ({ data }) => {
        if (data.type !== 'packet') return;
        frames.push(new Int16Array(data.buffer));
        if (data.rms > 0.008) {
          candidate = undefined;
          last = frames.length;
          count++;
          end = data.time;
        }
        const quiet = frames.length - last;
        if (count >= 6 && quiet === 54) candidate = decode();
        if (frames.length < 3000 && (count < 6 ? frames.length < 800 : quiet < 103)) return;
        clearTimeout(timer);
        signal.removeEventListener('abort', abort);
        input.port.onmessage = null;
        mic.disconnect();
        if (count < 6) return reject(Error('没听到说话声，请检查麦克风再试。'));
        resolve();
      };
      mic.connect(input);
    });
    release();
    const bus = ctx.createGain();
    bus.connect(ctx.destination);
    const output = meter(24000);
    bus.connect(output);
    output.port.onmessage = ({ data }) => {
      if (!heard && data.type === 'packet' && data.rms > 0.008) {
        heard = true;
        onSound(Math.round((data.time - end - 0.01) * 1000));
      }
    };
    let cursor = 0;
    let finished = Promise.resolve();
    return {
      recognition: candidate ?? decode(),
      enqueue(wav: Uint8Array) {
        signal.throwIfAborted();
        // The bundled worker emits canonical PCM16 mono WAV, 24 kHz, 44-byte RIFF header.
        const samples = new Int16Array(new Uint8Array(wav).buffer, 44);
        const buffer = ctx.createBuffer(1, samples.length, 24000);
        const channel = buffer.getChannelData(0);
        for (let i = 0; i < samples.length; ++i) channel[i] = samples[i] / 32768;
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(bus);
        const start = Math.max(ctx.currentTime + 0.015, cursor);
        cursor = start + buffer.duration;
        finished = new Promise<void>(resolve => { source.onended = () => resolve(); });
        source.start(start);
      },
      async drain() {
        if (!cursor) throw Error('没有收到语音。');
        signal.throwIfAborted();
        await Promise.race([finished, new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true }))]);
        if (!heard && !signal.aborted) throw Error('未检测到有效语音输出。');
      },
    };
  } catch (error) {
    close();
    throw error;
  }
}
