import type { AliceApi, ChatMessage, DuplexEvent, DuplexAck } from '@shared/api';
import type { AppConfig } from '@shared/config';

interface Playback {
  id: string;
  epoch: number;
  lastInput: number;
  first: boolean;
  total: number;
  ended: boolean;
  seq: number;
  cursor: number;
  sources: Map<AudioBufferSourceNode, { start: number; length: number }>;
  played: number;
}

type Notice = DuplexEvent & { latency?: number };
const rate = 44100;

// One capture graph for the whole conversation. No microphone restart when a
// reply starts. A cancelled epoch can never enqueue another source.
export async function converse(api: AliceApi['api'], id: string, cfg: AppConfig, signal: AbortSignal,
  notify: (event: Notice) => void, history: ChatMessage[] = []) {
  const ctx = new AudioContext({ latencyHint: 'interactive' });
  let stream: MediaStream | undefined;
  let output: Playback | undefined;
  let latest = -1;
  let lastInput = 0;
  let turnEnd = 0;
  let tick: ReturnType<typeof setInterval> | undefined;
  let off = () => {};
  let closed = false;
  let rejectInput: (error: Error) => void;
  const failure = new Promise<never>((_, reject) => { rejectInput = reject; });
  const send = (kind: string, extra: Partial<Notice> = {}) => notify({ live: id, kind, ...extra });
  function ack(state: Playback, reason: DuplexAck['reason']) {
    let samples = state.played;
    for (const data of state.sources.values()) {
      samples += Math.min(data.length, Math.max(0, Math.floor((ctx.currentTime - data.start) * rate)));
    }
    api.uplink(id, { response_id: state.id, epoch: state.epoch, ack_seq: ++state.seq, rendered_samples: samples,
      final: reason !== 'progress', reason, client_audio_time: ctx.currentTime });
  }
  function finish(reason: 'ended' | 'cancelled') {
    const state = output;
    if (!state) return;
    output = undefined;
    ack(state, reason);
    for (const source of state.sources.keys()) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    state.sources.clear();
    send(reason, { epoch: state.epoch, response_id: state.id });
  }
  function cleanup() {
    if (closed) return;
    closed = true;
    off();
    clearInterval(tick);
    finish('cancelled');
    stream?.getTracks().forEach(track => track.stop());
    if (ctx.state !== 'closed') void ctx.close();
    void api.cancel(id);
  }
  signal.addEventListener('abort', cleanup, { once: true });
  try {
    await ctx.resume();
    await ctx.audioWorklet.addModule(new URL('./web/worklets/capture.js', location.href).href);
    signal.throwIfAborted();
    const { noiseSuppression, autoGainControl } = cfg.audio;
    stream = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, echoCancellation: true, noiseSuppression, autoGainControl,
    } });
    if (signal.aborted) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    const input = ctx.createMediaStreamSource(stream);
    const meter = (outRate: number, packetSamples: number) => new AudioWorkletNode(ctx, 'alice-capture', {
      numberOfOutputs: 0, processorOptions: { outRate, packetSamples },
    });
    const mic = meter(16000, 512);
    const sink = meter(rate, 441);
    const bus = ctx.createGain();
    bus.connect(ctx.destination);
    bus.connect(sink);
    const deviceError = () => { if (!closed) rejectInput(Error('音频设备已断开，请重新开启连续对话。')); };
    mic.onprocessorerror = sink.onprocessorerror = deviceError;
    stream.getAudioTracks()[0].onended = deviceError;
    mic.port.onmessage = ({ data }) => {
      if (closed || data.type !== 'packet') return;
      // Last voiced 8 ms subframe of the microphone packet, on the render clock.
      const samples = new Int16Array(data.buffer);
      for (let j = samples.length; j > 0; j -= 128) {
        let energy = 0;
        for (let i = j-128; i < j; ++i) energy += samples[i] * samples[i];
        if (energy > 128 * (32768 * .008) ** 2) {
          lastInput = data.time - (samples.length - j) / 16000;
          break;
        }
      }
      api.uplink(id, new Uint8Array(data.buffer));
    };
    sink.port.onmessage = ({ data }) => {
      const state = output;
      if (state && state.first && state.total && data.type === 'packet' && data.rms > .008) {
        state.first = false;
        send('audible', { epoch: state.epoch, response_id: state.id,
          latency: Math.round((data.time - .01 - state.lastInput) * 1000) });
      }
    };
    tick = setInterval(() => { if (output?.total) ack(output, 'progress'); }, 120);
    off = api.onLive(event => {
      if (closed || event.live !== id) return;
      const state = output;
      switch (event.kind) {
        case 'failure':
          rejectInput(Error(event.text || '语音会话中断。'));
          return;
        case 'open':
          input.connect(mic);
          break;
        case 'turn.end':
          turnEnd = lastInput;
          break;
        case 'response.created': {
          if (event.epoch === undefined || !event.response_id || event.epoch < latest) return;
          finish('cancelled');
          latest = event.epoch;
          output = { id: event.response_id, epoch: latest, lastInput: turnEnd, first: true,
            total: 0, ended: false, cursor: 0, seq: 0, sources: new Map(), played: 0 };
          break;
        }
        case 'playback.cancel':
        case 'response.cancelled_before_audio':
          if (state && state.id === event.response_id) finish('cancelled');
          return;
        case 'response.audio_complete':
          if (state?.id === event.response_id && state) {
            state.ended = true;
            if (!state.sources.size) finish('ended');
          }
          return;
        case 'pcm': {
          if (!state || state.epoch !== event.epoch || !event.pcm) return;
          const bytes = new Uint8Array(event.pcm);
          const samples = new Int16Array(bytes.buffer);
          const buffer = ctx.createBuffer(1, samples.length, rate);
          const channel = buffer.getChannelData(0);
          for (let i = 0; i < samples.length; ++i) channel[i] = samples[i] / 32768;
          const source = ctx.createBufferSource();
          source.buffer = buffer;
          source.connect(bus);
          const start = Math.max(ctx.currentTime + .004, state.cursor);
          state.cursor = start + buffer.duration;
          state.total += samples.length;
          state.sources.set(source, { start, length: samples.length });
          source.onended = () => {
            state.sources.delete(source);
            state.played += samples.length;
            source.disconnect();
            if (state === output && state.ended && !state.sources.size) finish('ended');
          };
          source.start(start);
          return;
        }
      }
      notify(event);
    });
    await Promise.race([api.listen(id, cfg.api.llm, history), failure]);
  } finally {
    signal.removeEventListener('abort', cleanup);
    cleanup();
  }
}
