// The fixed PCM contract is shared by the capture worklet, server handshake and config file.
export const AUDIO_PROTOCOL = 'alicization.v0';
export const AUDIO_WIRE = {
  inputSampleRate: 16000,
  inputFrameMs: 80,
  inputChunkSamples: 1280,
  outputSampleRate: 44100,
} as const;

export interface AudioConfig {
  inputSampleRate: number;
  inputFrameMs: number;
  inputChunkSamples: number;
  outputSampleRate: number;
  echoCancellation: boolean;
  noiseSuppression: boolean;
  autoGainControl: boolean;
  prebufferMs: number;
  rebufferMs: number;
}

export const MAX_BUFFER_MS = 2000;
export const DEFAULT_AUDIO: AudioConfig = {
  ...AUDIO_WIRE,
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: false,
  prebufferMs: 0,
  rebufferMs: 400,
};

export function audioEngineOptions(audio: AudioConfig) {
  return {
    aec: audio.echoCancellation,
    ns: audio.noiseSuppression,
    agc: audio.autoGainControl,
    prebufferMs: audio.prebufferMs,
    rebufferMs: audio.rebufferMs,
  };
}

const isRecord = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

export const CHUNK_EXPLANATION = '上行麦克风每包须为 16000 Hz × 80 ms / 1000 = 1280 个单声道 PCM16 样本（2560 字节）。分包不符会改变采集节拍；帧头样本数与载荷字节数不同会被拒绝。';

// Validate only what the server advertises in session.created. Old servers also use the v0 wire format.
export function audioHandshakeError(event: Record<string, unknown>): string | null {
  if (event.protocol !== AUDIO_PROTOCOL) return '这台服务器的会话协议与桌面端不兼容。请连接支持 alicization.v0 的服务。';
  const audio = event.audio;
  if (!isRecord(audio) || !isRecord(audio.input) || !isRecord(audio.output)) return '服务器握手缺少 audio.input 或 audio.output，无法确定上下行音频格式。';
  if (audio.input.sample_rate !== AUDIO_WIRE.inputSampleRate || audio.input.frame_ms !== AUDIO_WIRE.inputFrameMs) return CHUNK_EXPLANATION;
  if (audio.output.sample_rate !== AUDIO_WIRE.outputSampleRate) return '下行语音须为 44100 Hz PCM16，采样率不符会改变音调、时长与播放确认位置。';
  for (const side of [audio.input, audio.output]) {
    if ((side.format !== undefined && side.format !== 'pcm16') || (side.encoding !== undefined && side.encoding !== 'pcm16')) return '上行和下行须使用 PCM16。请核对服务器输出的音频编码。';
  }
  return null;
}
