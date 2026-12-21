import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';
import { AUDIO_PROTOCOL, AUDIO_WIRE, DEFAULT_AUDIO, audioEngineOptions, audioHandshakeError } from '@shared/audio';
import { defaultConfig, migrateConfig } from '@shared/config';
import { checkConfigFile } from '@shared/config-check';
import { configJsonSchema } from '@shared/config-schema';
import { ServerClient, normalizeServerUrl, type WsFactory } from '../../src/main/server-client';

const uid = () => 'desk-audio-test';
const event = {
  type: 'session.created', protocol: AUDIO_PROTOCOL,
  audio: { input: { sample_rate: 16000, frame_ms: 80 }, output: { sample_rate: 44100, format: 'pcm16' } },
};

describe('v0 audio configuration', () => {
  it('shares the wire constants with the shipped browser engine', async () => {
    const engine = await import(pathToFileURL(resolve(__dirname, '../../../web/js/engine.js')).href);
    expect(AUDIO_PROTOCOL).toBe(engine.PROTOCOL);
    expect(AUDIO_WIRE).toEqual({
      inputSampleRate: engine.UPLINK_RATE, inputFrameMs: engine.UPLINK_FRAME_MS,
      inputChunkSamples: engine.UPLINK_FRAME_SAMPLES, outputSampleRate: engine.DOWNLINK_RATE,
    });
    const browser = new engine.DuplexEngine(audioEngineOptions({ ...DEFAULT_AUDIO, prebufferMs: 120, rebufferMs: 500 }));
    expect(browser._prebufferSamples()).toBe(5292);
    expect(browser._rebufferSamples()).toBe(22050);
  });

  it('keeps legacy connection settings, and sends custom capture and playback options to the engine', () => {
    const raw = { version: 3, mode: 'server', server: { url: 'http://localhost:8123' }, audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true, prebufferMs: 120 } };
    const cfg = migrateConfig(raw, uid).config;
    expect(cfg.server.url).toBe(raw.server.url);
    expect(checkConfigFile(raw, cfg)).toEqual({ errors: [], warnings: [] });
    expect(audioEngineOptions(cfg.audio)).toEqual({ aec: false, ns: false, agc: true, prebufferMs: 120, rebufferMs: 400 });
  });

  it('flags a 20 ms / 320 sample pair even when it agrees with itself, including the required unit', () => {
    const raw = { audio: { inputFrameMs: 20, inputChunkSamples: 320 } };
    const result = checkConfigFile(raw, migrateConfig(raw, uid).config);
    expect(result.errors.map(i => [i.path, i.code])).toEqual([
      ['audio.inputFrameMs', 'audio_contract'], ['audio.inputChunkSamples', 'audio_contract'],
    ]);
    expect(result.errors[1].message).toContain('1280 个单声道 PCM16 样本（2560 字节）');
    expect(result.warnings).toEqual([]);
  });

  it('rejects an incompatible sample rate, unknown encoding or incomplete handshake', () => {
    expect(audioHandshakeError(event)).toBeNull();
    expect(audioHandshakeError({ ...event, protocol: 'v9' })).toContain(AUDIO_PROTOCOL);
    expect(audioHandshakeError({ ...event, audio: {} })).toContain('audio.input');
    expect(audioHandshakeError({ ...event, audio: { ...event.audio, output: { sample_rate: 48000 } } })).toContain('44100');
    expect(audioHandshakeError({ ...event, audio: { ...event.audio, output: { sample_rate: 44100, encoding: 'opus' } } })).toContain('PCM16');
    for (const [key, v] of Object.entries(AUDIO_WIRE)) {
      const cfg = defaultConfig(uid());
      const raw = { audio: { [key]: v + 1 } };
      expect(configJsonSchema().properties?.audio.properties?.[key].enum).toEqual([v]);
      expect(checkConfigFile(raw, cfg).errors[0]).toMatchObject({ path: `audio.${key}`, code: 'audio_contract' });
    }
  });

  it('fails the real connection probe at handshake time and closes the probe socket', async () => {
    let closed = false;
    const fakeWs: WsFactory = () => {
      const ws = { onmessage: (_ev: { data: string }) => {}, close: () => { closed = true; } };
      queueMicrotask(() => ws.onmessage({ data: JSON.stringify({ ...event, audio: { ...event.audio, input: { sample_rate: 16000, frame_ms: 40 } } }) }));
      return ws as unknown as WebSocket;
    };
    const client = new ServerClient(async () => { throw new Error('unexpected HTTP'); }, fakeWs);
    const result = await client.wsProbe(normalizeServerUrl('http://localhost'), null);
    expect(result).toMatchObject({ ok: false, code: 'audio_contract' });
    expect(closed).toBe(true);
  });
});
