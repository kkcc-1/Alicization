import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { supportsLocalLive } from '@shared/config';
import { liveBootstrap, liveModels, supportsMacSpeech } from '../../src/main/live-runtime';
import { desktopRules } from '../../src/main/acp/native-agent';

const root = join(__dirname, '../../resources');

describe('Mac Live', () => {
  it('uses verified Mac binaries and selects the MLX speech model and three pinned presets', () => {
    for (const arch of ['arm64', 'x64']) {
      const payload = liveBootstrap(root, true, arch);
      expect(payload.url).toContain(arch === 'x64' ? 'x86_64.whl' : 'arm64.whl');
      expect(payload.entry).toMatch(/\/scripts\/uv$/);
      expect(payload.sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(payload.bin).toMatch(/^[a-f0-9]{64}$/);
    }
    expect(() => liveBootstrap(root, true, 'ia32')).toThrow();
    const files = liveModels(root, true);
    const tts = 'Qwen3-TTS-12Hz-0.6B-Base-4bit';
    expect(files.filter(f => f.folder === tts && f.path.endsWith('.safetensors'))).toHaveLength(2);
    for (const mac of [true, false]) {
      expect(liveModels(root, mac).filter(f => f.folder === 'test_voice').map(f => f.path).sort()).toEqual([
        'en/ref.txt', 'en/ref.wav', 'ref.txt', 'ref.wav', 'zh/ref.txt', 'zh/ref.wav',
      ]);
    }
    expect(files.filter(f => ![tts, 'test_voice'].includes(f.folder)).map(f => f.path).sort()).toEqual([
      'LICENSE', 'LICENSE.txt', 'model.int8.onnx', 'silero_vad.onnx', 'smart-turn-v3.2-cpu.onnx', 'tokens.txt',
    ]);
    expect(files.every(f => f.size > 0 && /^[a-f0-9]{64}$/.test(f.sha256) && /^[0-9a-f]{40}$/.test(f.revision))).toBe(true);
    expect(liveBootstrap(root, false, 'x64').entry).toBe('uv.exe');
    expect(liveModels(root, false).some(f => f.folder === 's2-pro')).toBe(true);
  });

  it('retains platform and permission boundaries with Skydive installed', () => {
    expect(['darwin', 'win32', 'linux'].map(supportsLocalLive)).toEqual([true, true, false]);
    expect(['12.6', '13.2.9', '14.9', '15.0', '26.1'].map(supportsMacSpeech)).toEqual([false, false, false, true, true]);
    const rules = desktopRules('darwin');
    expect(rules).toContain('macOS');
    expect(rules).not.toContain('Windows');
    expect(rules).toMatch(/Skydive MCP.*direct OpenAI Skydive.*Computer Use/);
    expect(rules).toContain('Stop if access is denied');
    expect(desktopRules('win32')).toContain('Windows');
  });
});
