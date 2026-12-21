import { mkdirSync, readFileSync, utimesSync, writeFileSync, existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { unzipSync, strFromU8 } from 'fflate';
import { describe, expect, it, vi } from 'vitest';
import { entryBytes, expandSelection, fileUrl, formatBytes, downloadBase, type Catalog } from '@shared/catalog';
import { registerSecret, clearRegisteredSecrets } from '@shared/redact';
import { buildDiagnosticsZip } from '../../src/main/diagnostics';
import { parseNvidiaSmi, tierFor, detectHardware } from '../../src/main/hardware';
import { isValidAccelerator, Shortcuts } from '../../src/main/shortcuts';
import { silentWav, testApi } from '../../src/main/api-test';
import { SecretStore, type Cipher } from '../../src/main/secrets';
import { tempDir } from './helpers';

vi.mock('electron-log/main', () => ({ default: { create: () => ({}), transports: {}, hooks: [] } }));
const { rotateGenerations, sweepOldFiles } = await import('../../src/main/logging');

const catalog = JSON.parse(readFileSync(resolve(__dirname, '../../resources/model-catalog.json'), 'utf8')) as Catalog;

describe('model catalog', () => {
  it('every entry pins a commit, lists sizes and sha256, names a known license', () => {
    for (const m of catalog.models) {
      if (m.verified) expect(m.revision, m.id).toMatch(/^[0-9a-f]{40}$/);
      expect(catalog.licenses[m.license], m.id).toBeDefined();
      for (const f of m.files) {
        if (m.verified) {
          expect(f.sha256, `${m.id}/${f.path}`).toMatch(/^[0-9a-f]{64}$/);
          expect(f.size).toBeGreaterThan(0);
        }
      }
      for (const r of m.requires) expect(catalog.models.some((x) => x.id === r)).toBe(true);
      expect(m.label.trim()).not.toBe('');
      expect(m.description_zh.trim()).not.toBe('');
    }
  });
  it('VAD and turn models are required in local and API mode; requirements expand', () => {
    const api = expandSelection(catalog, [], 'api').map((m) => m.id);
    expect(api).toEqual(['vad-silero', 'turn-smart-turn-v3']);
    const local = expandSelection(catalog, ['tts-alice-v1'], 'local').map((m) => m.id);
    expect(local).toEqual(expect.arrayContaining(['vad-silero', 'turn-smart-turn-v3', 'tts-s2pro-base', 'tts-alice-v1']));
    expect(expandSelection(catalog, [], 'server')).toEqual([]);
    expect(entryBytes(catalog.models.find((m) => m.id === 'vad-silero')!)).toBeGreaterThan(1_000_000);
  });
  it('the Fish Audio license must be accepted', () => {
    expect(catalog.licenses['fish-audio-research'].requiresAcceptance).toBe(true);
  });
  it('download URLs', () => {
    expect(fileUrl(downloadBase('hf-mirror', ''), 'a/b', 'abc', 'model/x y.onnx')).toBe('https://hf-mirror.com/a/b/resolve/abc/model/x%20y.onnx');
    expect(downloadBase('custom', 'https://m.example/')).toBe('https://m.example');
    expect(formatBytes(1536)).toBe('1.5 KB');
  });
});

describe('hardware', () => {
  it('parses nvidia-smi and picks a tier', () => {
    expect(parseNvidiaSmi('NVIDIA GeForce RTX 4090, 24564 MiB\r\nNVIDIA GeForce RTX 3060, 12288 MiB\n')).toEqual([
      { name: 'NVIDIA GeForce RTX 4090', vramMB: 24564, source: 'nvidia-smi' },
      { name: 'NVIDIA GeForce RTX 3060', vramMB: 12288, source: 'nvidia-smi' },
    ]);
    expect(tierFor(null)).toBe('none');
    expect(tierFor(12 * 1024)).toBe('none');
    expect(tierFor(20 * 1024)).toBe('small');
    expect(tierFor(24564)).toBe('medium');
    expect(tierFor(48 * 1024)).toBe('large');
  });
  it('falls back to Chromium GPU info without nvidia-smi', async () => {
    const r = await detectHardware(tempDir(), { platform: 'win32', runNvidiaSmi: async () => null, chromiumGpu: async () => ({ gpuDevice: [{ active: true, deviceString: 'Intel Iris Xe' }] }) });
    expect(r.gpus).toEqual([{ name: 'Intel Iris Xe', vramMB: null, source: 'chromium' }]);
    expect(r.recommendedTier).toBe('none');
    expect(r.disk.freeMB).toBeGreaterThan(0);
  });
});

describe('shortcuts', () => {
  it('temporarily adds Ctrl to busy Windows defaults, then hands them back without changing preferences', () => {
    const config = { togglePet: 'Alt+Shift+X', toggleMute: 'Alt+Shift+M', interrupt: 'Alt+Shift+S' };
    const busy = new Set(Object.values(config));
    const active = new Map<string, () => void>();
    let muted = false;
    const shortcuts = new Shortcuts({
      register: (a, cb) => !busy.has(a) && !active.has(a) && !!active.set(a, cb),
      unregister: a => { active.delete(a); },
      isRegistered: a => active.has(a),
    }, { togglePet: () => {}, toggleMute: () => { muted = true; }, interrupt: () => {} }, true);
    expect(shortcuts.applyAll(config).toggleMute).toEqual({ ok: true, accelerator: 'Ctrl+Alt+Shift+M', preferred: 'Alt+Shift+M' });
    expect(shortcuts.needsRetry()).toBe(true);
    shortcuts.applyAll(config);
    active.get('Ctrl+Alt+Shift+M')!();
    expect(muted).toBe(true);
    busy.clear();
    expect(shortcuts.applyAll(config).toggleMute).toEqual({ ok: true, accelerator: 'Alt+Shift+M' });
    expect(shortcuts.needsRetry()).toBe(false);
    expect([...active.keys()]).toEqual(Object.values(config));
    busy.add('Alt+Shift+T');
    expect(shortcuts.applyAll({ ...config, toggleMute: 'Alt+Shift+T' }).toggleMute.ok).toBe(false);
    expect(active.has('Ctrl+Alt+Shift+T')).toBe(false);
  });
  it('validates accelerators', () => {
    for (const a of ['Alt+Shift+X', 'CommandOrControl+Alt+M', 'Ctrl+F5', 'Super+Space']) expect(isValidAccelerator(a), a).toBe(true);
    for (const a of ['X', 'Shift+X', 'Alt+', 'Alt+Shift+Foo', 'Hyper+X']) expect(isValidAccelerator(a), a).toBe(false);
  });
  it('reports conflicts and keeps the previous registration', () => {
    const reg = new Map<string, () => void>();
    const gs = {
      register: (a: string, cb: () => void) => (a === 'Alt+Shift+T' ? false : (reg.set(a, cb), true)),
      unregister: (a: string) => void reg.delete(a),
      isRegistered: (a: string) => reg.has(a),
    };
    const s = new Shortcuts(gs, { togglePet: () => undefined, toggleMute: () => undefined, interrupt: () => undefined });
    expect(s.set('togglePet', 'Alt+Shift+X').ok).toBe(true);
    expect(s.set('togglePet', 'Alt+Shift+T')).toEqual({ ok: false, accelerator: 'Alt+Shift+T', error: 'conflict' });
    expect(reg.has('Alt+Shift+X')).toBe(true);
    expect(s.set('toggleMute', 'Alt+Shift+X')).toMatchObject({ ok: false, error: 'conflict' });
    expect(s.set('interrupt', 'nonsense')).toMatchObject({ ok: false, error: 'invalid' });
    expect(s.set('togglePet', 'Alt+Shift+Y').ok).toBe(true);
    expect(reg.has('Alt+Shift+X')).toBe(false);
  });
});

describe('API tests', () => {
  it('silent WAV is a valid 16 kHz mono PCM16 file', () => {
    const w = silentWav(0.5);
    const v = new DataView(w.buffer);
    expect(String.fromCharCode(...w.slice(0, 4))).toBe('RIFF');
    expect(v.getUint32(24, true)).toBe(16000);
    expect(w.length).toBe(44 + 16000);
  });
  it('LLM / ASR / TTS requests, latency, errors without leaking the key', async () => {
    const calls: { url: string; headers: Record<string, string>; body: unknown }[] = [];
    const fetchFn = async (url: string, init: { headers: Record<string, string>; body: string | Uint8Array }) => {
      calls.push({ url, headers: init.headers, body: init.body });
      if (url.endsWith('/chat/completions')) return new Response(JSON.stringify({ choices: [{ message: { content: 'p' } }] }), { status: 200 });
      if (url.endsWith('/audio/transcriptions')) return new Response(JSON.stringify({ text: '' }), { status: 200 });
      if (url.endsWith('/audio/speech') || url.endsWith('/v1/tts')) return new Response(new Uint8Array(500), { status: 200, headers: { 'content-type': 'audio/mpeg' } });
      return new Response('{"error":{"message":"bad key sk-leakedleakedleaked"}}', { status: 401 });
    };
    const ep = { provider: 'openai', baseUrl: 'https://api.example/v1/', model: 'm', hasKey: false, voice: 'alloy', referenceId: '' };
    expect(await testApi('llm', ep, 'sk-test', fetchFn as never)).toMatchObject({ ok: true, status: 200 });
    expect(calls[0].url).toBe('https://api.example/v1/chat/completions');
    expect(calls[0].headers.Authorization).toBe('Bearer sk-test');
    expect(await testApi('asr', ep, 'sk-test', fetchFn as never)).toMatchObject({ ok: true });
    expect(calls[1].headers['content-type']).toMatch(/^multipart\/form-data; boundary=/);
    const tts = await testApi('tts', ep, 'sk-test', fetchFn as never);
    expect(tts.ok && tts.audioBase64 && tts.audioMime).toBeTruthy();
    const fish = await testApi('tts', { ...ep, provider: 'fish', baseUrl: 'https://api.fish.audio', model: 's1', referenceId: 'ref1' }, 'k', fetchFn as never);
    expect(fish.ok).toBe(true);
    expect(JSON.parse(String(calls.at(-1)!.body))).toEqual({ text: 'こんにちは', format: 'mp3', reference_id: 'ref1' });
    const bad = await testApi('llm', { ...ep, baseUrl: 'https://api.example/other' }, 'k', (async () => new Response('{"error":{"message":"bad key sk-leakedleakedleaked"}}', { status: 401 })) as never);
    expect(bad.ok).toBe(false);
    expect(bad.message).not.toContain('sk-leakedleakedleaked');
    expect((await testApi('llm', ep, null, fetchFn as never)).message).toMatch(/API Key/);
    expect((await testApi('llm', { ...ep, baseUrl: 'ftp://x' }, 'k', fetchFn as never)).ok).toBe(false);
  });
});

describe('secrets', () => {
  const fake: Cipher = {
    available: () => true,
    kind: () => 'os',
    encrypt: (s) => Buffer.from(`enc:${Buffer.from(s).toString('base64')}`),
    decrypt: (b) => Buffer.from(b.toString().slice(4), 'base64').toString(),
  };
  it('stores only ciphertext and reads it back', () => {
    const p = join(tempDir(), 'secrets.json');
    const s = new SecretStore(p, fake);
    s.set('server.password', 'p@ss-word');
    expect(readFileSync(p, 'utf8')).not.toContain('p@ss-word');
    expect(new SecretStore(p, fake).get('server.password')).toBe('p@ss-word');
    s.set('server.password', null);
    expect(new SecretStore(p, fake).has('server.password')).toBe(false);
  });
  it('retires old ciphertext when a replacement cannot be encrypted', () => {
    const p = join(tempDir(), 'secrets.json');
    new SecretStore(p, fake).set('test', 'previous');
    const s = new SecretStore(p, { ...fake, encrypt: () => { throw Error('unavailable'); } });
    expect(s.set('test', 'replacement')).toBe(false);
    expect(s.get('test')).toBe('replacement');
    expect(new SecretStore(p, fake).has('test')).toBe(false);
    expect(new SecretStore(p, fake).has('constructor')).toBe(false);
    expect(new SecretStore(p, { ...fake, kind: () => 'basic' }).set('test', 'memory')).toBe(false);
  });
  it('without OS encryption: memory only', () => {
    const p = join(tempDir(), 'secrets.json');
    const s = new SecretStore(p, { ...fake, available: () => false });
    s.set('api.llm.key', 'k-1');
    expect(s.get('api.llm.key')).toBe('k-1');
    expect(s.kind).toBe('unavailable');
    expect(existsSync(p)).toBe(false);
  });
});

describe('log files', () => {
  it('rotation keeps 5 generations', () => {
    const d = tempDir();
    const p = join(d, 'main.log');
    for (let i = 0; i < 8; i++) {
      writeFileSync(p, `gen ${i}`);
      rotateGenerations(p, 5);
    }
    expect(readFileSync(join(d, 'main.1.log'), 'utf8')).toBe('gen 7');
    expect(readFileSync(join(d, 'main.4.log'), 'utf8')).toBe('gen 4');
    expect(existsSync(join(d, 'main.5.log'))).toBe(false);
  });
  it('the start-up sweep removes files older than 14 days', () => {
    const d = tempDir();
    writeFileSync(join(d, 'old.jsonl'), 'x');
    writeFileSync(join(d, 'new.jsonl'), 'y');
    const old = (Date.now() - 15 * 24 * 3600 * 1000) / 1000;
    utimesSync(join(d, 'old.jsonl'), old, old);
    expect(sweepOldFiles([d, join(d, 'missing')])).toEqual(['old.jsonl']);
    expect(existsSync(join(d, 'new.jsonl'))).toBe(true);
  });
  it('the diagnostics zip has the logs, config, system info and versions, re-redacted', () => {
    const d = tempDir();
    mkdirSync(join(d, 'logs'));
    registerSecret('leaky-password');
    writeFileSync(join(d, 'logs', 'main.log'), 'line with leaky-password and Bearer abcdefghijkl');
    writeFileSync(join(d, 'logs', 'errors.jsonl'), '{"a":1}\n');
    const { zip, files } = buildDiagnosticsZip({ logsDir: join(d, 'logs'), crashDir: null, config: { mode: 'server' }, system: { platform: 'test' }, selfTest: null, versions: { app: '0.1.0' } });
    const z = unzipSync(zip);
    expect(Object.keys(z).sort()).toEqual(['README.txt', 'config.json', 'crash-dumps.json', 'logs/errors.jsonl', 'logs/main.log', 'selftest.json', 'system.json', 'versions.json']);
    expect(files).toContain('logs/main.log');
    const main = strFromU8(z['logs/main.log']);
    expect(main).not.toContain('leaky-password');
    expect(main).not.toContain('abcdefghijkl');
    clearRegisteredSecrets();
  });
});
