import { createHash } from 'node:crypto';
import { existsSync, linkSync, mkdirSync, readFileSync, truncateSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import type { Catalog } from '@shared/catalog';
import { defaultConfig } from '@shared/config';
import { estimateModelMemory } from '@shared/model-memory';
import { Downloader } from '../../src/main/downloader';
import { testLocalBrain } from '../../src/main/local-brain';
import { ModelManager } from '../../src/main/models';
import { tempDir } from './helpers';

const catalog = JSON.parse(readFileSync(resolve(__dirname, '../../resources/model-catalog.json'), 'utf8')) as Catalog;
const q2 = catalog.models.find((m) => m.id === 'llm-qwen38-27b-ud-q2-k-xl')!;
const q8 = catalog.models.find((m) => m.id === 'llm-qwen38-27b-q8-0')!;

describe('model memory estimates', () => {
  it('sums all selected local workers, counts the TTS base once, and changes with the quantization', () => {
    const cfg = defaultConfig('test');
    cfg.mode = 'local';
    cfg.models.selected = { asr: 'asr-qwen3-0.6b', llm: q2.id, tts: 'tts-alice-v1' };
    const small = estimateModelMemory(cfg, catalog);
    expect(small.complete).toBe(true);
    expect(small.rows.map((r) => r.id)).toEqual(['vad', 'turn', 'asr', 'llm', 'tts']);
    expect(small.rows.at(-1)).toMatchObject({ lowGiB: 22, highGiB: 28 });
    expect(small.lowGiB).toBeGreaterThan(34);
    cfg.models.selected.llm = q8.id;
    const big = estimateModelMemory(cfg, catalog);
    expect(big.lowGiB - small.lowGiB).toBeCloseTo((q8.files[0].size - q2.files[0].size) / 2 ** 30, 0);
    cfg.models.selected.asr = 'unknown';
    expect(estimateModelMemory(cfg, catalog)).toMatchObject({ complete: false });
  });
  it('distinguishes remote, loopback and unconfigured endpoints across modes', () => {
    const cfg = defaultConfig('test');
    cfg.mode = 'server';
    cfg.server.url = 'https://example.org';
    expect(estimateModelMemory(cfg, catalog)).toMatchObject({ complete: true, lowGiB: 0, highGiB: 0 });
    cfg.server.url = 'http://127.0.0.1:18880';
    expect(estimateModelMemory(cfg, catalog)).toMatchObject({ complete: false });
    cfg.mode = 'api';
    cfg.api.llm.baseUrl = 'http://[::1]:8080/v1';
    cfg.api.asr.baseUrl = 'https://api.example.org';
    cfg.api.tts.baseUrl = '';
    const r = estimateModelMemory(cfg, catalog);
    expect(r.complete).toBe(false);
    expect(r.rows.map((m) => m.lowGiB)).toEqual([0, 0, 0, null, null]);
  });
});

function manager(models: Catalog['models'], dl: Downloader) {
  const dir = tempDir();
  return new ModelManager({
    catalog: { ...catalog, models }, dir: () => dir, config: () => defaultConfig('test'),
    downloader: dl, hfToken: () => null, freeBytes: async () => null,
  });
}

describe('local GGUF', () => {
  it('installs only after all hashes pass, requires installed files to run, and reinstalls after removal', async () => {
    const payload = 'ok';
    const sha256 = createHash('sha256').update(payload).digest('hex');
    const m = { ...q2, files: ['test.gguf', 'LICENSE'].map((path) => ({ path, size: 2, sha256 })) };
    const dl = new Downloader({ fetch: async () => new Response(payload), concurrency: 1, spaceMargin: 0 });
    const mm = manager([m], dl);
    const dir = mm.modelDir(m.id);
    const run = vi.fn(async () => '你好 [end of text]');
    expect((await testLocalBrain(mm, m.id, run)).ok).toBe(false);
    mkdirSync(dir);
    writeFileSync(join(dir, 'LICENSE'), 'xx');
    const states: number[] = [];
    dl.on('file-done', () => states.push(mm.installed().length));
    const idle = () => new Promise<void>((r) => dl.once('idle', r));
    const first = idle();
    await mm.start([m.id]);
    await first;
    expect(states).toEqual([0, 1]);
    expect(await testLocalBrain(mm, m.id, run)).toMatchObject({ ok: true, message: '本机大脑回复：你好' });
    expect(run).toHaveBeenCalledWith(join(dir, 'test.gguf'));
    truncateSync(join(dir, 'test.gguf'), 1);
    expect(mm.installed()).toEqual([]);
    expect(mm.remove(m.id)).toBe(true);
    const second = idle();
    await mm.start([m.id]);
    await second;
    expect(mm.installed()).toHaveLength(1);
    expect(existsSync(join(dir, 'test.gguf'))).toBe(true);
  });

  it.skipIf(!process.env.ALICE_QWEN38_Q2_GGUF)('verifies the real pinned Q2 file and generates an offline reply', async () => {
    const dl = new Downloader({ fetch: async () => { throw new Error('network disabled'); } });
    const mm = manager([q2], dl);
    const dir = mm.modelDir(q2.id);
    mkdirSync(dir);
    linkSync(process.env.ALICE_QWEN38_Q2_GGUF!, join(dir, q2.files[0].path));
    const done = new Promise<void>((r) => dl.once('idle', r));
    await mm.start([q2.id]);
    await done;
    const result = await testLocalBrain(mm, q2.id);
    console.info(result.message);
    expect(result.ok, result.message).toBe(true);
    expect(result.message).toMatch(/本机大脑回复：.*[\u4e00-\u9fff]/);
    expect(result.message).not.toContain('[end of text]');
  }, 240_000);
});
