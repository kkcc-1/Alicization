// Optional network check (ALICE_NET_TESTS=1): download the two small required models from Hugging Face exactly as the
// app does (catalog URL, Downloader, sha256) - a few MB, never the GB-sized ones.
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { downloadBase, fileUrl, type Catalog } from '@shared/catalog';
import { Downloader, type DlFile } from '../../src/main/downloader';
import { tempDir } from './helpers';

const catalog = JSON.parse(readFileSync(resolve(__dirname, '../../resources/model-catalog.json'), 'utf8')) as Catalog;

describe.skipIf(!process.env.ALICE_NET_TESTS)('catalog against Hugging Face (network)', () => {
  it('VAD and smart-turn download and verify from the pinned revisions', async () => {
    const dir = tempDir();
    const files: DlFile[] = catalog.models
      .filter((m) => m.id === 'vad-silero' || m.id === 'turn-smart-turn-v3')
      .flatMap((m) => m.files.map((f) => ({ id: `${m.id}/${f.path}`, modelId: m.id, path: f.path, label: f.path, url: fileUrl(downloadBase('hf', ''), m.repo, m.revision, f.path), dest: join(dir, m.id, f.path), size: f.size, sha256: f.sha256 })));
    const d = new Downloader({ fetch: (u, i) => fetch(u, i) });
    const done = new Promise<void>((r) => d.once('idle', () => r()));
    expect((await d.start(files)).ok).toBe(true);
    await done;
    expect(d.status().map((s) => `${s.id}:${s.state}`)).toEqual(files.map((f) => `${f.id}:done`));
  }, 120_000);
});
