import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import type { Mock } from 'vitest';
import { describe, expect, it, vi } from 'vitest';
import type { Catalog, CatalogEntry } from '@shared/catalog';
import { defaultConfig } from '@shared/config';
import { AutoModelDownloads } from '../../src/main/auto-model-downloads';
import { Downloader, type FetchLike } from '../../src/main/downloader';
import { ModelManager } from '../../src/main/models';
import { tempDir } from './helpers';

const bytes = Buffer.from('model fixture');
const entry = (id: string, required = false): CatalogEntry => ({
  id, label: id, component: required ? 'vad' : 'llm', modes: ['local'], description_zh: '', revision: 'fixture',
  repo: `fixture/${id}`, license: required ? 'open' : 'review', vram_gb: 0, requires: [], required,
  verified: true, verified_by: 'local-cache', access: 'public', tier_min_vram_gb: 0,
  files: [{ path: 'weights.bin', size: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }],
});
const catalog: Catalog = {
  schema: 1, version: 'fixture', generated: '', models: [entry('q4'), entry('q8'), entry('vad', true)],
  licenses: Object.fromEntries(['open', 'review'].map(id => [id, { id, name: id, url: '', summary_zh: '', requiresAcceptance: id === 'review' }])),
};
function setup(fetch: Mock<FetchLike> = vi.fn(async () => new Response(bytes)), free: () => Promise<number | null> = async () => 1e9) {
  const cfg = defaultConfig('desk-fixture');
  cfg.mode = 'local';
  cfg.models.dir = tempDir();
  cfg.models.selected.llm = 'q4';
  cfg.models.acceptedLicenses = ['review'];
  const dl = new Downloader({ fetch, freeBytes: free, concurrency: 1, retries: 0, spaceMargin: 1, throttleMs: 1 });
  const manager = new ModelManager({ catalog, config: () => cfg, dir: () => cfg.models.dir, hfToken: () => null, downloader: dl, freeBytes: free });
  const report = vi.fn();
  const auto = new AutoModelDownloads(manager, dl, report);
  const sync = () => auto.update(cfg);
  const use = (enabled: boolean) => { cfg.models.autoDownload = enabled; sync(); };
  return { cfg, dl, manager, report, fetch, sync, use };
}

describe('explicit model downloads from config.json', () => {
  it('does nothing by default, in a remote mode or without an explicit selection', async () => {
    const { cfg, use, sync, fetch } = setup();
    sync();
    cfg.mode = 'server';
    use(true);
    cfg.mode = 'api';
    sync();
    cfg.mode = 'local';
    cfg.models.selected.llm = '';
    sync();
    await new Promise<void>(r => setImmediate(r));
    expect(fetch).not.toHaveBeenCalled();
  });

  it('checks licenses before any fetch, fetches dependencies once, and skips installed files across restarts', async () => {
    const { cfg, dl, manager, report, use, sync, fetch } = setup();
    cfg.models.acceptedLicenses = [];
    use(true);
    await vi.waitFor(() => expect(report).toHaveBeenCalledWith('license_not_accepted', expect.stringContaining('review')));
    expect(fetch).not.toHaveBeenCalled();
    cfg.models.acceptedLicenses = ['review'];
    sync(); sync();
    await vi.waitFor(() => expect(manager.installed().map(m => m.id).sort()).toEqual(['q4', 'vad']));
    expect(fetch).toHaveBeenCalledTimes(2);
    const newProcess = new AutoModelDownloads(manager, dl, report);
    newProcess.update(cfg);
    await new Promise<void>(r => setImmediate(r));
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it('coalesces a changed plan while free-space lookup is pending', async () => {
    let release!: (n: number) => void;
    const initial = new Promise<number>(r => { release = r; });
    const free = vi.fn(async () => 1e9).mockImplementationOnce(() => initial);
    const { cfg, manager, use, sync, fetch } = setup(undefined, free);
    const previousDir = cfg.models.dir;
    use(true);
    cfg.models.dir = tempDir();
    cfg.models.selected.llm = 'q8';
    sync(); sync();
    release(1e9);
    await vi.waitFor(() => expect(manager.installed().map(m => m.id).sort()).toEqual(['q8', 'vad']));
    expect(existsSync(join(previousDir, 'q4'))).toBe(false);
    expect(fetch.mock.calls.every(([url]) => !url.includes('fixture/q4'))).toBe(true);
    expect(free).toHaveBeenCalledTimes(2);
  });

  it('retains a partial file on pause and resumes with Range after an explicit new plan', async () => {
    const fetch = vi.fn<FetchLike>(async (_url, init) => {
      if (init.headers.Range) {
        return new Response(bytes.subarray(4), { status: 206, headers: { 'content-range': `bytes 4-${bytes.length - 1}/${bytes.length}` } });
      }
      return new Response(bytes);
    });
    fetch.mockImplementationOnce(async () => new Response(new ReadableStream({ start(c) { c.enqueue(bytes.subarray(0, 4)); } })));
    const { cfg, manager, dl, use, sync } = setup(fetch);
    use(true);
    const part = join(cfg.models.dir, 'q4', 'weights.bin.part');
    await vi.waitFor(() => expect(existsSync(part) && statSync(part).size === 4).toBe(true));
    dl.pause();
    await vi.waitFor(() => expect(dl.idle).toBe(true));
    cfg.pet.alwaysOnTop = false;
    sync();
    expect(fetch).toHaveBeenCalledTimes(1);
    use(false);
    expect(readFileSync(part).equals(bytes.subarray(0, 4))).toBe(true);
    use(true);
    await vi.waitFor(() => expect(manager.installed().length).toBe(2));
    expect(fetch.mock.calls[1][1].headers.Range).toBe('bytes=4-');
  });

  it('switches directory during a transfer without deleting partial bytes or writing a stale marker', async () => {
    const fetch = vi.fn<FetchLike>(async () => new Response(bytes));
    fetch.mockImplementationOnce(async () => new Response(new ReadableStream({ start(c) { c.enqueue(bytes.subarray(0, 3)); } })));
    const { cfg, use, sync, manager } = setup(fetch);
    const old = cfg.models.dir;
    use(true);
    const part = join(old, 'q4', 'weights.bin.part');
    await vi.waitFor(() => expect(existsSync(part) && statSync(part).size === 3).toBe(true));
    cfg.models.dir = tempDir();
    cfg.models.selected.llm = 'q8';
    sync();
    await vi.waitFor(() => expect(manager.installed().map(m => m.id).sort()).toEqual(['q8', 'vad']));
    expect(readFileSync(part)).toEqual(bytes.subarray(0, 3));
    expect(existsSync(join(old, 'q4', '.alice-installed.json'))).toBe(false);
    expect(existsSync(join(cfg.models.dir, 'q4'))).toBe(false);
  });

  it('leaves an in-flight manual download alone while the auto plan changes', async () => {
    let complete!: () => void;
    const fetch = vi.fn<FetchLike>(async () => new Response(bytes));
    fetch.mockImplementationOnce(async () => new Response(new ReadableStream({
      start(c) { complete = () => { c.enqueue(bytes); c.close(); }; },
    })));
    const { cfg, manager, use } = setup(fetch);
    await manager.start(['q4']);
    cfg.models.selected.llm = 'q8';
    use(true); use(false);
    complete();
    await vi.waitFor(() => expect(manager.installed().map(m => m.id).sort()).toEqual(['q4', 'vad']));
    expect(fetch).toHaveBeenCalledTimes(2);
    use(true);
    await vi.waitFor(() => expect(manager.installed().length).toBe(3));
    expect(fetch).toHaveBeenCalledTimes(3);
  });

  it('reports insufficient space once, then rechecks when autoDownload is re-enabled', async () => {
    const free = vi.fn(async () => 0);
    const { use, sync, fetch, report, manager } = setup(undefined, free);
    use(true);
    await vi.waitFor(() => expect(report).toHaveBeenCalledWith('no_space', expect.stringContaining('空间不足')));
    sync(); sync();
    expect(report).toHaveBeenCalledTimes(1);
    expect(fetch).not.toHaveBeenCalled();
    free.mockResolvedValue(1e9);
    use(false); use(true);
    await vi.waitFor(() => expect(manager.installed().length).toBe(2));
  });
});
