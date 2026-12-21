// Resumable, verified downloads (pure Node + an injected fetch, so the app uses Electron's net.fetch with the system
// proxy and the tests use a local HTTP server).
//
//   * <dest>.part + HTTP Range resume; a server that ignores Range (200) restarts the file
//   * 2 files at a time, 3 retries per file with exponential back-off (network errors, 5xx, 408, 429, short reads)
//   * sha256 checked when a file completes; a mismatch deletes it and downloads once more, then fails
//   * free-space check before starting; pause / resume / cancel per file or for everything
//   * progress events throttled to one per 250 ms
import { EventEmitter } from 'node:events';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, existsSync, mkdirSync, renameSync, rmSync, statSync } from 'node:fs';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { statfs } from 'node:fs/promises';
import { dirname } from 'node:path';
import type { DownloadItemStatus, DownloadState } from '@shared/api';

export interface DlFile {
  id: string;
  modelId: string;
  path: string;
  label: string;
  url: string;
  dest: string;
  size: number;
  sha256: string;
  headers?: Record<string, string>;
}

export type FetchLike = (url: string, init: { headers: Record<string, string>; signal: AbortSignal }) => Promise<Response>;

export interface DownloaderOptions {
  fetch: FetchLike;
  freeBytes?: (dir: string) => Promise<number | null>;
  concurrency?: number;
  retries?: number;
  backoffMs?: (attempt: number) => number;
  throttleMs?: number;
  /** bytes kept free beyond what the downloads need */
  spaceMargin?: number;
  now?: () => number;
}

interface Item extends DlFile {
  automaticCurrent?: () => boolean;
  state: DownloadState;
  received: number;
  speed: number;
  attempts: number;
  error?: string;
  ctrl: AbortController | null;
  abortReason: 'pause' | 'cancel' | null;
  lastTick: { t: number; bytes: number };
  rehashed: boolean;
}

class HttpStatusError extends Error {
  constructor(readonly status: number) {
    super(`HTTP ${status}`);
  }
  get retryable(): boolean {
    return this.status >= 500 || this.status === 408 || this.status === 429;
  }
}

export async function defaultFreeBytes(dir: string): Promise<number | null> {
  let d = dir;
  // statfs needs an existing path: walk up to the nearest existing parent
  for (let i = 0; i < 32 && !existsSync(d); i++) d = dirname(d);
  try {
    const s = await statfs(d);
    return Number(s.bavail) * Number(s.bsize);
  } catch {
    return null;
  }
}

export function sha256File(path: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const h = createHash('sha256');
    // Multi-GB Live shards: avoid hundreds of thousands of tiny reads on Windows.
    createReadStream(path, { highWaterMark: 4 * 1024 * 1024 })
      .on('data', (c) => h.update(c))
      .on('end', () => resolve(h.digest('hex')))
      .on('error', reject);
  });
}

const sizeOf = (p: string) => (existsSync(p) ? statSync(p).size : 0);

export class Downloader extends EventEmitter {
  private items = new Map<string, Item>();
  private running = 0;
  private lastEmit = 0;
  private emitTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly o: Required<Omit<DownloaderOptions, 'freeBytes'>> & { freeBytes: (dir: string) => Promise<number | null> };

  constructor(opts: DownloaderOptions) {
    super();
    this.o = {
      concurrency: 2,
      retries: 3,
      backoffMs: (a) => Math.min(30_000, 1000 * 2 ** (a - 1)),
      throttleMs: 250,
      spaceMargin: 200 * 1024 * 1024,
      now: () => Date.now(),
      freeBytes: defaultFreeBytes,
      ...opts,
    } as typeof this.o;
  }

  /** Bytes still to fetch for these files (complete + verified-size files count as done). */
  static remainingBytes(files: DlFile[]): number {
    let n = 0;
    for (const f of files) {
      if (sizeOf(f.dest) === f.size) continue;
      n += Math.max(0, f.size - Math.min(sizeOf(`${f.dest}.part`), f.size));
    }
    return n;
  }

  verified(file: Pick<DlFile, 'id' | 'dest' | 'sha256' | 'size'>): boolean {
    const item = this.items.get(file.id);
    return item?.state === 'done' && item.dest === file.dest && item.sha256 === file.sha256 && sizeOf(file.dest) === file.size;
  }

  async start(files: DlFile[], automaticCurrent?: () => boolean): Promise<{ ok: boolean; error?: string; needed?: number; free?: number | null }> {
    const otherDestination = files.some((f) => {
      const it = this.items.get(f.id);
      return it && it.dest !== f.dest && !['done', 'cancelled', 'error'].includes(it.state);
    });
    if (otherDestination) return { ok: false, error: '同一模型还在其他目录的队列中。请先取消原下载，再从新目录开始。' };
    const shouldStart = (f: DlFile) => {
      const it = this.items.get(f.id);
      return !it || it.state === 'error' || it.state === 'cancelled' || (it.state === 'done' && !this.verified(f));
    };
    const fresh = files.filter(shouldStart);
    const needed = Downloader.remainingBytes(fresh);
    if (fresh.length) {
      const free = await this.o.freeBytes(dirname(fresh[0].dest));
      if (automaticCurrent && !automaticCurrent()) return { ok: false, error: 'superseded' };
      if (free !== null && free < needed + this.o.spaceMargin) {
        this.emit('no-space', { needed, free });
        return { ok: false, error: 'no_space', needed, free };
      }
    }
    for (const f of fresh) {
      if (!shouldStart(f)) continue;
      this.items.set(f.id, {
        ...f, automaticCurrent, state: 'queued', received: Math.min(sizeOf(`${f.dest}.part`), f.size), speed: 0, attempts: 0,
        ctrl: null, abortReason: null, lastTick: { t: this.o.now(), bytes: 0 }, rehashed: false,
      });
    }
    this.pump();
    this.emitProgress(true);
    return { ok: true, needed };
  }

  status(): DownloadItemStatus[] {
    return [...this.items.values()].map((it) => ({
      id: it.id,
      modelId: it.modelId,
      path: it.path,
      label: it.label,
      size: it.size,
      received: it.received,
      speed: it.speed,
      etaS: it.speed > 0 && it.state === 'downloading' ? Math.round((it.size - it.received) / it.speed) : null,
      state: it.state,
      error: it.error,
      attempts: it.attempts,
    }));
  }

  get idle(): boolean {
    return this.running === 0 && ![...this.items.values()].some((i) => i.state === 'queued');
  }

  private targets(id?: string): Item[] {
    return id ? [this.items.get(id)].filter((x): x is Item => !!x) : [...this.items.values()];
  }

  pause(id?: string): void {
    for (const it of this.targets(id)) {
      if (it.state === 'downloading' || it.state === 'verifying') {
        it.abortReason = 'pause';
        it.ctrl?.abort();
      } else if (it.state === 'queued') {
        it.state = 'paused';
      }
    }
    this.emitProgress(true);
  }

  resume(id?: string): void {
    for (const it of this.targets(id)) {
      if (it.state === 'paused' || it.state === 'error') {
        // a failed file gets a fresh set of retries; a paused one keeps its count
        if (it.state === 'error') it.attempts = 0;
        it.state = 'queued';
        it.error = undefined;
        it.rehashed = false;
      }
    }
    this.pump();
    this.emitProgress(true);
  }

  cancel(id?: string): void {
    for (const it of this.targets(id)) {
      if (it.state === 'downloading' || it.state === 'verifying') {
        it.abortReason = 'cancel';
        it.ctrl?.abort();
      } else if (it.state !== 'done') {
        rmSync(`${it.dest}.part`, { force: true });
        it.state = 'cancelled';
        it.received = 0;
      }
    }
    this.emitProgress(true);
  }

  /** A changed JSON plan relinquishes only its own files, preserving partial bytes and manual work. */
  retireAutomatic(): void {
    let changed = false;
    for (const [id, it] of this.items) {
      if (!it.automaticCurrent || it.automaticCurrent() || it.state === 'done') continue;
      changed = true;
      if (it.state === 'downloading' || it.state === 'verifying') {
        it.abortReason = 'pause';
        it.ctrl?.abort();
      } else {
        this.items.delete(id);
      }
    }
    if (changed) this.emitProgress(true);
  }

  /** Drop finished / cancelled entries from the list. */
  clearFinished(): void {
    for (const [id, it] of this.items) if (it.state === 'done' || it.state === 'cancelled') this.items.delete(id);
  }

  private pump(): void {
    for (const it of this.items.values()) {
      if (this.running >= this.o.concurrency) break;
      if (it.state !== 'queued') continue;
      this.running++;
      it.state = 'downloading';
      void this.run(it).catch((error: Error) => {
        it.state = 'error';
        it.error = error.message;
        this.emit('file-error', { id: it.id, modelId: it.modelId, path: it.path, error: error.message });
      }).finally(() => {
        this.running--;
        if (it.automaticCurrent && !it.automaticCurrent() && this.items.get(it.id) === it && it.state !== 'done') {
          this.items.delete(it.id);
        }
        this.emitProgress(true);
        this.pump();
        if (this.idle) this.emit('idle', this.status());
      });
    }
  }

  private async run(it: Item): Promise<void> {
    const part = `${it.dest}.part`;
    mkdirSync(dirname(it.dest), { recursive: true });
    // already complete from an earlier run?
    if (sizeOf(it.dest) === it.size && !existsSync(part)) {
      it.state = 'verifying';
      this.emitProgress(true);
      const digest = await sha256File(it.dest);
      if (it.abortReason) {
        it.state = it.abortReason === 'pause' ? 'paused' : 'cancelled';
        return;
      }
      if (digest === it.sha256) {
        it.received = it.size;
        it.state = 'done';
        this.emit('file-done', it);
        return;
      }
      rmSync(it.dest, { force: true });
    }
    for (;;) {
      it.attempts++;
      it.abortReason = null;
      it.ctrl = new AbortController();
      try {
        await this.fetchOnce(it, part);
        it.state = 'verifying';
        this.emitProgress(true);
        const got = await sha256File(part);
        if (it.abortReason) throw new Error('verification interrupted');
        if (got !== it.sha256) {
          rmSync(part, { force: true });
          it.received = 0;
          if (!it.rehashed) {
            it.rehashed = true;
            this.emit('warn', { id: it.id, code: 'checksum_mismatch_retry', expected: it.sha256, got });
            it.state = 'downloading';
            it.attempts--; // the re-download after a bad hash is not a network retry
            continue;
          }
          throw Object.assign(new Error('checksum_mismatch'), { fatal: true, detail: { expected: it.sha256, got } });
        }
        renameSync(part, it.dest);
        it.received = it.size;
        it.state = 'done';
        this.emit('file-done', it);
        return;
      } catch (e) {
        if (it.abortReason === 'pause') {
          it.state = 'paused';
          it.received = Math.min(sizeOf(part), it.size);
          return;
        }
        if (it.abortReason === 'cancel') {
          rmSync(part, { force: true });
          it.state = 'cancelled';
          it.received = 0;
          return;
        }
        const fatal = (e as { fatal?: boolean }).fatal || (e instanceof HttpStatusError && !e.retryable);
        const msg = e instanceof Error ? e.message : String(e);
        if (fatal || it.attempts > this.o.retries) {
          it.state = 'error';
          it.error = msg;
          it.received = Math.min(sizeOf(part), it.size);
          this.emit('file-error', { id: it.id, modelId: it.modelId, path: it.path, error: msg, attempts: it.attempts, detail: (e as { detail?: unknown }).detail });
          return;
        }
        this.emit('warn', { id: it.id, code: 'retry', attempt: it.attempts, error: msg });
        await new Promise((r) => setTimeout(r, this.o.backoffMs(it.attempts)));
        // paused / cancelled while waiting for the retry
        if (it.abortReason === 'pause') {
          it.state = 'paused';
          return;
        }
        if (it.abortReason === 'cancel') {
          rmSync(part, { force: true });
          it.state = 'cancelled';
          it.received = 0;
          return;
        }
      } finally {
        it.ctrl = null;
      }
    }
  }

  private async fetchOnce(it: Item, part: string): Promise<void> {
    let have = sizeOf(part);
    if (have > it.size) {
      rmSync(part, { force: true });
      have = 0;
    }
    it.received = have;
    if (have === it.size) return;
    const headers: Record<string, string> = { ...(it.headers ?? {}) };
    if (have > 0) headers.Range = `bytes=${have}-`;
    const res = await this.o.fetch(it.url, { headers, signal: it.ctrl!.signal });
    if (res.status === 416) {
      // the part is already complete (or the server lost the file): verify decides
      await res.body?.cancel().catch(() => undefined);
      return;
    }
    if (res.status !== 200 && res.status !== 206) {
      await res.body?.cancel().catch(() => undefined);
      throw new HttpStatusError(res.status);
    }
    if (!res.body) throw new Error('empty body');
    if (res.status === 206) {
      const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(res.headers.get('content-range') ?? '');
      if (!range || Number(range[1]) !== have || Number(range[3]) !== it.size) {
        await res.body.cancel().catch(() => undefined);
        throw new Error('invalid Content-Range');
      }
    } else if (have > 0) {
      have = 0;
      it.received = 0;
    }
    it.lastTick = { t: this.o.now(), bytes: it.received };
    const meter = new Transform({
      transform: (chunk: Buffer, _encoding, callback) => {
        it.received += chunk.length;
        this.tickSpeed(it);
        this.emitProgress(false);
        if (it.received > it.size) callback(new Error('more data than expected'));
        else callback(null, chunk);
      },
    });
    await pipeline(
      Readable.fromWeb(res.body as import('node:stream/web').ReadableStream<Uint8Array>), meter,
      createWriteStream(part, { flags: have > 0 ? 'a' : 'w' }), { signal: it.ctrl!.signal },
    );
    if (it.received !== it.size) throw new Error(`short read ${it.received}/${it.size}`);
  }

  private tickSpeed(it: Item): void {
    const t = this.o.now();
    const dt = t - it.lastTick.t;
    if (dt >= 500) {
      const inst = ((it.received - it.lastTick.bytes) * 1000) / dt;
      it.speed = it.speed ? it.speed * 0.6 + inst * 0.4 : inst;
      it.lastTick = { t, bytes: it.received };
    }
  }

  private emitProgress(force: boolean): void {
    const t = this.o.now();
    if (force || t - this.lastEmit >= this.o.throttleMs) {
      this.lastEmit = t;
      if (this.emitTimer) {
        clearTimeout(this.emitTimer);
        this.emitTimer = null;
      }
      this.emit('progress', this.status());
      return;
    }
    if (!this.emitTimer) {
      this.emitTimer = setTimeout(() => {
        this.emitTimer = null;
        this.lastEmit = this.o.now();
        this.emit('progress', this.status());
      }, this.o.throttleMs - (t - this.lastEmit));
    }
  }
}
