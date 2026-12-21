import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync, lstatSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join, dirname } from 'node:path';
import { unzip, type Unzipped } from 'fflate';
import type { UpdateStatus } from '@shared/api';
import { feedUrl, newer, treeDigest, verifyRelease, type Release } from './update-format';

function read(path: string) {
  try { return readFileSync(path, 'utf8'); } catch { return ''; }
}
function atomic(path: string, raw: string) {
  const temp = path + '.' + randomUUID();
  writeFileSync(temp, raw, { flag: 'wx' });
  renameSync(temp, path);
}
function physical<T>(fn: () => T): T {
  const old = process.noAsar;
  try { process.noAsar = true; return fn(); } finally { process.noAsar = old; }
}
export function activeUpdate(root: string, current: string) {
  try {
    const r = verifyRelease(read(join(root, 'active.json')));
    const dir = join(root, r.sha256);
    if (newer(r.version, current) && physical(() => treeDigest(dir)) === r.tree)
      return join(dir, 'ALICE.exe');
  } catch { /* Keep using the known working application if an update was removed or damaged. */ }
  return null;
}

async function receive(url: string, limit: number, signal: AbortSignal, report?: (percent: number) => void) {
  const res = await fetch(url, { redirect: 'error', signal, credentials: 'omit' });
  if (!res.ok) throw Error('network');
  if (res.status === 204 || !res.body) return Buffer.alloc(0);
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0, last = -1;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.length;
      if (size > limit) throw Error('size');
      chunks.push(value);
      const pct = Math.floor(size * 100 / limit);
      if (pct !== last) report?.(pct);
      last = pct;
    }
    return Buffer.concat(chunks, size);
  } finally { await reader.cancel().catch(() => {}); }
}

async function extract(bytes: Buffer, dir: string) {
  const files = await new Promise<Unzipped>((resolve, reject) =>
    unzip(bytes, (err, data) => err ? reject(err) : resolve(data)));
  if (!files['ALICE.exe'] || !files['resources/app.asar']) throw Error('incomplete');
  for (const [name, data] of Object.entries(files)) {
    if (/[:\\]/.test(name) || name.startsWith('/') || name.split('/').includes('..')) throw Error('path');
    if (name.endsWith('/')) continue;
    const dest = join(dir, name);
    await mkdir(dirname(dest), { recursive: true });
    // Electron treats *.asar as a directory. Write the physical archive under a temporary name.
    if (dest.endsWith('.asar')) {
      await writeFile(dest + '.part', data, { flag: 'wx' });
      physical(() => renameSync(dest + '.part', dest));
    } else await writeFile(dest, data, { flag: 'wx' });
  }
}

interface Options {
  root: string;
  version: string;
  feed?: string;
  changed: (state: UpdateStatus, show: boolean) => void;
  restart: (path: string) => void;
}

export class WindowsUpdates {
  private release?: Release;
  private raw = '';
  private state: UpdateStatus;
  private lifetime = new AbortController();
  private preparing?: Promise<void>;
  private waiting = false;
  private seen = 0;
  private later = 0;
  private restart = false;
  private url: string;
  constructor(private opts: Options) {
    mkdirSync(opts.root, { recursive: true });
    this.url = feedUrl(opts.feed);
    this.state = { current: opts.version, auto: read(this.path('automatic')) === 'yes', phase: 'idle' };
    this.later = Number(read(this.path('later'))) || 0;
    const cached = read(this.path('pending.json'));
    if (cached) {
      try {
        const r = verifyRelease(cached);
        if (newer(r.version, opts.version)) {
          this.raw = cached;
          this.release = r;
          this.state = { ...this.state, version: r.version, notes: r.notes, phase: 'available' };
        }
      } catch { /* Never trust damaged cache files. */ }
    }
  }
  private path(name: string) { return join(this.opts.root, name); }
  status() { return { ...this.state }; }
  private set(change: Partial<UpdateStatus>, show = false) {
    Object.assign(this.state, change);
    if (!this.lifetime.signal.aborted) this.opts.changed(this.status(), show);
  }
  start() {
    if (this.release) this.offer();
    void this.watch();
  }
  private async watch() {
    let delay = 1000;
    let first = true;
    while (!this.lifetime.signal.aborted) {
      try {
        await this.check(first ? 'initial' : 'watch');
        delay = 1000;
      } catch { delay = Math.min(delay * 2, 60000); }
      first = false;
      if (this.lifetime.signal.aborted) return;
      await new Promise<void>(resolve => setTimeout(resolve, delay).unref());
    }
  }
  async check(mode: 'manual' | 'watch' | 'initial' = 'manual') {
    const manual = mode === 'manual';
    if (manual && !this.release) this.set({ phase: 'checking', error: undefined });
    let error: UpdateStatus['error'] = 'network';
    try {
      const suffix = mode === 'watch' ? 'watch?after=' + this.seen : 'latest.json';
      const bytes = await receive(this.url + suffix, 32768,
        AbortSignal.any([this.lifetime.signal, AbortSignal.timeout(mode === 'watch' ? 35000 : 10000)]));
      if (bytes.length) {
        error = 'verify';
        const raw = bytes.toString();
        const r = verifyRelease(raw);
        if (this.preparing) await this.preparing;
        if (this.lifetime.signal.aborted || this.restart) return;
        const prev = this.release;
        if (newer(r.version, this.state.current) && (!prev || (r.revision > prev.revision &&
          (newer(r.version, prev.version) || (prev.version === r.version && r.sha256 === prev.sha256))))) {
          atomic(this.path('pending.json'), raw);
          this.raw = raw;
          this.seen = r.revision;
          this.release = r;
          this.offer();
          return;
        }
        this.seen = r.revision;
      }
      if (manual && !this.preparing) this.set({ phase: this.release ? (this.state.phase === 'ready' ? 'ready' : 'available') : 'idle', error: undefined });
    } catch {
      if (manual && !this.preparing && this.state.phase !== 'ready') this.set({ phase: 'error', error });
      if (!manual) throw Error('feed unavailable');
    }
  }
  private offer() {
    const r = this.release!;
    const prompt = r.push && r.revision !== this.later;
    this.set({ version: r.version, notes: r.notes, phase: 'available', prompt, error: undefined, percent: undefined }, prompt);
    if (this.state.auto && this.later !== r.revision) void this.prepare();
  }
  automatic(enabled: boolean) {
    atomic(this.path('automatic'), enabled ? 'yes' : 'no');
    this.set({ auto: enabled });
    if (enabled && this.release) {
      this.later = 0;
      atomic(this.path('later'), '0');
      void this.prepare();
    }
  }
  defer() {
    if (!this.release) return;
    this.later = this.release.revision;
    atomic(this.path('later'), String(this.later));
    this.waiting = false;
    this.set({ prompt: false });
  }
  async now() {
    if (!this.release || this.restart) return;
    if (this.preparing && this.state.phase !== 'downloading') await this.preparing;
    if (this.restart || this.lifetime.signal.aborted) return;
    this.waiting = true;
    await this.prepare();
  }
  private prepare(): Promise<void> {
    if (!this.preparing) this.preparing = this.stage().finally(() => { this.preparing = undefined; });
    return this.preparing;
  }
  private async stage() {
    const r = this.release!;
    const dir = this.path(r.sha256);
    const temp = this.path('stage-' + randomUUID());
    let error: UpdateStatus['error'] = 'install';
    try {
      if (!existsSync(dir) || physical(() => treeDigest(dir)) !== r.tree) {
        this.set({ phase: 'downloading', percent: 0, error: undefined });
        error = 'network';
        const zip = await receive(this.url + r.sha256 + '.zip', r.size,
          AbortSignal.any([this.lifetime.signal, AbortSignal.timeout(600000)]), percent => this.set({ percent }));
        error = 'verify';
        if (zip.length !== r.size || createHash('sha256').update(zip).digest('hex') !== r.sha256) throw Error('corrupt');
        error = 'install';
        await extract(zip, temp);
        if (physical(() => treeDigest(temp)) !== r.tree) { error = 'verify'; throw Error('invalid contents'); }
        if (existsSync(dir)) renameSync(dir, this.path('damaged-' + randomUUID()));
        renameSync(temp, dir);
      }
      this.set({ phase: 'ready', percent: 100, error: undefined });
      if (this.waiting && !this.lifetime.signal.aborted) {
        this.activate();
        this.restart = true;
        this.opts.restart(join(dir, 'ALICE.exe'));
      }
    } catch {
      this.waiting = false;
      this.set({ phase: 'error', error });
    } finally {
      try { physical(() => rmSync(temp, { recursive: true, force: true })); } catch { /* locked by antivirus */ }
    }
  }
  private activate() {
    const previous = read(this.path('active.json'));
    if (previous && previous !== this.raw) {
      // Retain one rollback. Only retire an older copy we installed and can still verify in full.
      try {
        const current = verifyRelease(previous);
        if (current.sha256 !== this.release?.sha256) {
          this.retirePrevious(current);
          atomic(this.path('previous.json'), previous);
        }
      } catch { /* A damaged rollback record must not block a verified update. */ }
    }
    atomic(this.path('active.json'), this.raw);
  }
  private retirePrevious(current: Release) {
    try {
      const old = verifyRelease(read(this.path('previous.json')));
      const dir = this.path(old.sha256);
      if (!newer(current.version, old.version) || old.sha256 === current.sha256 || old.sha256 === this.release?.sha256 ||
          dir.toLowerCase() === dirname(process.execPath).toLowerCase() || lstatSync(dir).isSymbolicLink()) return;
      physical(() => {
        if (treeDigest(dir) === old.tree) rmSync(dir, { recursive: true, force: true });
      });
    } catch { /* Leave unknown, modified or in-use directories alone. */ }
  }
  stop() {
    this.lifetime.abort();
    if (!this.restart && this.state.auto && this.state.phase === 'ready' && this.release?.revision !== this.later) {
      try { this.activate(); } catch { /* Next launch can retry. */ }
    }
  }
}
