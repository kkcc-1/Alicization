// Model catalog + install state. Files land in <models dir>/<model id>/<path>; a model whose every file downloaded and
// verified gets <model id>/.alice-installed.json. Nothing is downloaded until the user picked a mode and models.
import { existsSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';
import type { DownloadPlan, InstalledModel } from '@shared/api';
import { downloadBase, entryBytes, expandSelection, fileUrl, type Catalog, type CatalogEntry } from '@shared/catalog';
import type { AppConfig } from '@shared/config';
import { Downloader, type DlFile } from './downloader';

const MARKER = '.alice-installed.json';

export function loadCatalog(path: string): Catalog {
  const c = JSON.parse(readFileSync(path, 'utf8')) as Catalog;
  if (c.schema !== 1 || !Array.isArray(c.models)) throw new Error('unsupported model catalog');
  return c;
}

export interface ModelManagerDeps {
  catalog: Catalog;
  dir: () => string;
  config: () => AppConfig;
  hfToken: () => string | null;
  downloader: Downloader;
  freeBytes: (dir: string) => Promise<number | null>;
}

export class ModelManager {
  constructor(private readonly d: ModelManagerDeps) {
    d.downloader.on('file-done', (file: DlFile) => this.markCompleted(file.modelId));
  }

  get catalog(): Catalog {
    return this.d.catalog;
  }

  modelDir(id: string): string {
    const root = resolve(this.d.dir());
    const p = resolve(root, id);
    if (!p.startsWith(root + sep)) throw new Error('bad model id');
    return p;
  }

  private filesFor(entries: CatalogEntry[]): DlFile[] {
    const cfg = this.d.config();
    const base = downloadBase(cfg.models.source, cfg.models.customBase);
    const token = this.d.hfToken();
    const toHf = base === 'https://huggingface.co';
    const out: DlFile[] = [];
    for (const e of entries) {
      for (const f of e.files) {
        out.push({
          id: `${e.id}/${f.path}`,
          modelId: e.id,
          path: f.path,
          label: `${e.label} · ${f.path}`,
          url: fileUrl(base, e.repo, e.revision, f.path),
          dest: join(this.modelDir(e.id), ...f.path.split('/')),
          size: f.size,
          sha256: f.sha256,
          // the token only ever goes to huggingface.co itself (not to mirrors / custom hosts)
          headers: token && toHf ? { Authorization: `Bearer ${token}` } : undefined,
        });
      }
    }
    return out;
  }

  async plan(ids: string[]): Promise<DownloadPlan> {
    const cfg = this.d.config();
    const entries = expandSelection(this.d.catalog, ids, cfg.mode);
    const files = this.filesFor(entries);
    const totalBytes = entries.reduce((n, e) => n + entryBytes(e), 0);
    const remaining = Downloader.remainingBytes(files);
    const dir = this.d.dir();
    const free = await this.d.freeBytes(dir);
    const lic = new Map<string, DownloadPlan['licenses'][number]>();
    for (const e of entries) {
      const L = this.d.catalog.licenses[e.license];
      if (!L) continue;
      const cur = lic.get(L.id) ?? { id: L.id, name: L.name, url: L.url, requiresAcceptance: L.requiresAcceptance, models: [] };
      cur.models.push(e.label);
      lic.set(L.id, cur);
    }
    return {
      modelIds: entries.map((e) => e.id),
      files: entries.flatMap((e) => e.files.map((f) => ({ modelId: e.id, path: f.path, size: f.size }))),
      totalBytes,
      alreadyBytes: totalBytes - remaining,
      freeBytes: free,
      enoughSpace: free === null ? true : free >= remaining + 200 * 1024 * 1024,
      licenses: [...lic.values()],
      dir,
    };
  }

  async start(ids: string[], automaticCurrent?: () => boolean): Promise<{ ok: boolean; error?: string }> {
    const cfg = this.d.config();
    const entries = expandSelection(this.d.catalog, ids, cfg.mode);
    const missing = entries.filter((e) => !e.verified);
    if (missing.length) return { ok: false, error: `unverified: ${missing.map((m) => m.id).join(', ')}` };
    for (const e of entries) {
      const L = this.d.catalog.licenses[e.license];
      if (L?.requiresAcceptance && !cfg.models.acceptedLicenses.includes(L.id)) return { ok: false, error: `license_not_accepted: ${L.id}` };
    }
    const installed = new Set(automaticCurrent ? this.installed().map((m) => m.id) : []);
    const pending = entries.filter((m) => !installed.has(m.id));
    if (!pending.length) return { ok: true };
    const files = this.filesFor(pending);
    const r = await this.d.downloader.start(files, automaticCurrent);
    if (automaticCurrent && !automaticCurrent()) return { ok: false, error: 'superseded' };
    if (r.ok) {
      for (const e of pending) {
        if (files.filter((f) => f.modelId === e.id).every((f) => this.d.downloader.verified(f))) {
          if (!existsSync(join(this.modelDir(e.id), MARKER))) this.markCompleted(e.id);
        } else {
          rmSync(join(this.modelDir(e.id), MARKER), { force: true });
        }
      }
    }
    return { ok: r.ok, error: r.error };
  }

  /** Only mark the current destination after each file passed the downloader's digest check. */
  private markCompleted(id: string): void {
    const e = this.d.catalog.models.find((m) => m.id === id);
    if (!e?.verified || !e.files.length) return;
    const dir = this.modelDir(id);
    if (!e.files.every((f) => this.d.downloader.verified({
      ...f, id: `${id}/${f.path}`, dest: join(dir, f.path),
    }))) return;
    const m: InstalledModel = { id: e.id, revision: e.revision, bytes: entryBytes(e), completedAt: new Date().toISOString() };
    writeFileSync(join(this.modelDir(id), MARKER), JSON.stringify(m, null, 1));
  }

  installed(): InstalledModel[] {
    const out: InstalledModel[] = [];
    for (const e of this.d.catalog.models) {
      const dir = this.modelDir(e.id);
      const p = join(dir, MARKER);
      if (!existsSync(p)) continue;
      try {
        const m = JSON.parse(readFileSync(p, 'utf8')) as InstalledModel;
        if (m.id !== e.id || m.revision !== e.revision || !e.verified || !e.files.length) continue;
        if (e.files.every((f) => statSync(join(dir, f.path)).size === f.size)) {
          out.push({ ...m, bytes: entryBytes(e) });
        }
      } catch {
        // An old marker, removed file or changed directory needs verification again.
      }
    }
    return out;
  }

  remove(id: string): boolean {
    if (!this.d.catalog.models.some((m) => m.id === id)) return false;
    for (const s of this.d.downloader.status()) if (s.modelId === id) this.d.downloader.cancel(s.id);
    const dir = this.modelDir(id);
    if (!existsSync(dir)) return false;
    rmSync(dir, { recursive: true, force: true });
    return true;
  }
}
