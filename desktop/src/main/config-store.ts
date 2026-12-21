// config.json in userData: migrated on load, written atomically (tmp + rename), broadcast on change.
//
// The file may be written by hand or by an AI agent (docs/ai-setup.md): a partial file is fine (missing fields =
// defaults), UTF-8 with or without BOM and UTF-16 (PowerShell 5's default) are read, and the store keeps the parsed
// object as written (`raw`) so that a later check can report every unknown or invalid field instead of silently
// dropping it. The file is only rewritten when it must be: an old format is migrated, a missing userId is added,
// the `secrets` block is moved into safeStorage (config-import.ts), or the app itself changes a setting (then the
// whole, sanitised config is written, except when selecting the interface language).
import { existsSync, mkdirSync, readFileSync, renameSync, watchFile, unwatchFile, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { createHash, randomBytes } from 'node:crypto';
import {
  applyConfigPatch,
  CONFIG_VERSION,
  isObj,
  migrateConfig,
  newUserId,
  USER_ID_RE,
  type AppConfig,
  type DeepPartial,
  type ToolPolicy,
} from '@shared/config';

export interface ConfigStoreOptions {
  path: string;
  defaultPolicies: Record<string, ToolPolicy>;
  onNote?: (note: string) => void;
  /** never write the file (another instance owns it) */
  readOnly?: boolean;
  /** Keep the current memory owner when a running agent writes a partial file. */
  fallbackUserId?: string;
  /**
   * --check-config: an unparseable file stays where it is (so it can be fixed in place) and no default file is
   * created when there is none. Normal start-up moves a broken file to config.json.corrupt-<ms> and writes defaults.
   */
  checkOnly?: boolean;
}

export type ConfigEncoding = 'utf8' | 'utf8-bom' | 'utf16le' | 'utf16be';

export interface ConfigLoadInfo {
  exists: boolean;
  encoding: ConfigEncoding | null;
  /** where the file stopped being JSON (1-based); the hint never quotes the file */
  parseError: { line: number; column: number; hint: string } | null;
  /** the broken file was renamed to this path */
  movedTo: string | null;
  /** version found on disk (0 = none / unreadable) */
  from: number;
  notes: string[];
  /** a userId was generated and written back */
  userIdAdded: boolean;
}

const cryptoRand = () => randomBytes(1)[0] / 256;

/** Decode config bytes: UTF-8 (BOM optional), UTF-16 LE / BE (BOM, or LE without one). */
export function decodeConfigBytes(buf: Buffer): { text: string; encoding: ConfigEncoding } {
  if (buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) return { text: buf.subarray(3).toString('utf8'), encoding: 'utf8-bom' };
  if (buf.length >= 2 && buf[0] === 0xff && buf[1] === 0xfe) return { text: buf.subarray(2).toString('utf16le'), encoding: 'utf16le' };
  if (buf.length >= 2 && buf[0] === 0xfe && buf[1] === 0xff) {
    const body = Buffer.from(buf.subarray(2, buf.length - (buf.length % 2)));
    body.swap16();
    return { text: body.toString('utf16le'), encoding: 'utf16be' };
  }
  // UTF-16 LE without a BOM: every other byte of ASCII JSON is zero
  if (buf.length >= 4 && buf[1] === 0 && buf[3] === 0 && buf[0] !== 0) return { text: buf.toString('utf16le'), encoding: 'utf16le' };
  return { text: buf.toString('utf8'), encoding: 'utf8' };
}

/**
 * Offset of the first JSON syntax error (null = valid). V8's own messages sometimes quote a slice of the input
 * (which may contain a password), so the position is found here and the message is built from it.
 */
export function jsonErrorOffset(text: string): number | null {
  let i = 0;
  const n = text.length;
  const ws = () => {
    while (i < n && ' \t\r\n'.includes(text[i])) i++;
  };
  const fail = (): never => {
    throw i;
  };
  const lit = (w: string) => {
    if (text.startsWith(w, i)) i += w.length;
    else fail();
  };
  const str = () => {
    if (text[i] !== '"') fail();
    i++;
    while (i < n) {
      const c = text[i];
      if (c === '"') {
        i++;
        return;
      }
      if (c === '\\') {
        const e = text[i + 1];
        if (e === 'u') {
          if (!/^[0-9a-fA-F]{4}$/.test(text.slice(i + 2, i + 6))) {
            i += 1;
            fail();
          }
          i += 6;
        } else if (e !== undefined && '"\\/bfnrt'.includes(e)) i += 2;
        else {
          i += 1;
          fail();
        }
      } else if (c.charCodeAt(0) < 0x20) fail();
      else i++;
    }
    fail();
  };
  const num = () => {
    const m = /^-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?/.exec(text.slice(i, i + 400));
    if (!m || m[0] === '' || m[0] === '-') fail();
    i += m![0].length;
  };
  const value = (): void => {
    ws();
    const c = text[i];
    if (c === '{') {
      i++;
      ws();
      if (text[i] === '}') {
        i++;
        return;
      }
      for (;;) {
        ws();
        str();
        ws();
        if (text[i] !== ':') fail();
        i++;
        value();
        ws();
        if (text[i] === ',') {
          i++;
          continue;
        }
        if (text[i] === '}') {
          i++;
          return;
        }
        fail();
      }
    }
    if (c === '[') {
      i++;
      ws();
      if (text[i] === ']') {
        i++;
        return;
      }
      for (;;) {
        value();
        ws();
        if (text[i] === ',') {
          i++;
          continue;
        }
        if (text[i] === ']') {
          i++;
          return;
        }
        fail();
      }
    }
    if (c === '"') return str();
    if (c === 't') return lit('true');
    if (c === 'f') return lit('false');
    if (c === 'n') return lit('null');
    if (c === '-' || (c >= '0' && c <= '9')) return num();
    fail();
  };
  try {
    value();
    ws();
    if (i < n) fail();
    return null;
  } catch (e) {
    if (typeof e === 'number') return Math.min(e, n);
    return 0; // too deeply nested for the stack: report the start
  }
}

export function describeJsonError(text: string, offset: number): { line: number; column: number; hint: string } {
  const before = text.slice(0, offset);
  const line = before.split('\n').length;
  const column = offset - before.lastIndexOf('\n');
  const c = text[offset];
  const prev = before.trimEnd().slice(-1);
  let hint = '这里不是合法的 JSON';
  if (offset >= text.length) hint = '文件在这里提前结束了（少了 } 或 ]，或者字符串没有闭合）';
  else if (c === '/' || c === '#') hint = 'JSON 里不能写注释';
  else if ((c === '}' || c === ']') && prev === ',') hint = '最后一项后面不能有逗号';
  else if (c === "'") hint = '字符串和键名要用双引号 "，不能用单引号';
  else if (c === '"' && /["\d\]}el]$/.test(prev)) hint = '两项之间少了逗号';
  else if (c === '\\' || (prev === '\\' && c !== undefined)) hint = '字符串里的反斜杠要写成两个（例如 "C:\\\\Users\\\\me"）';
  else if (/[A-Za-z_]/.test(c ?? '')) hint = '键名和字符串都要加双引号';
  return { line, column, hint };
}

export class ConfigStore {
  private cfg: AppConfig;
  private diskHash: string | null = null;
  private guardWrites = false;
  private batching = false;
  private rejected = false;
  /** the parsed file as written (null when there is no usable file) */
  private raw: Record<string, unknown> | null;
  private listeners = new Set<(c: AppConfig) => void>();
  readonly loadedFrom: number;
  readonly info: ConfigLoadInfo;

  constructor(private readonly opts: ConfigStoreOptions) {
    const info: ConfigLoadInfo = { exists: existsSync(opts.path), encoding: null, parseError: null, movedTo: null, from: 0, notes: [], userIdAdded: false };
    let parsed: unknown = null;
    if (info.exists) {
      try {
        const bytes = readFileSync(opts.path);
        this.diskHash = createHash('sha256').update(bytes).digest('hex');
        const { text, encoding } = decodeConfigBytes(bytes);
        info.encoding = encoding;
        const off = jsonErrorOffset(text);
        if (off !== null) info.parseError = describeJsonError(text, off);
        else parsed = JSON.parse(text);
      } catch {
        info.parseError = { line: 1, column: 1, hint: '读不出这个文件' };
      }
      if (info.parseError) {
        const where = `line ${info.parseError.line} column ${info.parseError.column}`;
        if (!opts.checkOnly && !opts.readOnly) {
          // keep the unreadable file for the bug report, start from defaults
          const bad = `${opts.path}.corrupt-${Date.now()}`;
          try {
            renameSync(opts.path, bad);
            info.movedTo = bad;
          } catch {
            /* ignore */
          }
          info.notes.push(`config unreadable (${where}); moved to ${bad}`);
        } else info.notes.push(`config unreadable (${where}); left in place`);
      }
    }
    const m = migrateConfig(parsed, () => opts.fallbackUserId ?? newUserId(cryptoRand), opts.defaultPolicies);
    this.cfg = m.config;
    this.loadedFrom = m.from;
    info.from = m.from;
    info.notes.push(...m.notes);
    if (info.encoding && info.encoding !== 'utf8') info.notes.push(`config.json read as ${info.encoding}`);
    this.raw = isObj(parsed) ? structuredClone(parsed) : null;
    this.info = info;

    if (this.canWrite()) {
      if (this.raw === null || m.from !== CONFIG_VERSION) {
        // nothing usable on disk, or an older format: write the whole migrated config (a `secrets` block written
        // together with an old version number survives until it is imported)
        const secrets = this.raw?.secrets;
        this.saveFull(secrets === undefined ? undefined : { secrets });
      } else if (typeof this.raw.userId !== 'string' || !USER_ID_RE.test(this.raw.userId)) {
        // a hand-written file without a (valid) userId: keep the generated one, or the server-side memory owner
        // would change on every start
        this.raw.userId = this.cfg.userId;
        this.writeRaw(this.raw);
        info.userIdAdded = true;
      }
    }
    for (const n of info.notes) opts.onNote?.(n);
  }

  get(): AppConfig {
    return structuredClone(this.cfg);
  }

  /** The parsed file as written (a copy), or null. */
  getRaw(): Record<string, unknown> | null {
    return this.raw ? structuredClone(this.raw) : null;
  }

  update(patch: DeepPartial<AppConfig>): AppConfig {
    this.assertWritableRevision();
    const next = applyConfigPatch(this.cfg, patch);
    const languageOnly = patch.general?.language !== undefined && Object.keys(patch).length === 1 && Object.keys(patch.general).length === 1;
    if (this.canWrite() && this.raw && languageOnly) {
      // A first-run choice must not silently discard unrecognised fields or pending config errors.
      const general = isObj(this.raw.general) ? this.raw.general : {};
      this.writeRaw({ ...this.raw, general: { ...general, language: next.general.language } });
    } else {
      this.saveFull(this.raw?.secrets === undefined ? undefined : { secrets: this.raw.secrets }, next);
    }
    this.cfg = next;
    const snap = this.get();
    if (!this.batching) for (const l of this.listeners) l(snap);
    return snap;
  }

  /**
   * Change the file as written (every other field stays exactly as it is, invalid ones too, so they keep being
   * reported until someone fixes them) and re-derive the configuration from it. Without a usable file the
   * `fallback` patch goes through update(). Never writes in read-only mode, nor over a broken file in check mode.
   */
  editRaw(mutate: (raw: Record<string, unknown>) => void, fallback?: DeepPartial<AppConfig>): void {
    if (!this.canWrite()) return;
    if (!this.raw) {
      if (fallback) this.update(fallback);
      return;
    }
    this.assertWritableRevision();
    const raw = structuredClone(this.raw);
    mutate(raw);
    this.writeRaw(raw);
    const userId = this.cfg.userId;
    this.cfg = migrateConfig(this.raw, () => userId, this.opts.defaultPolicies).config;
    const snap = this.get();
    if (!this.batching) for (const l of this.listeners) l(snap);
  }

  onChange(cb: (c: AppConfig) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  /** Poll the path itself so editors that replace the inode and Windows atomic renames both work. */
  watch(
    validate: (candidate: ConfigStore) => boolean,
    apply: (previous: AppConfig) => void,
    onError: (error: unknown) => void,
  ): () => void {
    this.guardWrites = true;
    const reload = () => {
      try {
        const candidate = new ConfigStore({ ...this.opts, onNote: undefined, readOnly: true, fallbackUserId: this.cfg.userId });
        if (candidate.diskHash === this.diskHash && !this.rejected) return;
        if (!validate(candidate)) {
          this.rejected = true;
          return;
        }
        const previous = this.get();
        this.rejected = false;
        this.diskHash = candidate.diskHash;
        this.cfg = candidate.get();
        this.raw = candidate.getRaw();
        Object.assign(this.info, candidate.info);
        this.batching = true;
        try {
          // Partial editor saves retain the user's identity and language. An explicit null resets the chooser.
          const general = this.raw?.general;
          const keepLanguage = previous.general.language && (general === undefined || (isObj(general) && !Object.hasOwn(general, 'language')));
          const addUserId = this.raw && this.raw.userId !== this.cfg.userId;
          if (this.raw && (addUserId || keepLanguage)) {
            this.editRaw((raw) => {
              if (addUserId) raw.userId = this.cfg.userId;
              if (keepLanguage) raw.general = { ...(isObj(general) ? general : {}), language: previous.general.language };
            });
            this.info.userIdAdded = !!addUserId;
          }
          apply(previous);
        } finally {
          this.batching = false;
        }
        const snap = this.get();
        for (const listener of this.listeners) listener(snap);
      } catch (error) {
        onError(error);
      }
    };
    watchFile(this.opts.path, { interval: 350, persistent: false }, reload);
    reload();
    return () => unwatchFile(this.opts.path, reload);
  }

  private assertWritableRevision(): void {
    if (!this.guardWrites) return;
    const current = existsSync(this.opts.path) ? createHash('sha256').update(readFileSync(this.opts.path)).digest('hex') : null;
    if (this.rejected || current !== this.diskHash) throw new Error('配置文件正在修改或有待修正的错误。请查看配置检查结果，修正后再保存。');
  }

  private canWrite(): boolean {
    if (this.opts.readOnly) return false;
    return !(this.opts.checkOnly && (this.info.parseError || !this.info.exists));
  }

  private saveFull(extra?: Record<string, unknown>, cfg = this.cfg): void {
    if (!this.canWrite()) return;
    this.writeRaw({ ...structuredClone(cfg), ...extra });
  }

  private writeRaw(raw: Record<string, unknown>): void {
    mkdirSync(dirname(this.opts.path), { recursive: true });
    const tmp = `${this.opts.path}.tmp`;
    const bytes = Buffer.from(JSON.stringify(raw, null, 2), 'utf8');
    writeFileSync(tmp, bytes, { mode: 0o600 });
    renameSync(tmp, this.opts.path);
    this.raw = raw;
    this.diskHash = createHash('sha256').update(bytes).digest('hex');
  }
}
