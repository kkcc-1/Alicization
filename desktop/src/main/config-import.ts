// Start-up handling of a config.json written by hand or by an AI agent:
//   1. every string in the top-level `"secrets"` block is registered with the log redactor (before anything logs),
//   2. valid entries are stored in safeStorage (SecretStore) and removed from config.json right away (atomic
//      rewrite; entries with errors stay so they can be fixed), a changed server password drops the old login cookie,
//   3. the `has*` markers are set from what is really stored,
//   4. a stored login cookie that belongs to another server address is dropped.
// Nothing here ever logs or returns a secret value.
import { IMPORTABLE_SECRETS, isObj, SECRET_KEYS } from '@shared/config';
import { joinPath, planSecretImport, secretValuesIn, type ConfigIssue } from '@shared/config-check';
import { registerSecret } from '@shared/redact';
import type { ConfigStore } from './config-store';
import { normalizeServerUrl } from './server-client';

export interface SecretStoreLike {
  readonly kind: 'os' | 'basic' | 'unavailable';
  has(key: string): boolean;
  get(key: string): string | null;
  set(key: string, value: string | null): boolean;
}

export interface SecretImportResult {
  /** keys stored this run (values are never kept here) */
  imported: string[];
  /** keys deleted this run (`null` in the block) */
  cleared: string[];
  /** config.json was rewritten without the imported entries */
  stripped: boolean;
  /** why the stored login cookie was dropped, if it was */
  cookieDropped: 'password_changed' | 'server_changed' | null;
  errors: ConfigIssue[];
  warnings: ConfigIssue[];
  notes: string[];
}

/** Step 1: make sure no secret written into config.json can reach a log line. */
export function registerConfigSecrets(raw: Record<string, unknown> | null): number {
  const values = secretValuesIn(raw?.secrets);
  for (const v of values) registerSecret(v);
  return values.length;
}

function getIn(o: unknown, keys: readonly string[]): { found: boolean; value: unknown } {
  let cur = o;
  for (const k of keys) {
    if (!isObj(cur) || !(k in cur)) return { found: false, value: undefined };
    cur = cur[k];
  }
  return { found: true, value: cur };
}

/** Set a nested value; returns false (and changes nothing) when a parent exists but is not an object. */
function setIn(o: Record<string, unknown>, keys: readonly string[], value: unknown): boolean {
  let cur: Record<string, unknown> = o;
  for (const k of keys.slice(0, -1)) {
    if (cur[k] === undefined) cur[k] = {};
    if (!isObj(cur[k])) return false;
    cur = cur[k] as Record<string, unknown>;
  }
  cur[keys[keys.length - 1]] = value;
  return true;
}

/** Step 2. */
export function importConfigSecrets(store: ConfigStore, secrets: SecretStoreLike): SecretImportResult {
  const res: SecretImportResult = { imported: [], cleared: [], stripped: false, cookieDropped: null, errors: [], warnings: [], notes: [] };
  const raw = store.getRaw();
  if (!raw || !('secrets' in raw)) return res;
  const block = raw.secrets;
  registerConfigSecrets(raw);
  const plan = planSecretImport(block);
  res.errors.push(...plan.errors);
  res.warnings.push(...plan.warnings);

  const oldPassword = secrets.get(SECRET_KEYS.serverPassword);
  const persisted: string[] = [];
  for (const { key, value } of plan.set) {
    const onDisk = secrets.set(key, value);
    res.imported.push(key);
    if (onDisk) persisted.push(key);
  }
  for (const key of plan.clear) {
    const onDisk = secrets.set(key, null);
    res.cleared.push(key);
    if (onDisk) persisted.push(key);
  }
  const touchedPassword = plan.set.some((s) => s.key === SECRET_KEYS.serverPassword) || plan.clear.includes(SECRET_KEYS.serverPassword);
  if (touchedPassword && secrets.get(SECRET_KEYS.serverPassword) !== oldPassword && secrets.has(SECRET_KEYS.serverCookie)) {
    secrets.set(SECRET_KEYS.serverCookie, null);
    res.cookieDropped = 'password_changed';
    res.notes.push('server password changed: the old login cookie was dropped');
  }

  if (secrets.kind === 'unavailable') {
    if (plan.set.length || plan.clear.length) {
      res.warnings.push({
        path: 'secrets',
        code: 'no_encryption',
        message: '这台电脑的系统加密不可用：密钥只在这次运行里有效，config.json 里的 secrets 没有删（每次启动都会再读一次）',
      });
    }
    return res;
  }
  if (secrets.kind === 'basic' && plan.set.length) {
    res.warnings.push({ path: 'secrets', code: 'weak_encryption', message: '这台电脑没有系统钥匙串（Linux），密钥只做了简单混淆后存进 secrets.json' });
  }
  for (const key of plan.set.map((s) => s.key).concat(plan.clear)) {
    if (!persisted.includes(key)) {
      res.errors.push({ path: joinPath('secrets', key), code: 'not_saved', message: '没能写进 secrets.json（见 errors.jsonl）；还留在 config.json 里，这次运行先用它' });
    }
  }
  const strip = persisted.filter((k) => plan.strip.includes(k));
  const dropAll = block === null || (isObj(block) && Object.keys(block).every((k) => strip.includes(k)));
  if (strip.length || dropAll) {
    store.editRaw((r) => {
      if (dropAll) delete r.secrets;
      else if (isObj(r.secrets)) for (const k of strip) delete (r.secrets as Record<string, unknown>)[k];
    });
    res.stripped = true;
    res.notes.push(`config.json: ${dropAll ? 'secrets block removed' : `${strip.length} secret(s) removed from the secrets block`}`);
  }
  return res;
}

/** Step 3: the `has*` markers follow what is really stored. A marker written with a wrong value is reported. */
export function reconcileSecretFlags(store: ConfigStore, secrets: SecretStoreLike): ConfigIssue[] {
  const warnings: ConfigIssue[] = [];
  const cfg = store.get();
  const raw = store.getRaw();
  const fixes: { flag: readonly string[]; has: boolean }[] = [];
  for (const s of IMPORTABLE_SECRETS) {
    const has = secrets.has(s.key);
    if (getIn(cfg, s.flag).value === has) continue;
    fixes.push({ flag: s.flag, has });
    const written = getIn(raw, s.flag);
    if (written.found && typeof written.value === 'boolean') {
      warnings.push({ path: s.flag.join('.'), code: 'managed', message: `由程序维护：写的是 ${written.value}，实际${has ? '已经' : '没有'}保存这个密钥，已改成 ${has}` });
    }
  }
  if (fixes.length) {
    const fallback: Record<string, unknown> = {};
    for (const f of fixes) setIn(fallback, f.flag, f.has);
    store.editRaw((r) => {
      for (const f of fixes) setIn(r, f.flag, f.has);
    }, fallback);
  }
  return warnings;
}

/** Step 4: a stored login cookie is only sent to the server it came from. */
export function dropForeignCookie(store: ConfigStore, secrets: SecretStoreLike): boolean {
  const stored = secrets.get(SECRET_KEYS.serverCookie);
  if (!stored) return false;
  const origin = originOf(store.get().server.url);
  let cookieOrigin: unknown;
  try {
    cookieOrigin = (JSON.parse(stored) as { origin?: unknown }).origin;
  } catch {
    cookieOrigin = undefined;
  }
  if (origin && cookieOrigin === origin) return false;
  secrets.set(SECRET_KEYS.serverCookie, null);
  return true;
}

function originOf(url: string): string | null {
  try {
    return url ? normalizeServerUrl(url).origin : null;
  } catch {
    return null;
  }
}
