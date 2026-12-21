// Checking a config.json written by hand or by an AI agent: every unknown field, wrong type and invalid value is
// reported with its JSON path (nothing is changed silently), and the top-level `"secrets"` block is planned for
// import into safeStorage. Pure (no Electron, no fs): the main process applies the plan and writes
// logs/config-status.json (src/main/config-status.ts).
//
// Messages are Chinese (the people and agents who read them do); a value is never echoed for a field whose name
// looks like a secret, nor for anything inside `secrets`.

import { AUDIO_WIRE, CHUNK_EXPLANATION } from './audio';
import { CONFIG_VERSION, IMPORTABLE_SECRETS, isObj, type AppConfig } from './config';
import { configJsonSchema, type JsonType, type SchemaNode } from './config-schema';
import { checkModules } from './module-check';
import { isSensitiveKey } from './redact';

export interface ConfigIssue {
  /** JSON path, e.g. `conversation.replyLanguage`, `tools.policies.desktop_media`, `secrets["server.password"]` */
  path: string;
  /** machine-readable kind: unknown_field, type, enum, range, too_long, pattern, misplaced_secret, ... */
  code: string;
  message: string;
}

// ------------------------------------------------------------------ paths

const IDENT = /^[A-Za-z_$][\w$]*$/;
export function joinPath(base: string, key: string | number): string {
  if (typeof key === 'number') return `${base}[${key}]`;
  if (IDENT.test(key)) return base ? `${base}.${key}` : key;
  return `${base}[${JSON.stringify(key)}]`;
}

function getIn(obj: unknown, keys: (string | number)[]): { found: boolean; value: unknown } {
  let cur: unknown = obj;
  for (const k of keys) {
    if (cur === null || typeof cur !== 'object' || !(k in (cur as Record<string, unknown>))) return { found: false, value: undefined };
    cur = (cur as Record<string | number, unknown>)[k];
  }
  return { found: true, value: cur };
}

// ------------------------------------------------------------------ value display

const TYPE_ZH: Record<JsonType, string> = {
  object: '对象',
  array: '数组',
  string: '字符串',
  boolean: '布尔值（true / false）',
  integer: '整数',
  number: '数字',
  null: 'null',
};

function typeOf(v: unknown): JsonType | 'undefined' {
  if (v === null) return 'null';
  if (Array.isArray(v)) return 'array';
  if (typeof v === 'number') return Number.isInteger(v) ? 'integer' : 'number';
  if (typeof v === 'string' || typeof v === 'boolean' || typeof v === 'object') return typeof v as JsonType;
  return 'undefined';
}

/** A short, safe rendering of a (non-secret) value. */
export function showValue(v: unknown, max = 60): string {
  if (v === undefined) return '（没有）';
  if (Array.isArray(v)) return `数组（${v.length} 项）`;
  if (isObj(v)) return '对象';
  const s = JSON.stringify(v);
  return s.length > max ? `${s.slice(0, max)}…` : s;
}

const listValues = (vals: unknown[]) => vals.map((v) => (v === '' ? '""（空）' : JSON.stringify(v))).join(' / ');

// ------------------------------------------------------------------ "did you mean"

function editDistance(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  const d = Array.from({ length: m + 1 }, (_, i) => [i, ...Array(n).fill(0)] as number[]);
  for (let j = 1; j <= n; j++) d[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
  }
  return d[m][n];
}

export function suggest(key: string, known: string[]): string | null {
  const lower = key.toLowerCase().replace(/[-_\s]/g, '');
  let best: { k: string; d: number } | null = null;
  for (const k of known) {
    if (k.toLowerCase().replace(/[-_\s]/g, '') === lower) return k;
    const d = editDistance(key.toLowerCase(), k.toLowerCase());
    if (d <= Math.max(1, Math.min(3, Math.floor(k.length / 4))) && (!best || d < best.d)) best = { k, d };
  }
  return best?.k ?? null;
}

// ------------------------------------------------------------------ schema validation (the subset used by config-schema.ts)

interface SchemaIssue {
  path: string;
  keys: (string | number)[];
  code: 'unknown_field' | 'type' | 'enum' | 'range' | 'too_long' | 'too_short' | 'pattern' | 'too_many' | 'duplicate';
  node: SchemaNode;
  value: unknown;
  key?: string;
  known?: string[];
}

function typeMatches(node: SchemaNode, v: unknown): boolean {
  if (!node.type) return true;
  const want = Array.isArray(node.type) ? node.type : [node.type];
  const t = typeOf(v);
  return want.some((w) => w === t || (w === 'number' && t === 'integer'));
}

export function validateSchema(node: SchemaNode, value: unknown, keys: (string | number)[] = [], path = '', out: SchemaIssue[] = []): SchemaIssue[] {
  if (!typeMatches(node, value)) {
    out.push({ path, keys, code: 'type', node, value });
    return out;
  }
  if (node.enum && !node.enum.some((e) => e === value)) out.push({ path, keys, code: 'enum', node, value });
  if (typeof value === 'string') {
    if (node.maxLength !== undefined && value.length > node.maxLength) out.push({ path, keys, code: 'too_long', node, value });
    if (node.minLength !== undefined && value.length < node.minLength) out.push({ path, keys, code: 'too_short', node, value });
    if (node.pattern && !new RegExp(node.pattern).test(value)) out.push({ path, keys, code: 'pattern', node, value });
  }
  if (typeof value === 'number') {
    if ((node.minimum !== undefined && value < node.minimum) || (node.maximum !== undefined && value > node.maximum)) {
      out.push({ path, keys, code: 'range', node, value });
    }
  }
  if (Array.isArray(value)) {
    if (node.maxItems !== undefined && value.length > node.maxItems) out.push({ path, keys, code: 'too_many', node, value });
    if (node.uniqueItems && new Set(value.map((x) => JSON.stringify(x))).size !== value.length) out.push({ path, keys, code: 'duplicate', node, value });
    if (node.items) value.forEach((x, i) => validateSchema(node.items!, x, [...keys, i], joinPath(path, i), out));
  }
  if (isObj(value) && (node.properties || node.additionalProperties !== undefined)) {
    const props = node.properties ?? {};
    for (const [k, v] of Object.entries(value)) {
      if (props[k]) validateSchema(props[k], v, [...keys, k], joinPath(path, k), out);
      else if (isObj(node.additionalProperties)) validateSchema(node.additionalProperties, v, [...keys, k], joinPath(path, k), out);
      else if (node.additionalProperties === false) {
        out.push({ path: joinPath(path, k), keys: [...keys, k], code: 'unknown_field', node, value: v, key: k, known: Object.keys(props) });
      }
    }
  }
  return out;
}

// ------------------------------------------------------------------ config.json (everything except `secrets`)

const FLAG_PATHS = new Set(IMPORTABLE_SECRETS.map((s) => s.flag.join('.')));

function issueMessage(i: SchemaIssue, effective: AppConfig): ConfigIssue {
  const eff = getIn(effective, i.keys);
  const effText = eff.found ? (isObj(eff.value) ? '这一节按默认值处理' : `生效的值是 ${showValue(eff.value)}`) : '程序不用它';
  const secretish = i.keys.some((k) => typeof k === 'string' && isSensitiveKey(k) && !FLAG_PATHS.has(i.keys.join('.')));
  const val = secretish ? '（值不显示）' : showValue(i.value);
  const n = i.node;
  switch (i.code) {
    case 'type': {
      const want = (Array.isArray(n.type) ? n.type : [n.type!]).map((t) => TYPE_ZH[t]).join(' 或 ');
      const got = typeOf(i.value);
      return { path: i.path, code: 'type', message: `类型不对：要${want}，现在是${got === 'undefined' ? '空' : TYPE_ZH[got]}${secretish ? '' : ` ${val}`}；${effText}` };
    }
    case 'enum':
      return { path: i.path, code: 'enum', message: `${val} 不是允许的值（${listValues(n.enum!)}）；${effText}` };
    case 'range': {
      const range = n.minimum !== undefined && n.maximum !== undefined ? `${n.minimum}–${n.maximum}` : n.minimum !== undefined ? `≥ ${n.minimum}` : `≤ ${n.maximum}`;
      return { path: i.path, code: 'range', message: `${val} 超出范围 ${range}；${effText}` };
    }
    case 'too_long':
      return { path: i.path, code: 'too_long', message: `太长（${(i.value as string).length} 个字符，最多 ${n.maxLength}），只用前 ${n.maxLength} 个` };
    case 'too_short':
      return { path: i.path, code: 'too_short', message: `是空的；${effText}` };
    case 'pattern':
      return {
        path: i.path,
        code: 'pattern',
        message: i.keys.join('.') === 'userId' ? `格式不对（只能用字母、数字、. _ -，4–128 个字符）；程序换了一个新的 id：${showValue(eff.value)}` : `格式不对（要符合 ${n.pattern}）；${effText}`,
      };
    case 'too_many':
      return { path: i.path, code: 'too_many', message: `最多 ${n.maxItems} 项，现在 ${(i.value as unknown[]).length} 项；多出来的不用` };
    case 'duplicate':
      return { path: i.path, code: 'duplicate', message: '有重复项，重复的只算一次' };
    case 'unknown_field': {
      const key = i.key ?? '';
      if (isSensitiveKey(key) && typeof i.value === 'string' && i.value !== '') {
        return {
          path: i.path,
          code: 'misplaced_secret',
          message:
            '看起来是密钥，但这里不认：密钥只能写在顶层 "secrets" 里，例如 {"secrets": {"server.password": "…"}}。这个值没有被使用，也没有被删掉，请把它挪进 secrets 或删掉。',
        };
      }
      const s = suggest(key, i.known ?? []);
      return { path: i.path, code: 'unknown_field', message: `不认识的字段，程序不用它${s ? `（是不是 "${s}"？）` : ''}` };
    }
  }
}

function leafPaths(node: SchemaNode, value: unknown, keys: (string | number)[], out: (string | number)[][]): void {
  const isContainer = node.properties && isObj(value) && typeMatches({ type: 'object' }, value) && !(Array.isArray(node.type) && node.type.includes('null'));
  if (isContainer) {
    for (const [k, child] of Object.entries(node.properties!)) {
      if (isObj(value) && k in value) leafPaths(child, (value as Record<string, unknown>)[k], [...keys, k], out);
    }
    return;
  }
  out.push(keys);
}

export interface FileCheck {
  errors: ConfigIssue[];
  warnings: ConfigIssue[];
}

/**
 * Compare a raw config.json object with the configuration the app will actually use (`effective`, from
 * migrateConfig): schema violations, unknown fields and anything the sanitiser changed are reported with paths.
 * The `secrets` block is skipped here (see planSecretImport).
 */
export function checkConfigFile(raw: unknown, effective: AppConfig, schema: SchemaNode = configJsonSchema()): FileCheck {
  const errors: ConfigIssue[] = [];
  const warnings: ConfigIssue[] = [];
  if (!isObj(raw)) {
    errors.push({ path: '(文件)', code: 'not_object', message: '最外层要是一个 JSON 对象 { … }' });
    return { errors, warnings };
  }
  const body: Record<string, unknown> = { ...raw };
  delete body.secrets;
  const legacy = typeof raw.version === 'number' && raw.version < CONFIG_VERSION;
  if (legacy) {
    // an old file is migrated (and rewritten) by the store; reporting each moved field would only be noise
    return { errors, warnings };
  }
  const modules = checkModules(effective);
  errors.push(...modules.errors);
  warnings.push(...modules.warnings);
  const issues = validateSchema(schema, body);
  for (const i of issues) {
    if (i.keys.length === 2 && i.keys[0] === 'audio' && Object.hasOwn(AUDIO_WIRE, i.keys[1])) {
      const key = i.keys[1] as keyof typeof AUDIO_WIRE;
      const why = key === 'outputSampleRate' ? '下行播放和打断确认均按 44100 Hz PCM16 计数。' : CHUNK_EXPLANATION;
      errors.push({ path: i.path, code: 'audio_contract', message: `协议要求 ${i.path} = ${AUDIO_WIRE[key]}。${why}` });
      continue;
    }
    const m = issueMessage(i, effective);
    (m.code === 'misplaced_secret' ? errors : warnings).push(m);
  }
  // catch-all: a value the schema accepts but the sanitiser still changed is reported too (nothing is silent)
  const flagged = new Set(issues.map((i) => i.path));
  const leaves: (string | number)[][] = [];
  leafPaths(schema, body, [], leaves);
  for (const keys of leaves) {
    const path = keys.reduce<string>((p, k) => joinPath(p, k), '');
    if (keys.length === 0 || [...flagged].some((f) => f === path || f.startsWith(`${path}.`) || f.startsWith(`${path}[`) || path.startsWith(`${f}.`))) continue;
    const dotted = keys.join('.');
    if (dotted === 'version' || dotted === '$schema' || FLAG_PATHS.has(dotted)) continue;
    const want = getIn(body, keys);
    const got = getIn(effective, keys);
    if (!got.found || JSON.stringify(want.value) === JSON.stringify(got.value)) continue;
    warnings.push({ path, code: 'changed', message: `程序没有照写的值用：生效的值是 ${showValue(got.value)}` });
  }
  if (typeof raw.version === 'number' && raw.version > CONFIG_VERSION) {
    warnings.push({ path: 'version', code: 'newer_version', message: `是更新版本（${raw.version}）写的配置，这个版本只认 ${CONFIG_VERSION}；不认识的字段已忽略` });
  }
  return { errors, warnings };
}

// ------------------------------------------------------------------ the `secrets` block

export interface SecretImportPlan {
  /** valid entries to store: key -> value (values never logged) */
  set: { key: string; value: string }[];
  /** `null` entries: delete the stored value */
  clear: string[];
  /** keys to remove from config.json once stored (set + clear); entries with errors stay in the file */
  strip: string[];
  /** remove the whole `secrets` key afterwards (nothing left in it) */
  dropBlock: boolean;
  errors: ConfigIssue[];
  warnings: ConfigIssue[];
}

/** `<向用户要>` (the example's placeholder), any `<…>`, and the redaction mask `***` */
const PLACEHOLDER = /^\s*<[^<>]*>\s*$|向用户要|^\s*\*\*\*\s*$/;

export function planSecretImport(block: unknown): SecretImportPlan {
  const plan: SecretImportPlan = { set: [], clear: [], strip: [], dropBlock: false, errors: [], warnings: [] };
  if (block === undefined) return plan;
  if (block === null) {
    plan.dropBlock = true;
    plan.warnings.push({ path: 'secrets', code: 'empty', message: 'secrets 是 null，没有要保存的密钥；已从 config.json 删掉这一项' });
    return plan;
  }
  if (!isObj(block)) {
    plan.errors.push({ path: 'secrets', code: 'type', message: 'secrets 要是对象，例如 {"server.password": "…"}；什么都没保存，也没有删' });
    return plan;
  }
  const known: string[] = IMPORTABLE_SECRETS.map((s) => s.key);
  for (const [key, value] of Object.entries(block)) {
    const path = joinPath('secrets', key);
    if (!known.includes(key)) {
      let hint: string;
      if (key === 'server.cookie') hint = '这是程序内部的登录 cookie，不能在这里写';
      else if (isObj(value)) {
        const nested = Object.keys(value).map((k) => `${key}.${k}`).find((k) => known.includes(k));
        hint = nested ? `键要写成带点的完整名字，例如 "${nested}": "…"，不要写成嵌套对象` : `键要写成带点的完整名字：${known.join('、')}`;
      } else {
        const s = suggest(key, known);
        hint = s ? `是不是 "${s}"？` : `能写的键：${known.join('、')}`;
      }
      plan.errors.push({ path, code: 'unknown_secret', message: `不认识的密钥名（${hint}）；没有保存，还留在 config.json 里，改好再运行` });
      continue;
    }
    if (value === null) {
      plan.clear.push(key);
      plan.strip.push(key);
      continue;
    }
    if (typeof value !== 'string') {
      plan.errors.push({ path, code: 'type', message: '要是字符串（或 null = 删除已保存的值）；没有保存，还留在 config.json 里' });
      continue;
    }
    if (value.trim() === '') {
      plan.errors.push({ path, code: 'empty', message: '是空的；没有保存。要删除已保存的值请写 null' });
      continue;
    }
    if (PLACEHOLDER.test(value)) {
      plan.errors.push({ path, code: 'placeholder', message: '还是占位符，不是真的值：向用户要真实的值再写进来；没有保存' });
      continue;
    }
    plan.set.push({ key, value });
    plan.strip.push(key);
  }
  plan.dropBlock = plan.strip.length === Object.keys(block).length;
  return plan;
}

/** Every string value inside a `secrets` block (registered with the log redactor before anything is logged). */
export function secretValuesIn(block: unknown): string[] {
  if (typeof block === 'string') return [block];
  if (!isObj(block) && !Array.isArray(block)) return [];
  const out: string[] = [];
  for (const v of Object.values(block as Record<string, unknown>)) out.push(...secretValuesIn(v));
  return out;
}
