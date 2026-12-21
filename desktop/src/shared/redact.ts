// One redaction pass for everything that leaves memory: log lines, errors.jsonl, tools.jsonl, session logs and the
// diagnostics bundle. API keys, passwords, cookies, Authorization headers and tokens in URLs become "***".
// Known secret values (the actual password / keys the user typed) can be registered so they are caught even when
// they show up in an unexpected place (an echoed request body, an exception message).

export const MASK = '***';

const SENSITIVE_KEYS = new Set([
  'password', 'passwd', 'pwd', 'pass', 'secret', 'token', 'accesstoken', 'refreshtoken', 'idtoken', 'apikey',
  'xapikey', 'authorization', 'proxyauthorization', 'cookie', 'setcookie', 'hftoken', 'clientsecret', 'privatekey',
  'credential', 'credentials', 'xhumeapikey', 'xgoogapikey', 'sessiontoken', 'bearer', 'key',
]);

function normKey(k: string): string {
  return k.toLowerCase().replace(/[-_\s.]/g, '');
}

/** True for object keys whose (string) value must never be written anywhere. */
export function isSensitiveKey(k: string): boolean {
  const n = normKey(k);
  if (SENSITIVE_KEYS.has(n)) return true;
  if (n.endsWith('apikey') || n.endsWith('password') || n.endsWith('secret') || n.endsWith('cookie')) return true;
  if (n.endsWith('token') && !n.endsWith('maxtoken')) return true;
  return false;
}

const registered = new Set<string>();

/** Remember a secret value (≥ 4 chars) so every later redact() pass masks it wherever it appears. */
export function registerSecret(value: string | null | undefined): void {
  if (typeof value === 'string' && value.length >= 4) registered.add(value);
}

export function clearRegisteredSecrets(): void {
  registered.clear();
}

const URL_SECRET_PARAMS =
  /([?&#](?:access_token|token|key|api_key|apikey|api-key|password|pass|pwd|secret|sig|signature|auth|code|client_secret|hf_token|x-amz-signature|x-amz-credential|jwt)=)[^&#\s"'<>]*/gi;

const STRING_RULES: Array<[RegExp, string | ((...m: string[]) => string)]> = [
  // Authorization / Proxy-Authorization headers, "Bearer xxx", "Basic xxx"
  [/\b((?:proxy-)?authorization)\s*[:=]\s*("?)(?:bearer|basic|token)?\s*[^\s",;]+/gi, (_m, h, q) => `${h}: ${q}${MASK}`],
  [/\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{6,}/gi, (_m, s) => `${s} ${MASK}`],
  // Cookie / Set-Cookie headers: keep the cookie names, mask the values
  [/\b(set-cookie|cookie)\s*[:=]\s*([^\r\n]*)/gi, (_m, h, v) => `${h}: ${maskCookieValues(v)}`],
  // URL user-info
  [/\b([a-z][a-z0-9+.-]*:\/\/)[^\s/@:]+:[^\s/@]+@/gi, (_m, s) => `${s}${MASK}@`],
  // secrets in URL query strings / fragments
  [URL_SECRET_PARAMS, (_m, p) => `${p}${MASK}`],
  // quoted JSON-ish fields: "password":"...", 'api_key': '...', "Cookie": "..."
  [
    /(["'])((?:[a-z0-9_-]*?)(?:password|passwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|hf[_-]?token|client[_-]?secret|authorization|set-cookie|cookie))\1(\s*:\s*)("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s,}\]]+)/gi,
    (_m, q, k, sep, v) => `${q}${k}${q}${sep}${v.startsWith('"') ? `"${MASK}"` : v.startsWith("'") ? `'${MASK}'` : MASK}`,
  ],
  // unquoted key=value / key: value (form bodies, log text); cookie / authorization have their own rules above
  [
    /\b((?:[a-z0-9_-]*?)(?:password|passwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|hf[_-]?token|client[_-]?secret))(\s*[:=]\s*)("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s,&}\]"']+)/gi,
    (_m, k, sep, v) => `${k}${sep}${v.startsWith('"') ? `"${MASK}"` : v.startsWith("'") ? `'${MASK}'` : MASK}`,
  ],
  // well-known key shapes
  [/\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{12,}/g, `sk-${MASK}`],
  [/\bhf_[A-Za-z0-9]{16,}/g, `hf_${MASK}`],
  [/\bAIza[0-9A-Za-z_-]{20,}/g, `AIza${MASK}`],
  [/\bgh[pousr]_[A-Za-z0-9]{20,}/g, `gh_${MASK}`],
  [/\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}/g, `jwt:${MASK}`],
];

function maskCookieValues(v: string): string {
  return v
    .split(';')
    .map((part) => {
      const i = part.indexOf('=');
      if (i < 0) return part;
      const name = part.slice(0, i).trim();
      // attributes keep their value (path, max-age...), cookie pairs are masked
      if (/^(path|domain|expires|max-age|samesite|priority)$/i.test(name)) return part;
      return `${part.slice(0, i + 1)}${MASK}`;
    })
    .join(';');
}

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/** Replace every registered secret value (only those; no pattern rules) - for structured files like config-status.json. */
export function maskKnownSecrets(input: string): string {
  let s = input;
  for (const v of registered) {
    if (s.includes(v)) s = s.split(v).join(MASK);
    // the value as it would appear inside a JSON string
    const j = JSON.stringify(v).slice(1, -1);
    if (j !== v && s.includes(j)) s = s.split(j).join(MASK);
  }
  return s;
}

/** Redact secrets inside free text. */
export function redactString(input: string): string {
  if (!input) return input;
  let s = input;
  for (const v of registered) {
    if (s.includes(v)) s = s.replace(new RegExp(escapeRe(v), 'g'), MASK);
  }
  for (const [re, rep] of STRING_RULES) {
    s = s.replace(re, rep as (substring: string, ...args: string[]) => string);
  }
  return s;
}

/** Deep-copy `value` with sensitive keys masked and every string passed through redactString. */
export function redact<T>(value: T, depth = 0): T {
  if (depth > 12) return '[depth]' as unknown as T;
  if (typeof value === 'string') return redactString(value) as unknown as T;
  if (value === null || typeof value !== 'object') return value;
  if (value instanceof Error) {
    return { name: value.name, message: redactString(value.message), stack: value.stack ? redactString(value.stack) : undefined } as unknown as T;
  }
  if (Array.isArray(value)) return value.map((v) => redact(v, depth + 1)) as unknown as T;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (isSensitiveKey(k) && (typeof v === 'string' || typeof v === 'number') && v !== '') out[k] = MASK;
    else if (isSensitiveKey(k) && Array.isArray(v)) out[k] = v.map(() => MASK);
    else out[k] = redact(v, depth + 1);
  }
  return out as T;
}

/** Truncate long strings inside a value (tools.jsonl arguments, error contexts). */
export function truncateDeep<T>(value: T, maxString = 300, depth = 0): T {
  if (depth > 8) return '[depth]' as unknown as T;
  if (typeof value === 'string') {
    return (value.length > maxString ? `${value.slice(0, maxString)}…(${value.length})` : value) as unknown as T;
  }
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.slice(0, 50).map((v) => truncateDeep(v, maxString, depth + 1)) as unknown as T;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>).slice(0, 50)) out[k] = truncateDeep(v, maxString, depth + 1);
  return out as T;
}
