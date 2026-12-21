// Secret redaction, approval prompt sanitization & spoken-conclusion clamping for ACP agent outputs.
// Partially adapted from Qwen-Live-Harness (Apache-2.0, packages/qwen-live-harness/src/adaptor/public-activity.ts).

const MAX_REDACT_INPUT_CHARS = 2 * 1024 * 1024; // 2 MiB pre-cap before regex scanning (ReDoS guard)

const SECRET_PATTERNS: readonly RegExp[] = [
  // Bounded non-nesting PEM body prevents quadratic backtracking on repeated BEGIN headers without END.
  /-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----(?:(?!-----BEGIN )[\s\S]){0,32768}?-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----/g,
  /\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{12,}\b/g,
  /\bAIza[0-9A-Za-z_-]{20,}\b/g,
  /\b(?:ya29|AQ)\.[A-Za-z0-9._-]{20,}\b/g,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b/g,
  /\bgithub_pat_[A-Za-z0-9_]{20,}\b/g,
  /\bhf_[A-Za-z0-9]{20,}\b/g,
  /\bxox[baprs]-[A-Za-z0-9-]{10,}\b/g,
  /\b(Bearer\s+)[A-Za-z0-9._~+/-]{16,}=*/gi,
  /([?&](?:access_token|id_token|refresh_token|token|api_key|apikey|key|secret)=)[^&\s"'<>]+/gi,
  /(?<![a-z0-9])((?:api[_-]?key|(?:access|auth|refresh|id)[_-]?token|token|secret|password)['"]?\s*[:=]\s*)(?:"(?:[^"\\]|\\.)*(?:"|$)|'(?:[^'\\]|\\.)*(?:'|$)|[^\s,;]+)/gi,
  // Disallow ':' in username segment and lookahead for '@' so complexity is strictly O(n) and '@' is preserved.
  /(\b[a-z][a-z0-9+.-]{0,30}:\/\/)[^\s/@:]*:[^\s/@]+(?=@)/gi,
];

const LONG_WS_RUN_RE = /[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]{6,}/g;

// Invisible / Bidi / zero-width / blank-filler / Unicode Tags codepoints that can spoof approval confirmations (Hermes A-02).
function isInvisibleCodePoint(cp: number): boolean {
  return (
    cp === 0x00ad ||
    cp === 0x034f ||
    cp === 0x061c ||
    cp === 0x115f ||
    cp === 0x1160 ||
    cp === 0x180e ||
    (cp >= 0x200b && cp <= 0x200f) ||
    (cp >= 0x202a && cp <= 0x202e) ||
    (cp >= 0x2060 && cp <= 0x206f) ||
    cp === 0x2800 ||
    cp === 0x3164 ||
    (cp >= 0xfe00 && cp <= 0xfe0f) ||
    cp === 0xfeff ||
    cp === 0xffa0 ||
    (cp >= 0xe0000 && cp <= 0xe007f)
  );
}

/**
 * Scrub common credential, API key, bearer token, and private key formats from arbitrary text.
 * Runs on full text (up to 2 MiB) BEFORE downstream truncation and fails closed on unexpected errors.
 */
export function redactSecrets(text: string): string {
  if (!text) return '';
  try {
    let out = text;
    let truncated = false;
    if (out.length > MAX_REDACT_INPUT_CHARS) {
      out = out.slice(0, MAX_REDACT_INPUT_CHARS);
      truncated = true;
    }
    for (const re of SECRET_PATTERNS) {
      out = out.replace(re, (_match, prefix?: string) =>
        typeof prefix === 'string' && prefix.length > 0 ? `${prefix}[REDACTED]` : '[REDACTED]',
      );
    }
    // A clipped private key has no closing delimiter. Never return its tail.
    const begin = out.search(/-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----/);
    if (begin !== -1) out = out.slice(0, begin) + '[REDACTED]';
    if (truncated) out += '… [TRUNCATED]';
    return out;
  } catch {
    return '[REDACTED: unavailable]';
  }
}

/**
 * Make hidden Bidi/zero-width characters and long whitespace padding runs visible in approval prompts
 * (Hermes `sanitize_command_for_display`), preventing horizontal scroll-off smuggling.
 */
export function sanitizeCommandForDisplay(text: string): string {
  if (!text) return '';
  let escaped = '';
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    if (cp < 32 || cp === 127 || isInvisibleCodePoint(cp)) {
      escaped += cp > 0xffff ? `\\u{${cp.toString(16)}}` : `\\u${cp.toString(16).padStart(4, '0')}`;
    } else {
      escaped += ch;
    }
  }
  return escaped.replace(LONG_WS_RUN_RE, (m) => ` ⟨+${m.length} spaces⟩ `);
}

/** Collapse whitespace into a single readable line capped at `maxChars`. */
export function oneLine(text: string, maxChars = 240): string {
  const s = text.replace(/\s+/g, ' ').trim();
  if (s.length <= maxChars) return s;
  return `${s.slice(0, Math.max(0, maxChars - 1))}…`;
}

/**
 * Clamp long multi-paragraph agent output while preserving both opening context (~25%) and final verdict (~75%),
 * matching `alicization.harness.backends.describe.clamp_conclusion`.
 */
export function clampConclusion(text: string, maxChars = 1500): string {
  const cleaned = text.trim();
  if (!cleaned || cleaned.length <= maxChars) return cleaned;
  const sep = '\n…\n';
  const avail = Math.max(20, maxChars - sep.length);
  const head = Math.max(10, Math.floor(avail * 0.25));
  const tail = avail - head;
  return `${cleaned.slice(0, head).trimEnd()}${sep}${cleaned.slice(cleaned.length - tail).trimStart()}`;
}
