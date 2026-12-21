// Strict allowlist environment builder for local ACP child processes.
// Prevents leaking host API keys / tokens (e.g. ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY)
// into subscription-backed local coding agents.

export const ALLOWED_PASSTHROUGH_ENV = [
  'HOME',
  'USER',
  'LOGNAME',
  'SHELL',
  'PATH',
  'LANG',
  'LC_ALL',
  'LC_CTYPE',
  'TZ',
  'TMPDIR',
  'TEMP',
  'TMP',
  'XDG_CONFIG_HOME',
  'XDG_DATA_HOME',
  'XDG_CACHE_HOME',
  'XDG_STATE_HOME',
  'CODEX_HOME',
  'CLAUDE_CONFIG_DIR',
  // Windows essentials
  'USERPROFILE',
  'APPDATA',
  'LOCALAPPDATA',
  'HOMEDRIVE',
  'HOMEPATH',
  'SystemRoot',
  'ComSpec',
  'PATHEXT',
  'PROGRAMDATA',
] as const;

export function buildSafeChildEnv(sourceEnv: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const out: Record<string, string> = { NO_BROWSER: '1' };
  const keys = process.platform === 'win32' ? Object.keys(sourceEnv) : [];
  for (const key of ALLOWED_PASSTHROUGH_ENV) {
    const val = sourceEnv[key] ?? sourceEnv[keys.find(k => k.toUpperCase() === key.toUpperCase()) ?? key];
    if (val) out[key] = val;
  }
  return out;
}
