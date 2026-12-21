// App configuration: schema, defaults and migration. Pure (no Electron, no fs) so the main process, the browser mock
// and the unit tests share one definition. Secrets (passwords, API keys, cookies, HF token) are NOT stored here:
// the main process keeps them in safeStorage (src/main/secrets.ts) and the config only records `has*` flags.

import { AUDIO_WIRE, DEFAULT_AUDIO, MAX_BUFFER_MS, type AudioConfig } from './audio';

export const DEFAULT_SERVER_URL = 'http://127.0.0.1:18880';
export const CONFIG_VERSION = 3;
export const supportsLocalLive = (platform: string) => platform === 'win32' || platform === 'darwin';

export type Mode = 'server' | 'local' | 'api';
export type ToolPolicy = 'allow' | 'ask' | 'off';
/** '' = leave the server default */
export type ReplyLanguage = '' | 'ja' | 'zh' | 'en';
/** '' = leave the server default */
export type InputLanguage = '' | 'auto' | 'ja' | 'zh' | 'en';
export type DownloadSource = 'hf' | 'hf-mirror' | 'custom';
export type ThemePref = 'system' | 'light' | 'dark';
export const UI_LANGUAGES = ['zh', 'ja', 'en'] as const;
export type UiLanguage = (typeof UI_LANGUAGES)[number];

export interface ApiEndpointConfig {
  provider: string;
  baseUrl: string;
  model: string;
  /** a key is stored in safeStorage under secretKeyFor(component) */
  hasKey: boolean;
  /** TTS only: OpenAI voice name */
  voice: string;
  /** TTS only: Fish Audio reference_id */
  referenceId: string;
}

export interface ServerSummary {
  checkedAt: string;
  protocol: string | null;
  features: string[];
  brains: number;
  personas: number;
  instanceId: string | null;
}

export interface AgentBackendConfig {
  enabled: boolean;
  /** optional explicit absolute executable path (empty = resolve installed binary on PATH; never npx) */
  command: string;
  args: string[];
}

export function canTrustAgentServer(url: string): boolean {
  try {
    const u = new URL(url);
    return !u.username && !u.password && !u.search && !u.hash && u.pathname === '/' &&
      (u.protocol === 'https:' || (u.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(u.hostname)));
  } catch { return false; }
}

export const LIVE_AGENT_ORIGIN = 'alice:local-live';
export interface AgentsConfig {
  trustedServer: string;
  /** default false: opt-in local ACP agent orchestration */
  enabled: boolean;
  /** explicit whitelist of local directories that local ACP agents are allowed to access */
  workspaces: string[];
  /** refuse backends that report API-key billing instead of subscription login */
  requireSubscription: boolean;
  computerUse: boolean;
  backends: {
    claude: AgentBackendConfig;
    codex: AgentBackendConfig;
    agy: AgentBackendConfig;
    deepseek: AgentBackendConfig;
    workbuddy: AgentBackendConfig;
    custom: AgentBackendConfig;
  };
}

export interface AppConfig {
  version: number;
  setupComplete: boolean;
  /** furthest wizard step reached (lets the wizard resume after a restart) */
  setupStep: number;
  mode: Mode | null;
  /** stable random id sent as session.update.user_id (memory owner on the server) */
  userId: string;
  server: { live?: boolean; url: string; hasPassword: boolean; last: ServerSummary | null };
  audio: AudioConfig;
  conversation: {
    replyLanguage: ReplyLanguage;
    inputLanguage: InputLanguage;
    /** '' = server default */
    personaId: string;
    /** '' = server default */
    brain: string;
    /** request the display-only Chinese translation of replies */
    translate: boolean;
    ttsEmotion: boolean;
  };
  pet: {
    width: number;
    height: number;
    x: number | null;
    y: number | null;
    alwaysOnTop: boolean;
    clickThrough: boolean;
    visible: boolean;
  };
  general: { launchAtLogin: boolean; theme: ThemePref; muted: boolean; language: UiLanguage | null };
  tools: { policies: Record<string, ToolPolicy> };
  shortcuts: { togglePet: string; toggleMute: string; interrupt: string };
  models: {
    autoDownload: boolean;
    /** '' = <userData>/models */
    dir: string;
    source: DownloadSource;
    customBase: string;
    hasHfToken: boolean;
    selected: { asr: string; llm: string; tts: string };
    acceptedLicenses: string[];
  };
  api: { llm: ApiEndpointConfig; asr: ApiEndpointConfig; tts: ApiEndpointConfig };
  logging: {
    logTranscript: boolean;
    /**
     * "开发调试：把详细日志自动发到服务器": record the client timeline (conversation text, per-turn times, mic settings,
     * playback, stop presses, errors) and upload it to the configured server's POST /api/devlog (src/main/devlog.ts).
     * Implies the conversation text in the local session log too. Opt in only.
     */
    uploadToServer: boolean;
  };
  agents: AgentsConfig;
}

export type ApiComponent = 'llm' | 'asr' | 'tts';

export const SECRET_KEYS = {
  serverPassword: 'server.password',
  serverCookie: 'server.cookie',
  hfToken: 'models.hfToken',
  apiKey: (c: ApiComponent) => `api.${c}.key`,
} as const;

/**
 * Secrets that may be written in plain text into config.json's top-level `"secrets"` block (by a person or an AI
 * agent). On start-up they are moved into safeStorage and removed from the file; `flag` is the config path of the
 * matching `has*` marker. The login cookie (`server.cookie`) is internal and NOT importable.
 */
export const IMPORTABLE_SECRETS = [
  { key: 'server.password', flag: ['server', 'hasPassword'] },
  { key: 'api.llm.key', flag: ['api', 'llm', 'hasKey'] },
  { key: 'api.asr.key', flag: ['api', 'asr', 'hasKey'] },
  { key: 'api.tts.key', flag: ['api', 'tts', 'hasKey'] },
  { key: 'models.hfToken', flag: ['models', 'hasHfToken'] },
] as const;
export type ImportableSecretKey = (typeof IMPORTABLE_SECRETS)[number]['key'];

export const PET_MIN = { width: 220, height: 300 };
export const PET_MAX = { width: 720, height: 960 };
export const PET_DEFAULT = { width: 320, height: 440 };
export function petSize(percent: number) {
  const scale = Math.min(218, Math.max(69, Math.round(percent))) / 100;
  return { width: Math.round(PET_DEFAULT.width * scale), height: Math.round(PET_DEFAULT.height * scale) };
}

export const DEFAULT_SHORTCUTS = {
  togglePet: 'Alt+Shift+X',
  toggleMute: 'Alt+Shift+M',
  interrupt: 'Alt+Shift+S',
} as const;

function emptyEndpoint(provider: string, baseUrl: string, model: string): ApiEndpointConfig {
  return { provider, baseUrl, model, hasKey: false, voice: '', referenceId: '' };
}

export function defaultConfig(userId: string, defaultPolicies: Record<string, ToolPolicy> = {}): AppConfig {
  return {
    version: CONFIG_VERSION,
    setupComplete: false,
    setupStep: 0,
    mode: 'server',
    userId,
    audio: { ...DEFAULT_AUDIO },
    server: { url: DEFAULT_SERVER_URL, live: false, hasPassword: false, last: null },
    conversation: { replyLanguage: '', inputLanguage: '', personaId: '', brain: '', translate: true, ttsEmotion: true },
    pet: { ...PET_DEFAULT, x: null, y: null, alwaysOnTop: true, clickThrough: false, visible: true },
    general: { launchAtLogin: false, theme: 'system', muted: false, language: null },
    tools: { policies: { ...defaultPolicies } },
    shortcuts: { ...DEFAULT_SHORTCUTS },
    models: {
      autoDownload: false,
      dir: '',
      source: 'hf',
      customBase: '',
      hasHfToken: false,
      selected: { asr: '', llm: '', tts: '' },
      acceptedLicenses: [],
    },
    api: {
      llm: emptyEndpoint('deepseek', 'https://api.deepseek.com/v1', 'deepseek-flash'),
      asr: emptyEndpoint('openai', 'https://api.openai.com/v1', 'whisper-1'),
      tts: { ...emptyEndpoint('openai', 'https://api.openai.com/v1', 'gpt-4o-mini-tts'), voice: 'alloy' },
    },
    logging: { logTranscript: false, uploadToServer: false },
    agents: {
      trustedServer: '',
      enabled: false,
      workspaces: [],
      requireSubscription: true,
      computerUse: false,
      backends: {
        claude: { enabled: true, command: '', args: [] },
        codex: { enabled: true, command: '', args: [] },
        agy: { enabled: true, command: '', args: [] },
        deepseek: { enabled: false, command: '', args: [] },
        workbuddy: { enabled: false, command: '', args: [] },
        custom: { enabled: false, command: '', args: [] },
      },
    },
  };
}

/** A random id usable as user_id (≤ 128 chars, [a-z0-9-]). */
export function newUserId(rand: () => number = Math.random): string {
  const hex = (n: number) => Array.from({ length: n }, () => Math.floor(rand() * 16).toString(16)).join('');
  return `desk-${hex(8)}-${hex(4)}-${hex(12)}`;
}

// ---------------------------------------------------------------- validation helpers

// the allowed values (also used by the JSON Schema in config-schema.ts, so the two cannot drift apart)
export const MODES = ['server', 'local', 'api'] as const;
export const POLICIES = ['allow', 'ask', 'off'] as const;
export const REPLY_LANGS = ['', 'ja', 'zh', 'en'] as const;
export const INPUT_LANGS = ['', 'auto', 'ja', 'zh', 'en'] as const;
export const SOURCES = ['hf', 'hf-mirror', 'custom'] as const;
export const THEMES = ['system', 'light', 'dark'] as const;
/** a valid userId */
export const USER_ID_RE = /^[A-Za-z0-9._-]{4,128}$/;
/** a tool name accepted in tools.policies */
export const TOOL_NAME_RE = /^desktop_[a-z0-9_]{1,48}$/;
/** string length limits applied by sanitizeConfig (the schema states the same limits) */
export const STR_MAX = { url: 2048, id: 64, model: 256, voice: 128, selected: 128, shortcut: 64, provider: 64 } as const;

export const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const pickStr = (v: unknown, d: string, max: number = STR_MAX.url) => (typeof v === 'string' ? v.slice(0, max) : d);
const pickBool = (v: unknown, d: boolean) => (typeof v === 'boolean' ? v : d);
const pickNum = (v: unknown, d: number, lo: number, hi: number) =>
  typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.round(v))) : d;
const pickNullableNum = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? Math.round(v) : null);
function pickEnum<T extends string>(v: unknown, allowed: readonly T[], d: T): T {
  return typeof v === 'string' && (allowed as readonly string[]).includes(v) ? (v as T) : d;
}

function migrateFlash(ep: ApiEndpointConfig): ApiEndpointConfig {
  // Only upgrade the old, unused official preset. Preserve explicitly configured/custom endpoints.
  if (!ep.hasKey && ep.model === 'deepseek-chat' && ep.provider === 'deepseek' && ep.baseUrl === 'https://api.deepseek.com/v1') {
    return { ...ep, model: 'deepseek-flash' };
  }
  return ep;
}

function sanitizeEndpoint(raw: unknown, d: ApiEndpointConfig): ApiEndpointConfig {
  const o = isObj(raw) ? raw : {};
  return {
    provider: pickStr(o.provider, d.provider, STR_MAX.provider),
    baseUrl: pickStr(o.baseUrl, d.baseUrl),
    model: pickStr(o.model, d.model, STR_MAX.model),
    hasKey: pickBool(o.hasKey, d.hasKey),
    voice: pickStr(o.voice, d.voice, STR_MAX.voice),
    referenceId: pickStr(o.referenceId, d.referenceId, STR_MAX.voice),
  };
}

function sanitizeSummary(raw: unknown): ServerSummary | null {
  if (!isObj(raw)) return null;
  return {
    checkedAt: pickStr(raw.checkedAt, ''),
    protocol: typeof raw.protocol === 'string' ? raw.protocol : null,
    features: Array.isArray(raw.features) ? raw.features.filter((f): f is string => typeof f === 'string').slice(0, 32) : [],
    brains: pickNum(raw.brains, 0, 0, 1000),
    personas: pickNum(raw.personas, 0, 0, 1000),
    instanceId: typeof raw.instanceId === 'string' ? raw.instanceId : null,
  };
}

function sanitizeAgentBackend(raw: unknown, d: AgentBackendConfig): AgentBackendConfig {
  const o = isObj(raw) ? raw : {};
  return {
    enabled: pickBool(o.enabled, d.enabled),
    command: pickStr(o.command, d.command),
    args: Array.isArray(o.args) ? o.args.filter((x): x is string => typeof x === 'string').slice(0, 32).map((s) => s.slice(0, 512)) : [...d.args],
  };
}

/** Coerce a current-version object into a valid AppConfig (unknown keys dropped, bad values -> defaults). */
export function sanitizeConfig(raw: unknown, base: AppConfig): AppConfig {
  const o = isObj(raw) ? raw : {};
  const server = isObj(o.server) ? o.server : {};
  const audio = isObj(o.audio) ? o.audio : {};
  const conv = isObj(o.conversation) ? o.conversation : {};
  const pet = isObj(o.pet) ? o.pet : {};
  const general = isObj(o.general) ? o.general : {};
  const tools = isObj(o.tools) ? o.tools : {};
  const shortcuts = isObj(o.shortcuts) ? o.shortcuts : {};
  const models = isObj(o.models) ? o.models : {};
  const selected = isObj(models.selected) ? models.selected : {};
  const api = isObj(o.api) ? o.api : {};
  const agents = isObj(o.agents) ? o.agents : {};
  const agentBackends = isObj(agents.backends) ? agents.backends : {};
  const logging = isObj(o.logging) ? o.logging : {};

  const policies: Record<string, ToolPolicy> = { ...base.tools.policies };
  if (isObj(tools.policies)) {
    for (const [k, v] of Object.entries(tools.policies)) {
      if (TOOL_NAME_RE.test(k)) policies[k] = pickEnum(v, POLICIES, policies[k] ?? 'ask');
    }
  }
  return {
    version: CONFIG_VERSION,
    setupComplete: pickBool(o.setupComplete, base.setupComplete),
    setupStep: pickNum(o.setupStep, base.setupStep, 0, 16),
    mode:
      typeof o.mode === 'string' && (MODES as readonly string[]).includes(o.mode)
        ? (o.mode as Mode)
        : o.mode === null
          ? null
          : base.mode,
    userId: typeof o.userId === 'string' && USER_ID_RE.test(o.userId) ? o.userId : base.userId,
    server: {
      live: o.mode === 'server' && pickBool(server.live, false),
      url: pickStr(server.url, base.server.url),
      hasPassword: pickBool(server.hasPassword, base.server.hasPassword),
      last: sanitizeSummary(server.last),
    },
    audio: {
      ...AUDIO_WIRE,
      echoCancellation: pickBool(audio.echoCancellation, base.audio.echoCancellation),
      noiseSuppression: pickBool(audio.noiseSuppression, base.audio.noiseSuppression),
      autoGainControl: pickBool(audio.autoGainControl, base.audio.autoGainControl),
      prebufferMs: pickNum(audio.prebufferMs, base.audio.prebufferMs, 0, MAX_BUFFER_MS),
      rebufferMs: pickNum(audio.rebufferMs, base.audio.rebufferMs, 0, MAX_BUFFER_MS),
    },
    conversation: {
      replyLanguage: pickEnum(conv.replyLanguage, REPLY_LANGS, base.conversation.replyLanguage),
      inputLanguage: pickEnum(conv.inputLanguage, INPUT_LANGS, base.conversation.inputLanguage),
      personaId: pickStr(conv.personaId, base.conversation.personaId, STR_MAX.id),
      brain: pickStr(conv.brain, base.conversation.brain, STR_MAX.id),
      translate: pickBool(conv.translate, base.conversation.translate),
      ttsEmotion: pickBool(conv.ttsEmotion, base.conversation.ttsEmotion),
    },
    pet: {
      width: pickNum(pet.width, base.pet.width, PET_MIN.width, PET_MAX.width),
      height: pickNum(pet.height, base.pet.height, PET_MIN.height, PET_MAX.height),
      x: pet.x === undefined ? base.pet.x : pickNullableNum(pet.x),
      y: pet.y === undefined ? base.pet.y : pickNullableNum(pet.y),
      alwaysOnTop: pickBool(pet.alwaysOnTop, base.pet.alwaysOnTop),
      clickThrough: pickBool(pet.clickThrough, base.pet.clickThrough),
      visible: pickBool(pet.visible, base.pet.visible),
    },
    general: {
      launchAtLogin: pickBool(general.launchAtLogin, base.general.launchAtLogin),
      theme: pickEnum(general.theme, THEMES, base.general.theme),
      muted: pickBool(general.muted, base.general.muted),
      language: general.language === null ? null
        : typeof general.language === 'string' && (UI_LANGUAGES as readonly string[]).includes(general.language)
          ? general.language as UiLanguage : base.general.language,
    },
    tools: { policies },
    shortcuts: {
      togglePet: pickStr(shortcuts.togglePet, base.shortcuts.togglePet, STR_MAX.shortcut),
      toggleMute: pickStr(shortcuts.toggleMute, base.shortcuts.toggleMute, STR_MAX.shortcut),
      interrupt: pickStr(shortcuts.interrupt, base.shortcuts.interrupt, STR_MAX.shortcut),
    },
    models: {
      autoDownload: pickBool(models.autoDownload, base.models.autoDownload),
      dir: pickStr(models.dir, base.models.dir),
      source: pickEnum(models.source, SOURCES, base.models.source),
      customBase: pickStr(models.customBase, base.models.customBase),
      hasHfToken: pickBool(models.hasHfToken, base.models.hasHfToken),
      selected: {
        asr: pickStr(selected.asr, base.models.selected.asr, STR_MAX.selected),
        llm: pickStr(selected.llm, base.models.selected.llm, STR_MAX.selected),
        tts: pickStr(selected.tts, base.models.selected.tts, STR_MAX.selected),
      },
      acceptedLicenses: Array.isArray(models.acceptedLicenses)
        ? [...new Set(models.acceptedLicenses.filter((x): x is string => typeof x === 'string'))].slice(0, 64)
        : base.models.acceptedLicenses,
    },
    api: {
      llm: migrateFlash(sanitizeEndpoint(api.llm, base.api.llm)),
      asr: sanitizeEndpoint(api.asr, base.api.asr),
      tts: sanitizeEndpoint(api.tts, base.api.tts),
    },
    logging: {
      logTranscript: pickBool(logging.logTranscript, base.logging.logTranscript),
      uploadToServer: pickBool(logging.uploadToServer, base.logging.uploadToServer),
    },
    agents: {
      trustedServer: pickStr(agents.trustedServer, base.agents.trustedServer),
      enabled: pickBool(agents.enabled, base.agents.enabled) && (o.mode === 'server' && server.live === true
        ? agents.trustedServer === LIVE_AGENT_ORIGIN
        : pickStr(agents.trustedServer, base.agents.trustedServer) === pickStr(server.url, base.server.url)
          && canTrustAgentServer(pickStr(server.url, base.server.url))),
      workspaces: Array.isArray(agents.workspaces)
        ? [...new Set(agents.workspaces.filter((x): x is string => typeof x === 'string' && x.trim().length > 0).map((s) => s.trim().slice(0, STR_MAX.url)))].slice(0, 32)
        : [...base.agents.workspaces],
      computerUse: o.mode === 'server' && server.live === true && agents.trustedServer === LIVE_AGENT_ORIGIN
        && agents.enabled === true && Array.isArray(agents.workspaces)
        && agents.workspaces.some(path => typeof path === 'string' && !!path.trim())
        && sanitizeAgentBackend(agentBackends.codex, base.agents.backends.codex).enabled && agents.computerUse === true,
      requireSubscription: pickBool(agents.requireSubscription, base.agents.requireSubscription),
      backends: {
        claude: sanitizeAgentBackend(agentBackends.claude, base.agents.backends.claude),
        codex: sanitizeAgentBackend(agentBackends.codex, base.agents.backends.codex),
        agy: sanitizeAgentBackend(agentBackends.agy, base.agents.backends.agy),
        deepseek: sanitizeAgentBackend(agentBackends.deepseek, base.agents.backends.deepseek),
        workbuddy: sanitizeAgentBackend(agentBackends.workbuddy, base.agents.backends.workbuddy),
        custom: sanitizeAgentBackend(agentBackends.custom, base.agents.backends.custom),
      },
    },
  };
}

export interface MigrationResult {
  config: AppConfig;
  /** version found on disk (0 = nothing / unreadable) */
  from: number;
  /** human-readable notes, logged by the caller */
  notes: string[];
}

/**
 * Bring a config read from disk to CONFIG_VERSION.
 *
 *  v1 (0.0.x prototypes): flat `{version: 1, mode, serverUrl, petBounds: {x, y, width, height}, toolPolicies,
 *       alwaysOnTop}`.
 *  v2 (0.1.0 pre-release): today's nested shape without `general`, `logging` and `server.last`; the pet's
 *       launch-at-login lived in `pet.launchAtLogin` and the transcript switch in `conversation.logTranscript`.
 *  v3: current.
 *
 * A file from a NEWER version is loaded field by field (unknown fields dropped) and noted; it is never refused, so a
 * downgrade keeps the user's server address and policies.
 */
export function migrateConfig(
  raw: unknown,
  makeUserId: () => string,
  defaultPolicies: Record<string, ToolPolicy> = {},
): MigrationResult {
  const notes: string[] = [];
  if (!isObj(raw)) {
    return { config: defaultConfig(makeUserId(), defaultPolicies), from: 0, notes: ['no config on disk: defaults'] };
  }
  // A file without `version` is either a flat v1 prototype file or a hand / AI-written partial config in today's
  // nested shape: only the former is migrated, the latter is read as the current version (missing fields = defaults).
  const hasVersion = typeof raw.version === 'number' && Number.isInteger(raw.version);
  const from = hasVersion ? (raw.version as number) : isFlatV1(raw) ? 1 : CONFIG_VERSION;
  if (!hasVersion && from === CONFIG_VERSION && raw.version !== undefined) notes.push('version is not an integer: read as the current version');
  let cur: Record<string, unknown> = { ...raw, version: from };

  if (from <= 1) {
    const pb = isObj(raw.petBounds) ? raw.petBounds : {};
    cur = {
      version: 2,
      setupComplete: typeof raw.serverUrl === 'string' && raw.serverUrl !== '' ? true : raw.setupComplete,
      mode: raw.mode,
      userId: raw.userId,
      server: { url: raw.serverUrl, hasPassword: raw.hasPassword },
      pet: { x: pb.x, y: pb.y, width: pb.width, height: pb.height, alwaysOnTop: raw.alwaysOnTop },
      tools: { policies: raw.toolPolicies },
    };
    notes.push('migrated v1 -> v2 (flat prototype config)');
  }
  if ((cur.version as number) === 2) {
    const pet = isObj(cur.pet) ? { ...cur.pet } : {};
    const conv = isObj(cur.conversation) ? { ...cur.conversation } : {};
    const general = { launchAtLogin: pet.launchAtLogin, theme: 'system' };
    const logging = { logTranscript: conv.logTranscript };
    delete pet.launchAtLogin;
    delete conv.logTranscript;
    cur = { ...cur, version: 3, pet, conversation: conv, general, logging };
    notes.push('migrated v2 -> v3 (general / logging sections)');
  }
  if (from > CONFIG_VERSION) notes.push(`config written by a newer version (v${from}); unknown fields dropped`);

  const base = defaultConfig(makeUserId(), defaultPolicies);
  return { config: sanitizeConfig(cur, base), from, notes };
}

/** The 0.0.x prototype layout: flat keys, none of today's sections. */
function isFlatV1(raw: Record<string, unknown>): boolean {
  const flatKeys = ['serverUrl', 'petBounds', 'toolPolicies'];
  const sections = ['server', 'audio', 'conversation', 'pet', 'general', 'tools', 'shortcuts', 'models', 'api', 'logging'];
  return flatKeys.some((k) => k in raw) && !sections.some((k) => isObj(raw[k]));
}

/** Deep-merge a partial update (objects merged, everything else replaced), then sanitise. */
export function applyConfigPatch(cfg: AppConfig, patch: DeepPartial<AppConfig>): AppConfig {
  return sanitizeConfig(deepMerge(cfg as unknown as Record<string, unknown>, patch as Record<string, unknown>), cfg);
}

export type DeepPartial<T> = { [K in keyof T]?: T[K] extends (infer U)[] ? U[] : T[K] extends object | null ? DeepPartial<T[K]> | T[K] : T[K] };

function deepMerge(a: Record<string, unknown>, b: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...a };
  for (const [k, v] of Object.entries(b ?? {})) {
    if (v === undefined) continue;
    const prev = out[k];
    out[k] = isObj(v) && isObj(prev) && k !== 'policies' ? deepMerge(prev, v) : isObj(v) && isObj(prev) ? { ...prev, ...v } : v;
  }
  return out;
}

/** The config with nothing that could be private beyond what a bug report needs (for the diagnostics bundle). */
export function configForDiagnostics(cfg: AppConfig): Record<string, unknown> {
  const strip = (u: string) => {
    try {
      const url = new URL(u);
      url.username = '';
      url.password = '';
      url.search = url.search ? '?***' : '';
      return url.toString();
    } catch {
      return u ? '(invalid url)' : '';
    }
  };
  return {
    ...cfg,
    agents: { enabled: cfg.agents.enabled, workspaceCount: cfg.agents.workspaces.length },
    userId: cfg.userId ? cfg.userId.slice(0, 9) + '…' : '',
    server: { ...cfg.server, url: strip(cfg.server.url) },
    api: {
      llm: { ...cfg.api.llm, baseUrl: strip(cfg.api.llm.baseUrl) },
      asr: { ...cfg.api.asr, baseUrl: strip(cfg.api.asr.baseUrl) },
      tts: { ...cfg.api.tts, baseUrl: strip(cfg.api.tts.baseUrl) },
    },
    models: { ...cfg.models, customBase: strip(cfg.models.customBase) },
  };
}
