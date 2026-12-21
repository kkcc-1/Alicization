// The typed surface the preload exposes as `window.alice` (and the browser mock implements). Renderers talk to the main
// process only through this. Secrets go in through `secrets.set` and never come back out.

import type { ApiComponent, AppConfig, DeepPartial, Mode, ToolPolicy } from './config';
import type { ClientToolCall, ToolOutcome } from './client-tools';
import type {
  ClientAgentBackendDecl,
  ClientAgentCommand,
  ClientAgentEventPayload,
  ClientAgentReceiptPayload,
  ClientAgentSessionSummary,
} from './client-agents';
import type { Catalog, CatalogEntry } from './catalog';

export type Unsubscribe = () => void;

export interface ApiProfile {
  id: string;
  component: ApiComponent;
  endpoint: AppConfig['api']['llm'];
}

export interface AppInfo {
  name: string;
  version: string;
  platform: string;
  arch: string;
  electron: string;
  chrome: string;
  node: string;
  locale: string;
  userData: string;
  logsDir: string;
  isPackaged: boolean;
  safeStorage: 'os' | 'basic' | 'unavailable';
}

// ---------------------------------------------------------------- server

export type StepState = 'pending' | 'running' | 'ok' | 'fail' | 'skip';

export interface ConnectionStep {
  id: 'health' | 'login' | 'info' | 'ws';
  state: StepState;
  ms?: number;
  /** Original diagnostic text for logs and command-line checks. */
  detail?: string;
  code?: string;
  /** Values for formatting a completed check again after a language change. */
  result?:
    | { kind: 'health'; sessions: number }
    | { kind: 'login'; required: boolean }
    | { kind: 'info'; protocol: string | null; brains: number; personas: number; older: boolean }
    | { kind: 'ws'; clientTools: boolean }
    | { kind: 'wsSkipped' };
}

export interface BrainItem {
  id: string;
  arch?: string;
  label: string;
  note?: string;
  available?: boolean;
}

export interface PersonaItem {
  id: string;
  label: string;
  summary?: string;
  summary_zh?: string;
  is_default?: boolean;
}

export interface ServerTestReport {
  ok: boolean;
  steps: ConnectionStep[];
  url: string;
  instanceId: string | null;
  protocol: string | null;
  features: string[];
  clientTools: boolean;
  /** GET /api/info answered 404: a server from before client tools (§4c) */
  olderServer: boolean;
  brains: BrainItem[];
  brainDefault: string | null;
  personas: PersonaItem[];
  personaDefault: string | null;
}

export interface EngineStartOk {
  ok: true;
  mode: 'server';
  wsUrl: string;
  origin: string;
}

export interface EngineStartFail {
  ok: false;
  mode: Mode | null;
  code: 'not_implemented' | 'not_configured' | 'login_failed' | 'unreachable' | 'error';
  message: string;
}

export type EngineStartResult = EngineStartOk | EngineStartFail;

// ---------------------------------------------------------------- hardware / models / api

export interface GpuInfo {
  name: string;
  vramMB: number | null;
  source: 'nvidia-smi' | 'chromium' | 'none';
}

export interface HardwareReport {
  platform: string;
  gpus: GpuInfo[];
  totalRamMB: number;
  freeRamMB: number;
  disk: { path: string; freeMB: number | null; totalMB: number | null };
  recommendedTier: 'none' | 'small' | 'medium' | 'large';
  note: string;
}

export type DownloadState = 'queued' | 'downloading' | 'verifying' | 'paused' | 'done' | 'error' | 'cancelled';

export interface DownloadItemStatus {
  id: string;
  modelId: string;
  path: string;
  label: string;
  size: number;
  received: number;
  speed: number;
  etaS: number | null;
  state: DownloadState;
  error?: string;
  attempts: number;
}

export interface DownloadPlan {
  modelIds: string[];
  files: { modelId: string; path: string; size: number }[];
  totalBytes: number;
  alreadyBytes: number;
  freeBytes: number | null;
  enoughSpace: boolean;
  licenses: { id: string; name: string; url: string; requiresAcceptance: boolean; models: string[] }[];
  dir: string;
}

export interface InstalledModel {
  id: string;
  revision: string;
  bytes: number;
  completedAt: string;
}

export interface DuplexEvent {
  live: string;
  kind: string;
  epoch?: number;
  response_id?: string;
  cancelled_epoch?: number;
  turn_id?: string;
  text?: string;
  start?: number;
  pcm?: Uint8Array;
  ms?: number;
  model?: string;
  samples?: number;
  at_sample?: number;
  last_voiced_sample?: number;
  complete_prob?: number;
  reason?: string;
}
export interface DuplexAck {
  response_id: string;
  epoch: number;
  ack_seq: number;
  rendered_samples: number;
  client_audio_time: number;
  final: boolean;
  reason: 'progress' | 'ended' | 'cancelled';
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatTiming {
  first: number;
  sentence: number;
  done: number;
}

export interface ChatReply extends ChatTiming {
  text: string;
  model: string;
}

export interface ApiTestResult {
  ok: boolean;
  status: number | null;
  ms: number;
  message: string;
  /** TTS: base64 audio to play */
  audioBase64?: string;
  audioMime?: string;
}

// ---------------------------------------------------------------- tools

export type ToolAvailability = 'available' | 'needs_confirm' | 'unavailable' | 'off';

export interface ToolInfo {
  name: string;
  policy: ToolPolicy;
  supported: boolean;
  availability: ToolAvailability;
  reason?: string;
}

export type SelfTestStatus = 'ok' | 'warn' | 'fail' | 'unavailable' | 'running';

export interface SelfTestItem {
  id: string;
  status: SelfTestStatus;
  detail: string;
  ms: number;
  data?: Record<string, unknown>;
}

export interface SelfTestReport {
  at: string;
  platform: string;
  items: SelfTestItem[];
}

export interface ToolCallLog {
  ts: string;
  call_id: string;
  tool: string;
  args: Record<string, unknown>;
  policy: ToolPolicy | 'unknown';
  decision: 'auto' | 'allow' | 'always' | 'deny' | 'timeout' | 'cancelled' | 'policy_off' | 'n/a';
  status: string;
  ms: number;
  error: string | null;
  late?: boolean;
}

export interface ConfirmRequest {
  id: string;
  tool: string;
  /** "她想打开『微信』" style summary */
  summary: string;
  detail?: string;
  createdAt: number;
  timeoutMs: number;
}

export type ConfirmDecision = 'allow' | 'deny' | 'always' | 'task';

// ---------------------------------------------------------------- logs

export type ErrorSource = 'main' | 'settings' | 'pet' | 'confirm' | 'ws' | 'login' | 'download' | 'tool' | 'engine';

export interface ErrorRecord {
  ts: string;
  level: 'error' | 'warn' | 'fatal';
  source: ErrorSource;
  code: string | null;
  message: string;
  stack: string | null;
  context: Record<string, unknown> | null;
  app_version: string;
  os: string;
  session_id: string | null;
}

/** A client-timeline event (developer log): `kind` + any JSON fields; `ts` (epoch ms) is filled in when missing. */
export interface DevlogEventInput {
  kind: string;
  ts?: number;
  session_id?: string | null;
  [k: string]: unknown;
}

export interface DevlogStatusInfo {
  enabled: boolean;
  /** null = not known yet (no session / server not asked yet) */
  supported: boolean | null;
  queued: number;
  uploaded: number;
  dropped: number;
  lastError: string | null;
  lastUploadAt: number | null;
  clientSession: string;
}

export interface ReportedError {
  level?: 'error' | 'warn' | 'fatal';
  source: ErrorSource;
  code?: string | null;
  message: string;
  stack?: string | null;
  context?: Record<string, unknown> | null;
}

// ---------------------------------------------------------------- pet / status

export type PetStatus = 'idle' | 'listening' | 'user' | 'thinking' | 'speaking' | 'tool' | 'error' | 'offline' | 'muted';

export type PetCommand =
  | { type: 'mute'; muted: boolean }
  | { type: 'toggle-mute' }
  | { type: 'interrupt' }
  | { type: 'brain'; id: string }
  | { type: 'persona'; id: string }
  | { type: 'reconnect' }
  | { type: 'stop' };

export interface ShortcutResult {
  ok: boolean;
  accelerator: string;
  /** The user's preferred key while accelerator is a temporary alternative. */
  preferred?: string;
  error?: 'invalid' | 'conflict';
}

export interface DiagnosticsResult {
  ok: boolean;
  path?: string;
  bytes?: number;
  files?: string[];
  error?: string;
}

// ---------------------------------------------------------------- the bridge

export interface ConfigFeedback {
  state: 'loaded' | 'applied' | 'rejected';
  time: string;
  errors: import('./config-check').ConfigIssue[];
  warnings: import('./config-check').ConfigIssue[];
}

export interface LiveCheck {
  gpu: string | null;
  remainingBytes: number;
  diskOK: boolean;
}

export interface LiveStatus {
  stage: 'idle' | 'key' | 'packages' | 'models' | 'runtime' | 'gpu' | 'memory' | 'fish' | 'voice' | 'asr' | 'flash' | 'companion' | 'login' | 'ready' | 'failed';
  component?: string;
  percent?: number;
  free?: number;
  saved?: boolean;
  asrGraph?: boolean;
}

export interface UpdateStatus {
  disabled?: boolean;
  current: string;
  auto: boolean;
  version?: string;
  notes?: string;
  prompt?: boolean;
  phase: 'idle' | 'checking' | 'available' | 'downloading' | 'ready' | 'error';
  percent?: number;
  error?: 'network' | 'verify' | 'install';
}
export interface AliceApi {
  updates: {
    status(): Promise<UpdateStatus>;
    check(): Promise<void>;
    automatic(enabled: boolean): Promise<void>;
    now(): Promise<void>;
    later(): Promise<void>;
    onChange(cb: (value: UpdateStatus) => void): Unsubscribe;
  };
  live: {
    check(): Promise<LiveCheck>;
    status(): Promise<LiveStatus>;
    start(key: string | null): Promise<void>;
    stop(): Promise<void>;
  };
  readonly isMock: boolean;
  readonly platform: string;
  app: {
    info(): Promise<AppInfo>;
    quit(): Promise<void>;
    openExternal(url: string): Promise<boolean>;
  };
  config: {
    get(): Promise<AppConfig>;
    update(patch: DeepPartial<AppConfig>): Promise<AppConfig>;
    status(): Promise<ConfigFeedback>;
    onStatus(cb: (status: ConfigFeedback) => void): Unsubscribe;
    showFile(): Promise<void>;
    onChange(cb: (cfg: AppConfig) => void): Unsubscribe;
  };
  secrets: {
    set(key: string, value: string | null): Promise<void>;
    has(key: string): Promise<boolean>;
  };
  server: {
    test(url: string, password: string | null): Promise<ServerTestReport>;
    onTestStep(cb: (step: ConnectionStep) => void): Unsubscribe;
    brains(): Promise<{ items: BrainItem[]; default: string | null; current: string | null }>;
    personas(): Promise<{ items: PersonaItem[]; default: string | null }>;
    relogin(): Promise<boolean>;
  };
  engine: {
    start(): Promise<EngineStartResult>;
    stop(): Promise<void>;
  };
  hardware: { detect(dir?: string): Promise<HardwareReport> };
  models: {
    testBrain(id: string): Promise<{ ok: boolean; message: string }>;
    catalog(): Promise<Catalog>;
    plan(modelIds: string[]): Promise<DownloadPlan>;
    start(modelIds: string[]): Promise<{ ok: boolean; error?: string }>;
    pause(id?: string): Promise<void>;
    resume(id?: string): Promise<void>;
    cancel(id?: string): Promise<void>;
    status(): Promise<DownloadItemStatus[]>;
    onProgress(cb: (items: DownloadItemStatus[]) => void): Unsubscribe;
    installed(): Promise<InstalledModel[]>;
    remove(id: string): Promise<boolean>;
    chooseDir(): Promise<string | null>;
    defaultDir(): Promise<string>;
  };
  api: {
    profiles(component: ApiComponent): Promise<ApiProfile[]>;
    activateProfile(id: string): Promise<void>;
    removeProfile(id: string): Promise<void>;
    test(component: ApiComponent, cfg: AppConfig['api']['llm'], key: string | null): Promise<ApiTestResult>;
    ready(): Promise<boolean>;
    chat(id: string, endpoint: AppConfig['api']['llm'], messages: ChatMessage[]): Promise<ChatReply>;
    onDelta(cb: (delta: { id: string; text: string }) => void): () => void;
    cancel(id: string): Promise<void>;
    gpu(): Promise<{ gpu: string; asr: string; tts: string; memoryMiB: number; warmupMs: number } | null>;
    voice(id: string, endpoint: AppConfig['api']['llm'], messages: ChatMessage[], prompt: string): Promise<ChatReply & { prompt: string }>;
    listen(id: string, endpoint: AppConfig['api']['llm'], history?: ChatMessage[]): Promise<void>;
    uplink(id: string, packet: Uint8Array | DuplexAck): void;
    onLive(cb: (part: DuplexEvent) => void): () => void;
    onVoice(cb: (event: { id: string; ms: number; wav: Uint8Array }) => void): () => void;
    recognize(id: string, pcm: Uint8Array): Promise<string>;
    synthesize(id: string, text: string): Promise<Uint8Array>;
  };
  tools: {
    list(): Promise<ToolInfo[]>;
    setPolicy(name: string, policy: ToolPolicy): Promise<ToolInfo[]>;
    selfTest(): Promise<SelfTestReport>;
    lastSelfTest(): Promise<SelfTestReport | null>;
    onSelfTestItem(cb: (item: SelfTestItem) => void): Unsubscribe;
    tryTool(id: string): Promise<SelfTestItem>;
    recent(): Promise<ToolCallLog[]>;
    invoke(call: ClientToolCall): Promise<ToolOutcome>;
    /** client_tool.cancel from the server (§4b) */
    cancel(callId: string, reason: string): Promise<{ wasWaiting: boolean }>;
    cancelAll(reason: string): Promise<void>;
  };
  agents: {
    chooseWorkspace(): Promise<string | null>;
    hello(): Promise<{
      device_id: string;
      boot_id: string;
      backends: ClientAgentBackendDecl[];
      active_sessions: ClientAgentSessionSummary[];
      last_event_seq: number;
    }>;
    command(cmd: ClientAgentCommand): Promise<ClientAgentReceiptPayload>;
    replaySince(lastEventSeq: number): Promise<ClientAgentEventPayload[]>;
    stopAll(): Promise<void>;
    onEvent(cb: (ev: ClientAgentEventPayload) => void): Unsubscribe;
  };
  confirm: {
    onRequests(cb: (reqs: ConfirmRequest[]) => void): Unsubscribe;
    respond(id: string, decision: ConfirmDecision): Promise<void>;
    ready(): Promise<ConfirmRequest[]>;
    /** the overlay window follows the height of its card stack */
    setHeight(px: number): void;
  };
  pet: {
    show(): Promise<void>;
    hide(): Promise<void>;
    setStatus(status: PetStatus, detail?: string): Promise<void>;
    setClickThrough(on: boolean): Promise<void>;
    /** while click-through is on: let the mouse reach the toolbar under the cursor */
    setHoverCapture(on: boolean): Promise<void>;
    dragStart(): Promise<void>;
    dragEnd(): Promise<void>;
    resetPosition(): Promise<void>;
    onCommand(cb: (cmd: PetCommand) => void): Unsubscribe;
    setServerLists(lists: { brains: BrainItem[]; personas: PersonaItem[]; brain: string; persona: string }): Promise<void>;
    openSettings(page?: string): Promise<void>;
    onReminder(cb: (r: { text: string; missed: boolean }) => void): Unsubscribe;
    /** status the pet window last reported (for the settings sidebar) */
    onStatus(cb: (s: { status: PetStatus; detail?: string }) => void): Unsubscribe;
  };
  windows: {
    minimize(): Promise<void>;
    toggleMaximize(): Promise<void>;
    close(): Promise<void>;
    onNavigate(cb: (page: string) => void): Unsubscribe;
  };
  logs: {
    write(level: 'debug' | 'info' | 'warn' | 'error', message: string, context?: Record<string, unknown>): void;
    report(err: ReportedError): void;
    session(event: string, data?: Record<string, unknown>): void;
    /** one client-timeline event for the developer log (logging.uploadToServer; src/main/devlog.ts) */
    devlog(event: DevlogEventInput): void;
    /** send what is queued now (session end); resolves when the attempt is over */
    devlogFlush(reason: 'session_end' | 'manual'): Promise<void>;
    devlogStatus(): Promise<DevlogStatusInfo>;
    recentErrors(): Promise<ErrorRecord[]>;
    clearErrors(): Promise<void>;
    exportDiagnostics(): Promise<DiagnosticsResult>;
    openFolder(): Promise<void>;
  };
  shortcuts: {
    set(name: 'togglePet' | 'toggleMute' | 'interrupt', accelerator: string): Promise<ShortcutResult>;
    status(): Promise<Record<string, ShortcutResult>>;
  };
  setup: {
    finish(): Promise<{ engine: EngineStartResult | null }>;
    reopenWizard(): Promise<void>;
  };
}

export type { CatalogEntry };
