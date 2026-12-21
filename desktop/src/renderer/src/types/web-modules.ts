// Types for the shared browser client modules copied from ../web at build time (scripts/copy-web-assets.mjs).
// They are loaded at run time from ./web/js/*.js, never bundled, so the desktop app runs the exact bytes the web page
// runs. Only the members the desktop app uses are typed here.

export interface EngineRecord {
  id: string;
  text: string;
  finalText: string | null;
  status: string;
  phase?: string;
  translation?: { status: string; text: string; truncated?: boolean };
  brain?: string | null;
}

export interface EngineState {
  ws: string;
  input: string;
  gen: string;
  play: string;
}

export interface DuplexEngineLike extends EventTarget {
  readonly running: boolean;
  readonly state: EngineState;
  readonly instanceId: string | null;
  readonly sessionId: string | null;
  readonly currentResponse: EngineRecord | null;
  readonly canCancel: boolean;
  readonly audioContext: AudioContext | null;
  readonly playbackNode: AudioNode | null;
  readonly micMuted: boolean;
  options: Record<string, unknown>;
  start(): Promise<void>;
  stop(): Promise<void>;
  cancelResponse(): void;
  setMicMuted(m: boolean): void;
  sendProactiveDismiss(suggestionId: string): void;
  setTranslate(on: boolean): void;
  setSessionFields(p: Record<string, unknown>): void;
  updateSettings(p: Record<string, unknown>): void;
  sendJson(obj: Record<string, unknown>, quiet?: boolean): boolean;
  addLog(dir: string, type: string, detail?: unknown): void;
  injectEvent(obj: unknown): void;
}

export interface DuplexEngineModule {
  DuplexEngine: new (opts: Record<string, unknown>) => DuplexEngineLike;
  PROTOCOL: string;
}

export interface CharacterLike {
  start(): void;
  stop(): void;
  destroy(): void;
  resize(): void;
  setEmotion(e: string | null): void;
  attachAudio(ctx: AudioContext, node: AudioNode): void;
  detachAudio(): void;
  readonly status: { loaded: boolean; error: string | null; running: boolean; frames: number; emotion: string | null };
}

export interface LivLivModule {
  Character: { load(o: Record<string, unknown>): Promise<CharacterLike> };
  ensureRuntime(): Promise<{
    modelFiles(source: string | Blob, options: {
      signal: AbortSignal;
      onProgress?: (event: { progress: number }) => void;
    }): Promise<Map<string, Blob>>;
  }>;
}

export interface PresetsModule {
  KUJIRA_BUST: Record<string, unknown>;
}

const webUrl = (rel: string) => new URL(`./web/${rel}`, document.baseURI).href;

export function loadEngineModule(): Promise<DuplexEngineModule> {
  return import(/* @vite-ignore */ webUrl('js/engine.js')) as Promise<DuplexEngineModule>;
}

export function loadLivLivModule(): Promise<LivLivModule> {
  return import(/* @vite-ignore */ webUrl('js/live2d.js')) as Promise<LivLivModule>;
}

export function loadPresetsModule(): Promise<PresetsModule> {
  return import(/* @vite-ignore */ webUrl('js/presets.js')) as Promise<PresetsModule>;
}
