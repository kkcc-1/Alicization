// ALICE desktop - main process. Owns configuration, secrets, logs, downloads, the desktop tools, tray, global
// shortcuts, windows and the server login. Renderers reach it only through the typed `window.alice` bridge (preload).
import { LiveRuntime } from './live-runtime';
import { UPDATE_KEY } from './update-format';
import { activeUpdate, WindowsUpdates } from './updates';
import { gpuHome, gpuSpeech, recognizeGpu, speakGpu, closeGpu } from './gpu-speech';
import { createHash } from 'node:crypto';
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import { dirname, join, normalize, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  app,
  BrowserWindow,
  clipboard,
  crashReporter,
  dialog,
  globalShortcut,
  ipcMain,
  net,
  Notification,
  protocol,
  safeStorage,
  screen,
  session,
  shell,
  systemPreferences,
  type IpcMainEvent,
  type IpcMainInvokeEvent,
} from 'electron';
import type { ConfigFeedback, ConfirmDecision, PetCommand, PetStatus, ReportedError, SelfTestReport } from '@shared/api';
import type { ClientAgentCommand } from '@shared/client-agents';
import type { ClientToolCall } from '@shared/client-tools';
import { planSecretImport, type ConfigIssue } from '@shared/config-check';
import { configForDiagnostics, SECRET_KEYS, supportsLocalLive, type ApiComponent, type AppConfig, type DeepPartial, type ToolPolicy } from '@shared/config';
import { maskKnownSecrets, registerSecret } from '@shared/redact';
import { TOOL_SPECS, defaultPolicies, isToolSupported } from '@shared/tools-spec';
import { AutoModelDownloads } from './auto-model-downloads';
import { testApi, type FetchFn } from './api-test';
import { binding, chat } from './api-chat';
import { ApiProfiles } from './api-profiles';
import { normalizeEndpoint } from '@shared/providers';
import { assertChatMessages } from '@shared/chat-history';
import { offlineSpeech } from './windows-speech';
import type { ChatMessage } from '@shared/api';
import { localBrainSelected } from '@shared/module-check';
import { dropForeignCookie, importConfigSecrets, reconcileSecretFlags, registerConfigSecrets, type SecretImportResult } from './config-import';
import { alreadyRunningStatus, buildConfigStatus, connectionCheck, internalErrorStatus, writeConfigStatus, type ConfigStatus } from './config-status';
import { ConfigStore } from './config-store';
import { buildDiagnosticsZip } from './diagnostics';
import { Downloader, defaultFreeBytes } from './downloader';
import { DevlogUploader, newClientSession, type DevlogEvent } from './devlog';
import { cookieFromSecret, engineFor, ServerEngine, webRequestCookieInjector } from './engine';
import { ErrorRecorder } from './errors';
import { detectHardware } from './hardware';
import { electronHttp, nodeHttp } from './http';
import { JsonlWriter } from './jsonl';
import { dayStamp, SessionLog, setupLogging, sweepOldFiles } from './logging';
import { loadCatalog, ModelManager } from './models';
import { testLocalBrain } from './local-brain';
import { SecretStore, type Cipher } from './secrets';
import { normalizeServerUrl, ServerClient } from './server-client';
import { isValidAccelerator, Shortcuts, type ShortcutName } from './shortcuts';
import { ConfirmBroker, ToolExecutor } from './tools/executor';
import { DesktopAgentHost } from './acp/agent-host';
import { TOOL_IMPLS, type ToolContext } from './tools/impls';
import type { AppEntry } from './tools/apps';
import { isSafeAppId } from './tools/apps';
import { parsePsJson, runPowerShell } from './tools/powershell';
import { ReminderService } from './tools/reminders';
import { SelfTester } from './tools/selftest';
import { AppTray } from './tray';
import { Windows } from './windows';

const HERE = dirname(fileURLToPath(import.meta.url));
const APP_ID = 'app.alicization.desktop';
const SCHEME = 'app';
const HOST = 'alice';

// ------------------------------------------------------------------ before ready
// `--check-config` (docs/ai-setup.md): read config.json, import its `secrets`, test the server connection, write
// logs/config-status.json and exit (0 = no errors, 1 = errors, 2 = the app is already running). No window, no tray.
const CHECK_CONFIG = process.argv.includes('--check-config');
if (process.env.ALICE_USER_DATA) app.setPath('userData', process.env.ALICE_USER_DATA);
if (CHECK_CONFIG) app.disableHardwareAcceleration();
crashReporter.start({ uploadToServer: false, productName: 'ALICE', compress: true });
protocol.registerSchemesAsPrivileged([
  { scheme: SCHEME, privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true, stream: true, codeCache: true } },
]);
if (process.platform === 'win32') app.setAppUserModelId(APP_ID);

const userData = app.getPath('userData');
const updateRoot = join(userData, 'windows-updates');
const canUpdate = Boolean(UPDATE_KEY) && process.platform === 'win32' && process.arch === 'x64' && app.isPackaged && !CHECK_CONFIG;
let updates: WindowsUpdates | undefined;
if (canUpdate) {
  const next = activeUpdate(updateRoot, app.getVersion());
  // An older shortcut remains a stable launcher. Never forward the devtools flags or user-supplied arguments.
  if (next && normalize(next) !== normalize(process.execPath)) {
    app.relaunch({ execPath: next, args: process.argv.includes('--settings') ? ['--settings'] : [] });
    app.exit(0);
  }
}
const logsDir = join(userData, 'logs');
mkdirSync(logsDir, { recursive: true });
const loggers = setupLogging(logsDir);
const log = loggers.main;
const sessionLog = new SessionLog(logsDir);
// developer log uploader (logging.uploadToServer); created once config / secrets exist (see below)
let devlog: DevlogUploader | null = null;
const errors = new ErrorRecorder(
  new JsonlWriter(join(logsDir, 'errors.jsonl')),
  { appVersion: app.getVersion(), os: `${process.platform} ${os.release()} ${process.arch}`, sessionId: () => sessionLog.sessionId },
  (r) => {
    log.error(`[${r.source}] ${r.code ?? ''} ${r.message}`);
    devlog?.push({ kind: 'error', level: r.level, source: r.source, code: r.code, message: r.message.slice(0, 2000), context: r.context });
  },
);
process.on('uncaughtException', (e) => errors.fromError('main', e, 'uncaught_exception'));
process.on('unhandledRejection', (e) => errors.fromError('main', e, 'unhandled_rejection'));

const configPath = join(userData, 'config.json');
const gotLock = app.requestSingleInstanceLock({ checkConfig: CHECK_CONFIG });
if (!gotLock) {
  // another instance owns config.json / secrets.json: change nothing
  if (CHECK_CONFIG) {
    writeConfigStatus(logsDir, alreadyRunningStatus(app.getVersion(), configPath));
    log.warn('check-config: ALICE is already running; nothing checked (exit 2)');
    app.exit(2);
  } else app.quit();
}

const config = new ConfigStore({
  path: configPath,
  defaultPolicies: defaultPolicies(),
  onNote: (n) => log.info(`config: ${n}`),
  readOnly: !gotLock,
  checkOnly: CHECK_CONFIG,
});
// secrets written into config.json are masked in every log line from here on (they are imported once ready)
registerConfigSecrets(config.getRaw());

const removed = sweepOldFiles([logsDir, join(app.getPath('crashDumps'), 'reports'), join(app.getPath('crashDumps'), 'completed')]);
log.info(`ALICE ${app.getVersion()} starting; electron ${process.versions.electron}; ${process.platform} ${os.release()}; removed ${removed.length} old log files`);

const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL;
const appPath = app.getAppPath();

function assetPath(rel: string): string | null {
  for (const base of [join(appPath, 'out', 'renderer'), join(HERE, '..', 'renderer'), join(appPath, 'src', 'renderer', 'public')]) {
    const p = join(base, rel);
    if (existsSync(p)) return p;
  }
  return null;
}

function pageUrl(page: 'settings' | 'pet' | 'confirm', query: Record<string, string> = {}): string {
  const qs = new URLSearchParams(query).toString();
  const base = isDev ? process.env.ELECTRON_RENDERER_URL!.replace(/\/$/, '') : `${SCHEME}://${HOST}`;
  return `${base}/${page}.html${qs ? `?${qs}` : ''}`;
}

function isOwnUrl(u: string | undefined | null): boolean {
  if (!u) return false;
  try {
    const url = new URL(u);
    if (url.protocol === `${SCHEME}:` && url.host === HOST) return true;
    if (isDev && process.env.ELECTRON_RENDERER_URL) return url.origin === new URL(process.env.ELECTRON_RENDERER_URL).origin;
  } catch {
    /* not a url */
  }
  return false;
}

// ------------------------------------------------------------------ services (most need `ready`)
let secrets!: SecretStore;
let windows!: Windows;
let tray!: AppTray;
let shortcuts!: Shortcuts;
let retryShortcuts: ReturnType<typeof setTimeout> | undefined;
function applyShortcuts() {
  clearTimeout(retryShortcuts);
  const previous = shortcuts.status();
  const result = shortcuts.applyAll(config.get().shortcuts);
  if (JSON.stringify(result) !== JSON.stringify(previous)) tray?.rebuild();
  if (process.platform === 'win32' && !quitting && shortcuts.needsRetry()) {
    retryShortcuts = setTimeout(applyShortcuts, 4000);
    retryShortcuts.unref();
  }
  return result;
}
let server!: ServerEngine;
let models!: ModelManager;
let executor!: ToolExecutor;
let agentHost!: DesktopAgentHost;
let tester!: SelfTester;
let reminders!: ReminderService;
const confirm = new ConfirmBroker();
// login requests go through a private, in-memory cookie jar (only to read Set-Cookie back; nothing is persisted)
const serverHttp = process.env.ALICE_HTTP === 'node' ? nodeHttp : electronHttp(net, () => session.fromPartition('alice-login'));
const serverClient = new ServerClient(serverHttp);
const live = new LiveRuntime(app.isPackaged ? process.resourcesPath : join(appPath, 'resources'),
  process.env.ALICE_LIVE_HOME || join(userData, process.platform === 'darwin' ? 'LiveRuntime-' + process.arch : 'LiveRuntime'), join(userData, 'companion'),
  (url, init) => net.fetch(url, { ...init, credentials: 'omit' }), serverClient, closeLiveSession);

function closeLiveSession() {
  if (!config.get().server.live) return;
  void agentHost?.stopAll();
  webInjector().clear();
  confirm.cancelTools();
  windows.pet?.destroy();
  if (!windows.settings && !quitting) windows.openSettings();
}

const flash = {
  provider: 'deepseek', model: 'deepseek-flash', baseUrl: 'https://api.deepseek.com/v1',
  hasKey: true, voice: '', referenceId: '',
};
function savedFlash() {
  const key = secrets.get(SECRET_KEYS.apiKey('llm'));
  return key && secrets.get('destination:llm') === binding(flash, key) &&
    secrets.get('verified:llm') === binding(flash, key, true) ? key : null;
}
let lastFeatures: string[] | null = null;
let lastPetStatus: { status: PetStatus; detail?: string } | null = null;
let quitting = false;
let stopWatching: (() => void) | undefined;
let feedback: ConfigFeedback;
function reportConfig(status: ConfigStatus, state: ConfigFeedback['state']): void {
  const compact = { state, time: status.time, errors: status.errors, warnings: status.warnings };
  feedback = JSON.parse(maskKnownSecrets(JSON.stringify(compact))) as ConfigFeedback;
  windows?.broadcast('config.status', feedback);
  writeConfigStatus(logsDir, status);
}

function cipher(): Cipher {
  return {
    available: () => {
      try {
        return safeStorage.isEncryptionAvailable();
      } catch {
        return false;
      }
    },
    kind: () => {
      if (process.platform !== 'linux') return 'os';
      try {
        const b = safeStorage.getSelectedStorageBackend();
        return b === 'basic_text' ? 'basic' : 'os';
      } catch {
        return 'basic';
      }
    },
    encrypt: (s) => safeStorage.encryptString(s),
    decrypt: (b) => safeStorage.decryptString(b),
  };
}

let startAppsCache: { at: number; list: AppEntry[] } | null = null;
async function startApps(): Promise<AppEntry[]> {
  if (startAppsCache && Date.now() - startAppsCache.at < 10 * 60_000) return startAppsCache.list;
  const r = await runPowerShell('startApps', {}, 15000);
  const j = parsePsJson<{ n?: string; id?: string }[] | { n?: string; id?: string }>(r.stdout);
  const arr = Array.isArray(j) ? j : j ? [j] : [];
  const list: AppEntry[] = arr
    .filter((a) => typeof a.n === 'string' && typeof a.id === 'string' && isSafeAppId(a.id))
    .map((a) => ({ name: a.n!, kind: 'appx', target: a.id!, source: 'start-apps' }));
  startAppsCache = { at: Date.now(), list };
  return list;
}

function toolContext(): ToolContext {
  return {
    platform: process.platform,
    env: process.env,
    openExternal: (u) => shell.openExternal(u),
    openPath: (p) => shell.openPath(p),
    spawnDetached: (file, args) => {
      const c = spawn(file, args, { detached: true, stdio: 'ignore', windowsHide: false });
      c.on('error', (e) => errors.fromError('tool', e, 'spawn_failed'));
      c.unref();
    },
    clipboard: {
      readText: () => clipboard.readText(),
      writeText: (t) => clipboard.writeText(t),
      formats: async () => (await clipboard.read()).flatMap((i) => i.types),
    },
    notify: (title, body) => {
      if (!Notification.isSupported()) return false;
      const icon = assetPath('brand/app-128.png') ?? undefined;
      new Notification({ title, body, icon, silent: false }).show();
      return true;
    },
    folderPath: (f) => app.getPath(f),
    powershell: runPowerShell,
    reminders,
    screens: () => screen.getAllDisplays().length,
    appVersion: app.getVersion(),
    startApps: process.platform === 'win32' ? startApps : undefined,
    readShortcutTarget:
      process.platform === 'win32'
        ? (lnk) => {
            try {
              const t = shell.readShortcutLink(lnk).target;
              // Store / advertised shortcuts have no file target but still launch: keep them
              return t || '';
            } catch {
              return null;
            }
          }
        : undefined,
  };
}

function originForConfig(url: string): string | null {
  try { return normalizeServerUrl(url).origin; } catch { return null; }
}

function modelsDir(): string {
  return config.get().models.dir || join(userData, 'models');
}

function savePetBounds(b: Electron.Rectangle): void {
  config.update({ pet: { x: b.x, y: b.y, width: b.width, height: b.height } });
}

function sendPetCommand(cmd: PetCommand): void {
  if (windows.pet && !windows.pet.isDestroyed()) windows.pet.webContents.send('alice:event', 'pet.command', cmd);
}

function setPetVisible(visible: boolean): void {
  config.update({ pet: { visible } });
  if (visible) {
    if (config.get().setupComplete && config.get().general.language && (!config.get().server.live || live.session)) windows.openPet().showInactive();
    else windows.openSettings();
  } else if (windows.pet && !windows.pet.isDestroyed()) {
    windows.pet.hide();
  }
  tray.rebuild();
}

function toggleMute(): void {
  const muted = !config.get().general.muted;
  config.update({ general: { muted } });
  sendPetCommand({ type: 'mute', muted });
  tray.rebuild();
}

function hookWebContents(wc: Electron.WebContents, source: 'settings' | 'pet' | 'confirm'): void {
  wc.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) void shell.openExternal(url);
    return { action: 'deny' };
  });
  wc.on('will-navigate', (e, url) => {
    if (!isOwnUrl(url)) e.preventDefault();
  });
  wc.on('console-message', (details) => {
    const d = details as unknown as { level?: string; message?: string; lineNumber?: number; sourceId?: string };
    const level = d.level ?? 'info';
    const text = String(d.message ?? '');
    loggers.renderer.log(level === 'error' ? 'error' : level === 'warning' ? 'warn' : 'debug', `[${source}] ${text}`);
    if (level === 'error') {
      errors.record({ source, code: 'console_error', message: text.slice(0, 1000), context: { line: d.lineNumber, src: d.sourceId } });
    }
  });
  wc.on('render-process-gone', (_e, det) => {
    errors.record({ level: 'fatal', source, code: `render_gone_${det.reason}`, message: `renderer exited: ${det.reason} (${det.exitCode})` });
  });
  wc.on('did-fail-load', (_e, code, desc, url, isMain) => {
    if (code === -3) return; // aborted (navigation replaced)
    errors.record({ source, code: `did_fail_load_${code}`, message: `${desc} ${url}`, context: { isMain } });
  });
  wc.on('preload-error', (_e, p, err) => errors.fromError(source, err, 'preload_error', { preload: p }));
}

// ------------------------------------------------------------------ IPC
class ApiCancelled extends Error {}

type Handler = (e: IpcMainInvokeEvent, ...args: never[]) => unknown;
function handle(name: string, fn: Handler): void {
  ipcMain.handle(`alice:${name}`, async (e, ...args: unknown[]) => {
    if (!isOwnUrl(e.senderFrame?.url)) throw new Error('forbidden');
    try {
      return await (fn as (e: IpcMainInvokeEvent, ...a: unknown[]) => unknown)(e, ...args);
    } catch (err) {
      if (!(err instanceof ApiCancelled)) errors.fromError('main', err, `ipc_${name}`);
      throw err;
    }
  });
}
function on(name: string, fn: (e: IpcMainEvent, ...args: never[]) => void): void {
  ipcMain.on(`alice:${name}`, (e, ...args: unknown[]) => {
    if (!isOwnUrl(e.senderFrame?.url)) return;
    try {
      (fn as (e: IpcMainEvent, ...a: unknown[]) => void)(e, ...args);
    } catch (err) {
      errors.fromError('main', err, `ipc_${name}`);
    }
  });
}

function sourceOf(e: IpcMainEvent | IpcMainInvokeEvent): 'settings' | 'pet' | 'confirm' {
  const u = e.senderFrame?.url ?? '';
  return u.includes('/pet.html') ? 'pet' : u.includes('/confirm.html') ? 'confirm' : 'settings';
}

function toolInfos() {
  const cfg = config.get();
  return TOOL_SPECS.map((s) => {
    const policy = cfg.tools.policies[s.name] ?? s.defaultPolicy;
    const supported = isToolSupported(s, process.platform);
    return {
      name: s.name,
      policy,
      supported,
      availability: !supported ? 'unavailable' : policy === 'off' ? 'off' : policy === 'ask' ? 'needs_confirm' : 'available',
      reason: supported ? undefined : `只在 ${s.platforms.join(' / ')} 上可用`,
    };
  });
}

function lastSelfTest(): SelfTestReport | null {
  const p = join(userData, 'selftest-last.json');
  if (!existsSync(p)) return null;
  try {
    return JSON.parse(readFileSync(p, 'utf8')) as SelfTestReport;
  } catch {
    return null;
  }
}

// Reuse the speech endpoint connection even when playback and the next
// utterance are longer than Node's default idle connection lifetime.
const liveFetch: FetchFn = (url, init) => session.fromPartition('alice-voice').fetch(url, {
  ...init as RequestInit, redirect: 'error', credentials: 'omit', cache: 'no-store',
});
const apiFetch: FetchFn = (url, init) => fetch(url, { ...init as RequestInit, redirect: 'error', credentials: 'omit' });
function testedKey() {
  const cfg = config.get();
  const ep = cfg.api.llm;
  const key = secrets.get(SECRET_KEYS.apiKey('llm'));
  return cfg.mode === 'api' && ep.hasKey && key && secrets.get('verified:llm') === binding(ep, key, true) ? key : null;
}
const running = new Map<Electron.WebContents, { id: string; controller: AbortController }>();
async function apiTask<T>(e: IpcMainInvokeEvent, id: string, task: (signal: AbortSignal) => Promise<T>, continuous = false) {
  const wc = e.sender;
  if (wc !== windows.settings?.webContents || !testedKey()) throw Error('请先测试对话大脑。');
  running.get(wc)?.controller.abort();
  const controller = new AbortController();
  const cancel = () => controller.abort();
  running.set(wc, { id, controller });
  wc.once('destroyed', cancel);
  wc.once('did-start-navigation', cancel);
  const timer = continuous ? undefined : setTimeout(() => controller.abort('timeout'), 45000);
  try {
    return await task(controller.signal);
  } catch (err) {
    if (controller.signal.aborted) {
      if (controller.signal.reason === 'timeout') throw Error('请求超时，请重试。', { cause: err });
      throw new ApiCancelled('已停止', { cause: err });
    }
    throw err;
  } finally {
    clearTimeout(timer);
    wc.removeListener('destroyed', cancel);
    wc.removeListener('did-start-navigation', cancel);
    if (running.get(wc)?.controller === controller) running.delete(wc);
  }
}

function registerIpc(): void {
  const updater = (event: IpcMainInvokeEvent) => {
    if (event.sender !== windows.settings?.webContents || event.senderFrame !== event.sender.mainFrame) throw Error('settings only');
    return updates;
  };
  handle('updates.status', e => updater(e)?.status() ?? { phase: 'idle', auto: false, disabled: true, current: app.getVersion() });
  handle('updates.check', e => updater(e)?.check());
  handle('updates.auto', (e, value: boolean) => updater(e)?.automatic(value === true));
  handle('updates.now', e => updater(e)?.now());
  handle('updates.later', e => updater(e)?.defer());
  handle('app.info', () => ({
    name: 'ALICE',
    version: app.getVersion(),
    platform: process.platform,
    arch: process.arch,
    electron: process.versions.electron,
    chrome: process.versions.chrome,
    node: process.versions.node,
    locale: app.getLocale(),
    userData,
    logsDir,
    isPackaged: app.isPackaged,
    safeStorage: secrets.kind,
  }));
  handle('app.quit', () => {
    quitting = true;
    app.quit();
  });
  handle('app.openExternal', async (_e, url: string) => {
    if (!/^https?:\/\//i.test(String(url))) return false;
    await shell.openExternal(String(url));
    return true;
  });

  handle('config.status', () => feedback);
  handle('config.showFile', () => shell.showItemInFolder(configPath));
  handle('config.get', () => config.get());
  handle('config.update', (_e, patch: DeepPartial<AppConfig>) => config.update(patch));

  handle('secrets.set', (_e, key: string, value: string | null) => {
    if (typeof key !== 'string' || !/^[a-z]+(\.[a-zA-Z]+){1,2}$/.test(key)) throw new Error('bad secret key');
    secrets.set(key, value);
    if (key === SECRET_KEYS.hfToken) config.update({ models: { hasHfToken: !!value } });
    for (const c of ['llm', 'asr', 'tts'] as ApiComponent[]) {
      if (key === SECRET_KEYS.apiKey(c)) config.update({ api: { [c]: { hasKey: !!value } } } as DeepPartial<AppConfig>);
    }
  });
  handle('secrets.has', (_e, key: string) => secrets.has(String(key)));

  handle('server.test', async (e, url: string, password: string | null) => {
    const sameOrigin = originForConfig(String(url)) === originForConfig(config.get().server.url);
    const currentUrl = config.get().server.url;
    const pw = password === null ? (sameOrigin ? secrets.get(SECRET_KEYS.serverPassword) : null) : password;
    if (pw) registerSecret(pw);
    const { report, cookie, endpoint } = await serverClient.test(String(url ?? ''), pw, (step) => e.sender.send('alice:event', 'server.testStep', step));
    sessionLog.write('server.test', { ok: report.ok, url: report.url, steps: report.steps.map((s) => `${s.id}:${s.state}${s.code ? `:${s.code}` : ''}`), features: report.features });
    if (!report.ok) {
      const failed = report.steps.find((s) => s.state === 'fail');
      errors.record({ level: 'warn', source: failed?.id === 'login' ? 'login' : failed?.id === 'ws' ? 'ws' : 'main', code: failed?.code ?? 'test_failed', message: `connection test failed at ${failed?.id}: ${failed?.detail ?? ''}`, context: { url: report.url } });
      return report;
    }
    if (currentUrl !== config.get().server.url) return { ...report, ok: false };
    lastFeatures = report.features;
    devlog?.reset(); // maybe another server: ask it again whether it takes client logs
    if (password !== null || !sameOrigin) secrets.set(SECRET_KEYS.serverPassword, password || null);
    server.invalidateLogin();
    secrets.set('server.passwordOrigin', secrets.has(SECRET_KEYS.serverPassword) ? endpoint?.origin ?? null : null);
    secrets.set(SECRET_KEYS.serverCookie, cookie && endpoint ? JSON.stringify({ ...cookie, origin: endpoint.origin }) : null);
    if (endpoint) webInjector().set(endpoint, cookie);
    config.update({
      server: {
        url: report.url,
        hasPassword: secrets.has(SECRET_KEYS.serverPassword),
        last: {
          checkedAt: new Date().toISOString(),
          protocol: report.protocol,
          features: report.features,
          brains: report.brains.length,
          personas: report.personas.length,
          instanceId: report.instanceId,
        },
      },
    });
    return report;
  });
  handle('server.brains', async () => {
    if (config.get().server.live) {
      const s = live.session;
      if (!s) return { items: [], default: 'flash', current: 'flash' };
      const r = await serverClient.brains(s.endpoint, s.cookie);
      return { items: r.items, default: r.default, current: r.current };
    }
    const ep = normalizeServerUrl(config.get().server.url);
    const r = await serverClient.brains(ep, server.currentCookie ?? cookieFromSecret(secrets.get(SECRET_KEYS.serverCookie)));
    return { items: r.items, default: r.default, current: r.current };
  });
  handle('server.personas', async () => {
    if (config.get().server.live) {
      const s = live.session;
      return s ? serverClient.personas(s.endpoint, s.cookie) : { items: [] };
    }
    const ep = normalizeServerUrl(config.get().server.url);
    return serverClient.personas(ep, server.currentCookie ?? cookieFromSecret(secrets.get(SECRET_KEYS.serverCookie)));
  });
  handle('server.relogin', async () => {
    if (config.get().server.live) return false;
    server.forgetCookie();
    const r = await server.relogin();
    if (!r.ok) errors.record({ source: 'login', code: r.code ?? 'login_failed', message: r.message ?? 'login failed' });
    return r.ok;
  });

  handle('engine.start', async () => {
    const cfg = config.get();
    if (cfg.mode === 'server' && cfg.server.live) {
      const s = live.session;
      if (!s) return { ok: false, mode: 'server', code: 'unreachable', message: 'ALICE Live' };
      webInjector().set(s.endpoint, s.cookie);
      return { ok: true, mode: 'server', wsUrl: s.endpoint.wsUrl, origin: s.endpoint.origin };
    }
    const eng = engineFor(cfg.mode, server, (ev, d) => sessionLog.write(ev, d ?? {}));
    if (!eng) return { ok: false, mode: null, code: 'not_configured', message: 'no mode chosen' };
    const r = await eng.start();
    if (!r.ok && r.code !== 'not_implemented') errors.record({ source: 'engine', code: r.code, message: r.message });
    return r;
  });
  handle('engine.stop', async () => {
    await server.stop();
  });

  handle('hardware.detect', async (_e, dir?: string) => {
    if (process.env.ALICE_FAKE_HARDWARE) {
      const fake = JSON.parse(process.env.ALICE_FAKE_HARDWARE) as { name: string; vramMB: number };
      return detectHardware(dir || modelsDir(), {
        platform: process.platform,
        chromiumGpu: async () => ({}),
        runNvidiaSmi: async () => `${fake.name}, ${fake.vramMB} MiB`,
      });
    }
    return detectHardware(dir || modelsDir(), { platform: process.platform, chromiumGpu: () => app.getGPUInfo('complete') });
  });

  handle('models.testBrain', (_e, id: string) => testLocalBrain(models, String(id)));
  handle('models.catalog', () => models.catalog);
  handle('models.plan', (_e, ids: string[]) => models.plan(Array.isArray(ids) ? ids : []));
  handle('models.start', async (_e, ids: string[]) => {
    const r = await models.start(Array.isArray(ids) ? ids : []);
    if (!r.ok) errors.record({ source: 'download', code: r.error ?? 'start_failed', message: `download not started: ${r.error}` });
    sessionLog.write('download.start', { ok: r.ok, ids, error: r.error });
    return r;
  });
  handle('models.pause', (_e, id?: string) => downloader.pause(id));
  handle('models.resume', (_e, id?: string) => downloader.resume(id));
  handle('models.cancel', (_e, id?: string) => downloader.cancel(id));
  handle('models.status', () => downloader.status());
  handle('models.installed', () => models.installed());
  handle('models.remove', (_e, id: string) => models.remove(String(id)));
  handle('models.defaultDir', () => join(userData, 'models'));
  handle('models.chooseDir', async (e) => {
    const win = BrowserWindow.fromWebContents(e.sender) ?? undefined;
    const r = await dialog.showOpenDialog(win!, { properties: ['openDirectory', 'createDirectory'], defaultPath: modelsDir() });
    if (r.canceled || !r.filePaths[0]) return null;
    config.update({ models: { dir: r.filePaths[0] } });
    return r.filePaths[0];
  });

  handle('live.check', () => live.check());
  handle('live.status', () => ({ ...live.status, saved: !!savedFlash() }));
  handle('live.stop', e => {
    if (e.sender !== windows.settings?.webContents) throw Error('forbidden');
    live.stop();
    closeLiveSession();
  });
  handle('live.start', async (e, input: string | null) => {
    if (e.sender !== windows.settings?.webContents || !config.get().general.language || !supportsLocalLive(process.platform)) throw Error('forbidden');
    if (live.status.stage !== 'idle' && live.status.stage !== 'failed') return;
    const prior = config.get();
    const original = secrets.get(SECRET_KEYS.apiKey('llm'));
    const changed = () => e.sender.isDestroyed() || prior.mode !== config.get().mode || !config.get().general.language;
    closeGpu();
    await live.start(async signal => {
      if (process.platform === 'darwin' && !await systemPreferences.askForMediaAccess('microphone')) throw Error('microphone');
      signal.throwIfAborted();
      if (changed()) throw Error('settings changed');
      const key = input === null ? savedFlash() : String(input).trim();
      if (!key || key.length > 1024) throw Error('key');
      registerSecret(key);
      if (key !== savedFlash()) {
        const result = await testApi('llm', flash, key, apiFetch);
        signal.throwIfAborted();
        if (!result.ok || changed() || original !== secrets.get(SECRET_KEYS.apiKey('llm'))) throw Error('key');
        secrets.set(SECRET_KEYS.apiKey('llm'), key);
        secrets.set('destination:llm', binding(flash, key));
        secrets.set('verified:llm', binding(flash, key, true));
        profiles.save('llm', flash, key);
      }
      config.update({ api: { llm: flash } });
      return key;
    });
    if (!live.session) return;
    if (changed() || !savedFlash()) { live.stop(); return; }
    try {
      config.update({
        mode: 'server', server: { live: true }, setupComplete: true, setupStep: 0,
        // Empty language fields explicitly mean "use server default".
        conversation: { brain: 'flash', personaId: 'alice' },
        pet: { visible: true },
      });
      if (!windows.pet) windows.openPet();
    } catch {
      live.stop();
      throw Error('Unable to save Live configuration');
    }
  });
  handle('api.ready', () => !!testedKey());
  handle('api.cancel', (e, id: string) => {
    const task = running.get(e.sender);
    if (task && task.id === id) task.controller.abort();
  });
  handle('api.gpu', e => !live.session && gpuHome && e.sender === windows.settings?.webContents && testedKey() ? gpuSpeech().ready : null);
  handle('api.listen', (e, id: string, draft: AppConfig['api']['llm'], historySeed: ChatMessage[] = []) => apiTask(e, id, async signal => {
    assertChatMessages(historySeed, true);
    const saved = config.get().api.llm;
    const key = testedKey();
    if (!gpuHome || !key || !id || typeof id !== 'string' || binding(saved, key, true) !== binding(draft, key, true)) {
      throw Error('请先验证对话大脑并用 GPU 启动。');
    }
    // Warm only the validated origin. Preconnect sends no chat message or credential.
    const transport = session.fromPartition('alice-voice');
    const prepare = () => transport.preconnect({ url: saved.baseUrl, numSockets: 1 });
    prepare();
    await gpuSpeech().listen(id, signal,
      (history, turnSignal, delta) => chat(saved, key, [...historySeed, ...history].slice(-21), liveFetch, turnSignal, delta, 'duplex'),
      part => {
        if (signal.aborted || e.sender.isDestroyed()) return;
        if (part.kind === 'input_audio_buffer.speech_started') prepare();
        e.sender.send('alice:event', 'api.live', part);
      });
  }, true));
  on('api.uplink', (e, id: string, frame: Uint8Array | import('@shared/api').DuplexAck) => {
    if (gpuHome && e.sender === windows.settings?.webContents && id && running.get(e.sender)?.id === id) {
      gpuSpeech().feed(id, frame);
    }
  });
  handle('api.voice', (e, id: string, draft: AppConfig['api']['llm'], messages: ChatMessage[], prompt: string) => apiTask(e, id, async signal => {
    const saved = config.get().api.llm;
    const key = testedKey();
    if (!key || binding(saved, key, true) !== binding(draft, key, true)) throw Error('配置已变化，请重新测试。');
    if (!gpuHome || typeof prompt !== 'string') throw Error('请检查 GPU 语音配置。');
    const emit = (channel: string, data: object) => {
      if (!signal.aborted && !e.sender.isDestroyed()) e.sender.send('alice:event', channel, { id, ...data });
    };
    let buffer = '', failed: unknown, queue = Promise.resolve(), chunks = 0;
    const flush = () => {
      const phrase = buffer.trim();
      buffer = '';
      if (!/[\p{L}\p{N}]/u.test(phrase)) return;
      chunks++;
      queue = queue.then(async () => {
        if (!failed && !signal.aborted) emit('api.voicePart', await speakGpu(phrase, signal));
      }).catch(e => { failed = e; });
    };
    try {
      const reply = await chat(saved, key, [...messages, { role: 'user', content: prompt }], apiFetch, signal, text => {
        emit('api.delta', { text });
        for (const c of text) {
          buffer += c;
          if (/[。！？!?\n]/u.test(c) || (buffer.length >= (chunks ? 28 : 7) && /[，；,、]/u.test(c))) flush();
        }
      }, 'voice');
      flush();
      await queue;
      if (failed) throw failed;
      if (!chunks) throw Error('没有可朗读的内容。');
      return { ...reply, prompt };
    } catch (error) {
      failed = error;
      throw error;
    }
  }));
  handle('api.recognize', (e, id: string, pcm: Uint8Array) => apiTask(e, id, async signal => {
    if (!(pcm instanceof Uint8Array)) throw Error('无效录音');
    if (gpuHome) return (await recognizeGpu(pcm, signal)).result;
    return (await offlineSpeech(pcm, signal)).toString('utf8').trim();
  }));
  handle('api.synthesize', (e, id: string, text: string) => apiTask(e, id, async signal => {
    if (typeof text !== 'string') throw Error('无效文字');
    if (gpuHome) return (await speakGpu(text, signal)).wav;
    return new Uint8Array(await offlineSpeech(text, signal));
  }));
  handle('api.chat', (e, id: string, draft: AppConfig['api']['llm'], messages: ChatMessage[]) => apiTask(e, id, async signal => {
    const saved = config.get().api.llm;
    const key = testedKey();
    if (!key || binding(saved, key, true) !== binding(draft, key, true)) throw Error('配置已变化，请重新测试。');
    return chat(saved, key, messages, apiFetch, signal, text => {
      if (!signal.aborted && !e.sender.isDestroyed()) e.sender.send('alice:event', 'api.delta', { id, text });
    });
  }));
  const tests = new Map<ApiComponent, symbol>();
  const profiles = new ApiProfiles(secrets);
  profiles.importLegacy(config.get().api);
  handle('api.profiles', (e, component: ApiComponent) => {
    if (e.sender !== windows.settings?.webContents || !['llm', 'asr', 'tts'].includes(component)) throw Error('forbidden');
    return profiles.list(component);
  });
  handle('api.activateProfile', (e, id: string) => {
    if (e.sender !== windows.settings?.webContents || config.get().mode !== 'api') throw Error('forbidden');
    const p = profiles.get(id);
    tests.delete(p.component);
    config.update({ api: { [p.component]: p.endpoint } } as DeepPartial<AppConfig>);
    secrets.set(SECRET_KEYS.apiKey(p.component), p.key);
    secrets.set('destination:' + p.component, binding(p.endpoint, p.key));
    if (p.component === 'llm') {
      for (const task of running.values()) task.controller.abort();
      secrets.set('verified:llm', p.verified ? binding(p.endpoint, p.key, true) : null);
    }
  });
  handle('api.removeProfile', (e, id: string) => {
    if (e.sender !== windows.settings?.webContents) throw Error('forbidden');
    profiles.remove(id);
  });
  handle('api.test', async (e, component: ApiComponent, draft: AppConfig['api']['llm'], key: string | null) => {
    if (e.sender !== windows.settings?.webContents || config.get().mode !== 'api' || !['llm', 'asr', 'tts'].includes(component)) throw Error('forbidden');
    const cfg = normalizeEndpoint(draft);
    const token = Symbol();
    tests.set(component, token);
    const before = JSON.stringify(config.get().api[component]);
    const original = secrets.get(SECRET_KEYS.apiKey(component));
    const k = key == null ? original : key.trim();
    if (key == null && k && secrets.get('destination:' + component) !== binding(cfg, k)) {
      return { ok: false, ms: 0, status: null, message: '服务地址已变更或是旧版配置，请重新输入此服务的密钥。' };
    }
    if (k) registerSecret(k);
    const r = await testApi(component, cfg, k, apiFetch);
    if (tests.get(component) !== token || e.sender.isDestroyed() || before !== JSON.stringify(config.get().api[component]) ||
        original !== secrets.get(SECRET_KEYS.apiKey(component)) || config.get().mode !== 'api') {
      return { ok: false, ms: 0, status: null, message: '配置已变化，请重新测试。' };
    }
    sessionLog.write('api.test', { component, provider: cfg.provider, ok: r.ok, status: r.status, ms: r.ms });
    if (!r.ok && component === 'llm' && k && secrets.get('verified:llm') === binding(cfg, k, true)) {
      secrets.set('verified:llm', null);
    }
    if (!r.ok && k) profiles.invalidate(component, cfg, k);
    if (r.ok && k) {
      // A stale editor revision must not replace a working key if the config update is refused.
      const saved = config.update({ api: { [component]: { ...cfg, hasKey: true } } } as DeepPartial<AppConfig>).api[component];
      if (key != null) secrets.set(SECRET_KEYS.apiKey(component), k);
      secrets.set('destination:' + component, binding(cfg, k));
      if (component === 'llm') secrets.set('verified:llm', binding(cfg, k, true));
      profiles.save(component, saved, k);
    }
    return r;
  });

  handle('tools.list', () => toolInfos());
  handle('tools.setPolicy', (_e, name: string, policy: ToolPolicy) => {
    if (!TOOL_SPECS.some((t) => t.name === name) || !['allow', 'ask', 'off'].includes(policy)) throw new Error('bad policy');
    config.update({ tools: { policies: { [name]: policy } } });
    return toolInfos();
  });
  handle('tools.selfTest', async (e) => {
    const report = await tester.runAll((item) => e.sender.send('alice:event', 'tools.selfTestItem', item));
    writeFileSync(join(userData, 'selftest-last.json'), JSON.stringify(report, null, 1));
    log.info(`self-test: ${report.items.map((i) => `${i.id}=${i.status}`).join(' ')}`);
    return report;
  });
  handle('tools.lastSelfTest', () => lastSelfTest());
  handle('tools.tryTool', async (_e, id: string) => {
    const r = await tester.tryTool(String(id));
    log.info(`try ${id}: ${r.status} ${r.detail}`);
    return r;
  });
  handle('tools.recent', () => executor.recent());
  handle('tools.invoke', (_e, call: ClientToolCall) => executor.run(call));
  handle('tools.cancel', (_e, callId: string, reason: string) => {
    const r = executor.cancel(String(callId), String(reason).slice(0, 40));
    log.info(`client_tool.cancel ${callId} (${reason}): ${r.state}`);
    return { wasWaiting: r.wasWaiting };
  });
  handle('tools.cancelAll', (_e, reason: string) => {
    const n = confirm.cancelTools();
    if (n) log.info(`cancelled ${n} confirmation(s): ${reason}`);
  });

  handle('agents.chooseWorkspace', async (e) => {
    if (sourceOf(e) !== 'settings') throw new Error('forbidden');
    const picker = await dialog.showOpenDialog(BrowserWindow.fromWebContents(e.sender)!, {
      title: '选择 ALICE 代理工作区', properties: ['openDirectory', 'createDirectory'],
    });
    return picker.canceled ? null : picker.filePaths[0] ?? null;
  });
  handle('agents.hello', () => agentHost.buildHelloSnapshot());
  handle('agents.command', (e, cmd: ClientAgentCommand) => {
    if (windows.pet?.webContents !== e.sender || !config.get().agents.enabled) throw new Error('agent unavailable');
    return agentHost.handleCommand(cmd);
  });
  handle('agents.replaySince', (_e, lastSeq: number) => agentHost.replaySince(Number(lastSeq) || 0));
  handle('agents.stopAll', () => agentHost.stopAll());

  handle('confirm.ready', () => confirm.list());
  handle('confirm.respond', (e, id: string, decision: ConfirmDecision) => {
    if (String(id).startsWith('acp:desktop:') && windows.confirm?.webContents !== e.sender) throw Error('Local confirmation required');
    if (!['allow', 'deny', 'always', 'task'].includes(decision)) throw new Error('bad decision');
    confirm.respond(String(id), decision);
  });
  on('confirm.height', (_e, h: number) => windows.setConfirmHeight(Number(h)));

  handle('pet.show', () => setPetVisible(true));
  handle('pet.hide', () => setPetVisible(false));
  handle('pet.setStatus', (_e, status: PetStatus, detail?: string) => {
    tray.setStatus(status, detail);
    lastPetStatus = { status, detail };
    if (windows.settings && !windows.settings.isDestroyed()) windows.settings.webContents.send('alice:event', 'pet.status', lastPetStatus);
  });
  handle('pet.lastStatus', () => lastPetStatus);
  handle('pet.setClickThrough', (_e, on: boolean) => {
    config.update({ pet: { clickThrough: !!on } });
    windows.applyClickThrough();
  });
  handle('pet.setHoverCapture', (_e, on: boolean) => windows.setHoverCapture(!!on));
  handle('pet.dragStart', () => windows.dragStart());
  handle('pet.dragEnd', () => windows.dragEnd());
  handle('pet.resetPosition', () => windows.resetPetPosition());
  handle('pet.setServerLists', (_e, l: Parameters<AppTray['setLists']>[0]) => tray.setLists(l));
  handle('pet.openSettings', (_e, page?: string) => {
    windows.openSettings(page);
  });

  handle('windows.minimize', (e) => BrowserWindow.fromWebContents(e.sender)?.minimize());
  handle('windows.toggleMaximize', (e) => {
    const w = BrowserWindow.fromWebContents(e.sender);
    if (!w) return;
    if (w.isMaximized()) w.unmaximize();
    else w.maximize();
  });
  handle('windows.close', (e) => BrowserWindow.fromWebContents(e.sender)?.close());

  on('logs.write', (e, level: string, message: string, context?: Record<string, unknown>) => {
    const lv = ['debug', 'info', 'warn', 'error'].includes(level) ? (level as 'info') : 'info';
    loggers.renderer[lv](`[${sourceOf(e)}] ${String(message).slice(0, 4000)}`, context ?? '');
  });
  on('logs.report', (e, err: ReportedError) => {
    errors.record({ ...err, source: err?.source ?? sourceOf(e) });
  });
  on('logs.session', (_e, event: string, data?: Record<string, unknown>) => {
    const d = { ...(data ?? {}) };
    const lg = config.get().logging;
    // the developer log (uploadToServer) records the conversation text as well
    if (!lg.logTranscript && !lg.uploadToServer) {
      for (const k of ['text', 'transcript', 'reply', 'translation']) delete d[k];
    }
    sessionLog.write(String(event).slice(0, 64), d);
  });
  on('logs.devlog', (_e, ev: unknown) => devlog?.push(ev));
  handle('logs.devlogFlush', async () => {
    await devlog?.flushAll(3000, 'session_end');
  });
  handle('logs.devlogStatus', () =>
    devlog?.status() ?? { enabled: config.get().logging.uploadToServer, supported: null, queued: 0, uploaded: 0, dropped: 0, lastError: null, lastUploadAt: null, clientSession: '' },
  );
  handle('logs.recentErrors', () => errors.recent());
  handle('logs.clearErrors', () => errors.clearView());
  handle('logs.openFolder', () => shell.openPath(logsDir));
  handle('logs.exportDiagnostics', async (e) => {
    const cfg = config.get();
    const gpu = await app.getGPUInfo('basic').catch(() => null);
    const { zip, files } = buildDiagnosticsZip({
      logsDir,
      crashDir: app.getPath('crashDumps'),
      config: configForDiagnostics(cfg),
      system: {
        platform: process.platform,
        release: os.release(),
        arch: process.arch,
        cpus: os.cpus().length,
        cpuModel: os.cpus()[0]?.model,
        totalMemMB: Math.round(os.totalmem() / 2 ** 20),
        freeMemMB: Math.round(os.freemem() / 2 ** 20),
        locale: app.getLocale(),
        displays: screen.getAllDisplays().map((d) => ({ w: d.size.width, h: d.size.height, scale: d.scaleFactor })),
        gpu,
        safeStorage: secrets.kind,
      },
      selfTest: lastSelfTest(),
      versions: {
        app: app.getVersion(),
        electron: process.versions.electron,
        chrome: process.versions.chrome,
        node: process.versions.node,
        v8: process.versions.v8,
        catalog: models.catalog.version,
        webAssets: (() => {
          const p = assetPath('web/manifest.json');
          try {
            return p ? JSON.parse(readFileSync(p, 'utf8')) : null;
          } catch {
            return null;
          }
        })(),
      },
      extra: { installedModels: models.installed(), toolPolicies: cfg.tools.policies },
    });
    const name = `ALICE-diagnostics-${dayStamp()}-${new Date().toTimeString().slice(0, 8).replace(/:/g, '')}.zip`;
    let target: string;
    if (process.env.ALICE_DIAG_DIR) target = join(process.env.ALICE_DIAG_DIR, name);
    else {
      const win = BrowserWindow.fromWebContents(e.sender) ?? undefined;
      const r = await dialog.showSaveDialog(win!, { defaultPath: join(app.getPath('downloads'), name), filters: [{ name: 'Zip', extensions: ['zip'] }] });
      if (r.canceled || !r.filePath) return { ok: false, error: 'cancelled' };
      target = r.filePath;
    }
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, zip);
    log.info(`diagnostics exported (${zip.length} bytes, ${files.length} files)`);
    return { ok: true, path: target, bytes: zip.length, files };
  });

  handle('shortcuts.set', (_e, name: ShortcutName, acc: string) => {
    const r = shortcuts.set(name, String(acc));
    if (r.ok) config.update({ shortcuts: { [name]: r.accelerator } });
    else applyShortcuts();
    return r;
  });
  handle('shortcuts.status', () => shortcuts.status());

  handle('setup.finish', async () => {
    const current = config.get();
    if (current.mode === 'api' && !testedKey()) throw Error('请先测试对话大脑。');
    if (current.mode === 'local' && !localBrainSelected(current)) throw Error('请先选择可用的文本大脑。');
    const cfg = config.update({ setupComplete: true });
    sessionLog.write('setup.finish', { mode: cfg.mode });
    return { engine: null };
  });
  handle('setup.reopenWizard', () => {
    config.update({ setupComplete: false, setupStep: 0, server: { live: false } });
    windows.openSettings(undefined, true);
    if (windows.settings) windows.settings.webContents.send('alice:event', 'windows.navigate', 'wizard');
  });
}

let injectorInstance: ReturnType<typeof webRequestCookieInjector> | null = null;
function webInjector() {
  injectorInstance ??= webRequestCookieInjector(session.defaultSession, isOwnUrl);
  return injectorInstance;
}

const downloader = new Downloader({
  fetch: (url, init) => net.fetch(url, { headers: init.headers, signal: init.signal }),
  freeBytes: defaultFreeBytes,
});
downloader.on('progress', (items) => windows?.broadcast('models.progress', items));
downloader.on('file-error', (e: { id: string; error: string; attempts: number; detail?: unknown }) =>
  errors.record({ source: 'download', code: e.error === 'checksum_mismatch' ? 'checksum_mismatch' : 'download_failed', message: `${e.id}: ${e.error}`, context: { attempts: e.attempts, detail: e.detail } }),
);
downloader.on('warn', (w: Record<string, unknown>) => log.warn(`download: ${JSON.stringify(w)}`));
downloader.on('file-done', (it: { id: string; size: number }) => log.info(`download done: ${it.id} (${it.size} bytes)`));

// ------------------------------------------------------------------ ready
app.on('second-instance', (_e, argv, _cwd, data) => {
  // a `--check-config` run while we are running only writes its status file and exits 2: do not pop up a window
  if (argv.includes('--check-config') || (data as { checkConfig?: boolean } | null)?.checkConfig) return;
  windows?.openSettings();
});

/** Import config.json's `secrets`, fix the has* markers, drop a cookie that belongs to another server. */
function prepareConfig(): { imported: SecretImportResult; flagWarnings: ConfigIssue[]; notes: string[] } {
  const origin = originForConfig(config.get().server.url);
  const bound = secrets.get('server.passwordOrigin') ?? cookieFromSecret(secrets.get(SECRET_KEYS.serverCookie))?.origin;
  if (bound && bound !== origin) secrets.set(SECRET_KEYS.serverPassword, null);
  const imported = importConfigSecrets(config, secrets);
  for (const c of ['llm', 'asr', 'tts'] as const) {
    const key = secrets.get(SECRET_KEYS.apiKey(c));
    if (key && imported.imported.includes(SECRET_KEYS.apiKey(c))) secrets.set('destination:' + c, binding(config.get().api[c], key));
  }
  const passwordOrigin = secrets.has(SECRET_KEYS.serverPassword) ? origin : null;
  if (secrets.get('server.passwordOrigin') !== passwordOrigin) secrets.set('server.passwordOrigin', passwordOrigin);
  const flagWarnings = reconcileSecretFlags(config, secrets);
  const notes: string[] = [];
  if (dropForeignCookie(config, secrets)) notes.push('stored login cookie dropped (it was not for the configured server address)');
  for (const n of [...imported.notes, ...notes]) log.info(`config: ${n}`);
  if (imported.imported.length || imported.cleared.length) {
    log.info(`config: secrets imported from config.json: ${imported.imported.join(', ') || '-'}; cleared: ${imported.cleared.join(', ') || '-'}`);
  }
  return { imported, flagWarnings, notes };
}

/** --check-config: never opens a window; every outcome ends in logs/config-status.json and the exit code. */
async function runCheckConfig(): Promise<void> {
  let code: 0 | 1 = 1;
  // never leave an agent's `Start-Process -Wait` hanging: every network step has its own timeout, this is the backstop
  const watchdog = setTimeout(() => {
    errors.record({ source: 'main', code: 'check_config_timeout', message: '--check-config did not finish within 90 s' });
    writeConfigStatus(logsDir, internalErrorStatus(app.getVersion(), configPath, '90 秒内没有做完（多半是网络卡住了）'));
    app.exit(1);
  }, 90_000);
  try {
    const prep = prepareConfig();
    const cfg = config.get();
    const c = config.info.exists && !config.info.parseError && config.getRaw()
      ? await connectionCheck(serverClient, cfg, secrets)
      : { connection: { tested: false, reason: '先修正配置文件再测试连接。' } as const, errors: [], warnings: [] };
    const connection: import('./config-status').ConnectionStatus = c.connection;
    const extraErrors: ConfigIssue[] = [...c.errors];
    const extraWarnings: ConfigIssue[] = [...prep.flagWarnings, ...c.warnings];
    // a valid shortcut another program already holds would silently not work
    if (process.platform === 'win32' || process.platform === 'darwin') {
      const tried = new Set<string>();
      for (const [name, acc] of Object.entries(cfg.shortcuts)) {
        const key = acc.toLowerCase().replace(/\s/g, '');
        if (!isValidAccelerator(acc) || tried.has(key)) continue; // invalid / duplicate: reported by the semantic check
        tried.add(key);
        try {
          if (!globalShortcut.register(acc, () => undefined)) extraWarnings.push({ path: `shortcuts.${name}`, code: 'shortcut_taken', message: `${JSON.stringify(acc)} 被别的程序占用了，这个快捷键不会生效；换一个` });
        } catch {
          /* reported by the semantic check */
        }
      }
      globalShortcut.unregisterAll();
    }
    const status = buildConfigStatus({
      run: 'check-config',
      appVersion: app.getVersion(),
      configPath,
      cfg: config.get(),
      raw: config.getRaw(),
      info: config.info,
      secrets,
      imported: prep.imported,
      extraErrors,
      extraWarnings,
      extraNotes: prep.notes,
      connection,
    });
    code = status.ok ? 0 : 1;
    status.exitCode = code;
    writeConfigStatus(logsDir, status);
    log.info(`check-config: ok=${status.ok} errors=${status.errors.length} warnings=${status.warnings.length} connection=${connection?.tested ? (connection.ok ? 'ok' : 'failed') : 'not tested'} (exit ${code})`);
  } catch (e) {
    errors.fromError('main', e, 'check_config');
    try {
      writeConfigStatus(logsDir, internalErrorStatus(app.getVersion(), configPath, e instanceof Error ? e.message : String(e)));
    } catch {
      /* nothing left to report to */
    }
  }
  clearTimeout(watchdog);
  app.exit(code);
}

app.whenReady().then(async () => {
  if (!gotLock) return;
  // ALICE_TEST_BASIC_SAFESTORAGE: Linux test machines have no keyring, so safeStorage is unavailable; Chromium's basic
  // (obfuscation-only) backend lets the tests exercise the encrypted path. Never set in normal use; Linux only.
  if (process.platform === 'linux' && process.env.ALICE_TEST_BASIC_SAFESTORAGE) safeStorage.setUsePlainTextEncryption(true);
  secrets = new SecretStore(join(userData, 'secrets.json'), cipher(), (m, e) => errors.fromError('main', e ?? m, 'secrets', { note: m }));
  log.info(`secrets backend: ${secrets.kind}`);
  if (CHECK_CONFIG) {
    await runCheckConfig();
    return;
  }
  {
    const prep = prepareConfig();
    const status = buildConfigStatus({
      run: 'launch',
      appVersion: app.getVersion(),
      configPath,
      cfg: config.get(),
      raw: config.getRaw(),
      info: config.info,
      secrets,
      imported: prep.imported,
      extraWarnings: prep.flagWarnings,
      extraNotes: prep.notes,
    });
    try {
      reportConfig(status, 'loaded');
    } catch (e) {
      errors.fromError('main', e, 'config_status');
    }
    if (!status.ok) log.warn(`config: ${status.errors.length} error(s) in config.json; see logs/config-status.json`);
  }

  // renderer files over app://alice/ (a secure, standard origin: getUserMedia and AudioWorklet modules work)
  const rendererDir = normalize(join(HERE, '..', 'renderer'));
  protocol.handle(SCHEME, (req) => {
    const u = new URL(req.url);
    if (u.host !== HOST) return new Response('not found', { status: 404 });
    const rel = decodeURIComponent(u.pathname).replace(/^\/+/, '') || 'settings.html';
    const p = normalize(join(rendererDir, rel));
    if (!p.startsWith(rendererDir + sep)) return new Response('forbidden', { status: 403 });
    return net.fetch(pathToFileURL(p).toString());
  });

  const ses = session.defaultSession;
  ses.setPermissionRequestHandler((_wc, permission, cb, details) => {
    const ok = (permission === 'media' || permission === 'clipboard-sanitized-write') && isOwnUrl(details.requestingUrl);
    if (!ok) log.warn(`permission denied: ${permission} for ${details.requestingUrl}`);
    cb(ok);
  });
  ses.setPermissionCheckHandler((_wc, permission, origin) => (permission === 'media' || permission === 'clipboard-sanitized-write') && isOwnUrl(origin));

  reminders = new ReminderService({
    path: join(userData, 'reminders.json'),
    fire: (r, missed) => {
      const ctx = toolContext();
      ctx.notify(missed ? 'ALICE · 错过的提醒' : 'ALICE · 提醒', r.text);
      windows.broadcast('reminder.fired', { text: r.text, missed });
      sessionLog.write('reminder.fired', { id: r.id, missed });
    },
  });
  const rr = reminders.restore();
  if (rr.restored || rr.missed) log.info(`reminders: restored ${rr.restored}, missed ${rr.missed}`);

  devlog = new DevlogUploader({
    http: serverHttp,
    endpoint: () => {
      const c = config.get();
      if (c.mode !== 'server' || c.server.live || !c.server.url) return null;
      try {
        return normalizeServerUrl(c.server.url);
      } catch {
        return null;
      }
    },
    cookie: () => server?.currentCookie ?? cookieFromSecret(secrets.get(SECRET_KEYS.serverCookie)),
    enabled: () => config.get().logging.uploadToServer,
    appVersion: app.getVersion(),
    clientSession: newClientSession(),
    local: (ev: DevlogEvent) => {
      const { ts, kind, ...rest } = ev;
      sessionLog.write(kind, { ...rest, ts_ms: ts });
    },
    warn: (m) => log.warn(m),
  });
  devlog.start();
  devlog.push({ kind: 'app.start', version: app.getVersion(), platform: process.platform, os: os.release(), arch: process.arch, electron: process.versions.electron, mode: config.get().mode, client_session: devlog.status().clientSession });
  server = new ServerEngine({
    config: () => config.get(),
    secrets,
    client: serverClient,
    injector: webInjector(),
    log: (ev, d) => {
      sessionLog.write(ev, d ?? {});
      // login / engine start: the developer log keeps them too (no secrets: the cookie names only)
      if (ev.startsWith('login.') || ev.startsWith('engine.')) devlog?.push({ kind: `main.${ev}`, ...(d ?? {}) });
    },
  });
  const catalogPath = [join(appPath, 'resources', 'model-catalog.json'), join(process.resourcesPath ?? '', 'model-catalog.json')].find((p) => existsSync(p));
  models = new ModelManager({
    catalog: catalogPath ? loadCatalog(catalogPath) : { schema: 1, version: 'missing', generated: '', licenses: {}, models: [] },
    dir: modelsDir,
    config: () => config.get(),
    hfToken: () => secrets.get(SECRET_KEYS.hfToken),
    downloader,
    freeBytes: defaultFreeBytes,
  });
  if (!catalogPath) errors.record({ source: 'main', code: 'catalog_missing', message: 'resources/model-catalog.json not found' });

  executor = new ToolExecutor({
    platform: process.platform,
    impls: TOOL_IMPLS,
    ctx: toolContext,
    getPolicy: (n) => config.get().tools.policies[n] ?? TOOL_SPECS.find((t) => t.name === n)?.defaultPolicy ?? 'ask',
    setPolicy: (n, p) => config.update({ tools: { policies: { [n]: p } } }),
    confirm,
    log: new JsonlWriter(join(logsDir, 'tools.jsonl')),
    onError: (id, tool, err) => errors.record({ source: 'tool', code: tool, message: err, context: { call_id: id } }),
  });
  function makeAgentHost(cfg: AppConfig) {
    const scope = createHash('sha256').update(JSON.stringify([cfg.server.live ? 'alice:local-live' : originForConfig(cfg.server.url), cfg.userId, cfg.agents.backends])).digest('hex');
    const host: DesktopAgentHost = new DesktopAgentHost({
      deviceId: () => cfg.userId,
      getConfig: () => cfg.agents,
      sessionsFilePath: join(userData, 'agent-sessions-' + scope + '.json'),
      confirm,
      onEvent: (ev) => {
        if (agentHost === host && windows?.pet && !windows.pet.isDestroyed()) {
          windows.pet.webContents.send('alice:event', 'agents.event', ev);
        }
      },
    });
    return host;
  }
  agentHost = makeAgentHost(config.get());
  tester = new SelfTester({
    ctx: toolContext,
    notificationSupported: () => Notification.isSupported(),
    serverFeatures: () => lastFeatures ?? config.get().server.last?.features ?? null,
    canWrite: () => {
      try {
        writeFileSync(join(userData, '.write-test'), 'ok');
        return true;
      } catch {
        return false;
      }
    },
  });

  windows = new Windows({
    preload: join(HERE, '..', 'preload', 'index.cjs'),
    // ALICE_TEST_HOOKS: integration tests read the pet's engine state (window.__alicePet); never set in normal use
    url: (page, q) => pageUrl(page, page === 'pet' && process.env.ALICE_TEST_HOOKS ? { ...(q ?? {}), test: '1' } : q),
    icon: assetPath('brand/app-256.png') ?? undefined,
    config: () => config.get(),
    savePet: savePetBounds,
    hookWebContents,
    platform: process.platform,
  });
  confirm.onChange((reqs) => {
    windows.showConfirm(reqs.length);
    windows.confirm?.webContents.send('alice:event', 'confirm.requests', reqs);
  });

  tray = new AppTray({
    iconPath: (n) => assetPath(`brand/${n}`),
    petVisible: () => !!windows.pet && !windows.pet.isDestroyed() && windows.pet.isVisible(),
    muted: () => config.get().general.muted,
    togglePet: () => setPetVisible(!(windows.pet && !windows.pet.isDestroyed() && windows.pet.isVisible())),
    toggleMute,
    interrupt: () => sendPetCommand({ type: 'interrupt' }),
    pickBrain: (id) => {
      config.update({ conversation: { brain: id } });
      sendPetCommand({ type: 'brain', id });
    },
    pickPersona: (id) => {
      config.update({ conversation: { personaId: id } });
      sendPetCommand({ type: 'persona', id });
    },
    openSettings: () => windows.openSettings(),
    openLogs: () => void shell.openPath(logsDir),
    quit: () => {
      quitting = true;
      app.quit();
    },
    isServerMode: () => config.get().mode === 'server' && config.get().setupComplete && !!config.get().general.language,
    shortcut: key => {
      const entry = shortcuts?.status()[key];
      return entry?.ok ? entry.accelerator : undefined;
    },
    language: () => config.get().general.language,
  });
  // ALICE_NO_TRAY: headless test runs (GTK menus abort without a display); never set in normal use
  if (process.env.ALICE_NO_TRAY) log.info('tray disabled by ALICE_NO_TRAY');
  else if (!tray.create()) log.warn('tray unavailable on this desktop');

  shortcuts = new Shortcuts(globalShortcut, {
    togglePet: () => setPetVisible(!(windows.pet && !windows.pet.isDestroyed() && windows.pet.isVisible())),
    toggleMute,
    interrupt: () => sendPetCommand({ type: 'interrupt' }),
  });
  const sc = applyShortcuts();
  for (const [k, v] of Object.entries(sc)) if (!v.ok) log.warn(`shortcut ${k} (${v.accelerator}) not registered: ${v.error}`);

  const automaticDownloads = new AutoModelDownloads(models, downloader, (code, message) =>
    errors.record({ source: 'download', code, message }));
  if (!feedback.errors.length) automaticDownloads.update(config.get());
  let previousConfig = config.get();
  let needsInitialApply = feedback.errors.length > 0;
  let refreshLogin = false;
  config.onChange((cfg) => {
    const prior = previousConfig;
    if (needsInitialApply && feedback.errors.length && prior.general.language !== cfg.general.language) {
      // Let users read the outstanding configuration errors before starting any sessions.
      previousConfig = cfg;
      windows.broadcast('config.changed', cfg);
      tray.rebuild();
      return;
    }
    if (cfg.mode !== prior.mode || JSON.stringify(prior.api.llm) !== JSON.stringify(cfg.api.llm)) {
      for (const task of running.values()) task.controller.abort();
    }
    previousConfig = cfg;
    automaticDownloads.update(cfg);
    const differentServer = !!prior.server.live !== !!cfg.server.live || originForConfig(prior.server.url) !== originForConfig(cfg.server.url);
    if (prior.server.live && (!cfg.server.live || !cfg.setupComplete || cfg.mode !== 'server')) live.stop();
    if (differentServer || cfg.userId !== prior.userId || cfg.mode !== prior.mode ||
        cfg.setupComplete !== prior.setupComplete || JSON.stringify(cfg.agents) !== JSON.stringify(prior.agents)) {
      const oldHost = agentHost;
      agentHost = makeAgentHost(cfg);
      void oldHost.stopAll();
    }
    const resetServerChoice = (['brain', 'personaId', 'replyLanguage', 'inputLanguage'] as const)
      .some(key => prior.conversation[key] && !cfg.conversation[key]);
    const initialApply = needsInitialApply;
    needsInitialApply = false;
    const newSession = initialApply || resetServerChoice || differentServer || refreshLogin || cfg.userId !== prior.userId || cfg.mode !== prior.mode ||
      cfg.audio.echoCancellation !== prior.audio.echoCancellation || cfg.audio.noiseSuppression !== prior.audio.noiseSuppression ||
      cfg.audio.autoGainControl !== prior.audio.autoGainControl;
    refreshLogin = false;
    if (differentServer || cfg.mode !== prior.mode) {
      server.invalidateLogin();
      dropForeignCookie(config, secrets);
      devlog?.reset(true);
      lastFeatures = null;
    }
    if (JSON.stringify(prior.shortcuts) !== JSON.stringify(cfg.shortcuts)) applyShortcuts();
    if (newSession || cfg.setupComplete !== prior.setupComplete || cfg.pet.visible !== prior.pet.visible || !!cfg.general.language !== !!prior.general.language) {
      const voice = cfg.mode === 'server' && cfg.setupComplete && !!cfg.general.language && (!cfg.server.live || !!live.session);
      if (!voice && !windows.settings) windows.openSettings(undefined, !cfg.setupComplete);
      if (windows.pet && (!voice || newSession)) {
        confirm.cancelTools();
        windows.pet.destroy();
      }
      if (voice && cfg.pet.visible) windows.openPet();
      else windows.pet?.hide();
    }
    windows.broadcast('config.changed', cfg);
    windows.applyAlwaysOnTop();
    windows.applyClickThrough();
    windows.applyPetSize();
    if (process.platform !== 'linux') {
      try {
        if (app.getLoginItemSettings().openAtLogin !== cfg.general.launchAtLogin) app.setLoginItemSettings({ openAtLogin: cfg.general.launchAtLogin });
      } catch (e) {
        errors.fromError('main', e, 'login_item');
      }
    }
    tray.rebuild();
  });

  app.on('child-process-gone', (_e, det) => {
    if (det.reason === 'clean-exit') return;
    errors.record({ level: det.type === 'GPU' ? 'warn' : 'error', source: 'main', code: `child_gone_${det.type}_${det.reason}`, message: `${det.type} process ${det.reason} (${det.exitCode})`, context: { name: det.name } });
  });

  if (canUpdate) {
    try {
      updates = new WindowsUpdates({
        root: updateRoot, version: app.getVersion(), feed: process.env.ALICE_UPDATE_URL,
        changed: (state, show) => {
          if (quitting) return;
          if (show) windows.openSettings();
          windows.settings?.webContents.send('alice:event', 'updates.changed', state);
        },
        restart: execPath => { app.relaunch({ execPath, args: ['--settings'] }); app.quit(); },
      });
    } catch { log.warn('Client updates disabled: check update directory or URL'); }
  }
  registerIpc();

  const emptyImport: SecretImportResult = { errors: [], warnings: [], notes: [], imported: [], cleared: [], stripped: false, cookieDropped: null };
  const baseStatus = { run: 'reload' as const, appVersion: app.getVersion(), configPath, secrets };
  stopWatching = config.watch((candidate) => {
    const raw = candidate.getRaw();
    registerConfigSecrets(raw);
    const plan = raw && Object.hasOwn(raw, 'secrets') ? planSecretImport(raw.secrets) : null;
    const status = buildConfigStatus({
      ...baseStatus, cfg: candidate.get(), raw, info: candidate.info, imported: emptyImport, extraErrors: plan?.errors,
    });
    if (!candidate.info.parseError && !raw) {
      status.errors.push({ path: '(文件)', code: 'not_object', message: '请保存包含 JSON 对象的 config.json。' });
    }
    if (!status.errors.length) return true;
    status.ok = false;
    status.summary = '文件有错误，本次修改未应用。按 errors 的路径修正后保存。';
    status.effective = null;
    reportConfig(status, 'rejected');
    return false;
  }, (previous) => {
    if (originForConfig(previous.server.url) !== originForConfig(config.get().server.url)) {
      // Agent replacement may include the new origin's credential. Drop the old one before import.
      secrets.set(SECRET_KEYS.serverPassword, null);
      server.forgetCookie();
    }
    const oldPassword = secrets.get(SECRET_KEYS.serverPassword);
    const prep = prepareConfig();
    refreshLogin = oldPassword !== secrets.get(SECRET_KEYS.serverPassword);
    if (refreshLogin) server.forgetCookie();
    const status = buildConfigStatus({
      ...baseStatus, cfg: config.get(), raw: config.getRaw(), info: config.info, imported: prep.imported,
      extraWarnings: prep.flagWarnings, extraNotes: prep.notes,
    });
    reportConfig(status, 'applied');
  }, (error) => errors.fromError('main', error, 'config_reload'));

  const cfg = config.get();
  if (feedback.errors.length) windows.openSettings('config');
  else if (!cfg.general.language || !cfg.setupComplete) windows.openSettings(undefined, !cfg.setupComplete);
  else if (cfg.mode === 'server' && !cfg.server.live) {
    if (cfg.pet.visible) windows.openPet();
    if (process.argv.includes('--settings')) windows.openSettings();
  } else windows.openSettings();
  updates?.start();
  sessionLog.write('app.start', { version: app.getVersion(), mode: cfg.mode, setup: cfg.setupComplete });
});

app.on('window-all-closed', () => {
  if (CHECK_CONFIG) return;
  // tray app: keep running while the character lives in the tray; quit when there is nothing to come back to
  const cfg = config.get();
  if (!cfg.general.language || !cfg.setupComplete || cfg.mode !== 'server' || (cfg.server.live && !live.session) || quitting) app.quit();
});

let devlogQuitFlushed = false;
app.on('before-quit', (e) => {
  updates?.stop();
  clearTimeout(retryShortcuts);
  live.stop();
  closeGpu();
  quitting = true;
  stopWatching?.();
  if (devlog && !devlogQuitFlushed && !CHECK_CONFIG) {
    // the developer log's last events go to the server first (at most 3 s), then the quit goes on
    devlogQuitFlushed = true;
    devlog.push({ kind: 'app.quit' });
    if (devlog.status().queued) {
      e.preventDefault();
      void devlog
        .flushAll(3000, 'quit')
        .catch(() => undefined)
        .finally(() => app.quit());
      return;
    }
  }
  globalShortcut.unregisterAll();
  reminders?.dispose();
  void agentHost?.stopAll();
  sessionLog.write('app.quit', {});
});
