// logs/config-status.json: what the app made of config.json on this start (or on `--check-config`). Written for an
// AI agent that configures the app by editing JSON: errors and warnings each carry a JSON path and a Chinese message,
// the effective settings, which secrets are stored (never their values) and, for --check-config, the result of the
// same connection test the wizard runs (without opening a voice session).
import { mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { ServerTestReport } from '@shared/api';
import { IMPORTABLE_SECRETS, SECRET_KEYS, type AppConfig } from '@shared/config';
import { checkConfigFile, joinPath, type ConfigIssue } from '@shared/config-check';
import { maskKnownSecrets, redactString } from '@shared/redact';
import type { ConfigLoadInfo } from './config-store';
import type { SecretImportResult, SecretStoreLike } from './config-import';
import { normalizeServerUrl, type ServerClient } from './server-client';
import { isValidAccelerator } from './shortcuts';

export const STATUS_FILE = 'config-status.json';

export type StatusRun = 'check-config' | 'launch' | 'reload';

export interface ConnectionStatus {
  tested: boolean;
  /** why it was not tested */
  reason?: string;
  ok?: boolean;
  url?: string;
  steps?: { id: string; state: string; ms?: number; code?: string; detail?: string }[];
  /** the server announces computer control (client_tools) */
  clientTools?: boolean;
  /** /api/info answered 404: a server from before client tools (conversation works, computer control does not) */
  olderServer?: boolean;
  protocol?: string | null;
  features?: string[];
  /** the server takes the developer log (POST /api/devlog; features has "devlog") */
  devlog?: boolean;
  brains?: string[];
  brainDefault?: string | null;
  personas?: string[];
  personaDefault?: string | null;
}

export interface ConfigStatus {
  schema: 1;
  run: StatusRun | 'already-running';
  time: string;
  appVersion: string;
  configPath: string;
  ok: boolean;
  /** --check-config only: the process exit code (0 = no errors, 1 = errors, 2 = the app is already running) */
  exitCode?: 0 | 1 | 2;
  summary: string;
  errors: ConfigIssue[];
  warnings: ConfigIssue[];
  /** informational (migrations, rewrites) */
  notes: string[];
  file: { exists: boolean; encoding: string | null; version: number; movedTo: string | null } | null;
  effective: Record<string, unknown> | null;
  /** "已设" / "没设" per importable secret; values are never written anywhere */
  secrets: Record<string, '已设' | '没设'> | null;
  secretsImported: string[];
  secretsCleared: string[];
  /** os = Windows DPAPI / macOS Keychain / Linux keyring; basic = obfuscation only; unavailable = this run only */
  secretsStorage: 'os' | 'basic' | 'unavailable' | null;
  connection: ConnectionStatus | null;
}

const STARTUP: Record<string, string> = { pet: '桌宠', wizard: '初始化向导', settings: '设置窗口' };

function startupView(cfg: AppConfig): string {
  if (!cfg.general.language) return '语言选择';
  if (!cfg.setupComplete) return STARTUP.wizard;
  if (cfg.mode === 'server') return cfg.pet.visible ? STARTUP.pet : `${STARTUP.pet}（隐藏在托盘里）`;
  return STARTUP.settings;
}

/** Checks that need more than the schema: the server address, the mode, the shortcuts. */
export function semanticChecks(cfg: AppConfig, info: ConfigLoadInfo, raw: Record<string, unknown> | null, run: StatusRun): { errors: ConfigIssue[]; warnings: ConfigIssue[] } {
  const errors: ConfigIssue[] = [];
  const warnings: ConfigIssue[] = [];
  if (!info.exists) {
    (run === 'check-config' ? errors : warnings).push({
      path: '(文件)',
      code: 'missing',
      message: run === 'check-config' ? '找不到 config.json：先写好它再运行 --check-config' : '没有 config.json（第一次启动）：用默认设置，会进初始化向导',
    });
    return { errors, warnings };
  }
  if (info.parseError) {
    const p = info.parseError;
    errors.push({
      path: '(文件)',
      code: 'invalid_json',
      message: `config.json 不是合法的 JSON：第 ${p.line} 行第 ${p.column} 列附近，${p.hint}。${
        info.movedTo ? `文件已改名为 ${info.movedTo}（里面可能有密码，改好后把它删掉），程序这次用了默认设置。` : '文件没有动，改好再运行。'
      }`,
    });
    return { errors, warnings };
  }
  if (!raw) return { errors, warnings };

  if (!cfg.setupComplete) warnings.push({ path: 'setupComplete', code: 'wizard', message: '不是 true：正常启动会进入初始化向导。配好后写 "setupComplete": true' });
  if (cfg.setupComplete && cfg.mode === null) errors.push({ path: 'mode', code: 'no_mode', message: 'setupComplete 是 true，但没有选使用方式：写 "mode": "server"' });
  if (cfg.mode === 'api' && !cfg.api.llm.hasKey) warnings.push({ path: 'api.llm', code: 'no_key', message: '在连接设置中填入并测试对话大脑。' });
  if (!cfg.server.live && (cfg.mode === 'server' || cfg.server.url)) {
    const url = cfg.server.url.trim();
    if (!url) {
      if (cfg.mode === 'server') (cfg.setupComplete ? errors : warnings).push({ path: 'server.url', code: 'no_url', message: '是空的：写服务器地址，例如 "https://alice.example.com"' });
    } else if (/^<.*>$/.test(url) || url.includes('向用户要')) {
      errors.push({ path: 'server.url', code: 'placeholder', message: '还是占位符：向用户要服务器地址（例如 "https://alice.example.com"）再写进来' });
    } else {
      try {
        const ep = normalizeServerUrl(url);
        if (!/^https?:\/\//i.test(url)) {
          warnings.push({ path: 'server.url', code: 'no_scheme', message: `没写 http:// 或 https://，按 ${ep.origin} 连接` });
        } else {
          const u = new URL(url.replace(/^ws/i, 'http'));
          if ((u.pathname && u.pathname !== '/') || u.search || u.hash) warnings.push({ path: 'server.url', code: 'path_ignored', message: `只用到 协议 + 主机 + 端口，路径和参数会被忽略：按 ${ep.origin} 连接` });
        }
      } catch (e) {
        const creds = e instanceof Error && e.message === 'credentials in url';
        errors.push({ path: 'server.url', code: creds ? 'credentials_in_url' : 'bad_url', message: creds ? '地址里不能带用户名和密码（密码写在 secrets["server.password"]）' : '不是有效的地址，例如 "https://alice.example.com" 或 "http://127.0.0.1:18880"' });
      }
    }
  }
  const seen = new Map<string, string>();
  for (const [name, acc] of Object.entries(cfg.shortcuts)) {
    const path = `shortcuts.${name}`;
    if (!isValidAccelerator(acc)) {
      warnings.push({ path, code: 'bad_shortcut', message: `${JSON.stringify(acc)} 不是有效的快捷键（要有 Ctrl / Alt / Super 之类的修饰键加一个键，例如 "Alt+Shift+X"），这个快捷键不会生效` });
      continue;
    }
    const key = acc.toLowerCase().replace(/\s/g, '');
    if (seen.has(key)) warnings.push({ path, code: 'duplicate_shortcut', message: `和 shortcuts.${seen.get(key)} 一样，后一个不会生效` });
    else seen.set(key, name);
  }
  return { errors, warnings };
}

/** The wizard's connection test without the voice session; failures become errors with the path to fix. */
export async function connectionCheck(
  client: ServerClient,
  cfg: AppConfig,
  secrets: SecretStoreLike,
): Promise<{ connection: ConnectionStatus; errors: ConfigIssue[]; warnings: ConfigIssue[] }> {
  const errors: ConfigIssue[] = [];
  const warnings: ConfigIssue[] = [];
  if (cfg.mode !== 'server') return { connection: { tested: false, reason: `mode 是 ${JSON.stringify(cfg.mode)}，不是 "server"，没有测试连接` }, errors, warnings };
  if (cfg.server.live) return { connection: { tested: false, reason: 'ALICE Live 使用本机临时端口，启动后在工作台查看连接状态' }, errors, warnings };
  if (!cfg.server.url.trim()) return { connection: { tested: false, reason: '没有服务器地址，没有测试连接' }, errors, warnings };
  try {
    normalizeServerUrl(cfg.server.url);
  } catch {
    return { connection: { tested: false, reason: '服务器地址无效，没有测试连接' }, errors, warnings };
  }
  const password = secrets.get(SECRET_KEYS.serverPassword);
  let report: ServerTestReport;
  try {
    report = (await client.test(cfg.server.url, password, () => undefined, { ws: false })).report;
  } catch (e) {
    errors.push({ path: 'server.url', code: 'test_failed', message: `测试连接出错：${redactString(e instanceof Error ? e.message : String(e))}` });
    return { connection: { tested: true, ok: false }, errors, warnings };
  }
  const connection: ConnectionStatus = {
    tested: true,
    ok: report.ok,
    url: report.url,
    steps: report.steps.map((s) => ({ id: s.id, state: s.state, ms: s.ms, code: s.code, detail: s.detail ? redactString(s.detail) : undefined })),
    clientTools: report.clientTools,
    olderServer: report.olderServer,
    protocol: report.protocol,
    features: report.features,
    devlog: report.features.includes('devlog'),
    brains: report.brains.map((b) => b.id),
    brainDefault: report.brainDefault,
    personas: report.personas.map((p) => p.id),
    personaDefault: report.personaDefault,
  };
  const failed = report.steps.find((s) => s.state === 'fail');
  if (failed) {
    const detail = redactString(failed.detail ?? '');
    if (failed.id === 'health') errors.push({ path: 'server.url', code: `connect_${failed.code ?? 'failed'}`, message: `连不上服务器：${detail}。检查地址、网络、代理，或者服务器有没有开` });
    else if (failed.id === 'login') {
      const p = joinPath('secrets', SECRET_KEYS.serverPassword);
      if (failed.code === 'bad_password') errors.push({ path: p, code: 'bad_password', message: '密码不对，服务器拒绝了登录：向用户确认密码，写进 secrets["server.password"] 再运行' });
      else if (failed.code === 'password_required') errors.push({ path: p, code: 'password_required', message: '这台服务器要密码，但还没有保存密码：把密码写进 secrets["server.password"] 再运行' });
      else errors.push({ path: 'server.url', code: `login_${failed.code ?? 'failed'}`, message: `登录失败：${detail}` });
    } else errors.push({ path: 'server.url', code: `info_${failed.code ?? 'failed'}`, message: `读取服务器信息失败：${detail}` });
    return { connection, errors, warnings };
  }
  if (report.olderServer) {
    warnings.push({ path: 'server.url', code: 'older_server', message: '服务器是旧版（/api/info 返回 404）：能对话，但没有电脑操作，tools 里的设置不会生效' });
  } else if (!report.clientTools) {
    warnings.push({ path: 'server.url', code: 'no_client_tools', message: '服务器没有打开电脑操作（client_tools）：能对话，但 tools 里的设置不会生效' });
  }
  if (cfg.logging.uploadToServer && !connection.devlog) {
    warnings.push({ path: 'logging.uploadToServer', code: 'no_devlog', message: '服务器不收客户端日志（features 里没有 devlog）：详细日志只记在本机 session 日志里；要发到服务器，得用带 /api/devlog 的服务端' });
  }
  const { personaId, brain } = cfg.conversation;
  if (personaId && connection.personas!.length && !connection.personas!.includes(personaId)) {
    warnings.push({ path: 'conversation.personaId', code: 'unknown_persona', message: `服务器上没有人格 ${JSON.stringify(personaId)}（有：${connection.personas!.join('、')}）；会用服务器默认` });
  }
  if (brain && connection.brains!.length && !connection.brains!.includes(brain)) {
    warnings.push({ path: 'conversation.brain', code: 'unknown_brain', message: `服务器上没有大脑 ${JSON.stringify(brain)}（有：${connection.brains!.join('、')}）；会用服务器默认` });
  }
  return { connection, errors, warnings };
}

export interface BuildStatusInput {
  run: StatusRun;
  appVersion: string;
  configPath: string;
  cfg: AppConfig;
  raw: Record<string, unknown> | null;
  info: ConfigLoadInfo;
  secrets: SecretStoreLike;
  imported: SecretImportResult;
  extraErrors?: ConfigIssue[];
  extraWarnings?: ConfigIssue[];
  extraNotes?: string[];
  connection?: ConnectionStatus | null;
}

export function buildConfigStatus(i: BuildStatusInput): ConfigStatus {
  const file = i.info.exists && !i.info.parseError && i.raw ? checkConfigFile(i.raw, i.cfg) : { errors: [], warnings: [] };
  const sem = semanticChecks(i.cfg, i.info, i.raw, i.run);
  const errors = [...sem.errors, ...file.errors, ...i.imported.errors, ...(i.extraErrors ?? [])];
  const warnings = [...sem.warnings, ...file.warnings, ...i.imported.warnings, ...(i.extraWarnings ?? [])];
  // Existing startup migrations keep their coercion warnings. Agent validation and live replacement
  // must agree on whether exactly the submitted configuration can take effect.
  if (i.run === 'reload' || i.run === 'check-config') {
    const invalid = new Set(['type', 'enum', 'range', 'too_long', 'too_short', 'pattern', 'too_many', 'unknown_field', 'changed', 'newer_version', 'bad_shortcut', 'duplicate_shortcut']);
    for (let n = warnings.length - 1; n >= 0; n--) {
      if (invalid.has(warnings[n].code)) errors.push(...warnings.splice(n, 1));
    }
  }
  const notes = [...i.info.notes, ...i.imported.notes, ...(i.extraNotes ?? [])];
  if (i.info.userIdAdded) notes.push('userId was missing: generated one and wrote it back to config.json');
  const origin = originOf(i.cfg.server.url);
  const ok = errors.length === 0;
  const status: ConfigStatus = {
    schema: 1,
    run: i.run,
    time: new Date().toISOString(),
    appVersion: i.appVersion,
    configPath: i.configPath,
    ok,
    summary: '',
    errors,
    warnings,
    notes,
    file: { exists: i.info.exists, encoding: i.info.encoding, version: i.info.from, movedTo: i.info.movedTo },
    effective: {
      audio: i.cfg.audio,
      modelSelection: i.cfg.models.selected,
      mode: i.cfg.mode,
      serverUrl: origin ?? (i.cfg.server.url ? '（地址无效）' : ''),
      serverOrigin: origin,
      setupComplete: i.cfg.setupComplete,
      replyLanguage: i.cfg.conversation.replyLanguage,
      inputLanguage: i.cfg.conversation.inputLanguage,
      personaId: i.cfg.conversation.personaId,
      brain: i.cfg.conversation.brain,
      translate: i.cfg.conversation.translate,
      toolPolicies: i.cfg.tools.policies,
      pet: { width: i.cfg.pet.width, height: i.cfg.pet.height, alwaysOnTop: i.cfg.pet.alwaysOnTop, clickThrough: i.cfg.pet.clickThrough, visible: i.cfg.pet.visible },
      shortcuts: i.cfg.shortcuts,
      logging: { uploadToServer: i.cfg.logging.uploadToServer, logTranscript: i.cfg.logging.logTranscript || i.cfg.logging.uploadToServer },
      startup: startupView(i.cfg),
    },
    secrets: Object.fromEntries(IMPORTABLE_SECRETS.map((s) => [s.key, i.secrets.has(s.key) ? '已设' : '没设'])) as Record<string, '已设' | '没设'>,
    secretsImported: i.imported.imported,
    secretsCleared: i.imported.cleared,
    secretsStorage: i.secrets.kind,
    connection: i.connection ?? null,
  };
  status.summary = summarize(status);
  return status;
}

function originOf(url: string): string | null {
  try {
    return url ? normalizeServerUrl(url).origin : null;
  } catch {
    return null;
  }
}

function summarize(s: ConfigStatus): string {
  const w = s.warnings.length ? `，${s.warnings.length} 条 warning（看 warnings）` : '';
  if (s.run === 'already-running') return 'ALICE 正在运行：先退出它（托盘图标右键「退出」，或结束 ALICE.exe 进程），再运行 --check-config';
  if (!s.ok) return `有 ${s.errors.length} 个错误：按 errors 里每一项的 path 和 message 改 config.json，再运行 --check-config${w}`;
  if (s.connection?.tested && s.connection.ok) return `可以用：配置没有错误，服务器连接正常${s.connection.olderServer ? '（旧版服务器，没有电脑操作）' : ''}${w}`;
  return `配置没有错误${w}`;
}

/** Status for a --check-config run that could not take the single-instance lock. */
export function alreadyRunningStatus(appVersion: string, configPath: string): ConfigStatus {
  const s: ConfigStatus = {
    schema: 1,
    run: 'already-running',
    time: new Date().toISOString(),
    appVersion,
    configPath,
    ok: false,
    exitCode: 2,
    summary: '',
    errors: [{ path: '(程序)', code: 'already_running', message: '先退出正在运行的 ALICE（托盘图标右键「退出」，或在任务管理器里结束 ALICE.exe），再运行 --check-config。这次什么都没有检查、没有改。' }],
    warnings: [],
    notes: [],
    file: null,
    effective: null,
    secrets: null,
    secretsImported: [],
    secretsCleared: [],
    secretsStorage: null,
    connection: null,
  };
  s.summary = summarize(s);
  return s;
}

/** Status for a --check-config run that failed inside the app (or hung): exit 1, details in errors.jsonl. */
export function internalErrorStatus(appVersion: string, configPath: string, message: string): ConfigStatus {
  const s = alreadyRunningStatus(appVersion, configPath);
  s.run = 'check-config';
  s.exitCode = 1;
  s.errors = [{ path: '(程序)', code: 'internal', message: `检查时程序出错：${redactString(message)}（详情在 logs/errors.jsonl）` }];
  s.summary = '检查时程序出错：看 logs/errors.jsonl，或请用户导出诊断包';
  return s;
}

/** Atomic write; every registered secret value is masked once more on the way out. */
export function writeConfigStatus(logsDir: string, status: ConfigStatus): string {
  mkdirSync(logsDir, { recursive: true });
  const path = join(logsDir, STATUS_FILE);
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, maskKnownSecrets(JSON.stringify(status, null, 2)), 'utf8');
  renameSync(tmp, path);
  return path;
}
