// Hardened TypeScript ACP v1 JSON-RPC 2.0 stdio client for the Electron main process.
// Adapted from Qwen-Live-Harness (Apache-2.0, packages/qwen-live-harness/src/adaptor/acp-adaptor.ts)
// with security hardening:
//   - Strict allowlist child env (never copies arbitrary process.env secrets)
//   - Zero automatic API-key authenticate() calls (subscription-only policy)
//   - Mandatory asking-mode re-selection on both session/new and session/resume (fail-closed)
//   - Single-use permission mapping (allow_once / reject_once only; NEVER allow_always)
//   - Full-text post-assembly secret redaction + conclusion clamping

import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { isAbsolute, win32, relative } from 'node:path';
import { createInterface } from 'node:readline';
import { buildSafeChildEnv } from './env-allowlist';
import { type ConfirmDesktop, NativeSessions } from './native-agent';
import { clampConclusion, oneLine, redactSecrets, sanitizeCommandForDisplay } from './redact';

export const ACP_PROTOCOL_VERSION = 1;
// Aligned strictly with Python backend ASKING_MODES: Claude / AGY "default"; Codex "read-only".
const ASKING_MODES = ['default', 'read-only'] as const;
const MAX_QUEUED = 8;
const MAX_BUFFER_CHARS = 2 * 1024 * 1024;
const MAX_STDERR_LINES = 40;
const AUTH_HINT_RE = /\b(401|unauthorized|unauthenticated|login|re-?login|authenticate|token expired)\b/i;

export interface AcpPermissionOption {
  option_id: string;
  label: string;
  kind: 'allow_once' | 'allow_always' | 'reject_once' | 'reject_always' | 'other';
}

export interface AcpEvent {
  event_type:
    | 'turn_started'
    | 'activity'
    | 'progress'
    | 'permission_request'
    | 'permission_resolved'
    | 'turn_complete'
    | 'turn_error'
    | 'session_closed';
  backend: string;
  session_id?: string;
  job_ref?: string;
  payload?: Record<string, unknown>;
}

export interface AcpAdaptorOptions {
  native?: 'claude' | 'codex';
  confirmDesktop?: ConfirmDesktop;
  name: string;
  argv: string[];
  sourceEnv?: NodeJS.ProcessEnv;
  sessionMode?: string;
  strictAskingMode?: boolean;
  requireSubscription?: boolean;
  bootId?: string;
  requestTimeoutMs?: number;
  turnTimeoutMs?: number;
  permissionTimeoutMs?: number;
}

interface PendingRpc {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

interface PendingPerm {
  requestId: string;
  rpcId: number | string;
  sessionId: string;
  jobRef: string | null;
  options: AcpPermissionOption[];
  timer: ReturnType<typeof setTimeout>;
}

interface QueuedTurn {
  jobRef: string;
  text: string;
}

interface SessionState {
  id: string;
  cwd: string;
  state: 'resuming' | 'idle' | 'busy' | 'closed';
  replaying: boolean;
  activeJob: string | null;
  cancelRequested: boolean;
  buffer: string;
  finalSegment: string;
  queue: QueuedTurn[];
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

function classifyOptionKind(rawKind: unknown): AcpPermissionOption['kind'] {
  if (rawKind === 'allow_once' || rawKind === 'allow_always' || rawKind === 'reject_once' || rawKind === 'reject_always') {
    return rawKind;
  }
  return 'other';
}

export function killProcessTree(
  child: Pick<ChildProcessWithoutNullStreams, 'pid' | 'kill'>,
  signal: NodeJS.Signals,
  platform: NodeJS.Platform = process.platform,
  spawnFn: typeof spawn = spawn,
): void {
  const pid = child.pid;
  if (!pid) {
    try {
      child.kill(signal);
    } catch {
      // ignore
    }
    return;
  }
  if (platform === 'win32') {
    // On Windows, Node's child.kill('SIGTERM') calls TerminateProcess on the direct child only,
    // which exits immediately and orphans grandchildren. Run taskkill /T /F first for full tree termination.
    try {
      const killer = spawnFn(win32.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'taskkill.exe'), ['/PID', String(pid), '/T', '/F'], {
        windowsHide: true,
        stdio: 'ignore',
      });
      const fallback = () => {
        try {
          child.kill(signal);
        } catch {
          // ignore
        }
      };
      killer.on?.('error', fallback);
      killer.on?.('exit', code => { if (code) fallback(); });
      killer.unref?.();
      return;
    } catch {
      try {
        child.kill(signal);
      } catch {
        // ignore
      }
      return;
    }
  }
  try {
    // Child was spawned with detached: true -> negative pid kills entire process group (subshells / workers).
    process.kill(-pid, signal);
  } catch {
    try {
      child.kill(signal);
    } catch {
      // ignore
    }
  }
}

class RpcTimeoutError extends Error {
  constructor(backend: string, method: string, timeoutMs: number) {
    super(`ACP ${backend} RPC ${method} timed out after ${timeoutMs}ms`);
    this.name = 'RpcTimeoutError';
  }
}

export class AcpAdaptor extends EventEmitter {
  readonly name: string;
  private readonly argv: string[];
  private readonly sourceEnv: NodeJS.ProcessEnv;
  private readonly sessionMode: string | undefined;
  private readonly strictAskingMode: boolean;
  private readonly requireSubscription: boolean;
  private readonly bootPrefix: string;
  private readonly instanceTag = randomBytes(2).toString('hex');
  private readonly requestTimeoutMs: number;
  private readonly turnTimeoutMs: number;
  private readonly permissionTimeoutMs: number;

  private proc: ChildProcessWithoutNullStreams | null = null;
  private starting: Promise<void> | null = null;
  private nextRpcId = 1;
  private jobSeq = 0;
  private permSeq = 0;
  private pendingRpc = new Map<number, PendingRpc>();
  private pendingPerms = new Map<string, PendingPerm>();
  private sessions = new Map<string, SessionState>();
  private agentCaps: Record<string, unknown> = {};
  private authStatus: Record<string, unknown> | null = null;
  private stderrRing: string[] = [];
  private initialized = false;
  private dsh = false;
  private toolTitles = new Map<string, string>();
  private closed = false;
  private native?: NativeSessions;

  constructor(opts: AcpAdaptorOptions) {
    super();
    if (!opts.argv.length || !isAbsolute(opts.argv[0]) || (process.platform === 'win32' && !/^[a-z]:[\\/]/i.test(opts.argv[0]))) {
      throw new Error(`ACP backend ${opts.name}: argv[0] must be an absolute path`);
    }
    this.name = opts.name;
    this.argv = [...opts.argv];
    this.sourceEnv = opts.sourceEnv ?? process.env;
    this.sessionMode = opts.sessionMode;
    this.strictAskingMode = opts.strictAskingMode ?? true;
    this.requireSubscription = opts.requireSubscription ?? false;
    const rawBoot = (opts.bootId ?? randomBytes(4).toString('hex')).replace(/[^a-zA-Z0-9]/g, '');
    this.bootPrefix = rawBoot.slice(0, 8) || randomBytes(4).toString('hex');
    this.requestTimeoutMs = opts.requestTimeoutMs ?? 30_000;
    this.turnTimeoutMs = opts.turnTimeoutMs ?? 1_800_000;
    if (opts.native) {
      this.native = new NativeSessions(opts.native, this.argv, buildSafeChildEnv(this.sourceEnv), this.turnTimeoutMs,
        (sid, id, title) => this.handlePermissionRequest(id, {
          sessionId: sid, toolCall: { title, kind: 'execute' },
          options: [{ optionId: 'allow', kind: 'allow_once' }, { optionId: 'deny', kind: 'reject_once' }],
        }), child => killProcessTree(child, 'SIGKILL'), (sid, reason) => {
          const session = this.sessions.get(sid);
          if (session) this.closeSession(session, reason);
        }, opts.confirmDesktop);
    }
    this.permissionTimeoutMs = opts.permissionTimeoutMs ?? 300_000;
  }

  getAuthStatus(): Record<string, unknown> | null {
    return this.authStatus ? { ...this.authStatus } : null;
  }

  getStderrTail(): string[] {
    return [...this.stderrRing];
  }

  private unwrappedAuthStatus(): Record<string, unknown> | null {
    if (this.native?.auth) return { kind: this.native.auth };
    const raw = this.authStatus;
    if (!raw) return null;
    return isObj(raw.authStatus) ? raw.authStatus : raw;
  }

  getAuthKind(): string | null {
    if (this.native) return this.native.auth;
    const st = this.unwrappedAuthStatus();
    if (!st) return null;
    for (const k of ['kind', 'source', 'method', 'type', 'billing']) {
      const v = st[k];
      if (typeof v === 'string' && v) return v;
    }
    const accounts = Array.isArray(st.accounts) ? st.accounts : [];
    for (const acc of accounts) {
      if (!isObj(acc)) continue;
      if (acc.active || accounts.length === 1) {
        const meta = isObj(acc._meta) ? acc._meta : null;
        const cc = meta && isObj(meta.claudeCode) ? meta.claudeCode : null;
        if (cc && typeof cc.kind === 'string' && cc.kind) return cc.kind;
        if (typeof acc.kind === 'string' && acc.kind) return acc.kind;
      }
    }
    return null;
  }

  /** True if the adapter explicitly reported API-key / pay-per-token billing instead of subscription login. */
  isApiKeyBilling(): boolean {
    const st = this.unwrappedAuthStatus();
    if (!st) return false;
    const badKindRe = /(?:^|[^a-z0-9])(?:api[_-]?key|gateway|external)(?=$|[^a-z0-9])/i;
    for (const k of ['kind', 'source', 'method', 'type', 'billing']) {
      const v = st[k];
      if (typeof v === 'string' && badKindRe.test(v)) return true;
    }
    const apiSrc = typeof st.apiKeySource === 'string' ? st.apiKeySource.trim().toLowerCase() : '';
    if (apiSrc && !['none', 'oauth', 'subscription', 'account'].includes(apiSrc)) return true;
    const topMeta = isObj(st._meta) ? st._meta : null;
    const topCc = topMeta && isObj(topMeta.claudeCode) ? topMeta.claudeCode : null;
    if (topCc && typeof topCc.kind === 'string' && badKindRe.test(topCc.kind)) return true;
    const accounts = Array.isArray(st.accounts) ? st.accounts : [];
    for (const acc of accounts) {
      if (!isObj(acc)) continue;
      if (acc.active || accounts.length === 1) {
        if (typeof acc.kind === 'string' && badKindRe.test(acc.kind)) return true;
        const meta = isObj(acc._meta) ? acc._meta : null;
        const cc = meta && isObj(meta.claudeCode) ? meta.claudeCode : null;
        if (cc && typeof cc.kind === 'string' && badKindRe.test(cc.kind)) return true;
      }
    }
    return false;
  }

  isUnauthenticated(): boolean {
    const st = this.unwrappedAuthStatus();
    if (!st) return false;
    const s = String(st.state ?? st.status ?? '').toLowerCase();
    return s === 'unauthenticated' || s === 'logged_out' || s === 'expired';
  }

  getSubscriptionState(): 'verified' | 'forbidden' | 'unauthenticated' | 'unverified_local_env_clean' {
    if (this.isApiKeyBilling()) return 'forbidden';
    if (this.isUnauthenticated()) return 'unauthenticated';
    const st = this.unwrappedAuthStatus();
    if (st) {
      const good = new Set(['account', 'oauth', 'subscription', 'chatgpt', 'claudeai', 'claude.ai']);
      const k = (this.getAuthKind() ?? '').toLowerCase();
      if (good.has(k)) return 'verified';
    }
    return 'unverified_local_env_clean';
  }

  listSessions(): Array<{ backend: string; session_id: string; cwd: string; state: 'idle' | 'busy' | 'closed' }> {
    return [...this.sessions.values()]
      .filter((s) => s.state !== 'resuming')
      .map((s) => ({
        backend: this.name,
        session_id: s.id,
        cwd: s.cwd,
        state: s.state as 'idle' | 'busy' | 'closed',
      }));
  }

  hasLiveSession(sessionId: string): boolean {
    const s = this.sessions.get(sessionId);
    return !!s && (s.state === 'idle' || s.state === 'busy');
  }

  async ensureStarted(cwd: string): Promise<void> {
    if (this.closed) throw new Error(`ACP backend ${this.name} is closed`);
    if (this.native) return; // Native clients start in the approved workspace only.
    if (this.starting) return this.starting;
    if (this.initialized && this.proc && !this.proc.killed && this.proc.exitCode === null) return;
    this.starting = this.startInternal(cwd).catch(async (err) => {
      await this.close();
      throw err;
    }).finally(() => {
      this.starting = null;
    });
    return this.starting;
  }

  private async startInternal(cwd: string): Promise<void> {
    const safeEnv = buildSafeChildEnv(this.sourceEnv);
    const child = spawn(this.argv[0], this.argv.slice(1), {
      cwd, env: safeEnv,
      stdio: ['pipe', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
      windowsHide: true,
    });
    this.initialized = false;
    this.agentCaps = {};
    this.proc = child;
    this.authStatus = null;
    this.stderrRing = [];

    const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
    rl.on('line', (line) => { if (this.proc === child) this.handleLine(line); });
    const rlErr = createInterface({ input: child.stderr, crlfDelay: Infinity });
    rlErr.on('line', (line) => {
      const cleaned = oneLine(redactSecrets(line), 240);
      if (!cleaned) return;
      this.stderrRing.push(cleaned);
      if (this.stderrRing.length > MAX_STDERR_LINES) {
        this.stderrRing.splice(0, this.stderrRing.length - MAX_STDERR_LINES);
      }
    });
    // A child can exit between spawn and the first RPC write. Drain pipe errors.
    child.stdin.on('error', () => { if (this.proc === child) void this.close(); });
    child.on('error', (spawnErr) => {
      if (this.proc !== child) return;
      this.initialized = false;
      const err = new Error(`ACP backend ${this.name} spawn error: ${spawnErr.message}`);
      for (const p of this.pendingRpc.values()) {
        clearTimeout(p.timer);
        p.reject(err);
      }
      this.pendingRpc.clear();
      if (this.proc === child) this.proc = null;
    });
    child.on('exit', (code, sig) => {
      if (this.proc !== child) return;
      this.initialized = false;
      const tail = this.stderrRing.slice(-3).join(' | ');
      const authHint = AUTH_HINT_RE.test(tail) ? ' (authentication expired — please re-login in the CLI)' : '';
      const suffix = tail ? ` [stderr: ${tail.slice(0, 300)}]${authHint}` : '';
      const err = new Error(`ACP backend ${this.name} exited (code=${String(code)}, signal=${String(sig)})${suffix}`);
      for (const p of this.pendingRpc.values()) {
        clearTimeout(p.timer);
        p.reject(err);
      }
      this.pendingRpc.clear();
      this.withdrawAllPermissions('process_exited');
      for (const s of this.sessions.values()) {
        if (s.state !== 'closed') {
          this.closeSession(s, err.message);
        }
      }
      if (this.proc === child) this.proc = null;
    });

    const initRaw = await this.rpc('initialize', {
      protocolVersion: ACP_PROTOCOL_VERSION,
      clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false },
      clientInfo: { name: 'alice-desktop', version: '0.3.6-beta.1' },
    });
    const init = isObj(initRaw) ? initRaw : {};
    if (init.protocolVersion !== ACP_PROTOCOL_VERSION) {
      throw new Error(`ACP backend ${this.name} returned unsupported protocolVersion ${String(init.protocolVersion)}`);
    }
    this.agentCaps = isObj(init.agentCapabilities) ? init.agentCapabilities : {};
    this.dsh = this.name === 'deepseek' && isObj(init.agentInfo)
      && init.agentInfo.name === 'deepseek-harness-acp' && init.agentInfo.version === '0.0.1';
    const authCaps = isObj(this.agentCaps.auth) ? this.agentCaps.auth : {};
    if ('status' in authCaps) {
      try {
        const st = await this.rpc('auth/status', {}, Math.min(this.requestTimeoutMs, 10_000));
        if (isObj(st)) this.authStatus = st;
      } catch {
        // Optional extension
      }
    }
    if (this.closed || this.proc !== child || child.exitCode !== null) throw new Error('ACP handshake interrupted');
    this.initialized = true;
  }

  private writeJson(obj: Record<string, unknown>): void {
    if (!this.proc || !this.proc.stdin.writable) {
      throw new Error(`ACP backend ${this.name} stdin is not writable`);
    }
    this.proc.stdin.write(`${JSON.stringify(obj)}\n`);
  }

  private rpc(method: string, params: Record<string, unknown>, timeoutMs = this.requestTimeoutMs): Promise<unknown> {
    const id = this.nextRpcId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pendingRpc.delete(id);
        reject(new RpcTimeoutError(this.name, method, timeoutMs));
      }, timeoutMs);
      this.pendingRpc.set(id, { resolve, reject, timer });
      try {
        this.writeJson({ jsonrpc: '2.0', id, method, params });
      } catch (e) {
        clearTimeout(timer);
        this.pendingRpc.delete(id);
        reject(e instanceof Error ? e : new Error(String(e)));
      }
    });
  }

  private notify(method: string, params: Record<string, unknown>): void {
    if (this.native && method === 'session/cancel') return this.native.cancel(String(params.sessionId));
    this.writeJson({ jsonrpc: '2.0', method, params });
  }

  private replyOk(id: number | string, result: Record<string, unknown>): void {
    if (this.native) return this.native.answer(String(id), isObj(result.outcome) && result.outcome.optionId === 'allow');
    this.writeJson({ jsonrpc: '2.0', id, result });
  }

  private replyErr(id: number | string, code: number, message: string): void {
    this.writeJson({ jsonrpc: '2.0', id, error: { code, message } });
  }

  private emitAcp(ev: AcpEvent): void {
    this.emit('acp', ev);
  }

  private handleLine(line: string): void {
    const trimmed = line.trim();
    if (!trimmed) return;
    let msg: unknown;
    try {
      msg = JSON.parse(trimmed);
    } catch {
      return;
    }
    if (!isObj(msg)) return;
    const hasId = 'id' in msg && (typeof msg.id === 'number' || typeof msg.id === 'string');
    const hasMethod = typeof msg.method === 'string';

    // Response to our RPC
    if (hasId && !hasMethod) {
      const p = typeof msg.id === 'number' ? this.pendingRpc.get(msg.id) : undefined;
      if (!p) return;
      this.pendingRpc.delete(msg.id as number);
      clearTimeout(p.timer);
      if (isObj(msg.error)) {
        p.reject(new Error(`ACP RPC error ${typeof msg.error.code === 'number' ? msg.error.code : ''}: ${oneLine(redactSecrets(String(msg.error.message ?? 'unknown')), 300)}`));
      } else {
        p.resolve(msg.result);
      }
      return;
    }

    const params = isObj(msg.params) ? msg.params : {};

    // Agent -> Client request (e.g. session/request_permission)
    if (hasId && hasMethod) {
      if (msg.method === 'session/request_permission') {
        this.handlePermissionRequest(msg.id as number | string, params);
      } else {
        this.replyErr(msg.id as number | string, -32601, `method not supported: ${String(msg.method)}`);
      }
      return;
    }

    // Agent -> Client notification
    if (hasMethod) {
      if (msg.method === '_auth/status_update' || msg.method === 'auth/status_update') {
        this.authStatus = isObj(params.authStatus) ? params.authStatus : params;
      } else if (msg.method === 'session/update') {
        this.handleSessionUpdate(params);
      }
    }
  }

  private handlePermissionRequest(rpcId: number | string, params: Record<string, unknown>): void {
    const sid = typeof params.sessionId === 'string' ? params.sessionId : '';
    const st = this.sessions.get(sid);
    if (!st || st.state !== 'busy' || st.cancelRequested) {
      try {
        this.replyOk(rpcId, { outcome: { outcome: 'cancelled' } });
      } catch {
        // ignore write failure if process exited
      }
      return;
    }
    const toolCall = isObj(params.toolCall) ? params.toolCall : {};
    const rawOpts = Array.isArray(params.options) ? params.options : [];
    const options: AcpPermissionOption[] = rawOpts
      .filter((o): o is Record<string, unknown> => isObj(o) && typeof o.optionId === 'string')
      .map((o) => ({
        option_id: o.optionId as string,
        label: oneLine(redactSecrets(typeof o.name === 'string' ? o.name : (o.optionId as string)), 256),
        kind: classifyOptionKind(o.kind),
      }));
    const reqId = `perm_${this.bootPrefix}_${this.name}_${++this.permSeq}_${randomBytes(2).toString('hex')}`;
    const key = JSON.stringify([sid, toolCall.toolCallId]);
    const cached = this.toolTitles.get(key);
    if (this.dsh && !cached && !toolCall.title) {
      this.replyOk(rpcId, { outcome: { outcome: 'cancelled' } });
      return;
    }
    const rawTitle =
      typeof toolCall.title === 'string' && toolCall.title
        ? toolCall.title
        : cached ? cached : typeof toolCall.kind === 'string'
          ? toolCall.kind
          : 'Confirm agent action';
    const title = oneLine(sanitizeCommandForDisplay(redactSecrets(rawTitle)), 300);
    const toolKind = typeof toolCall.kind === 'string' ? toolCall.kind : null;

    const timer = setTimeout(() => {
      if (!this.pendingPerms.delete(reqId)) return;
      try {
        this.replyOk(rpcId, { outcome: { outcome: 'cancelled' } });
      } catch {
        // ignore write failure if process exited
      }
      this.emitAcp({
        event_type: 'permission_resolved',
        backend: this.name,
        session_id: sid || undefined,
        job_ref: st.activeJob ?? undefined,
        payload: { request_id: reqId, decision: null, outcome: 'expired' },
      });
    }, this.permissionTimeoutMs);

    this.pendingPerms.set(reqId, { requestId: reqId, rpcId, sessionId: sid, jobRef: st.activeJob ?? null, options, timer });

    this.emitAcp({
      event_type: 'permission_request',
      backend: this.name,
      session_id: sid || undefined,
      job_ref: st.activeJob ?? undefined,
      payload: {
        request_id: reqId,
        title,
        tool_kind: toolKind,
        important: toolKind !== 'read' && toolKind !== 'search',
        options,
      },
    });
  }

  private handleSessionUpdate(params: Record<string, unknown>): void {
    const sid = typeof params.sessionId === 'string' ? params.sessionId : '';
    const st = this.sessions.get(sid);
    if (!st || st.replaying || st.state === 'closed') return;
    const upd = isObj(params.update) ? params.update : {};
    const kind = typeof upd.sessionUpdate === 'string' ? upd.sessionUpdate : '';

    if (kind === 'agent_message_chunk') {
      const content = isObj(upd.content) ? upd.content : {};
      if (content.type === 'text' && typeof content.text === 'string') {
        st.buffer = (st.buffer + content.text).slice(-MAX_BUFFER_CHARS);
        st.finalSegment = (st.finalSegment + content.text).slice(-MAX_BUFFER_CHARS);
      }
    } else if (kind === 'tool_call' || kind === 'tool_call_update') {
      if (kind === 'tool_call') st.finalSegment = '';
      const title = typeof upd.title === 'string' ? upd.title : typeof upd.kind === 'string' ? upd.kind : 'tool';
      const status = typeof upd.status === 'string' ? upd.status : undefined;
      if (this.dsh && typeof upd.toolCallId === 'string') {
        const key = JSON.stringify([sid, upd.toolCallId]);
        if (status === 'completed' || status === 'failed') this.toolTitles.delete(key);
        else if (typeof upd.title === 'string' && upd.title && this.toolTitles.size < 128)
          this.toolTitles.set(key, oneLine(redactSecrets(upd.title), 300));
      }
      this.emitAcp({
        event_type: 'activity',
        backend: this.name,
        session_id: sid,
        job_ref: st.activeJob ?? undefined,
        payload: { kind: 'tool', text: oneLine(redactSecrets(title), 200), tool_status: status },
      });
    } else if (kind === 'plan') {
      const entries = Array.isArray(upd.entries) ? upd.entries : [];
      const line = entries
        .filter(isObj)
        .map((e) => (typeof e.content === 'string' ? e.content : ''))
        .filter(Boolean)
        .slice(0, 3)
        .join(' / ');
      if (line) {
        this.emitAcp({
          event_type: 'activity',
          backend: this.name,
          session_id: sid,
          job_ref: st.activeJob ?? undefined,
          payload: { kind: 'plan', text: oneLine(redactSecrets(line), 200) },
        });
      }
    } else if (kind === 'current_mode_update' && typeof upd.currentModeId === 'string') {
      const newMode = upd.currentModeId;
      if (this.strictAskingMode && !(ASKING_MODES as readonly string[]).includes(newMode)) {
        const reason = `strict_asking_mode closed session after mode switched to ${newMode}`;
        if (st.state === 'busy') {
          st.cancelRequested = true;
          try {
            this.notify('session/cancel', { sessionId: sid });
          } catch {
            // ignore if exiting
          }
        }
        this.closeSession(st, reason);
      }
    }
  }

  private closeSession(st: SessionState, reason: string): void {
    if (st.state === 'closed') return;
    this.withdrawSessionPermissions(st.id, reason);
    this.native?.dispose(st.id);
    if (st.state === 'busy' && st.activeJob) {
      this.emitAcp({
        event_type: 'turn_error',
        backend: this.name,
        session_id: st.id,
        job_ref: st.activeJob,
        payload: { error: reason },
      });
    }
    for (const q of st.queue.splice(0)) {
      this.emitAcp({
        event_type: 'turn_error',
        backend: this.name,
        session_id: st.id,
        job_ref: q.jobRef,
        payload: { error: reason },
      });
    }
    st.state = 'closed';
    st.activeJob = null;
    this.emitAcp({
      event_type: 'session_closed',
      backend: this.name,
      session_id: st.id,
      payload: { error: reason },
    });
  }

  private async selectAskingMode(sid: string, resp: Record<string, unknown>): Promise<void> {
    // dsh acp offers one-shot approvals instead of selectable session modes.
    // The host requires a local task confirmation before sending each prompt.
    if (this.dsh && resp.modes == null && Array.isArray(resp.configOptions)
      && !resp.configOptions.some(o => isObj(o) && o.category === 'mode')) return;
    const modes = isObj(resp.modes) ? resp.modes : null;
    const avail = modes && Array.isArray(modes.availableModes)
      ? modes.availableModes.filter(isObj).map((m) => (typeof m.id === 'string' ? m.id : '')).filter(Boolean)
      : [];
    const current = modes && typeof modes.currentModeId === 'string' ? modes.currentModeId : null;

    let target: string | null = null;
    if (this.sessionMode) {
      if (this.strictAskingMode && !(ASKING_MODES as readonly string[]).includes(this.sessionMode)) {
        throw new Error(
          `strict_asking_mode refusing session ${sid}: configured mode ${this.sessionMode} is not an asking mode (allowed: ${ASKING_MODES.join(', ')})`,
        );
      }
      if (avail.includes(this.sessionMode)) {
        target = this.sessionMode;
      } else if (this.strictAskingMode) {
        throw new Error(
          `strict_asking_mode refusing session ${sid}: configured mode ${this.sessionMode} not offered (offered: ${avail.join(', ') || 'none'})`,
        );
      }
    }
    if (!target) {
      target = ASKING_MODES.find((m) => avail.includes(m)) ?? null;
    }
    let selected = current;
    if (target && target !== current) {
      try {
        await this.rpc('session/set_mode', { sessionId: sid, modeId: target });
        selected = target;
      } catch (e) {
        if (this.strictAskingMode) {
          throw new Error(`strict_asking_mode refusing session ${sid}: session/set_mode(${target}) failed: ${e instanceof Error ? e.message : String(e)}`, { cause: e });
        }
      }
    } else if (!target && this.strictAskingMode) {
      throw new Error(`strict_asking_mode refusing session ${sid}: no known asking mode offered (${avail.join(', ') || 'none'})`);
    }
    if (this.strictAskingMode && (!selected || !(ASKING_MODES as readonly string[]).includes(selected))) {
      throw new Error(`strict_asking_mode refusing session ${sid}: effective mode ${String(selected)} is not an asking mode`);
    }
  }

  async createSession(cwd: string): Promise<{ session_id: string; cwd: string }> {
    await this.ensureStarted(cwd);
    const raw = this.native ? await this.native.open(cwd) : await this.rpc('session/new', { cwd, mcpServers: [] });
    const resp = isObj(raw) ? raw : {};
    const sid = typeof resp.sessionId === 'string' ? resp.sessionId : '';
    if (!sid) throw new Error(`ACP backend ${this.name} session/new returned no sessionId`);
    if (this.closed || (this.sessions.has(sid) && this.sessions.get(sid)?.state !== 'closed')) throw Error('Unavailable session');
    const st: SessionState = {
      id: sid,
      cwd,
      state: 'resuming',
      replaying: false,
      activeJob: null,
      cancelRequested: false,
      buffer: '',
      finalSegment: '',
      queue: [],
    };
    this.sessions.set(sid, st);
    try {
      if (!this.native) await this.selectAskingMode(sid, resp);
      if (this.closed || st.state === 'closed') throw Error('Session closed during setup');
      st.state = 'idle';
      return { session_id: sid, cwd };
    } catch (err) {
      if (this.sessions.get(sid) === st) this.sessions.delete(sid);
      throw err;
    }
  }

  async resumeSession(sessionId: string, cwd: string): Promise<{ session_id: string; cwd: string }> {
    await this.ensureStarted(cwd);
    const existing = this.sessions.get(sessionId);
    if (existing && relative(existing.cwd, cwd)) throw Error('Session workspace changed');
    if (existing && existing.state === 'resuming') {
      throw new Error(`session ${sessionId} is already resuming`);
    }
    if (existing && existing.state !== 'closed') {
      return { session_id: sessionId, cwd: existing.cwd };
    }
    const sc = isObj(this.agentCaps.sessionCapabilities) ? this.agentCaps.sessionCapabilities : {};
    const supportsResume = 'resume' in sc;
    const supportsLoad = Boolean(this.agentCaps.loadSession);
    if (!supportsResume && !supportsLoad) {
      throw new Error(`session_lost: ACP backend ${this.name} supports neither session/resume nor session/load`);
    }
    const st: SessionState = {
      id: sessionId,
      cwd,
      state: 'resuming',
      replaying: !supportsResume,
      activeJob: null,
      cancelRequested: false,
      buffer: '',
      finalSegment: '',
      queue: [],
    };
    this.sessions.set(sessionId, st);
    try {
      let raw: unknown;
      if (supportsResume) {
        raw = await this.rpc('session/resume', { sessionId, cwd, mcpServers: [] });
      } else {
        raw = await this.rpc('session/load', { sessionId, cwd, mcpServers: [] });
      }
      const resp = isObj(raw) ? raw : {};
      st.replaying = false;
      await this.selectAskingMode(sessionId, resp);
      // N7: Check whether the session was closed (e.g. process exit / mid-resume mode switch) before marking idle.
      if (st.state === 'closed' || this.sessions.get(sessionId) !== st) {
        throw new Error(`session ${sessionId} closed while resuming`);
      }
      st.state = 'idle';
      return { session_id: sessionId, cwd };
    } catch (e) {
      if (this.sessions.get(sessionId) === st) {
        this.withdrawSessionPermissions(sessionId, 'resume_failed');
        this.sessions.delete(sessionId);
      }
      throw new Error(`session_lost: ${e instanceof Error ? e.message : String(e)}`, { cause: e });
    }
  }

  prompt(sessionId: string, text: string, replace = false): { status: 'accepted' | 'queued' | 'rejected'; job_ref?: string; note?: string } {
    const st = this.sessions.get(sessionId);
    if (!st || st.state === 'closed') {
      return { status: 'rejected', note: `unknown or closed session ${sessionId}` };
    }
    if (st.state === 'resuming') {
      return { status: 'rejected', note: `session ${sessionId} is still resuming` };
    }
    if (this.requireSubscription && this.isApiKeyBilling()) {
      return { status: 'rejected', note: `backend ${this.name} reported API-key billing under subscription-only policy` };
    }
    const jobRef = `${this.bootPrefix}_${this.instanceTag}_${this.name}-job-${++this.jobSeq}`;
    if (st.state === 'busy') {
      if (st.queue.length >= MAX_QUEUED) {
        return { status: 'rejected', note: `session queue full (${MAX_QUEUED})` };
      }
      if (replace) {
        st.cancelRequested = true;
        this.withdrawSessionPermissions(sessionId, 'replaced');
        st.queue.unshift({ jobRef, text });
        try {
          this.notify('session/cancel', { sessionId });
        } catch {
          // ignore if exiting
        }
        return { status: 'queued', job_ref: jobRef, note: 'cancelling active step and replacing' };
      }
      st.queue.push({ jobRef, text });
      return { status: 'queued', job_ref: jobRef, note: 'queued behind current turn' };
    }
    this.runTurn(st, jobRef, text);
    return { status: 'accepted', job_ref: jobRef };
  }

  private runTurn(st: SessionState, jobRef: string, text: string): void {
    if (this.requireSubscription && this.isApiKeyBilling()) {
      this.emitAcp({
        event_type: 'turn_error',
        backend: this.name,
        session_id: st.id,
        job_ref: jobRef,
        payload: { error: `backend ${this.name} reported API-key billing under subscription-only policy` },
      });
      const next = st.queue.shift();
      if (next && st.state !== 'closed') {
        this.runTurn(st, next.jobRef, next.text);
      } else if (st.state !== 'closed') {
        st.state = 'idle';
      }
      return;
    }
    st.state = 'busy';
    st.activeJob = jobRef;
    st.cancelRequested = false;
    if (this.dsh) for (const key of this.toolTitles.keys()) {
      if (JSON.parse(key)[0] === st.id) this.toolTitles.delete(key);
    }
    st.buffer = '';
    st.finalSegment = '';
    this.emitAcp({ event_type: 'turn_started', backend: this.name, session_id: st.id, job_ref: jobRef });

    const turn = this.native ? this.native.run(st.id, text).then(reply => {
      st.buffer = reply;
      return { stopReason: 'end_turn' };
    }) : this.rpc('session/prompt', { sessionId: st.id, prompt: [{ type: 'text', text }] }, this.turnTimeoutMs);
    void turn
      .then((raw) => {
        if (st.state === 'closed' || st.activeJob !== jobRef) return;
        const res = isObj(raw) ? raw : {};
        const stopReason = typeof res.stopReason === 'string' ? res.stopReason : 'end_turn';
        const fullRedacted = redactSecrets(st.buffer).trim();
        const finalRedacted = redactSecrets(st.finalSegment).trim();
        const chosen = finalRedacted || fullRedacted;
        const summary = clampConclusion(chosen, 1500);
        if (stopReason === 'cancelled' || st.cancelRequested) {
          this.emitAcp({
            event_type: 'turn_error',
            backend: this.name,
            session_id: st.id,
            job_ref: jobRef,
            payload: { stop_reason: 'cancelled', error: 'cancelled', detail: fullRedacted || undefined },
          });
        } else {
          this.emitAcp({
            event_type: 'turn_complete',
            backend: this.name,
            session_id: st.id,
            job_ref: jobRef,
            payload: { stop_reason: stopReason, summary, detail: fullRedacted || summary },
          });
        }
      })
      .catch((e: unknown) => {
        if (st.state === 'closed' || st.activeJob !== jobRef) return;
        const rawMsg = e instanceof Error ? e.message : String(e);
        // N1: On turn RPC timeout, notify the child agent with session/cancel so it stops working.
        if (e instanceof RpcTimeoutError) {
          try {
            this.notify('session/cancel', { sessionId: st.id });
          } catch {
            // ignore if exiting
          }
          return this.closeSession(st, 'Agent turn timed out');
        }
        const msg = redactSecrets(rawMsg).slice(0, 300);
        this.emitAcp({
          event_type: 'turn_error',
          backend: this.name,
          session_id: st.id,
          job_ref: jobRef,
          payload: { error: msg },
        });
      })
      .finally(() => {
        if (st.activeJob !== jobRef) return;
        this.withdrawSessionPermissions(st.id, 'turn_ended');
        st.activeJob = null;
        if (st.state !== 'closed') {
          const next = st.queue.shift();
          if (next) {
            this.runTurn(st, next.jobRef, next.text);
          } else {
            st.state = 'idle';
          }
        }
      });
  }

  cancel(sessionId: string, jobRef?: string | null): 'stopping' | 'stopped' | 'not_found' {
    const st = this.sessions.get(sessionId);
    if (!st || st.state === 'closed') return 'not_found';
    if (jobRef && jobRef !== st.activeJob) {
      const idx = st.queue.findIndex((q) => q.jobRef === jobRef);
      if (idx >= 0) {
        st.queue.splice(idx, 1);
        this.emitAcp({
          event_type: 'turn_error',
          backend: this.name,
          session_id: sessionId,
          job_ref: jobRef,
          payload: { stop_reason: 'cancelled', error: 'cancelled' },
        });
        return 'stopped';
      }
      return 'not_found';
    }
    if (st.state !== 'busy') return 'not_found';
    st.cancelRequested = true;
    this.withdrawSessionPermissions(sessionId, 'cancelled');
    try {
      this.notify('session/cancel', { sessionId });
    } catch {
      return 'not_found';
    }
    return 'stopping';
  }

  /**
   * Resolve a pending ACP permission request. Strictly single-use: `allow` maps ONLY to `allow_once`
   * (never `allow_always`); `deny` maps to `reject_once` or `{ outcome: 'cancelled' }`.
   */
  respondPermission(requestId: string, decision: 'allow' | 'deny'): { status: string; error?: string } {
    const perm = this.pendingPerms.get(requestId);
    if (!perm) return { status: 'not_found', error: `unknown permission ${requestId}` };
    this.pendingPerms.delete(requestId);
    clearTimeout(perm.timer);

    let outcome: Record<string, unknown>;
    if (decision === 'allow') {
      const once = perm.options.find((o) => o.kind === 'allow_once');
      if (!once) {
        outcome = { outcome: 'cancelled' };
      } else {
        outcome = { outcome: 'selected', optionId: once.option_id };
      }
    } else {
      const rej = perm.options.find((o) => o.kind === 'reject_once');
      outcome = rej ? { outcome: 'selected', optionId: rej.option_id } : { outcome: 'cancelled' };
    }
    try {
      this.replyOk(perm.rpcId, { outcome });
    } catch (e) {
      return { status: 'error', error: e instanceof Error ? e.message : String(e) };
    }
    this.emitAcp({
      event_type: 'permission_resolved',
      backend: this.name,
      session_id: perm.sessionId || undefined,
      job_ref: perm.jobRef ?? undefined,
      payload: { request_id: requestId, decision: outcome.outcome === 'selected' ? decision : null,
        outcome: outcome.outcome !== 'selected' ? 'cancelled' : decision === 'allow' ? 'allowed' : 'denied' },
    });
    return { status: 'delivered' };
  }

  private withdrawSessionPermissions(sessionId: string, reason: string): void {
    for (const [reqId, perm] of [...this.pendingPerms.entries()]) {
      if (perm.sessionId !== sessionId) continue;
      this.pendingPerms.delete(reqId);
      clearTimeout(perm.timer);
      try {
        this.replyOk(perm.rpcId, { outcome: { outcome: 'cancelled' } });
      } catch {
        // ignore
      }
      this.emitAcp({
        event_type: 'permission_resolved',
        backend: this.name,
        session_id: sessionId,
        job_ref: perm.jobRef ?? undefined,
        payload: { request_id: reqId, decision: null, outcome: reason },
      });
    }
  }

  private withdrawAllPermissions(reason: string): void {
    for (const [reqId, perm] of [...this.pendingPerms.entries()]) {
      this.pendingPerms.delete(reqId);
      clearTimeout(perm.timer);
      try {
        this.replyOk(perm.rpcId, { outcome: { outcome: 'cancelled' } });
      } catch {
        // ignore
      }
      this.emitAcp({
        event_type: 'permission_resolved',
        backend: this.name,
        session_id: perm.sessionId || undefined,
        job_ref: perm.jobRef ?? undefined,
        payload: { request_id: reqId, decision: null, outcome: reason },
      });
    }
  }

  private killChildTree(child: ChildProcessWithoutNullStreams, signal: NodeJS.Signals): void {
    killProcessTree(child, signal);
  }

  async close(): Promise<void> {
    this.closed = true;
    this.native?.close();
    this.initialized = false;
    this.authStatus = null;
    // N3: Emit explicit permission_resolved(outcome: 'withdrawn') for every pending permission before tearing down.
    this.withdrawAllPermissions('withdrawn');
    for (const s of this.sessions.values()) {
      if (s.state !== 'closed') {
        this.closeSession(s, `ACP backend ${this.name} closed`);
      }
    }
    for (const p of this.pendingRpc.values()) {
      clearTimeout(p.timer);
      p.reject(new Error(`ACP backend ${this.name} closed`));
    }
    this.pendingRpc.clear();
    const child = this.proc;
    this.proc = null;
    if (!child || child.exitCode !== null) return;
    await new Promise<void>((resolve) => {
      const killTimer = setTimeout(() => {
        this.killChildTree(child, 'SIGKILL');
        resolve();
      }, 2000);
      child.once('exit', () => {
        clearTimeout(killTimer);
        resolve();
      });
      try {
        this.killChildTree(child, 'SIGTERM');
      } catch {
        clearTimeout(killTimer);
        resolve();
      }
    });
  }
}
