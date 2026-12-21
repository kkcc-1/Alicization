// Electron Main-process DesktopAgentHost: manages local Claude Code / Codex / AGY ACP backends on the user's PC.
//
// Security & Reliability guarantees:
// - Disabled unless `config.agents.enabled === true`
// - Explicit workspace whitelist (fails closed when empty; symlink-safe canonical path containment)
// - Persisted session index (`agent-sessions.json`) for restart recovery via `session/resume`
// - Idempotent command handling (deduplicates repeated `idempotency_key` across WS reconnects)
// - Subscription-only guard (refuses backends reporting API-key billing when `requireSubscription: true`)
// - Single-use permission resolution (local ConfirmBroker OR remote voice command; NEVER `allow_always`)
// - Monotonic event sequence & bounded 256-entry offline ring buffer for reconnect replay
// - `stopAll()` emergency kill on user request or app quit

import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, realpathSync, statSync, renameSync, writeFileSync } from 'node:fs';
import { delimiter, dirname, isAbsolute, resolve, sep } from 'node:path';
import { supportsLocalLive } from '@shared/config';
import type {
  ClientAgentBackendDecl,
  ClientAgentCommand,
  ClientAgentEventPayload,
  ClientAgentReceiptPayload,
  ClientAgentSessionSummary,
} from '@shared/client-agents';
import type { ConfirmBroker } from '../tools/executor';
import { sanitizeCommandForDisplay, redactSecrets } from './redact';
import { AcpAdaptor, type AcpEvent } from './acp-adaptor';
import { detectLocalAgents, type AgentBackendName, type BackendOverrideConfig, type DetectedAgentBackend } from './agent-detector';

export interface AgentsHostConfig {
  enabled: boolean;
  workspaces: string[];
  requireSubscription: boolean;
  computerUse?: boolean;
  backends: Partial<Record<AgentBackendName, Partial<BackendOverrideConfig>>>;
}

export interface PersistedAgentSession {
  backend: string;
  session_id: string;
  cwd: string;
  updated_at: number;
}

export interface DesktopAgentHostDeps {
  deviceId: () => string;
  getConfig: () => AgentsHostConfig;
  sessionsFilePath: string;
  confirm?: ConfirmBroker;
  onEvent?: (ev: ClientAgentEventPayload) => void;
  sourceEnv?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  adaptorFactory?: (detected: DetectedAgentBackend) => AcpAdaptor;
}

const MAX_EVENT_RING = 256;
const MAX_RECEIPT_CACHE = 256;

function canonicalPath(p: string): string {
  if (process.platform === 'win32' && !/^[a-z]:[\\/]/i.test(p)) return '';
  const abs = resolve(p);
  try {
    return statSync(abs).isDirectory() ? realpathSync.native(abs) : '';
  } catch {
    return '';
  }
}

/**
 * Symlink-aware workspace whitelist check. Fails closed when `approvedWorkspaces` is empty or `target` is relative.
 */
export function isWorkspaceAllowed(target: string | null | undefined, approvedWorkspaces: readonly string[]): boolean {
  if (!target || !isAbsolute(target) || approvedWorkspaces.length === 0) return false;
  const targetCanon = canonicalPath(target);
  if (!targetCanon) return false;
  for (const ws of approvedWorkspaces) {
    if (!ws || !isAbsolute(ws)) continue;
    const wsCanon = canonicalPath(ws);
    if (!wsCanon) continue;
    if (targetCanon === wsCanon || targetCanon.startsWith(wsCanon.endsWith(sep) ? wsCanon : wsCanon + sep)) {
      return true;
    }
  }
  return false;
}

export class DesktopAgentHost {
  readonly bootId = randomUUID();
  private adaptors = new Map<string, AcpAdaptor>();
  private persisted = new Map<string, PersistedAgentSession>();
  private receiptCache = new Map<string, ClientAgentReceiptPayload>();
  private eventRing: ClientAgentEventPayload[] = [];
  private seq = 0;
  private activeConfirmIds = new Set<string>();

  constructor(private readonly deps: DesktopAgentHostDeps) {
    // Finder omits Homebrew from PATH. npm-installed Codex also needs node on the child PATH.
    if ((deps.platform ?? process.platform) === 'darwin') {
      const env = deps.sourceEnv ?? process.env;
      const paths = [env.PATH, '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin'];
      this.deps = { ...deps, sourceEnv: { ...env, PATH: paths.filter(Boolean).join(delimiter) } };
    }
    this.loadPersisted();
  }

  private loadPersisted(): void {
    try {
      if (!existsSync(this.deps.sessionsFilePath)) return;
      const raw = JSON.parse(readFileSync(this.deps.sessionsFilePath, 'utf8')) as unknown;
      if (!Array.isArray(raw)) return;
      for (const row of raw) {
        if (
          row &&
          typeof row === 'object' &&
          typeof (row as PersistedAgentSession).session_id === 'string' &&
          typeof (row as PersistedAgentSession).backend === 'string' &&
          typeof (row as PersistedAgentSession).cwd === 'string'
        ) {
          const s = row as PersistedAgentSession;
          this.persisted.set(`${s.backend}:${s.session_id}`, s);
        }
      }
    } catch {
      // Corrupt store starts fresh rather than crashing app boot
    }
  }

  private savePersisted(): void {
    try {
      const dir = dirname(this.deps.sessionsFilePath);
      mkdirSync(dir, { recursive: true });
      const tmp = `${this.deps.sessionsFilePath}.tmp`;
      writeFileSync(tmp, JSON.stringify([...this.persisted.values()], null, 2), 'utf8');
      renameSync(tmp, this.deps.sessionsFilePath);
    } catch {
      // Best-effort persistence
    }
  }

  detect(): DetectedAgentBackend[] {
    const cfg = this.deps.getConfig();
    const detected = detectLocalAgents(cfg.backends, this.deps.sourceEnv, this.deps.platform);
    const codex = detected.find(d => d.available && d.native === 'codex');
    if (cfg.enabled && cfg.computerUse && this.deps.confirm && codex && supportsLocalLive(this.deps.platform ?? process.platform)) {
      detected.push({ ...codex, name: 'codex_desktop', sessionMode: 'default' });
    }
    return detected;
  }

  buildHelloSnapshot(): {
    device_id: string;
    boot_id: string;
    backends: ClientAgentBackendDecl[];
    active_sessions: ClientAgentSessionSummary[];
    last_event_seq: number;
  } {
    const cfg = this.deps.getConfig();
    const detected = this.detect();
    const workspaces = cfg.enabled ? cfg.workspaces.filter((w) => isAbsolute(w) && !!canonicalPath(w)) : [];
    const backends: ClientAgentBackendDecl[] = detected.map((d) => {
      const ad = this.adaptors.get(d.name);
      return {
        name: d.name,
        available: cfg.enabled && d.available && workspaces.length > 0,
        auth_kind: ad?.getAuthKind() ?? null,
        workspaces,
      };
    });
    const activeSessions: ClientAgentSessionSummary[] = [];
    for (const ad of this.adaptors.values()) {
      activeSessions.push(...ad.listSessions());
    }
    return {
      device_id: this.deps.deviceId(),
      boot_id: this.bootId,
      backends,
      active_sessions: activeSessions,
      last_event_seq: this.seq,
    };
  }

  replaySince(lastSeq: number): ClientAgentEventPayload[] {
    return this.eventRing.filter((e) => e.seq > lastSeq);
  }

  getLastSeq(): number {
    return this.seq;
  }

  private getOrCreateAdaptor(backendName: string): AcpAdaptor {
    const existing = this.adaptors.get(backendName);
    if (existing) return existing;
    const detected = this.detect().find((d) => d.name === backendName);
    if (!detected || !detected.available) {
      throw new Error(detected?.reason ?? `backend ${backendName} is not available`);
    }
    const cfg = this.deps.getConfig();
    const adaptor = this.deps.adaptorFactory
      ? this.deps.adaptorFactory(detected)
      : new AcpAdaptor({
          native: detected.native,
          confirmDesktop: detected.name === 'codex_desktop' ? async (text, signal, app) => {
            const broker = this.deps.confirm;
            if (!broker || signal.aborted) return 'deny';
            const id = 'acp:desktop:' + randomUUID();
            const cancel = () => broker.cancel(id);
            signal.addEventListener('abort', cancel);
            try {
              const tool = app ? 'agent_codex_app' : 'agent_codex_desktop';
              const result = await broker.ask(id, tool, sanitizeCommandForDisplay(text), undefined, 60_000);
              return result === 'allow' || (app && result === 'task') ? result : 'deny';
            } finally { signal.removeEventListener('abort', cancel); }
          } : undefined,
          name: detected.name,
          argv: detected.argv,
          sourceEnv: this.deps.sourceEnv,
          sessionMode: detected.sessionMode,
          strictAskingMode: true,
          requireSubscription: cfg.requireSubscription,
          bootId: this.bootId,
        });
    adaptor.on('acp', (ev: AcpEvent) => this.handleAdaptorEvent(adaptor, ev));
    this.adaptors.set(backendName, adaptor);
    return adaptor;
  }

  private handleAdaptorEvent(adaptor: AcpAdaptor, ev: AcpEvent): void {
    const payload: ClientAgentEventPayload = {
      seq: ++this.seq,
      backend: ev.backend,
      event_type: ev.event_type,
      session_id: ev.session_id,
      job_ref: ev.job_ref,
      payload: ev.payload,
    };
    this.eventRing.push(payload);
    if (this.eventRing.length > MAX_EVENT_RING) {
      this.eventRing.splice(0, this.eventRing.length - MAX_EVENT_RING);
    }
    this.deps.onEvent?.(payload);

    // Grants require the local card. The server can still decline a pending request.
    // Strictly single-use: even if UI emits 'always', ACP ONLY receives 'allow' (which maps to allow_once).
    if (ev.event_type === 'permission_request' && this.deps.confirm && ev.payload) {
      const reqId = typeof ev.payload.request_id === 'string' ? ev.payload.request_id : '';
      const title = typeof ev.payload.title === 'string' ? ev.payload.title : '后台代理请求权限';
      if (reqId) {
        const confirmId = `acp:${reqId}`;
        this.activeConfirmIds.add(confirmId);
        void this.deps.confirm
          .ask(confirmId, `agent_${ev.backend}`, title, undefined, 300_000)
          .then((outcome) => {
            this.activeConfirmIds.delete(confirmId);
            if (outcome === 'cancelled') return;
            const decision: 'allow' | 'deny' = outcome === 'allow' || outcome === 'always' ? 'allow' : 'deny';
            adaptor.respondPermission(reqId, decision);
          }).catch(() => {
            this.activeConfirmIds.delete(confirmId);
            adaptor.respondPermission(reqId, 'deny');
          });
      }
    } else if (ev.event_type === 'permission_resolved' && this.deps.confirm && ev.payload) {
      const reqId = typeof ev.payload.request_id === 'string' ? ev.payload.request_id : '';
      const confirmId = `acp:${reqId}`;
      if (reqId && this.activeConfirmIds.delete(confirmId)) {
        this.deps.confirm.cancel(confirmId);
      }
    }
  }

  private cacheReceipt(key: string, receipt: ClientAgentReceiptPayload): ClientAgentReceiptPayload {
    this.receiptCache.set(key, receipt);
    if (this.receiptCache.size > MAX_RECEIPT_CACHE) {
      const oldest = this.receiptCache.keys().next().value;
      if (oldest !== undefined) this.receiptCache.delete(oldest);
    }
    return receipt;
  }

  async handleCommand(cmd: ClientAgentCommand): Promise<ClientAgentReceiptPayload> {
    const cached = this.receiptCache.get(cmd.idempotency_key);
    if (cached) return { ...cached, command_id: cmd.command_id };

    const cfg = this.deps.getConfig();
    if (!cfg.enabled) {
      return this.cacheReceipt(cmd.idempotency_key, {
        command_id: cmd.command_id,
        backend: cmd.backend,
        status: 'rejected',
        error: 'local desktop agents are disabled in desktop config',
      });
    }

    try {
      const adaptor = this.getOrCreateAdaptor(cmd.backend);

      if (cmd.op === 'session_open' || cmd.op === 'session_resume') {
        const prior = this.persisted.get(cmd.backend + ':' + cmd.session_id);
        const targetCwd = cmd.cwd || (cmd.op === 'session_resume' && prior?.cwd) || cfg.workspaces[0] || '';
        if (cmd.op === 'session_resume' && (!prior || canonicalPath(targetCwd) !== canonicalPath(prior.cwd))) {
          return this.cacheReceipt(cmd.idempotency_key, { command_id: cmd.command_id, backend: cmd.backend,
            status: 'rejected', error: 'unknown session or workspace changed' });
        }
        if (!isWorkspaceAllowed(targetCwd, cfg.workspaces)) {
          return this.cacheReceipt(cmd.idempotency_key, {
            command_id: cmd.command_id,
            backend: cmd.backend,
            status: 'rejected',
            error: `workspace not in approved whitelist: ${targetCwd || '(empty)'}`,
          });
        }
        try {
          await adaptor.ensureStarted(canonicalPath(targetCwd));
        } catch (error) {
          if (this.adaptors.get(cmd.backend) === adaptor) this.adaptors.delete(cmd.backend);
          throw error;
        }
        if (cfg.requireSubscription && adaptor.isApiKeyBilling()) {
          return this.cacheReceipt(cmd.idempotency_key, {
            command_id: cmd.command_id,
            backend: cmd.backend,
            status: 'rejected',
            error: `backend ${cmd.backend} reported API-key billing; blocked under subscription-only policy`,
          });
        }
        const res =
          cmd.op === 'session_open'
            ? await adaptor.createSession(canonicalPath(targetCwd))
            : await adaptor.resumeSession(cmd.session_id ?? '', canonicalPath(targetCwd));
        this.persisted.set(`${cmd.backend}:${res.session_id}`, {
          backend: cmd.backend,
          session_id: res.session_id,
          cwd: res.cwd,
          updated_at: Date.now(),
        });
        this.savePersisted();
        return this.cacheReceipt(cmd.idempotency_key, {
          command_id: cmd.command_id,
          backend: cmd.backend,
          status: 'ok',
          session_id: res.session_id,
          cwd: res.cwd,
        });
      }

      if (cmd.op === 'prompt') {
        if (!cmd.session_id || !cmd.text) {
          return this.cacheReceipt(cmd.idempotency_key, {
            command_id: cmd.command_id,
            backend: cmd.backend,
            status: 'rejected',
            error: 'prompt requires session_id and text',
          });
        }
        if (cfg.requireSubscription && adaptor.isApiKeyBilling()) {
          return this.cacheReceipt(cmd.idempotency_key, {
            command_id: cmd.command_id,
            backend: cmd.backend,
            status: 'rejected',
            error: `backend ${cmd.backend} reported API-key billing`,
          });
        }
        if (['deepseek', 'workbuddy', 'custom'].includes(cmd.backend)) {
          const id = 'acp:task:' + randomUUID();
          this.activeConfirmIds.add(id);
          try {
            const decision = await this.deps.confirm?.ask(id, 'agent_' + cmd.backend,
              sanitizeCommandForDisplay(redactSecrets(cmd.text)), undefined, 25_000);
            if (decision !== 'allow' || this.adaptors.get(cmd.backend) !== adaptor) {
              return this.cacheReceipt(cmd.idempotency_key, {
                command_id: cmd.command_id, backend: cmd.backend, status: 'rejected', error: 'Local approval required',
              });
            }
          } finally { this.activeConfirmIds.delete(id); }
        }
        const r = adaptor.prompt(cmd.session_id, cmd.text, Boolean(cmd.replace));
        return this.cacheReceipt(cmd.idempotency_key, {
          command_id: cmd.command_id,
          backend: cmd.backend,
          status: r.status,
          session_id: cmd.session_id,
          job_ref: r.job_ref,
          note: r.note,
        });
      }

      if (cmd.op === 'cancel') {
        const st = cmd.session_id ? adaptor.cancel(cmd.session_id, cmd.job_ref) : 'not_found';
        return this.cacheReceipt(cmd.idempotency_key, {
          command_id: cmd.command_id,
          backend: cmd.backend,
          status: st,
          session_id: cmd.session_id ?? undefined,
        });
      }

      if (cmd.op === 'permission_respond') {
        if (!cmd.request_id || !cmd.decision) {
          return this.cacheReceipt(cmd.idempotency_key, {
            command_id: cmd.command_id,
            backend: cmd.backend,
            status: 'rejected',
            error: 'permission_respond requires request_id and decision',
          });
        }
        if (cmd.decision !== 'deny') {
          return this.cacheReceipt(cmd.idempotency_key, {
            command_id: cmd.command_id, backend: cmd.backend, status: 'rejected',
            error: 'Confirm this command on the desktop.',
          });
        }
        const r = adaptor.respondPermission(cmd.request_id, 'deny');
        return this.cacheReceipt(cmd.idempotency_key, {
          command_id: cmd.command_id,
          backend: cmd.backend,
          status: r.status,
          error: r.error,
        });
      }

      return this.cacheReceipt(cmd.idempotency_key, {
        command_id: cmd.command_id,
        backend: cmd.backend,
        status: 'rejected',
        error: `unsupported op ${String(cmd.op)}`,
      });
    } catch (e) {
      return this.cacheReceipt(cmd.idempotency_key, {
        command_id: cmd.command_id,
        backend: cmd.backend,
        status: 'error',
        error: redactSecrets(e instanceof Error ? e.message : String(e)).slice(0, 300),
      });
    }
  }

  /** Emergency kill: cancel all open confirmation cards and terminate all local ACP child processes. */
  async stopAll(): Promise<void> {
    for (const cid of [...this.activeConfirmIds]) {
      this.activeConfirmIds.delete(cid);
      this.deps.confirm?.cancel(cid);
    }
    const closes = [...this.adaptors.values()].map((a) => a.close().catch(() => undefined));
    this.adaptors.clear();
    await Promise.all(closes);
  }
}
