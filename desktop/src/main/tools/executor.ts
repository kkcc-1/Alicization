// Runs one client tool call: platform -> arguments -> policy (allow / ask / off) -> confirmation -> tool -> log.
// The client is the final gatekeeper (protocol §6): `off` answers `denied` without asking; `ask` waits for the
// confirmation card (15 s, no answer = `timeout`); "总是允许" switches the policy to `allow`.
import type { ConfirmDecision, ConfirmRequest, ToolCallLog } from '@shared/api';
import type { ClientToolCall, ToolOutcome } from '@shared/client-tools';
import type { ToolPolicy } from '@shared/config';
import { redact, truncateDeep } from '@shared/redact';
import { checkArguments, isToolSupported, toolSpec } from '@shared/tools-spec';
import type { JsonlWriter } from '../jsonl';
import { describeCall, type ToolContext, type ToolImpl } from './impls';

export const CONFIRM_TIMEOUT_MS = 15_000;

export type ConfirmOutcome = ConfirmDecision | 'timeout' | 'cancelled';

/** Pending confirmation cards; the confirm window renders `list()` and answers through respond(). */
export class ConfirmBroker {
  private pending = new Map<string, { req: ConfirmRequest; resolve: (d: ConfirmOutcome) => void; timer: unknown }>();
  private listeners = new Set<(reqs: ConfirmRequest[]) => void>();

  constructor(
    private readonly setTimer: (fn: () => void, ms: number) => unknown = (fn, ms) => setTimeout(fn, ms),
    private readonly clearTimer: (t: unknown) => void = (t) => clearTimeout(t as ReturnType<typeof setTimeout>),
    private readonly now: () => number = () => Date.now(),
  ) {}

  ask(id: string, tool: string, summary: string, detail: string | undefined, timeoutMs = CONFIRM_TIMEOUT_MS): Promise<ConfirmOutcome> {
    return new Promise((resolve) => {
      const req: ConfirmRequest = { id, tool, summary, detail, createdAt: this.now(), timeoutMs };
      const timer = this.setTimer(() => this.settle(id, 'timeout'), timeoutMs);
      this.pending.set(id, { req, resolve, timer });
      this.emit();
    });
  }

  /** Answer a card. Unknown / already settled ids are ignored (returns false). */
  respond(id: string, decision: ConfirmDecision): boolean {
    if (decision === 'task' && this.pending.get(id)?.req.tool !== 'agent_codex_app') return false;
    return this.settle(id, decision);
  }

  /** Close one card (server withdrew the call, §4b). True when it was still waiting. */
  cancel(id: string): boolean {
    return this.settle(id, 'cancelled');
  }

  has(id: string): boolean {
    return this.pending.has(id);
  }

  // ACP prompts belong to the long-lived agent host, independent of voice reconnections.
  cancelTools(): number {
    const ids = [...this.pending.keys()].filter(id => !id.startsWith('acp:'));
    for (const id of ids) this.settle(id, 'cancelled');
    return ids.length;
  }

  list(): ConfirmRequest[] {
    return [...this.pending.values()].map((p) => p.req);
  }

  onChange(cb: (reqs: ConfirmRequest[]) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  private settle(id: string, d: ConfirmOutcome): boolean {
    const p = this.pending.get(id);
    if (!p) return false;
    this.pending.delete(id);
    this.clearTimer(p.timer);
    p.resolve(d);
    this.emit();
    return true;
  }

  private emit(): void {
    const l = this.list();
    for (const cb of this.listeners) cb(l);
  }
}

export interface ExecutorDeps {
  platform: NodeJS.Platform;
  impls: Record<string, ToolImpl>;
  ctx: () => ToolContext;
  getPolicy: (name: string) => ToolPolicy;
  setPolicy: (name: string, p: ToolPolicy) => void;
  confirm: ConfirmBroker;
  log: JsonlWriter;
  onError?: (callId: string, tool: string, error: string) => void;
  now?: () => number;
}

const RECENT = 50;

export class ToolExecutor {
  private recentCalls: ToolCallLog[] = [];
  /** calls in flight: waiting for the confirmation card, or running the tool */
  private inflight = new Map<string, 'confirm' | 'running'>();
  /** server cancel reasons (client_tool.cancel) by call id */
  private withdrawn = new Map<string, string>();

  constructor(private readonly d: ExecutorDeps) {
    for (const r of d.log.tail(RECENT)) this.recentCalls.push(r as unknown as ToolCallLog);
  }

  recent(): ToolCallLog[] {
    return [...this.recentCalls].reverse();
  }

  /**
   * client_tool.cancel (§4b): a call still waiting for confirmation is closed and never runs; a running one finishes
   * normally; anything else is only logged. Returns whether a confirmation card was waiting.
   */
  cancel(callId: string, reason: string): { wasWaiting: boolean; state: 'waiting_confirmation' | 'running' | 'not_pending' } {
    const st = this.inflight.get(callId);
    let wasWaiting = false;
    if (st === 'confirm') {
      this.withdrawn.set(callId, reason);
      wasWaiting = this.d.confirm.cancel(callId);
    }
    const state = wasWaiting ? 'waiting_confirmation' : st === 'running' ? 'running' : 'not_pending';
    this.d.log.append({ ts: new Date().toISOString(), event: 'cancel', call_id: callId, reason, state });
    return { wasWaiting, state };
  }

  async run(call: ClientToolCall): Promise<ToolOutcome> {
    const now = this.d.now ?? (() => Date.now());
    const t0 = now();
    if (call.call_id.startsWith('acp:')) return { status: 'denied', data: {}, error: 'reserved confirmation id' };
    const spec = toolSpec(call.name);
    let policy: ToolPolicy | 'unknown' = 'unknown';
    let decision: ToolCallLog['decision'] = 'n/a';
    let out: ToolOutcome;
    try {
      if (spec) policy = this.d.getPolicy(call.name);
      if (!spec || !this.d.impls[call.name]) {
        out = { status: 'unavailable', data: {}, error: `unknown tool ${call.name} on this client` };
      } else if (!isToolSupported(spec, this.d.platform)) {
        out = { status: 'unavailable', data: {}, error: `${call.name} is not available on this computer (${this.d.platform}); it works on ${spec.platforms.join(', ')}` };
      } else {
        const bad = checkArguments(spec, call.arguments);
        if (policy === 'off') {
          decision = 'policy_off';
          out = { status: 'denied', data: {}, error: 'the user declined (this tool is turned off on this computer)' };
        } else if (bad) {
          out = { status: 'error', data: {}, error: `bad arguments: ${bad}` };
        } else {
          let go = policy === 'allow';
          if (policy === 'allow') decision = 'auto';
          if (policy === 'ask') {
            const { summary, detail } = describeCall(call.name, call.arguments);
            this.inflight.set(call.call_id, 'confirm');
            const d = await this.d.confirm.ask(call.call_id, call.name, summary, detail);
            decision = d === 'task' ? 'deny' : d;
            if (d === 'always') this.d.setPolicy(call.name, 'allow');
            go = d === 'allow' || d === 'always';
            if (!go) {
              const why = this.withdrawn.get(call.call_id);
              out =
                d === 'timeout'
                  ? { status: 'timeout', data: {}, error: 'the user did not answer the confirmation in time' }
                  : d === 'cancelled' && why
                    ? { status: 'unavailable', data: {}, error: `withdrawn by the server (${why}) before the user answered`, withdrawn: true }
                    : d === 'cancelled'
                      ? { status: 'unavailable', data: {}, error: 'the connection ended before the user answered' }
                      : { status: 'denied', data: {}, error: 'the user declined' };
            }
          }
          if (go) {
            this.inflight.set(call.call_id, 'running');
            out = await this.d.impls[call.name](call.arguments, this.d.ctx());
          }
        }
      }
    } catch (e) {
      out = { status: 'error', data: {}, error: e instanceof Error ? e.message : String(e) };
    } finally {
      this.inflight.delete(call.call_id);
    }
    out ??= { status: 'error', data: {}, error: 'no result' };
    const withdrawnReason = this.withdrawn.get(call.call_id);
    this.withdrawn.delete(call.call_id);
    const ms = now() - t0;
    const rec: ToolCallLog = {
      ts: new Date(t0).toISOString(),
      call_id: call.call_id,
      tool: call.name,
      args: truncateDeep(redact(call.arguments), 200),
      policy,
      decision,
      status: out.status,
      ms,
      error: out.error,
      late: ms > call.timeout_ms ? true : undefined,
    };
    this.d.log.append({
      ...rec,
      turn_id: call.turn_id,
      response_id: call.response_id,
      timeout_ms: call.timeout_ms,
      ...(withdrawnReason ? { withdrawn: withdrawnReason } : {}),
    });
    this.recentCalls.push(rec);
    if (this.recentCalls.length > RECENT) this.recentCalls.splice(0, this.recentCalls.length - RECENT);
    if (out.status === 'error') this.d.onError?.(call.call_id, call.name, out.error ?? '');
    return out;
  }
}
