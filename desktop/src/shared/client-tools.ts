// Client tools protocol v1 (client side). The contract is fixed by protocol-client-tools.md; field names, event names
// and values below must not change.
//
//   server -> client  session.created.extra (flattened onto the event) / GET /api/info:
//                       "features": ["client_tools"],
//                       "client_tools": {version: 1, max_tools: 24, timeout_s: 20, max_result_bytes: 16384, name_prefix: "desktop_"}
//   client -> server  session.update {client_tools: {version: 1, tools: [{name, description, parameters, timeout_s?}]}}
//                       (only after the feature was seen; every send replaces the set; [] or null clears it)
//   server -> client  client_tool.call {call_id, name, arguments, turn_id, response_id, timeout_ms}
//   client -> server  client_tool.result {instance_id, call_id, status: ok|error|denied|timeout|unavailable, data: {}, error}
//   server -> client  client_tool.cancel {call_id, reason: timeout|reply_cancelled|closing}   (§4b)
//                       still waiting for the user's confirmation -> close the card, do NOT run, send nothing;
//                       already running -> finish and send the result as usual (the server logs it as late);
//                       already answered / unknown -> ignore. Every cancel is logged (tools.jsonl).
// §4c: the capability block of session.created is flat on the event (also accepted under `extra`); GET /api/info is
// new (404 = older server without computer control); the server renames `status` / `error` keys inside result data.

import type { ToolSpec } from './tools-spec';

export const CLIENT_TOOLS_FEATURE = 'client_tools';
export const CLIENT_TOOLS_VERSION = 1;
export const TOOL_NAME_RE = /^desktop_[a-z0-9_]{1,48}$/;
export const MAX_DESCRIPTION = 600;
export const MAX_PARAMETERS_BYTES = 4096;

export type ClientToolStatus = 'ok' | 'error' | 'denied' | 'timeout' | 'unavailable';
export const CLIENT_TOOL_STATUSES: readonly ClientToolStatus[] = ['ok', 'error', 'denied', 'timeout', 'unavailable'];

export interface ClientToolsParams {
  version: number;
  max_tools: number;
  timeout_s: number;
  max_result_bytes: number;
  name_prefix: string;
}

export const DEFAULT_PARAMS: ClientToolsParams = {
  version: 1,
  max_tools: 24,
  timeout_s: 20,
  max_result_bytes: 16384,
  name_prefix: 'desktop_',
};

export interface ToolDeclaration {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  timeout_s?: number;
}

export interface ClientToolCall {
  call_id: string;
  name: string;
  arguments: Record<string, unknown>;
  turn_id: string | null;
  response_id: string | null;
  timeout_ms: number;
  instance_id: string | null;
}

export interface ClientToolResultMsg {
  type: 'client_tool.result';
  instance_id: string;
  call_id: string;
  status: ClientToolStatus;
  data: Record<string, unknown>;
  error: string | null;
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

/** byte length of a string as UTF-8 (no TextEncoder dependency issues in either runtime) */
export function utf8Bytes(s: string): number {
  let n = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c < 0x80) n += 1;
    else if (c < 0x800) n += 2;
    else if (c >= 0xd800 && c <= 0xdbff) { n += 4; i++; }
    else n += 3;
  }
  return n;
}

/**
 * Feature detection from `session.created` (extra fields are flattened onto the event by the server's encoder; a
 * nested `extra` object is accepted too) or from the GET /api/info body. Returns null when the server does not
 * announce client tools.
 */
export function detectClientTools(ev: unknown): ClientToolsParams | null {
  if (!isObj(ev)) return null;
  const extra = isObj(ev.extra) ? ev.extra : {};
  const features = Array.isArray(ev.features) ? ev.features : Array.isArray(extra.features) ? extra.features : [];
  if (!features.includes(CLIENT_TOOLS_FEATURE)) return null;
  const p = isObj(ev.client_tools) ? ev.client_tools : isObj(extra.client_tools) ? extra.client_tools : {};
  const num = (v: unknown, d: number, lo: number, hi: number) =>
    typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi ? v : d;
  return {
    version: num(p.version, DEFAULT_PARAMS.version, 1, 1000),
    max_tools: num(p.max_tools, DEFAULT_PARAMS.max_tools, 0, 1000),
    timeout_s: num(p.timeout_s, DEFAULT_PARAMS.timeout_s, 1, 600),
    max_result_bytes: num(p.max_result_bytes, DEFAULT_PARAMS.max_result_bytes, 256, 16 * 1024 * 1024),
    name_prefix: typeof p.name_prefix === 'string' ? p.name_prefix : DEFAULT_PARAMS.name_prefix,
  };
}

export function featuresOf(ev: unknown): string[] {
  if (!isObj(ev)) return [];
  const extra = isObj(ev.extra) ? ev.extra : {};
  const f = Array.isArray(ev.features) ? ev.features : Array.isArray(extra.features) ? extra.features : [];
  return f.filter((x): x is string => typeof x === 'string');
}

/** Turn local tool specs into protocol declarations. */
export function declarationsFor(specs: ToolSpec[]): ToolDeclaration[] {
  return specs.map((s) => ({ name: s.name, description: s.description, parameters: s.parameters, timeout_s: s.timeoutS }));
}

/** Validate a declaration list with the same rules as the server (§2). Returns the problems (empty = valid). */
export function validateDeclarations(tools: ToolDeclaration[], params: ClientToolsParams = DEFAULT_PARAMS): string[] {
  const errs: string[] = [];
  if (tools.length > params.max_tools) errs.push(`too many tools: ${tools.length} > ${params.max_tools}`);
  const seen = new Set<string>();
  for (const t of tools) {
    if (typeof t.name !== 'string' || !TOOL_NAME_RE.test(t.name)) errs.push(`bad name: ${String(t.name)}`);
    else if (params.name_prefix && !t.name.startsWith(params.name_prefix)) errs.push(`name without prefix: ${t.name}`);
    if (seen.has(t.name)) errs.push(`duplicate name: ${t.name}`);
    seen.add(t.name);
    if (typeof t.description !== 'string' || t.description.length > MAX_DESCRIPTION) errs.push(`description too long: ${t.name}`);
    if (!isObj(t.parameters) || t.parameters.type !== 'object') errs.push(`parameters must be an object schema: ${t.name}`);
    else if (utf8Bytes(JSON.stringify(t.parameters)) > MAX_PARAMETERS_BYTES) errs.push(`parameters too large: ${t.name}`);
    if (t.timeout_s !== undefined && !(Number.isInteger(t.timeout_s) && t.timeout_s >= 1 && t.timeout_s <= 60)) {
      errs.push(`timeout_s out of range: ${t.name}`);
    }
  }
  return errs;
}

/** The session.update that (re)declares the tool set. `tools: []` clears it. */
export function buildClientToolsUpdate(instanceId: string, tools: ToolDeclaration[]): Record<string, unknown> {
  return { type: 'session.update', instance_id: instanceId, client_tools: { version: CLIENT_TOOLS_VERSION, tools } };
}

export type ParsedCall = { ok: true; call: ClientToolCall } | { ok: false; error: string; callId: string | null };

export type CancelReason = 'timeout' | 'reply_cancelled' | 'closing';
export const CANCEL_REASONS: readonly CancelReason[] = ['timeout', 'reply_cancelled', 'closing'];

/** Parse a `client_tool.cancel` event (§4b). Unknown reasons are kept as given (logged), never fatal. */
export function parseClientToolCancel(ev: unknown): { ok: true; callId: string; reason: string } | { ok: false; error: string } {
  if (!isObj(ev) || ev.type !== 'client_tool.cancel') return { ok: false, error: 'not a client_tool.cancel' };
  if (typeof ev.call_id !== 'string' || !ev.call_id) return { ok: false, error: 'missing call_id' };
  return { ok: true, callId: ev.call_id, reason: typeof ev.reason === 'string' ? ev.reason : 'unknown' };
}

/** Parse a `client_tool.call` event (§3). The server already checked the arguments against the schema. */
export function parseClientToolCall(ev: unknown, defaultTimeoutS = DEFAULT_PARAMS.timeout_s): ParsedCall {
  if (!isObj(ev) || ev.type !== 'client_tool.call') return { ok: false, error: 'not a client_tool.call', callId: null };
  const callId = typeof ev.call_id === 'string' && ev.call_id ? ev.call_id : null;
  if (!callId) return { ok: false, error: 'missing call_id', callId: null };
  if (typeof ev.name !== 'string' || !ev.name) return { ok: false, error: 'missing name', callId };
  const args = ev.arguments === undefined || ev.arguments === null ? {} : ev.arguments;
  if (!isObj(args)) return { ok: false, error: 'arguments must be an object', callId };
  const t = typeof ev.timeout_ms === 'number' && Number.isFinite(ev.timeout_ms) && ev.timeout_ms > 0 ? ev.timeout_ms : defaultTimeoutS * 1000;
  return {
    ok: true,
    call: {
      call_id: callId,
      name: ev.name,
      arguments: args,
      turn_id: typeof ev.turn_id === 'string' ? ev.turn_id : null,
      response_id: typeof ev.response_id === 'string' ? ev.response_id : null,
      timeout_ms: Math.min(t, 600_000),
      instance_id: typeof ev.instance_id === 'string' ? ev.instance_id : null,
    },
  };
}

/** Build a `client_tool.result` (§4). `data` must be a JSON object; anything else is wrapped. */
export function buildClientToolResult(
  instanceId: string,
  callId: string,
  status: ClientToolStatus,
  data: unknown,
  error: string | null,
): ClientToolResultMsg {
  if (!CLIENT_TOOL_STATUSES.includes(status)) throw new Error(`bad status ${status}`);
  const obj = data === undefined || data === null ? {} : isObj(data) ? data : { value: data };
  return { type: 'client_tool.result', instance_id: instanceId, call_id: callId, status, data: obj, error: error ?? null };
}

// ---------------------------------------------------------------- per-connection call bookkeeping

export interface ToolOutcome {
  status: ClientToolStatus;
  data: Record<string, unknown>;
  error: string | null;
  /** local only (never sent): the server withdrew the call while its confirmation was open, the tool did not run */
  withdrawn?: boolean;
}

export interface BrokerDeps {
  /** run the tool (policy, confirmation, execution) - lives in the main process */
  execute: (call: ClientToolCall) => Promise<ToolOutcome>;
  /**
   * The server withdrew a call (§4b). Closes its confirmation card if it is still waiting (the tool then never runs)
   * and logs the cancel; resolves whether a card was waiting.
   */
  cancelPending?: (callId: string, reason: string) => Promise<{ wasWaiting: boolean }>;
  /** send a JSON event on the current socket; false when it could not be sent */
  send: (msg: ClientToolResultMsg) => boolean;
  /** current session instance id (null while disconnected) */
  instanceId: () => string | null;
  /** diagnostics */
  log?: (kind: BrokerLogKind, detail: Record<string, unknown>) => void;
  now?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (t: unknown) => void;
}

export type BrokerLogKind = 'call' | 'result' | 'late' | 'duplicate' | 'bad_call' | 'dropped' | 'unknown_call' | 'cancel' | 'cancelled';

interface Pending {
  call: ClientToolCall;
  startedAt: number;
  instanceId: string;
  timer: unknown;
  expired: boolean;
  /** set by client_tool.cancel */
  cancelReason: string | null;
  /** the cancel closed a waiting confirmation: the tool did not run and nothing is sent */
  suppress: boolean;
}

/**
 * Tracks the calls of one WebSocket session: each call gets exactly one result; a duplicate call_id is ignored; when
 * the server deadline (timeout_ms) has passed, the server already resolved the call as `timeout`, so a result that
 * finishes later is dropped and logged as late (the server would discard it anyway, §4); on disconnect every pending
 * call ends at once (the server ends them as `unavailable`) and their results are dropped.
 */
export class ClientToolBroker {
  private pending = new Map<string, Pending>();
  private finished = new Set<string>();
  private readonly deps: Required<Omit<BrokerDeps, 'log' | 'cancelPending'>> & Pick<BrokerDeps, 'log' | 'cancelPending'>;
  private params: ClientToolsParams = DEFAULT_PARAMS;

  constructor(deps: BrokerDeps) {
    this.deps = {
      now: () => Date.now(),
      setTimer: (fn, ms) => setTimeout(fn, ms),
      clearTimer: (t) => clearTimeout(t as ReturnType<typeof setTimeout>),
      ...deps,
    };
  }

  setParams(p: ClientToolsParams): void {
    this.params = p;
  }

  get pendingIds(): string[] {
    return [...this.pending.keys()];
  }

  /** Handle a raw `client_tool.call` event. Returns the promise of the send (for tests). */
  handle(ev: unknown): Promise<void> {
    const parsed = parseClientToolCall(ev, this.params.timeout_s);
    if (!parsed.ok) {
      this.deps.log?.('bad_call', { error: parsed.error, call_id: parsed.callId });
      // A call we cannot parse but can identify still gets an answer, so the brain is not left waiting.
      const inst = this.deps.instanceId();
      if (parsed.callId && inst && !this.finished.has(parsed.callId) && !this.pending.has(parsed.callId)) {
        this.finished.add(parsed.callId);
        this.deps.send(buildClientToolResult(inst, parsed.callId, 'error', {}, `bad call: ${parsed.error}`));
      }
      return Promise.resolve();
    }
    const call = parsed.call;
    if (this.pending.has(call.call_id) || this.finished.has(call.call_id)) {
      this.deps.log?.('duplicate', { call_id: call.call_id });
      return Promise.resolve();
    }
    const inst = this.deps.instanceId();
    if (!inst) {
      this.deps.log?.('dropped', { call_id: call.call_id, reason: 'no session' });
      return Promise.resolve();
    }
    const p: Pending = { call, startedAt: this.deps.now(), instanceId: inst, timer: null, expired: false, cancelReason: null, suppress: false };
    p.timer = this.deps.setTimer(() => {
      p.expired = true;
      this.deps.log?.('late', { call_id: call.call_id, reason: 'server deadline passed', timeout_ms: call.timeout_ms });
    }, call.timeout_ms);
    this.pending.set(call.call_id, p);
    this.deps.log?.('call', { call_id: call.call_id, name: call.name });

    return this.deps
      .execute(call)
      .catch((e: unknown): ToolOutcome => ({ status: 'error', data: {}, error: e instanceof Error ? e.message : String(e) }))
      .then((out) => this.finish(call.call_id, out));
  }

  private finish(callId: string, out: ToolOutcome): void {
    const p = this.pending.get(callId);
    if (!p) {
      // already ended by a disconnect
      this.deps.log?.('unknown_call', { call_id: callId, status: out.status });
      return;
    }
    this.pending.delete(callId);
    this.finished.add(callId);
    this.deps.clearTimer(p.timer);
    const ms = this.deps.now() - p.startedAt;
    if (p.suppress || (p.cancelReason !== null && out.withdrawn)) {
      this.deps.log?.('cancelled', { call_id: callId, reason: p.cancelReason, ms, sent: false });
      return;
    }
    if (p.expired) {
      this.deps.log?.('late', { call_id: callId, status: out.status, ms, sent: false });
      return;
    }
    const inst = this.deps.instanceId();
    if (!inst || inst !== p.instanceId) {
      this.deps.log?.('dropped', { call_id: callId, reason: 'session changed', ms });
      return;
    }
    const ok = this.deps.send(buildClientToolResult(inst, callId, out.status, out.data, out.error));
    this.deps.log?.('result', { call_id: callId, status: out.status, ms, sent: ok });
  }

  /**
   * Handle a raw `client_tool.cancel` event (§4b). Waiting for confirmation -> the card closes and the tool never
   * runs (no result is sent); running -> it finishes and its result is sent as usual; answered / unknown -> ignored.
   */
  async handleCancel(ev: unknown): Promise<'closed_confirmation' | 'running' | 'ignored'> {
    const parsed = parseClientToolCancel(ev);
    if (!parsed.ok) {
      this.deps.log?.('bad_call', { error: parsed.error });
      return 'ignored';
    }
    const p = this.pending.get(parsed.callId);
    if (!p) {
      this.deps.log?.('cancel', { call_id: parsed.callId, reason: parsed.reason, state: this.finished.has(parsed.callId) ? 'answered' : 'unknown' });
      if (this.deps.cancelPending) await this.deps.cancelPending(parsed.callId, parsed.reason).catch(() => undefined);
      return 'ignored';
    }
    p.cancelReason = parsed.reason; // set before the await: the withdrawn outcome may come back first
    const r = this.deps.cancelPending ? await this.deps.cancelPending(parsed.callId, parsed.reason).catch(() => ({ wasWaiting: false })) : { wasWaiting: false };
    if (r.wasWaiting) p.suppress = true;
    this.deps.log?.('cancel', { call_id: parsed.callId, reason: parsed.reason, state: r.wasWaiting ? 'waiting_confirmation' : 'running' });
    return r.wasWaiting ? 'closed_confirmation' : 'running';
  }

  /** The socket closed: every pending call is over (the server answers them `unavailable`). */
  disconnect(): string[] {
    const ids = [...this.pending.keys()];
    for (const [id, p] of this.pending) {
      this.deps.clearTimer(p.timer);
      this.finished.add(id);
      this.deps.log?.('dropped', { call_id: id, reason: 'disconnected' });
    }
    this.pending.clear();
    return ids;
  }

  /** Forget finished ids (bounded memory for long sessions). */
  trim(max = 500): void {
    if (this.finished.size <= max) return;
    const keep = [...this.finished].slice(-max);
    this.finished = new Set(keep);
  }
}
