// Desktop client agents protocol v1 (`client_agent.*`), decoupled from synchronous `client_tools`.
// Mirrors `src/alicization/serving/protocol.py` on the server byte-for-byte.

export const CLIENT_AGENTS_FEATURE = 'client_agents';
export const CLIENT_AGENTS_VERSION = 1;

export const CLIENT_AGENT_OPS = ['session_open', 'session_resume', 'prompt', 'cancel', 'permission_respond'] as const;
export type ClientAgentOp = (typeof CLIENT_AGENT_OPS)[number];

export const CLIENT_AGENT_EVENT_TYPES = [
  'turn_started',
  'activity',
  'progress',
  'permission_request',
  'permission_resolved',
  'turn_complete',
  'turn_error',
  'session_closed',
] as const;
export type ClientAgentEventType = (typeof CLIENT_AGENT_EVENT_TYPES)[number];

export interface ClientAgentsParams {
  version: number;
  max_backends: number;
}

export interface ClientAgentBackendDecl {
  name: string;
  available: boolean;
  auth_kind?: string | null;
  workspaces?: string[];
}

export interface ClientAgentSessionSummary {
  backend: string;
  session_id: string;
  cwd: string;
  state: 'idle' | 'busy' | 'closed';
}

export interface ClientAgentCommand {
  command_id: string;
  idempotency_key: string;
  op: ClientAgentOp;
  backend: string;
  session_id?: string | null;
  cwd?: string | null;
  text?: string | null;
  replace?: boolean;
  job_ref?: string | null;
  request_id?: string | null;
  decision?: 'allow' | 'deny' | null;
  instance_id?: string | null;
}

export interface ClientAgentHelloMsg {
  type: 'client_agent.hello';
  instance_id: string;
  device_id: string;
  backends: ClientAgentBackendDecl[];
  active_sessions: ClientAgentSessionSummary[];
  last_event_seq: number;
  boot_id?: string;
}

export interface ClientAgentHelloAck {
  device_id: string;
  acked_seq: number;
  backends: string[];
  boot_id: string | null;
  instance_id: string | null;
}

export interface ClientAgentReceiptMsg {
  type: 'client_agent.receipt';
  instance_id: string;
  command_id: string;
  backend: string;
  status: string;
  session_id?: string;
  job_ref?: string;
  cwd?: string;
  note?: string;
  error?: string;
}

export interface ClientAgentEventMsg {
  type: 'client_agent.event';
  instance_id: string;
  seq: number;
  backend: string;
  event_type: ClientAgentEventType;
  session_id?: string;
  job_ref?: string;
  payload?: Record<string, unknown>;
}

export interface ClientAgentReceiptPayload {
  command_id: string;
  backend: string;
  status: string;
  session_id?: string;
  job_ref?: string;
  cwd?: string;
  note?: string;
  error?: string;
}

export interface ClientAgentEventPayload {
  seq: number;
  backend: string;
  event_type: ClientAgentEventType;
  session_id?: string;
  job_ref?: string;
  payload?: Record<string, unknown>;
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

/** Feature detection from `session.created` or `GET /api/info`. Returns null when server does not advertise `client_agents`. */
export function detectClientAgents(ev: unknown): ClientAgentsParams | null {
  if (!isObj(ev)) return null;
  const extra = isObj(ev.extra) ? ev.extra : {};
  const features = Array.isArray(ev.features) ? ev.features : Array.isArray(extra.features) ? extra.features : [];
  if (!features.includes(CLIENT_AGENTS_FEATURE)) return null;
  const raw = isObj(ev.client_agents) ? ev.client_agents : isObj(extra.client_agents) ? extra.client_agents : {};
  if (raw.version !== undefined && raw.version !== CLIENT_AGENTS_VERSION) return null;
  const num = (v: unknown, d: number, lo: number, hi: number) =>
    typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi ? Math.round(v) : d;
  return {
    version: num(raw.version, CLIENT_AGENTS_VERSION, 1, 1000),
    max_backends: num(raw.max_backends, 8, 1, 32),
  };
}

export type ParsedClientAgentCommand =
  | { ok: true; command: ClientAgentCommand }
  | { ok: false; error: string; commandId: string | null; backend: string | null };

export function parseClientAgentCommand(ev: unknown): ParsedClientAgentCommand {
  if (!isObj(ev) || ev.type !== 'client_agent.command') {
    return { ok: false, error: 'not a client_agent.command', commandId: null, backend: null };
  }
  const commandId = typeof ev.command_id === 'string' && ev.command_id ? ev.command_id : null;
  const backend = typeof ev.backend === 'string' && ev.backend ? ev.backend : null;
  if (!commandId) return { ok: false, error: 'missing command_id', commandId: null, backend };
  if (!backend) return { ok: false, error: 'missing backend', commandId, backend: null };
  const op = ev.op;
  if (typeof op !== 'string' || !(CLIENT_AGENT_OPS as readonly string[]).includes(op)) {
    return { ok: false, error: `unknown op ${String(op)}`, commandId, backend };
  }
  const decision =
    ev.decision === 'allow' || ev.decision === 'deny' ? ev.decision : ev.decision === undefined || ev.decision === null ? null : null;
  if (op === 'permission_respond' && decision === null) {
    return { ok: false, error: 'permission_respond requires decision allow or deny', commandId, backend };
  }
  return {
    ok: true,
    command: {
      command_id: commandId,
      idempotency_key: typeof ev.idempotency_key === 'string' && ev.idempotency_key ? ev.idempotency_key : commandId,
      op: op as ClientAgentOp,
      backend,
      session_id: typeof ev.session_id === 'string' ? ev.session_id : null,
      cwd: typeof ev.cwd === 'string' ? ev.cwd : null,
      text: typeof ev.text === 'string' ? ev.text : null,
      replace: typeof ev.replace === 'boolean' ? ev.replace : false,
      job_ref: typeof ev.job_ref === 'string' ? ev.job_ref : null,
      request_id: typeof ev.request_id === 'string' ? ev.request_id : null,
      decision,
      instance_id: typeof ev.instance_id === 'string' ? ev.instance_id : null,
    },
  };
}

export function parseClientAgentHelloAck(ev: unknown): ClientAgentHelloAck | null {
  if (!isObj(ev) || ev.type !== 'client_agent.hello_ack') return null;
  const deviceId = typeof ev.device_id === 'string' && ev.device_id ? ev.device_id : null;
  if (!deviceId) return null;
  const ackedSeq = typeof ev.acked_seq === 'number' && Number.isFinite(ev.acked_seq) && ev.acked_seq >= 0 ? Math.floor(ev.acked_seq) : 0;
  const backends = Array.isArray(ev.backends) ? ev.backends.filter((b): b is string => typeof b === 'string') : [];
  return {
    device_id: deviceId,
    acked_seq: ackedSeq,
    backends,
    boot_id: typeof ev.boot_id === 'string' ? ev.boot_id : null,
    instance_id: typeof ev.instance_id === 'string' ? ev.instance_id : null,
  };
}

export function buildClientAgentHello(
  instanceId: string,
  deviceId: string,
  backends: ClientAgentBackendDecl[],
  activeSessions: ClientAgentSessionSummary[],
  lastEventSeq: number,
  bootId?: string,
): ClientAgentHelloMsg {
  const msg: ClientAgentHelloMsg = {
    type: 'client_agent.hello',
    instance_id: instanceId,
    device_id: deviceId,
    backends,
    active_sessions: activeSessions,
    last_event_seq: lastEventSeq,
  };
  if (bootId) msg.boot_id = bootId;
  return msg;
}

export function buildClientAgentReceipt(instanceId: string, receipt: ClientAgentReceiptPayload): ClientAgentReceiptMsg {
  const msg: ClientAgentReceiptMsg = {
    type: 'client_agent.receipt',
    instance_id: instanceId,
    command_id: receipt.command_id,
    backend: receipt.backend,
    status: receipt.status,
  };
  if (receipt.session_id !== undefined) msg.session_id = receipt.session_id;
  if (receipt.job_ref !== undefined) msg.job_ref = receipt.job_ref;
  if (receipt.cwd !== undefined) msg.cwd = receipt.cwd;
  if (receipt.note !== undefined) msg.note = receipt.note;
  if (receipt.error !== undefined) msg.error = receipt.error;
  return msg;
}

export function buildClientAgentEvent(instanceId: string, ev: ClientAgentEventPayload): ClientAgentEventMsg {
  const msg: ClientAgentEventMsg = {
    type: 'client_agent.event',
    instance_id: instanceId,
    seq: ev.seq,
    backend: ev.backend,
    event_type: ev.event_type,
  };
  if (ev.session_id !== undefined) msg.session_id = ev.session_id;
  if (ev.job_ref !== undefined) msg.job_ref = ev.job_ref;
  if (ev.payload !== undefined) msg.payload = ev.payload;
  return msg;
}
