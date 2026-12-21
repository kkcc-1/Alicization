// "开发调试：把详细日志自动发到服务器" (config logging.uploadToServer, default on while the app is in development).
// The pet window records a client timeline (mic settings actually applied, arrival of the key server events with
// their text, local playback start / end / cut, stop-button presses, settings switches, errors); each event is
// written to the local session-YYYYMMDD.jsonl and, here, queued and POSTed to the server the app is connected to
// (POST /api/devlog, behind the same login cookie), where it lands next to the server's own session log.
//
//   * batches: every 3 s, or at once when 200 events are waiting; one request per server session id (events recorded
//     before a session existed go with the session that follows them, else the latest one; with no session at all
//     after 30 s, under the app's run id);
//   * failures: retried after 1 / 2 / 5 / 10 s (then every 10 s); at most 5,000 events are kept in memory, the
//     oldest are dropped and a "devlog.dropped" record says how many;
//   * a server without the route (/info lists no "devlog", or the POST answers 404): nothing is sent, the local file
//     still gets everything; checked again on the next session.created / every 5 minutes;
//   * the server's reply carries its clock (server_ms): a "clock.sync" record (offset + round trip) lets
//     scripts/session_timeline.py put the client times on the server clock.
// Only the server the user configured ever receives anything (its origin, its own cookie). No password is sent.
import type { HttpTransport } from './http';
import type { ServerEndpoint, SessionCookie } from './server-client';

export const FLUSH_INTERVAL_MS = 3000;
export const BATCH_EVENTS = 200;
export const MAX_QUEUED = 5000;
export const BACKOFF_MS = [1000, 2000, 5000, 10000];
export const ORPHAN_WAIT_MS = 30_000;
export const MAX_REQUEST_BYTES = 480 * 1024; // the server takes 512 KB
export const MAX_EVENT_BYTES = 16 * 1024;
export const RECHECK_MS = 5 * 60_000;
export const SYNC_EVERY_MS = 30_000;
const ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

export interface DevlogEvent {
  /** client epoch ms */
  ts: number;
  kind: string;
  /** the server session id current when it was recorded (null before the first session) */
  session_id?: string | null;
  [k: string]: unknown;
}

export interface DevlogStatus {
  enabled: boolean;
  supported: boolean | null;
  queued: number;
  uploaded: number;
  dropped: number;
  lastError: string | null;
  lastUploadAt: number | null;
  clientSession: string;
}

export interface DevlogDeps {
  http: HttpTransport;
  /** the configured server (null = not configured / not server mode) */
  endpoint: () => ServerEndpoint | null;
  cookie: () => SessionCookie | null;
  /** logging.uploadToServer */
  enabled: () => boolean;
  appVersion: string;
  /** this run of the app: [A-Za-z0-9_-]{1,64} */
  clientSession: string;
  /** the local copy (session-YYYYMMDD.jsonl) */
  local: (ev: DevlogEvent) => void;
  warn?: (msg: string) => void;
  now?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (t: unknown) => void;
}

export function newClientSession(rand: () => number = Math.random, now = Date.now()): string {
  const hex = Array.from({ length: 8 }, () => Math.floor(rand() * 16).toString(16)).join('');
  return `run-${now.toString(36)}-${hex}`;
}

/** Keep an event small and JSON-safe: drop functions, cap long strings, refuse what still does not fit. */
export function cleanEvent(raw: unknown, now: number): DevlogEvent | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.kind !== 'string' || !r.kind || r.kind.length > 64) return null;
  const out: DevlogEvent = { ts: typeof r.ts === 'number' && Number.isFinite(r.ts) ? r.ts : now, kind: r.kind };
  for (const [k, v] of Object.entries(r)) {
    if (k === 'ts' || k === 'kind' || typeof v === 'function' || v === undefined) continue;
    out[k] = typeof v === 'string' && v.length > 4000 ? `${v.slice(0, 4000)}…` : v;
  }
  try {
    const n = JSON.stringify(out).length;
    if (n > MAX_EVENT_BYTES) return { ts: out.ts, kind: out.kind, session_id: out.session_id ?? null, truncated: n };
  } catch {
    return { ts: out.ts, kind: out.kind, session_id: (out.session_id as string | null) ?? null, unserialisable: true };
  }
  return out;
}

function parseObject(text: string): Record<string, unknown> | null {
  try {
    const v = JSON.parse(text) as unknown;
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

export class DevlogUploader {
  private queue: DevlogEvent[] = [];
  private generation = 0;
  private droppedPending = 0;
  private timer: unknown = null;
  private inFlight: Promise<void> | null = null;
  private backoffIdx = -1;
  private retryAt = 0;
  private sessionId: string | null = null;
  private supported: boolean | null = null;
  private checkedAt = 0;
  private lastSyncAt = 0;
  private bestRtt = Infinity;
  private uploaded = 0;
  private droppedTotal = 0;
  private lastError: string | null = null;
  private lastUploadAt: number | null = null;
  private stopped = false;
  /** after a 413: send at most this many events per request until one gets through */
  private batchLimit = BATCH_EVENTS;
  /** the "devlog.dropped" records this uploader made (they are not in the queue) */
  private readonly synthetic = new WeakSet<DevlogEvent>();
  private readonly now: () => number;

  constructor(private readonly d: DevlogDeps) {
    this.now = d.now ?? Date.now;
  }

  start(): void {
    this.stopped = false;
    this.arm();
  }

  stop(): void {
    this.stopped = true;
    if (this.timer !== null) (this.d.clearTimer ?? clearTimeout)(this.timer as ReturnType<typeof setTimeout>);
    this.timer = null;
  }

  private arm(): void {
    if (this.stopped || this.timer !== null) return;
    const set = this.d.setTimer ?? ((fn: () => void, ms: number) => setTimeout(fn, ms));
    this.timer = set(() => {
      this.timer = null;
      void this.flush('timer').finally(() => this.arm());
    }, FLUSH_INTERVAL_MS);
  }

  status(): DevlogStatus {
    return {
      enabled: this.d.enabled(),
      supported: this.supported,
      queued: this.queue.length,
      uploaded: this.uploaded,
      dropped: this.droppedTotal,
      lastError: this.lastError,
      lastUploadAt: this.lastUploadAt,
      clientSession: this.d.clientSession,
    };
  }

  /** Record one event: always written locally (when enabled), queued for the server when it can take it. */
  push(raw: unknown): void {
    if (!this.d.enabled()) return;
    const ev = cleanEvent(raw, this.now());
    if (!ev) return;
    if (typeof ev.session_id === 'string' && ID_RE.test(ev.session_id)) this.sessionId = ev.session_id;
    else if (ev.session_id !== undefined && ev.session_id !== null) ev.session_id = null;
    if (ev.kind === 'session.created') {
      const f = Array.isArray(ev.features) ? (ev.features as unknown[]) : null;
      if (f) {
        this.supported = f.includes('devlog');
        this.checkedAt = this.now();
      } else if (this.supported === false) {
        this.supported = null; // a new session: ask the server again
      }
    }
    this.d.local(ev);
    if (this.supported === false) return;
    this.queue.push(ev);
    if (this.queue.length > MAX_QUEUED) {
      const n = this.queue.length - MAX_QUEUED;
      this.queue.splice(0, n);
      this.droppedPending += n;
      this.droppedTotal += n;
    }
    if (this.queue.length >= BATCH_EVENTS && this.now() >= this.retryAt) void this.flush('batch');
  }

  /** Point at a (new) server: forget what we knew about it. */
  reset(changeDestination = false): void {
    if (changeDestination) {
      this.generation++;
      this.queue = [];
      this.sessionId = null;
      this.droppedPending = 0;
    }
    this.supported = null;
    this.checkedAt = 0;
    this.bestRtt = Infinity;
    this.backoffIdx = -1;
    this.retryAt = 0;
  }

  /** Send what is queued (one request per session id). `final`: also send events still waiting for a session. */
  flush(reason: 'timer' | 'batch' | 'session_end' | 'quit' | 'manual' = 'manual'): Promise<void> {
    if (this.inFlight) return this.inFlight;
    this.inFlight = this.doFlush(reason === 'session_end' || reason === 'quit').finally(() => {
      this.inFlight = null;
    });
    return this.inFlight;
  }

  /** Flush until the queue is empty, the server refuses, or `timeoutMs` passed (session end, app quit). */
  async flushAll(timeoutMs = 3000, reason: 'session_end' | 'quit' = 'quit'): Promise<void> {
    const t0 = this.now();
    this.retryAt = 0;
    while (this.queue.length && this.now() - t0 < timeoutMs && this.d.enabled() && this.supported !== false) {
      const before = this.queue.length;
      if (this.inFlight) await this.inFlight;
      await this.flush(reason);
      if (this.queue.length >= before) break; // no progress (offline / refused): keep the rest for later
    }
  }

  private async doFlush(final: boolean): Promise<void> {
    if (!this.d.enabled()) {
      this.queue = [];
      return;
    }
    if (!this.queue.length || this.now() < this.retryAt) return;
    const generation = this.generation;
    const ep = this.d.endpoint();
    if (!ep) return;
    if (this.supported === null || (this.supported === false && this.now() - this.checkedAt > RECHECK_MS)) {
      await this.probe(ep, generation);
      if (this.generation !== generation) return;
      if (this.supported === null) return;
    }
    if (this.supported === false) {
      this.queue = [];
      return;
    }
    while (this.generation === generation && this.queue.length && this.now() >= this.retryAt) {
      const batch = this.takeBatch(final);
      if (!batch) return;
      const ok = await this.send(ep, batch.sid, batch.events, generation);
      if (!ok) return;
    }
  }

  /** Does the server take client logs? /api/info (servers with client tools list their features there), else /info. */
  private async probe(ep: ServerEndpoint, generation: number): Promise<void> {
    try {
      let res = await this.d.http({ method: 'GET', url: `${ep.origin}/api/info`, headers: this.headers(), timeoutMs: 6000 });
      if (this.generation !== generation) return;
      let j = res.status === 200 ? parseObject(res.body.toString('utf8')) : null;
      if (res.status === 404 || (res.status === 200 && !(j && Array.isArray(j.features) && (j.features as unknown[]).includes('devlog')))) {
        const r2 = await this.d.http({ method: 'GET', url: `${ep.origin}/info`, headers: this.headers(), timeoutMs: 6000 });
        if (this.generation !== generation) return;
        if (r2.status === 200 || res.status === 404) {
          res = r2;
          j = r2.status === 200 ? parseObject(r2.body.toString('utf8')) : null;
        }
      }
      this.checkedAt = this.now();
      if (res.status === 200) this.supported = !!j && Array.isArray(j.features) && (j.features as unknown[]).includes('devlog');
      else if (res.status === 404) this.supported = false;
      else this.fail(`info HTTP ${res.status}`);
    } catch (e) {
      if (this.generation !== generation) return;
      this.fail(`info: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  private headers(extra: Record<string, string> = {}): Record<string, string> {
    const c = this.d.cookie();
    return { accept: 'application/json', ...(c ? { cookie: c.header } : {}), ...extra };
  }

  /** The head of the queue that shares one session id (null = wait: the session is not known yet). */
  private takeBatch(final: boolean): { sid: string | null; events: DevlogEvent[] } | null {
    const head = this.queue[0];
    const sidOf = (e: DevlogEvent) => (typeof e.session_id === 'string' ? e.session_id : null);
    let sid = sidOf(head);
    if (sid === null) {
      // events recorded before a session existed belong to the session that follows them
      const next = this.queue.find((e) => sidOf(e) !== null);
      if (next) sid = sidOf(next);
      else if (this.sessionId) sid = this.sessionId;
      else if (!final && this.now() - head.ts < ORPHAN_WAIT_MS) return null;
    }
    const events: DevlogEvent[] = [];
    if (this.droppedPending) {
      const d: DevlogEvent = { ts: this.now(), kind: 'devlog.dropped', n: this.droppedPending, session_id: sid };
      this.synthetic.add(d);
      events.push(d);
      this.droppedPending = 0;
    }
    let bytes = 512;
    for (const e of this.queue) {
      const s = sidOf(e);
      if (s !== null && s !== sid) break;
      const n = JSON.stringify(e).length + 1;
      if (events.length >= this.batchLimit || (events.length && bytes + n > MAX_REQUEST_BYTES)) break;
      events.push(e);
      bytes += n;
    }
    return { sid, events };
  }

  private async send(ep: ServerEndpoint, sid: string | null, events: DevlogEvent[], generation: number): Promise<boolean> {
    const body = JSON.stringify({ app: 'alice-desktop', app_version: this.d.appVersion, client_session: this.d.clientSession, session_id: sid, events });
    const t0 = this.now();
    let status: number;
    let reply: Record<string, unknown> | null;
    try {
      const res = await this.d.http({ method: 'POST', url: `${ep.origin}/api/devlog`, headers: this.headers({ 'content-type': 'application/json' }), body, timeoutMs: 10000 });
      if (this.generation !== generation) return false;
      status = res.status;
      reply = parseObject(res.body.toString('utf8'));
    } catch (e) {
      if (this.generation !== generation) return false;
      this.fail(e instanceof Error ? e.message : String(e));
      this.requeueDropped(events);
      return false;
    }
    const t1 = this.now();
    if (status === 200) {
      this.remove(events);
      this.batchLimit = BATCH_EVENTS;
      this.uploaded += events.length;
      this.lastUploadAt = t1;
      this.lastError = null;
      this.backoffIdx = -1;
      this.retryAt = 0;
      if (reply && typeof reply.server_ms === 'number') this.clockSync(reply.server_ms, t0, t1, sid);
      return true;
    }
    if (status === 404) {
      this.supported = false;
      this.checkedAt = t1;
      this.queue = [];
      return false;
    }
    if (status === 413 && events.length > 1) {
      // too big: the next try sends half as many (a single oversized event is dropped below)
      this.requeueDropped(events);
      this.batchLimit = Math.max(1, Math.floor(events.length / 2));
      return true; // try again at once with the smaller batch
    }
    if (status === 413 || status === 400) {
      this.remove(events); // the server will never take these: do not retry them forever
      this.lastError = `HTTP ${status}${reply && typeof reply.error === 'string' ? ` ${reply.error}` : ''}`;
      this.d.warn?.(`devlog: ${events.length} events refused (${this.lastError})`);
      return true;
    }
    this.requeueDropped(events);
    this.fail(`HTTP ${status}${reply && typeof reply.error === 'string' ? ` ${reply.error}` : ''}`, status === 429 ? 3 : undefined);
    return false;
  }

  private remove(events: DevlogEvent[]): void {
    const set = new Set(events);
    this.queue = this.queue.filter((e) => !set.has(e));
  }

  private requeueDropped(events: DevlogEvent[]): void {
    const d = events.find((e) => this.synthetic.has(e));
    if (d && typeof d.n === 'number') this.droppedPending += d.n;
  }

  private fail(msg: string, idx?: number): void {
    this.lastError = msg;
    this.backoffIdx = idx ?? Math.min(this.backoffIdx + 1, BACKOFF_MS.length - 1);
    this.retryAt = this.now() + BACKOFF_MS[this.backoffIdx];
  }

  private clockSync(serverMs: number, t0: number, t1: number, sid: string | null): void {
    const rtt = t1 - t0;
    const now = this.now();
    if (rtt < this.bestRtt * 0.8 || now - this.lastSyncAt > SYNC_EVERY_MS) {
      this.bestRtt = Math.min(this.bestRtt, rtt);
      this.lastSyncAt = now;
      // server clock - client clock, assuming the server stamped the reply half-way through the round trip
      const offset = Math.round(serverMs - (t0 + t1) / 2);
      this.push({ ts: t1, kind: 'clock.sync', offset_ms: offset, rtt_ms: rtt, session_id: sid });
    }
  }
}
