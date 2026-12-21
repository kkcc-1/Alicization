// Talking to an ALICE server: /health, POST /login (shared-password gate, cookie name taken from the response),
// /api/info (falls back to /info on servers that only have that), /api/brains, /api/personas, and a WebSocket probe
// that waits for session.created. Used by the wizard's "测试连接" and by the server engine provider.
import type { BrainItem, ConnectionStep, PersonaItem, ServerTestReport } from '@shared/api';
import { AUDIO_PROTOCOL, audioHandshakeError } from '@shared/audio';
import { detectClientTools, featuresOf } from '@shared/client-tools';
import { zh } from '@shared/i18n/zh';
import { connectionDetail } from '@shared/i18n/connection';
import type { HttpResponse, HttpTransport } from './http';
import { HttpError } from './http';

export interface ServerEndpoint {
  /** http(s)://host[:port] (no trailing slash, no path) */
  origin: string;
  /** ws(s)://host[:port]/ws */
  wsUrl: string;
}

export interface SessionCookie {
  /** "name=value; name2=value2" as sent in the Cookie header */
  header: string;
  names: string[];
  /** epoch ms; null = session cookie */
  expiresAt: number | null;
  /** the server origin the cookie came from (set when it is stored; a cookie is never sent anywhere else) */
  origin?: string;
}

export type LoginResult =
  | { ok: true; cookie: SessionCookie | null; required: boolean; ms: number }
  | { ok: false; code: 'bad_password' | 'password_required' | 'http' | 'network' | 'timeout' | 'no_cookie'; status?: number; message: string; ms: number };

const PRIVATE_HOST = /^(localhost|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|\[::1\]|::1$)/i;

export function normalizeServerUrl(input: string): ServerEndpoint {
  let s = (input || '').trim();
  if (!s) throw new Error('empty url');
  if (/^[a-z][a-z\d+.-]*:\/\//i.test(s) && !/^(?:http|ws)s?:\/\//i.test(s)) throw new Error('unsupported protocol');
  if (/^wss?:\/\//i.test(s)) s = s.replace(/^ws/i, 'http');
  if (!/^https?:\/\//i.test(s)) {
    const host = s.split('/')[0];
    s = (PRIVATE_HOST.test(host) ? 'http://' : 'https://') + s;
  }
  const u = new URL(s);
  if (u.username || u.password) throw new Error('credentials in url');
  const origin = `${u.protocol}//${u.host}`;
  const wsUrl = `${u.protocol === 'https:' ? 'wss:' : 'ws:'}//${u.host}/ws`;
  return { origin, wsUrl };
}

export function parseSetCookie(values: string[] | undefined, now = Date.now()): SessionCookie | null {
  if (!values || values.length === 0) return null;
  const pairs: string[] = [];
  const names: string[] = [];
  let expiresAt: number | null = null;
  for (const raw of values) {
    const parts = raw.split(';').map((p) => p.trim());
    const first = parts[0] ?? '';
    const eq = first.indexOf('=');
    if (eq <= 0) continue;
    const name = first.slice(0, eq).trim();
    const value = first.slice(eq + 1).trim();
    if (!value) continue; // a deletion
    pairs.push(`${name}=${value}`);
    names.push(name);
    for (const attr of parts.slice(1)) {
      const [k, v] = attr.split('=');
      if (k && /^max-age$/i.test(k.trim()) && v) {
        const t = now + Number(v) * 1000;
        if (Number.isFinite(t)) expiresAt = expiresAt === null ? t : Math.min(expiresAt, t);
      } else if (k && /^expires$/i.test(k.trim()) && v) {
        const t = Date.parse(attr.slice(attr.indexOf('=') + 1));
        if (Number.isFinite(t)) expiresAt = expiresAt === null ? t : Math.min(expiresAt, t);
      }
    }
  }
  if (!pairs.length) return null;
  return { header: pairs.join('; '), names, expiresAt };
}

function json(res: HttpResponse): Record<string, unknown> | null {
  try {
    const v = JSON.parse(res.body.toString('utf8')) as unknown;
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function errText(e: unknown): { code: 'network' | 'timeout'; message: string } {
  if (e instanceof HttpError && e.code === 'timeout') return { code: 'timeout', message: zh.server.err.timeout };
  return { code: 'network', message: `${zh.server.err.network}（${e instanceof Error ? e.message : String(e)}）` };
}

export type WsProbeResult =
  | { ok: true; ms: number; event: Record<string, unknown> }
  | { ok: false; ms: number; code: string; message: string };

export type WsFactory = (url: string, headers: Record<string, string>) => WebSocket;

export const defaultWsFactory: WsFactory = (url, headers) =>
  // Node ≥ 22 global WebSocket (undici) accepts a non-standard {headers} init
  new (WebSocket as unknown as new (u: string, o: unknown) => WebSocket)(url, { headers });

export class ServerClient {
  constructor(
    private readonly http: HttpTransport,
    private readonly wsFactory: WsFactory = defaultWsFactory,
  ) {}

  private headers(cookie: SessionCookie | null, extra: Record<string, string> = {}): Record<string, string> {
    return { accept: 'application/json', ...(cookie ? { cookie: cookie.header } : {}), ...extra };
  }

  async health(ep: ServerEndpoint): Promise<{ ok: boolean; status: number; ms: number; instanceId: string | null; sessions: number | null }> {
    const res = await this.http({ method: 'GET', url: `${ep.origin}/health`, headers: this.headers(null), timeoutMs: 6000 });
    const j = json(res);
    return {
      ok: res.status === 200 && !!j && j.ok === true,
      status: res.status,
      ms: res.ms,
      instanceId: j && typeof j.instance_id === 'string' ? j.instance_id : null,
      sessions: j && typeof j.sessions === 'number' ? j.sessions : null,
    };
  }

  /** Is the password gate on? (an API route answers 401 without the cookie) */
  async gateRequired(ep: ServerEndpoint): Promise<boolean> {
    const res = await this.http({ method: 'GET', url: `${ep.origin}/api/brains`, headers: this.headers(null), timeoutMs: 6000 });
    return res.status === 401;
  }

  async login(ep: ServerEndpoint, password: string | null): Promise<LoginResult> {
    const t0 = Date.now();
    try {
      if (!password) {
        const required = await this.gateRequired(ep);
        return required
          ? { ok: false, code: 'password_required', message: zh.server.err.passwordRequired, ms: Date.now() - t0 }
          : { ok: true, cookie: null, required: false, ms: Date.now() - t0 };
      }
      const body = new URLSearchParams({ password, next: '/' }).toString();
      const res = await this.http({
        method: 'POST',
        url: `${ep.origin}/login`,
        headers: { 'content-type': 'application/x-www-form-urlencoded', accept: 'text/html' },
        body,
        timeoutMs: 8000,
        captureCookies: true,
      });
      if (res.status === 401) {
        // 401 also comes from a server WITHOUT a password gate (its /login refuses every post)
        const required = await this.gateRequired(ep);
        return required
          ? { ok: false, code: 'bad_password', status: 401, message: zh.server.err.badPassword, ms: Date.now() - t0 }
          : { ok: true, cookie: null, required: false, ms: Date.now() - t0 };
      }
      if (res.status >= 200 && res.status < 400) {
        const cookie = parseSetCookie(res.headers['set-cookie'] as string[] | undefined);
        if (!cookie) return { ok: false, code: 'no_cookie', status: res.status, message: zh.server.err.noCookie, ms: Date.now() - t0 };
        return { ok: true, cookie, required: true, ms: Date.now() - t0 };
      }
      return { ok: false, code: 'http', status: res.status, message: `${zh.server.err.http} ${res.status}`, ms: Date.now() - t0 };
    } catch (e) {
      const t = errText(e);
      return { ok: false, code: t.code, message: t.message, ms: Date.now() - t0 };
    }
  }

  async info(ep: ServerEndpoint, cookie: SessionCookie | null): Promise<{ status: number; body: Record<string, unknown> | null; path: string; ms: number }> {
    const r1 = await this.http({ method: 'GET', url: `${ep.origin}/api/info`, headers: this.headers(cookie), timeoutMs: 6000 });
    if (r1.status !== 404) return { status: r1.status, body: json(r1), path: '/api/info', ms: r1.ms };
    const r2 = await this.http({ method: 'GET', url: `${ep.origin}/info`, headers: this.headers(cookie), timeoutMs: 6000 });
    return { status: r2.status, body: json(r2), path: '/info', ms: r1.ms + r2.ms };
  }

  async brains(ep: ServerEndpoint, cookie: SessionCookie | null): Promise<{ items: BrainItem[]; default: string | null; current: string | null; personas: PersonaItem[] | null }> {
    const res = await this.http({ method: 'GET', url: `${ep.origin}/api/brains`, headers: this.headers(cookie), timeoutMs: 6000 });
    if (res.status !== 200) return { items: [], default: null, current: null, personas: null };
    const j = json(res) ?? {};
    const items = Array.isArray(j.items) ? (j.items as BrainItem[]).filter((b) => b && typeof b.id === 'string') : [];
    const per = j.personas && typeof j.personas === 'object' ? (j.personas as Record<string, unknown>) : null;
    return {
      items,
      default: typeof j.default === 'string' ? j.default : null,
      current: typeof j.current === 'string' ? j.current : null,
      personas: per && Array.isArray(per.items) ? (per.items as PersonaItem[]) : null,
    };
  }

  async personas(ep: ServerEndpoint, cookie: SessionCookie | null): Promise<{ items: PersonaItem[]; default: string | null }> {
    const res = await this.http({ method: 'GET', url: `${ep.origin}/api/personas`, headers: this.headers(cookie), timeoutMs: 6000 });
    if (res.status !== 200) return { items: [], default: null };
    const j = json(res) ?? {};
    const items = Array.isArray(j.items) ? (j.items as PersonaItem[]).filter((p) => p && typeof p.id === 'string') : [];
    return { items, default: typeof j.default === 'string' ? j.default : null };
  }

  /** Open /ws with the cookie, wait for session.created, close. */
  wsProbe(ep: ServerEndpoint, cookie: SessionCookie | null, timeoutMs = 8000): Promise<WsProbeResult> {
    const t0 = Date.now();
    return new Promise((resolve) => {
      let settled = false;
      let ws: WebSocket;
      const done = (r: WsProbeResult) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        try {
          ws.close(1000, 'probe done');
        } catch {
          /* ignore */
        }
        resolve(r);
      };
      const timer = setTimeout(() => done({ ok: false, ms: Date.now() - t0, code: 'timeout', message: zh.server.err.wsTimeout }), timeoutMs);
      try {
        ws = this.wsFactory(ep.wsUrl, cookie ? { Cookie: cookie.header } : {});
      } catch (e) {
        done({ ok: false, ms: Date.now() - t0, code: 'ws_open', message: (e as Error).message });
        return;
      }
      ws.onmessage = (m) => {
        if (typeof m.data !== 'string') return;
        try {
          const ev = JSON.parse(m.data) as Record<string, unknown>;
          if (ev.type === 'session.created') {
            const message = audioHandshakeError(ev);
            const ms = Date.now() - t0;
            done(message ? { ok: false, ms, code: 'audio_contract', message } : { ok: true, ms, event: ev });
          }
        } catch {
          /* ignore */
        }
      };
      ws.onclose = (c) => {
        const code = c.code === 4401 ? 'unauthorized' : `close_${c.code}`;
        const msg = c.code === 4401 ? zh.server.err.wsUnauthorized : `${zh.server.err.wsClosed}（code ${c.code}${c.reason ? ` ${c.reason}` : ''}）`;
        done({ ok: false, ms: Date.now() - t0, code, message: msg });
      };
      ws.onerror = () => {
        /* onclose follows with the code */
      };
    });
  }

  /**
   * The wizard's connection test: health -> login -> info -> ws, one step at a time (each reported through
   * `onStep`), stopping at the first failure.
   */
  async test(
    url: string,
    password: string | null,
    onStep: (s: ConnectionStep) => void,
    opts: { ws?: boolean } = {},
  ): Promise<{ report: ServerTestReport; cookie: SessionCookie | null; endpoint: ServerEndpoint | null }> {
    const steps: ConnectionStep[] = (['health', 'login', 'info', 'ws'] as const).map((id) => ({ id, state: 'pending' }));
    const report: ServerTestReport = {
      ok: false, steps, url, instanceId: null, protocol: null, features: [], clientTools: false, olderServer: false,
      brains: [], brainDefault: null, personas: [], personaDefault: null,
    };
    const set = (i: number, patch: Partial<ConnectionStep>) => {
      steps[i] = { ...steps[i], ...patch };
      if (patch.result) steps[i].detail = connectionDetail(steps[i], zh.server);
      onStep(steps[i]);
    };
    const fail = (i: number, detail: string, code: string, ms?: number) => {
      set(i, { state: 'fail', detail, code, ms });
      for (let j = i + 1; j < steps.length; j++) set(j, { state: 'skip' });
      return { report, cookie: null, endpoint: null };
    };

    let ep: ServerEndpoint;
    try {
      ep = normalizeServerUrl(url);
    } catch {
      set(0, { state: 'running' });
      return fail(0, zh.server.err.badUrl, 'bad_url');
    }
    report.url = ep.origin;

    // 1 health
    set(0, { state: 'running' });
    try {
      const h = await this.health(ep);
      if (!h.ok) return fail(0, `${zh.server.err.health}（HTTP ${h.status}）`, `http_${h.status}`, h.ms);
      report.instanceId = h.instanceId;
      set(0, { state: 'ok', ms: h.ms, result: h.sessions !== null ? { kind: 'health', sessions: h.sessions } : undefined });
    } catch (e) {
      const t = errText(e);
      return fail(0, t.message, t.code);
    }

    // 2 login
    set(1, { state: 'running' });
    const lr = await this.login(ep, password);
    if (!lr.ok) return fail(1, lr.message, lr.code, lr.ms);
    const cookie = lr.cookie;
    set(1, { state: 'ok', ms: lr.ms, result: { kind: 'login', required: lr.required } });

    // 3 info (+ brains / personas, best effort)
    set(2, { state: 'running' });
    try {
      const info = await this.info(ep, cookie);
      if (info.status === 401) return fail(2, zh.server.err.unauthorized, 'unauthorized', info.ms);
      // §4c: /api/info is new; an older server answers 404 there (and maybe on /info): that is "no computer control",
      // not a broken connection
      const older = info.path === '/info' || info.status === 404;
      if (info.status !== 200 && info.status !== 404) return fail(2, `${zh.server.err.info}（HTTP ${info.status}）`, `http_${info.status}`, info.ms);
      report.protocol = info.body && typeof info.body.protocol === 'string' ? info.body.protocol : null;
      if (report.protocol && report.protocol !== AUDIO_PROTOCOL) {
        return fail(2, '服务器协议与桌面端不兼容。需要 alicization.v0。', 'protocol_mismatch', info.ms);
      }
      // /api/info lists features (client_tools ...); a server without it may still list some on /info (devlog)
      report.features = info.body ? featuresOf(info.body) : [];
      report.olderServer = older;
      const [b, p] = await Promise.all([this.brains(ep, cookie).catch(() => null), this.personas(ep, cookie).catch(() => null)]);
      if (b) {
        report.brains = b.items;
        report.brainDefault = b.default;
      }
      if (p && p.items.length) {
        report.personas = p.items;
        report.personaDefault = p.default;
      } else if (b?.personas) report.personas = b.personas;
      set(2, {
        state: 'ok',
        ms: info.ms,
        result: { kind: 'info', protocol: report.protocol, brains: report.brains.length, personas: report.personas.length, older },
      });
    } catch (e) {
      const t = errText(e);
      return fail(2, t.message, t.code);
    }

    // 4 websocket (--check-config skips it: probing /ws opens a conversation session on the server)
    if (opts.ws === false) {
      report.clientTools = report.features.includes('client_tools');
      set(3, { state: 'skip', result: { kind: 'wsSkipped' } });
      report.ok = true;
      return { report, cookie, endpoint: ep };
    }
    set(3, { state: 'running' });
    const ws = await this.wsProbe(ep, cookie);
    if (!ws.ok) return fail(3, ws.message, ws.code, ws.ms);
    const ct = detectClientTools(ws.event);
    report.clientTools = !!ct || report.features.includes('client_tools');
    for (const f of featuresOf(ws.event)) if (!report.features.includes(f)) report.features.push(f);
    if (typeof ws.event.instance_id === 'string') report.instanceId = ws.event.instance_id;
    set(3, { state: 'ok', ms: ws.ms, result: { kind: 'ws', clientTools: report.clientTools } });
    report.ok = true;
    return { report, cookie, endpoint: ep };
  }
}
