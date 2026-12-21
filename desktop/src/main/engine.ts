// EngineProvider: where the voice pipeline runs. Phase 1 implements `server` (the pet window's DuplexEngine talks
// to a remote ALICE server over one WebSocket). API chat and local text trials run on demand in settings,
// independently of this full-duplex WebSocket engine.
import type { EngineStartResult } from '@shared/api';
import type { AppConfig, Mode } from '@shared/config';
import { SECRET_KEYS } from '@shared/config';
import type { SecretStore } from './secrets';
import { normalizeServerUrl, type ServerClient, type ServerEndpoint, type SessionCookie } from './server-client';

export interface EngineProvider {
  readonly mode: Mode;
  start(): Promise<EngineStartResult>;
  stop(): Promise<void>;
}

/** Adds the login cookie to the desktop app's authenticated voice socket only. */
export interface CookieInjector {
  set(endpoint: ServerEndpoint, cookie: SessionCookie | null): void;
  clear(): void;
}

export interface ServerEngineDeps {
  config: () => AppConfig;
  secrets: SecretStore;
  client: ServerClient;
  injector: CookieInjector;
  log: (event: string, data?: Record<string, unknown>) => void;
}

export function cookieFromSecret(raw: string | null): SessionCookie | null {
  if (!raw) return null;
  try {
    const c = JSON.parse(raw) as SessionCookie;
    if (typeof c.header !== 'string' || !c.header) return null;
    if (c.expiresAt && c.expiresAt < Date.now() + 60_000) return null;
    return c;
  } catch {
    return null;
  }
}

export class ServerEngine implements EngineProvider {
  readonly mode = 'server' as const;
  private cookie: SessionCookie | null = null;
  private generation = 0;

  constructor(private readonly d: ServerEngineDeps) {}

  /** Log in again (stored password) and refresh the injected cookie. */
  async relogin(): Promise<{ ok: boolean; code?: string; message?: string }> {
    const cfg = this.d.config();
    let ep: ServerEndpoint;
    try {
      ep = normalizeServerUrl(cfg.server.url);
    } catch {
      return { ok: false, code: 'not_configured', message: 'no server url' };
    }
    const generation = this.generation;
    const lr = await this.d.client.login(ep, this.d.secrets.get(SECRET_KEYS.serverPassword));
    if (generation !== this.generation) return { ok: false, code: 'changed', message: '连接设置已更新，请重新连接。' };
    if (!lr.ok) {
      this.d.log('login.failed', { code: lr.code, status: lr.ok === false ? lr.status : undefined });
      return { ok: false, code: lr.code, message: lr.message };
    }
    this.cookie = lr.cookie;
    this.d.secrets.set(SECRET_KEYS.serverCookie, lr.cookie ? JSON.stringify({ ...lr.cookie, origin: ep.origin }) : null);
    this.d.injector.set(ep, lr.cookie);
    this.d.log('login.ok', { cookie_names: lr.cookie?.names ?? [], required: lr.required });
    return { ok: true };
  }

  async start(): Promise<EngineStartResult> {
    const cfg = this.d.config();
    let ep: ServerEndpoint;
    try {
      ep = normalizeServerUrl(cfg.server.url);
    } catch {
      return { ok: false, mode: 'server', code: 'not_configured', message: 'no server url' };
    }
    // reuse a stored cookie (it outlives restarts on the server side); log in when there is none
    this.cookie = this.cookie ?? cookieFromSecret(this.d.secrets.get(SECRET_KEYS.serverCookie));
    if (!this.cookie) {
      const r = await this.relogin();
      if (!r.ok) {
        const code = r.code === 'network' || r.code === 'timeout' ? 'unreachable' : 'login_failed';
        return { ok: false, mode: 'server', code, message: r.message ?? 'login failed' };
      }
    } else {
      this.d.injector.set(ep, this.cookie);
    }
    this.d.log('engine.start', { mode: 'server', origin: ep.origin });
    return { ok: true, mode: 'server', wsUrl: ep.wsUrl, origin: ep.origin };
  }

  async stop(): Promise<void> {
    this.d.log('engine.stop', { mode: 'server' });
  }

  invalidateLogin(): void {
    this.generation++;
    this.cookie = null;
    this.d.injector.clear();
  }

  forgetCookie(): void {
    this.invalidateLogin();
    this.d.secrets.set(SECRET_KEYS.serverCookie, null);
  }

  get currentCookie(): SessionCookie | null {
    return this.cookie;
  }
}

/** The full-duplex engine is server-only. Text trials and push-to-talk use separate IPC. */
export class PendingEngine implements EngineProvider {
  constructor(
    readonly mode: 'local' | 'api',
    private readonly log: (event: string, data?: Record<string, unknown>) => void,
  ) {}

  async start(): Promise<EngineStartResult> {
    this.log('engine.not_implemented', { mode: this.mode });
    return {
      ok: false,
      mode: this.mode,
      code: 'not_implemented',
      message: '全双工桌宠需要连接服务器。API 对话请使用工作台，本机试跑请到模型与硬件。',
    };
  }

  async stop(): Promise<void> {
    /* nothing runs */
  }
}

export function engineFor(mode: Mode | null, server: ServerEngine, log: (e: string, d?: Record<string, unknown>) => void): EngineProvider | null {
  if (mode === 'server') return server;
  if (mode === 'local' || mode === 'api') return new PendingEngine(mode, log);
  return null;
}

/** Electron implementation of CookieInjector (session.webRequest.onBeforeSendHeaders). */
export function webRequestCookieInjector(session: Electron.Session, ownPage: (url: string) => boolean): CookieInjector {
  let target: { wsUrl: string; header: string } | null = null;
  const toHttpOrigin = (u: string) => {
    try {
      const url = new URL(u);
      const proto = url.protocol === 'wss:' ? 'https:' : url.protocol === 'ws:' ? 'http:' : url.protocol;
      return `${proto}//${url.host}`;
    } catch {
      return '';
    }
  };
  const listener = (details: Electron.OnBeforeSendHeadersListenerDetails, cb: (r: Electron.BeforeSendResponse) => void) => {
    if (target && details.url === target.wsUrl) {
      const headers = { ...details.requestHeaders };
      const origin = Object.keys(headers).find(k => k.toLowerCase() === 'origin');
      if (!origin || !ownPage(headers[origin])) return cb({});
      // The app renderer is a native client. Only its exact authenticated voice socket gets the server origin.
      headers[origin] = toHttpOrigin(target.wsUrl);
      for (const key of Object.keys(headers)) {
        if (key.toLowerCase() === 'sec-fetch-site') headers[key] = 'same-origin';
      }
      const existing = Object.keys(headers).find((k) => k.toLowerCase() === 'cookie');
      const prev = existing ? headers[existing] : '';
      if (existing) delete headers[existing];
      headers.Cookie = prev ? `${prev}; ${target.header}` : target.header;
      cb({ requestHeaders: headers });
      return;
    }
    cb({ requestHeaders: details.requestHeaders });
  };
  return {
    set(ep, cookie) {
      if (!cookie) {
        target = null;
        session.webRequest.onBeforeSendHeaders(null);
        return;
      }
      const u = new URL(ep.origin);
      target = { wsUrl: ep.wsUrl, header: cookie.header };
      const wsProto = u.protocol === 'https:' ? 'wss' : 'ws';
      // match patterns ignore the port on purpose (the listener compares the exact origin)
      const urls = [`${wsProto}://${u.hostname}/ws`];
      session.webRequest.onBeforeSendHeaders({ urls }, listener);
    },
    clear() {
      target = null;
      session.webRequest.onBeforeSendHeaders(null);
    },
  };
}
