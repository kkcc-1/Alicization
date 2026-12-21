// A tiny HTTP transport so the server client can run on Electron's network stack (system proxy, PAC, corporate
// certificates) in the app and on node:http in unit tests. Redirects are NOT followed: POST /login answers 303 with
// the Set-Cookie we need.
import http from 'node:http';
import https from 'node:https';

export interface HttpRequest {
  method: 'GET' | 'POST';
  url: string;
  headers?: Record<string, string>;
  body?: string | Buffer;
  timeoutMs?: number;
  /**
   * The caller needs the response's Set-Cookie (POST /login). Chromium's network stack does not expose Set-Cookie
   * headers to `net`, so the Electron transport routes such a request through a private cookie jar and reads the
   * cookies back from it.
   */
  captureCookies?: boolean;
}

export interface HttpResponse {
  status: number;
  /** lower-case names; set-cookie is always an array */
  headers: Record<string, string | string[]>;
  body: Buffer;
  ms: number;
}

export type HttpTransport = (req: HttpRequest) => Promise<HttpResponse>;

export class HttpError extends Error {
  constructor(
    message: string,
    readonly code: 'timeout' | 'network' | 'bad_url',
  ) {
    super(message);
  }
}

function normHeaders(h: Record<string, string | string[] | undefined>): Record<string, string | string[]> {
  const out: Record<string, string | string[]> = {};
  for (const [k, v] of Object.entries(h)) {
    if (v === undefined) continue;
    const key = k.toLowerCase();
    if (key === 'set-cookie') out[key] = Array.isArray(v) ? v : [v];
    else out[key] = Array.isArray(v) ? v.join(', ') : v;
  }
  return out;
}

export const nodeHttp: HttpTransport = (req) =>
  new Promise((resolve, reject) => {
    let u: URL;
    try {
      u = new URL(req.url);
    } catch {
      reject(new HttpError(`bad url ${req.url}`, 'bad_url'));
      return;
    }
    const lib = u.protocol === 'https:' ? https : http;
    const t0 = Date.now();
    const r = lib.request(
      u,
      { method: req.method, headers: { 'user-agent': 'ALICE-Desktop', ...(req.headers ?? {}) } },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () =>
          resolve({ status: res.statusCode ?? 0, headers: normHeaders(res.headers), body: Buffer.concat(chunks), ms: Date.now() - t0 }),
        );
        res.on('error', (e) => reject(new HttpError(e.message, 'network')));
      },
    );
    r.setTimeout(req.timeoutMs ?? 8000, () => r.destroy(new HttpError('timeout', 'timeout')));
    r.on('error', (e) => reject(e instanceof HttpError ? e : new HttpError(e.message, 'network')));
    if (req.body) r.write(req.body);
    r.end();
  });

/** Electron `net` transport (created lazily so this module also loads outside Electron). */
export function electronHttp(net: typeof import('electron').net, cookieJar?: () => Electron.Session): HttpTransport {
  return async (req) => {
    const jar = req.captureCookies && cookieJar ? cookieJar() : null;
    if (jar) await jar.clearStorageData({ storages: ['cookies'] });
    const res = await electronRequest(net, req, jar);
    if (jar && !(res.headers['set-cookie'] as string[] | undefined)?.length) {
      const cookies = await jar.cookies.get({ url: req.url });
      if (cookies.length) {
        res.headers['set-cookie'] = cookies.map(
          (c) => `${c.name}=${c.value}; Path=${c.path ?? '/'}${c.expirationDate ? `; Expires=${new Date(c.expirationDate * 1000).toUTCString()}` : ''}`,
        );
      }
      await jar.clearStorageData({ storages: ['cookies'] });
    }
    return res;
  };
}

function electronRequest(net: typeof import('electron').net, req: HttpRequest, jar: Electron.Session | null): Promise<HttpResponse> {
    return new Promise((resolve, reject) => {
      const t0 = Date.now();
      let done = false;
      const finish = (fn: () => void) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        fn();
      };
      let request: Electron.ClientRequest;
      try {
        request = jar
          ? net.request({ method: req.method, url: req.url, redirect: 'manual', session: jar, useSessionCookies: true, credentials: 'include' })
          : net.request({ method: req.method, url: req.url, redirect: 'manual', useSessionCookies: false, credentials: 'omit' });
      } catch (e) {
        reject(new HttpError((e as Error).message, 'bad_url'));
        return;
      }
      const timer = setTimeout(() => {
        finish(() => reject(new HttpError('timeout', 'timeout')));
        try {
          request.abort();
        } catch {
          /* ignore */
        }
      }, req.timeoutMs ?? 8000);
      request.setHeader('user-agent', 'ALICE-Desktop');
      for (const [k, v] of Object.entries(req.headers ?? {})) request.setHeader(k, v);
      request.on('redirect', (status, _method, redirectUrl, headers) => {
        // do not follow: report the 30x with its headers (Set-Cookie of POST /login lives here)
        finish(() =>
          resolve({ status, headers: { ...normHeaders(headers), location: redirectUrl }, body: Buffer.alloc(0), ms: Date.now() - t0 }),
        );
        try {
          request.abort();
        } catch {
          /* ignore */
        }
      });
      request.on('response', (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(Buffer.from(c)));
        res.on('end', () =>
          finish(() => resolve({ status: res.statusCode, headers: normHeaders(res.headers), body: Buffer.concat(chunks), ms: Date.now() - t0 })),
        );
        res.on('error', (e: Error) => finish(() => reject(new HttpError(e.message, 'network'))));
      });
      request.on('error', (e) => finish(() => reject(new HttpError(e.message, 'network'))));
      if (req.body) request.write(req.body);
      request.end();
    });
}
