// JSON calls to the desk server's owner routes.
// Every call resolves (never throws): {ok, status, data, code, message}. Errors of the server are
// {"error": {"code", "message"}} with a Chinese message the page can show as it is.

export const UNAUTHORIZED_JA = '登录已失效：请在另一个标签页重新打开这个页面并登录，然后回来再试一次（你写的内容还在）。';

export function makeApi(baseFn) {
  return async function api(method, path, body) {
    const init = {
      method,
      headers: { Accept: 'application/json', 'X-Alicization-Admin': '1' },
      credentials: 'same-origin',
    };
    if (body !== undefined) {
      if (typeof FormData !== 'undefined' && body instanceof FormData) {
        init.body = body;
      } else {
        init.headers['Content-Type'] = 'application/json';
        init.body = JSON.stringify(body);
      }
    }
    let r;
    try {
      r = await fetch(baseFn() + path, init);
    } catch (e) {
      return { ok: false, status: 0, data: null, code: 'network', message: `连不上服务器：${e?.message || e}` };
    }
    let data = null;
    if ((r.headers.get('content-type') || '').includes('json')) {
      try { data = await r.json(); } catch { data = null; }
    }
    if (r.ok) return { ok: true, status: r.status, data, code: null, message: '' };
    const err = data && typeof data.error === 'object' && data.error ? data.error : null;
    if (r.status === 401) return { ok: false, status: 401, data, code: 'unauthorized', message: UNAUTHORIZED_JA };
    const code = err?.code || (r.status === 404 ? 'not_found' : `http_${r.status}`);
    const message = err?.message || (typeof data?.error === 'string' ? data.error : '') || `服务器返回 ${r.status}`;
    return { ok: false, status: r.status, data, code, message };
  };
}

// Short form of a long id for headers and lists: u-4b46…1719d (the full id goes into a tooltip).
export function shortId(id) {
  const s = String(id || '');
  return s.length > 14 ? `${s.slice(0, 6)}…${s.slice(-5)}` : s;
}

// "2026-11-11T10:02:03+09:00" -> "2026-11-11 10:02"; a bare date stays as it is.
export function fmtDate(iso) {
  if (!iso) return '';
  const s = String(iso);
  const m = s.match(/^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}))?/);
  return m ? (m[2] ? `${m[1]} ${m[2]}` : m[1]) : s;
}
