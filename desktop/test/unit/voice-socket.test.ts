import { expect, it } from 'vitest';
import { webRequestCookieInjector } from '../../src/main/engine';
import { normalizeServerUrl } from '../../src/main/server-client';

it('binds voice credentials to the app and the exact WebSocket origin, port and path', () => {
  let listen!: (details: object, callback: (r: Electron.BeforeSendResponse) => void) => void;
  const session = { webRequest: { onBeforeSendHeaders: (_filter: unknown, fn: typeof listen) => { listen = fn; } } };
  const injector = webRequestCookieInjector(session as unknown as Electron.Session, u => u === 'app://alice');
  const ep = normalizeServerUrl('http://127.0.0.1:12345');
  injector.set(ep, { header: 'session=test', names: ['session'], expiresAt: null });
  function headers(url: string, origin = 'app://alice') {
    let response: Electron.BeforeSendResponse = {};
    listen({ url, requestHeaders: { Origin: origin, 'Sec-Fetch-Site': 'cross-site' } }, r => { response = r; });
    return response.requestHeaders;
  }
  expect(headers(ep.wsUrl)).toEqual({ Origin: ep.origin, 'Sec-Fetch-Site': 'same-origin', Cookie: 'session=test' });
  expect(headers(ep.wsUrl, 'https://untrusted.example')?.Cookie).toBeUndefined();
  expect(headers(ep.wsUrl + '/other')?.Cookie).toBeUndefined();
  expect(headers(ep.wsUrl.replace('12345', '12346'))?.Cookie).toBeUndefined();
});
