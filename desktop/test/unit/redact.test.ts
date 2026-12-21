import { afterEach, describe, expect, it } from 'vitest';
import { clearRegisteredSecrets, isSensitiveKey, MASK, redact, redactString, registerSecret, truncateDeep } from '@shared/redact';

afterEach(() => clearRegisteredSecrets());

describe('redaction', () => {
  it('masks Authorization headers and bearer tokens', () => {
    expect(redactString('Authorization: Bearer sk-abcdef1234567890xyz')).toBe(`Authorization: ${MASK}`);
    expect(redactString('curl -H "authorization: Basic dXNlcjpwYXNz"')).not.toContain('dXNlcjpwYXNz');
    expect(redactString('got Bearer abc.def-ghi_123 back')).toBe(`got Bearer ${MASK} back`);
  });

  it('masks API key shapes anywhere', () => {
    for (const k of ['sk-proj-AbCdEf0123456789xyz', 'hf_ABCDEFGHIJKLMNOPQRSTUV', 'AIzaSyA1234567890abcdefghijk', 'ghp_abcdefghijklmnopqrstuvwxyz12']) {
      expect(redactString(`key is ${k} ok`)).not.toContain(k);
    }
  });

  it('masks cookie values but keeps names and attributes', () => {
    const s = redactString('Set-Cookie: alicization_access=0123456789abcdef; Path=/; HttpOnly; SameSite=Lax');
    expect(s).toContain('alicization_access=');
    expect(s).not.toContain('0123456789abcdef');
    expect(s).toContain('Path=/');
    expect(redactString('cookie: a=1; b=2')).toBe(`cookie: a=${MASK}; b=${MASK}`);
  });

  it('masks tokens and passwords in URLs', () => {
    const s = redactString('GET https://x.example/a?token=SECRET123&lang=ja#access_token=TOK2');
    expect(s).not.toContain('SECRET123');
    expect(s).not.toContain('TOK2');
    expect(s).toContain('lang=ja');
    expect(redactString('wss://user:pa55word@host/ws')).toBe(`wss://${MASK}@host/ws`);
  });

  it('masks password / api_key fields in JSON and form text', () => {
    expect(redactString('{"password":"hunter2","user":"me"}')).toBe(`{"password":"${MASK}","user":"me"}`);
    expect(redactString('password=hunter2&next=/')).toBe(`password=${MASK}&next=/`);
    expect(redactString("{'api_key': 'abc123'}")).toBe(`{'api_key': '${MASK}'}`);
  });

  it('masks registered secret values wherever they appear', () => {
    registerSecret('my-server-pass');
    expect(redactString('login failed for my-server-pass at host')).toBe(`login failed for ${MASK} at host`);
    registerSecret('abc'); // too short to register
    expect(redactString('abc')).toBe('abc');
  });

  it('deep-redacts objects by key, keeps booleans and harmless fields', () => {
    const o = redact({
      apiKey: 'sk-x', hfToken: 'hf_y', password: 'p', cookie: 'c=1', headers: { Authorization: 'Bearer z', 'x-api-key': 'k' },
      hasKey: true, hasPassword: true, max_tokens: 5, session_id: 'sess-1', nested: [{ secret: 's' }], note: 'Bearer abcdefgh',
    });
    expect(o.apiKey).toBe(MASK);
    expect(o.hfToken).toBe(MASK);
    expect(o.password).toBe(MASK);
    expect(o.cookie).toBe(MASK);
    expect(o.headers.Authorization).toBe(MASK);
    expect(o.headers['x-api-key']).toBe(MASK);
    expect(o.hasKey).toBe(true);
    expect(o.hasPassword).toBe(true);
    expect(o.max_tokens).toBe(5);
    expect(o.session_id).toBe('sess-1');
    expect(o.nested[0].secret).toBe(MASK);
    expect(o.note).toBe(`Bearer ${MASK}`);
  });

  it('redacts Error objects', () => {
    registerSecret('zzz-secret');
    const r = redact(new Error('failed with zzz-secret')) as unknown as { message: string };
    expect(r.message).not.toContain('zzz-secret');
  });

  it('key classifier', () => {
    expect(isSensitiveKey('ARK_API_KEY')).toBe(true);
    expect(isSensitiveKey('Proxy-Authorization')).toBe(true);
    expect(isSensitiveKey('set-cookie')).toBe(true);
    expect(isSensitiveKey('cookieName')).toBe(false);
    expect(isSensitiveKey('max_tokens')).toBe(false);
    expect(isSensitiveKey('turn_id')).toBe(false);
  });

  it('truncates long strings', () => {
    const t = truncateDeep({ a: 'x'.repeat(500), b: [1, 2] }, 10);
    expect(t.a).toMatch(/^x{10}…\(500\)$/);
    expect(t.b).toEqual([1, 2]);
  });
});
