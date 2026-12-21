// The server client against the fake server (node:http transport, Node's WebSocket).
import { spawn, type ChildProcess } from 'node:child_process';
import { join, resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { ConnectionStep } from '@shared/api';
import { nodeHttp } from '../../src/main/http';
import { normalizeServerUrl, parseSetCookie, ServerClient } from '../../src/main/server-client';
import { testPort } from './helpers';

const ROOT = resolve(__dirname, '..', '..');
const NEW_PORT = testPort(8);
const OLD_PORT = testPort(9);
const procs: ChildProcess[] = [];

function start(port: number, extra: string[]): Promise<void> {
  return new Promise((res, rej) => {
    const p = spawn(process.execPath, [join(ROOT, 'test/fake-server/server.mjs'), '--port', String(port), ...extra], { stdio: ['ignore', 'pipe', 'inherit'] });
    procs.push(p);
    p.stdout!.on('data', (d) => String(d).includes('fake server on') && res());
    p.on('exit', (c) => rej(new Error(`fake server exited ${c}`)));
  });
}

beforeAll(async () => {
  await Promise.all([start(NEW_PORT, ['--password', 'pw-123']), start(OLD_PORT, ['--old', '--password', ''])]);
});
afterAll(() => procs.forEach((p) => p.kill('SIGTERM')));

const client = new ServerClient(nodeHttp);

describe('url + cookie parsing', () => {
  it('normalises addresses', () => {
    expect(normalizeServerUrl('alice.example.com')).toEqual({ origin: 'https://alice.example.com', wsUrl: 'wss://alice.example.com/ws' });
    expect(normalizeServerUrl('127.0.0.1:18880')).toEqual({ origin: 'http://127.0.0.1:18880', wsUrl: 'ws://127.0.0.1:18880/ws' });
    expect(normalizeServerUrl('http://localhost:1/some/path?x=1')).toEqual({ origin: 'http://localhost:1', wsUrl: 'ws://localhost:1/ws' });
    expect(normalizeServerUrl('wss://h.example/ws')).toEqual({ origin: 'https://h.example', wsUrl: 'wss://h.example/ws' });
    expect(() => normalizeServerUrl('')).toThrow();
    expect(() => normalizeServerUrl('https://u:p@h.example')).toThrow();
  });
  it('takes the cookie name from Set-Cookie (never hard-coded)', () => {
    const c = parseSetCookie(['whatever_name=abc123; HttpOnly; Path=/; SameSite=Lax; Max-Age=60'], 1000);
    expect(c).toEqual({ header: 'whatever_name=abc123', names: ['whatever_name'], expiresAt: 61000 });
    expect(parseSetCookie(['a=1; Path=/', 'b=2'])?.header).toBe('a=1; b=2');
    expect(parseSetCookie(['gone=; Max-Age=0'])).toBeNull();
    expect(parseSetCookie(undefined)).toBeNull();
  });
});

describe('connection test', () => {
  it('all four steps against a current server, cookie in the WS handshake', async () => {
    const steps: ConnectionStep[] = [];
    const { report, cookie } = await client.test(`127.0.0.1:${NEW_PORT}`, 'pw-123', (s) => steps.push(s));
    expect(report.ok).toBe(true);
    expect(report.steps.map((s) => s.state)).toEqual(['ok', 'ok', 'ok', 'ok']);
    expect(steps.filter((s) => s.state === 'running').map((s) => s.id)).toEqual(['health', 'login', 'info', 'ws']);
    expect(cookie?.names).toEqual(['alice_test_session']);
    expect(report.clientTools).toBe(true);
    expect(report.olderServer).toBe(false);
    expect(report.brains.map((b) => b.id)).toEqual(['qwen38', 'moss8b']);
    expect(report.personas[0].id).toBe('alice');
    const st = (await (await fetch(`http://127.0.0.1:${NEW_PORT}/__test/state`)).json()) as { handshakes: { cookie: string }[] };
    expect(st.handshakes.at(-1)?.cookie).toBe(cookie?.header);
  });

  it('wrong password stops at login; later steps are skipped', async () => {
    const { report } = await client.test(`http://127.0.0.1:${NEW_PORT}`, 'nope', () => undefined);
    expect(report.ok).toBe(false);
    expect(report.steps.map((s) => s.state)).toEqual(['ok', 'fail', 'skip', 'skip']);
    expect(report.steps[1].code).toBe('bad_password');
  });

  it('no password where one is required', async () => {
    const { report } = await client.test(`http://127.0.0.1:${NEW_PORT}`, null, () => undefined);
    expect(report.steps[1]).toMatchObject({ state: 'fail', code: 'password_required' });
  });

  it('an older server (no /api/info, no feature) passes as "no computer control" (§4c)', async () => {
    const { report } = await client.test(`http://127.0.0.1:${OLD_PORT}`, null, () => undefined);
    expect(report.ok).toBe(true);
    expect(report.olderServer).toBe(true);
    expect(report.clientTools).toBe(false);
    expect(report.steps[1].detail).toMatch(/不需要密码/);
    expect(report.steps[2].detail).toMatch(/旧版服务器/);
  });

  it('unreachable server fails at health', async () => {
    const { report } = await client.test('http://127.0.0.1:1', null, () => undefined);
    expect(report.steps[0]).toMatchObject({ state: 'fail', code: 'network' });
  });

  it('bad url', async () => {
    const { report } = await client.test('http://', null, () => undefined);
    expect(report.steps[0].code).toBe('bad_url');
  });

  it('ws probe without the cookie is refused (4401)', async () => {
    const r = await client.wsProbe(normalizeServerUrl(`http://127.0.0.1:${NEW_PORT}`), null, 4000);
    expect(r).toMatchObject({ ok: false, code: 'unauthorized' });
  });
});
