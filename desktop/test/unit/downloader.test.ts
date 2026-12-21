// Downloader against a local HTTP server (Range support, corruption, slow bodies) on port testPort(7) (18977).
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { Downloader, type DlFile } from '../../src/main/downloader';
import { tempDir, testPort } from './helpers';

const PORT = testPort(7);
const blob = Buffer.alloc(300_000);
for (let i = 0; i < blob.length; i++) blob[i] = (i * 31 + 7) & 0xff;
const sha = createHash('sha256').update(blob).digest('hex');

let server: http.Server;
const seen: { path: string; range: string | null }[] = [];
let corruptCount = 0;

beforeAll(async () => {
  server = http.createServer((req, res) => {
    const u = new URL(req.url!, 'http://x');
    const range = req.headers.range ?? null;
    seen.push({ path: u.pathname, range });
    let body = blob;
    if (u.pathname === '/corrupt-once' && corruptCount++ === 0) {
      body = Buffer.from(blob);
      body[10] ^= 0xff;
    }
    if (u.pathname === '/always-corrupt') {
      body = Buffer.from(blob);
      body[10] ^= 0xff;
    }
    if (u.pathname === '/404') {
      res.writeHead(404);
      return res.end();
    }
    if (u.pathname === '/flaky' && seen.filter((s) => s.path === '/flaky').length <= 2) {
      res.writeHead(503);
      return res.end();
    }
    const m = range && u.pathname !== '/no-range' ? /bytes=(\d+)-/.exec(range) : null;
    const start = m ? Number(m[1]) : 0;
    const part = body.subarray(start);
    res.writeHead(m ? 206 : 200, { 'content-length': part.length, ...(m ? { 'content-range': `bytes ${start}-${body.length - 1}/${body.length}` } : {}) });
    if (u.pathname === '/slow') {
      // dribble the body so a pause / cancel lands mid-file
      let o = 0;
      const tick = () => {
        if (res.destroyed) return;
        if (o >= part.length) return res.end();
        res.write(part.subarray(o, o + 16384));
        o += 16384;
        setTimeout(tick, 20);
      };
      return tick();
    }
    res.end(part);
  });
  await new Promise<void>((r) => server.listen(PORT, '127.0.0.1', () => r()));
});
afterAll(() => new Promise<void>((r) => server.close(() => r())));

const base = () => `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
function file(dir: string, path: string, over: Partial<DlFile> = {}): DlFile {
  return { id: path, modelId: 'm', path, label: path, url: `${base()}/${path}`, dest: join(dir, path.replace(/\W/g, '_')), size: blob.length, sha256: sha, ...over };
}
function dl(over: Partial<ConstructorParameters<typeof Downloader>[0]> = {}) {
  return new Downloader({ fetch: (u, i) => fetch(u, i), freeBytes: async () => 10 * 2 ** 30, backoffMs: () => 10, spaceMargin: 0, ...over });
}
function idle(d: Downloader): Promise<void> {
  return new Promise((r) => d.once('idle', () => r()));
}

describe('downloader', () => {
  it('downloads and verifies sha256; progress is throttled', async () => {
    const dir = tempDir();
    const d = dl({ throttleMs: 250 });
    let events = 0;
    d.on('progress', () => events++);
    const f = file(dir, 'ok');
    const done = idle(d);
    expect((await d.start([f])).ok).toBe(true);
    await done;
    expect(d.status()[0].state).toBe('done');
    expect(readFileSync(f.dest).equals(blob)).toBe(true);
    expect(existsSync(`${f.dest}.part`)).toBe(false);
    expect(events).toBeLessThan(20);
  });

  it('resumes a .part file with an HTTP Range request', async () => {
    const dir = tempDir();
    const f = file(dir, 'resume');
    writeFileSync(`${f.dest}.part`, blob.subarray(0, 100_000));
    const d = dl();
    const done = idle(d);
    await d.start([f]);
    await done;
    expect(seen.filter((s) => s.path === '/resume').at(-1)?.range).toBe('bytes=100000-');
    expect(readFileSync(f.dest).equals(blob)).toBe(true);
  });

  it('restarts the file when the server ignores Range (200)', async () => {
    const dir = tempDir();
    const f = file(dir, 'no-range');
    writeFileSync(`${f.dest}.part`, Buffer.alloc(5000, 1));
    const d = dl();
    const done = idle(d);
    await d.start([f]);
    await done;
    expect(d.status()[0].state).toBe('done');
    expect(readFileSync(f.dest).equals(blob)).toBe(true);
  });

  it('a checksum mismatch is downloaded once more, then succeeds', async () => {
    const dir = tempDir();
    const d = dl();
    const warns: unknown[] = [];
    d.on('warn', (w) => warns.push(w));
    const f = file(dir, 'corrupt-once');
    const done = idle(d);
    await d.start([f]);
    await done;
    expect(d.status()[0].state).toBe('done');
    expect(warns.some((w) => (w as { code: string }).code === 'checksum_mismatch_retry')).toBe(true);
  });

  it('a file that never matches fails with checksum_mismatch and leaves nothing behind', async () => {
    const dir = tempDir();
    const d = dl();
    const errors: { error: string }[] = [];
    d.on('file-error', (e) => errors.push(e));
    const f = file(dir, 'always-corrupt');
    const done = idle(d);
    await d.start([f]);
    await done;
    expect(d.status()[0]).toMatchObject({ state: 'error', error: 'checksum_mismatch' });
    expect(errors[0].error).toBe('checksum_mismatch');
    expect(existsSync(f.dest)).toBe(false);
    expect(existsSync(`${f.dest}.part`)).toBe(false);
  });

  it('retries 5xx with back-off, fails fast on 404', async () => {
    const dir = tempDir();
    const d = dl();
    const done = idle(d);
    await d.start([file(dir, 'flaky'), file(dir, '404')]);
    await done;
    const st = Object.fromEntries(d.status().map((s) => [s.id, s]));
    expect(st.flaky.state).toBe('done');
    expect(st.flaky.attempts).toBe(3);
    expect(st['404']).toMatchObject({ state: 'error', error: 'HTTP 404', attempts: 1 });
  });

  it('cancel deletes the partial file', async () => {
    const dir = tempDir();
    const d = dl();
    const f = file(dir, 'slow');
    await d.start([f]);
    await new Promise((r) => setTimeout(r, 120));
    const done = idle(d);
    d.cancel();
    await done;
    expect(d.status()[0].state).toBe('cancelled');
    expect(existsSync(`${f.dest}.part`)).toBe(false);
    expect(existsSync(f.dest)).toBe(false);
  });

  it('pause keeps the partial file; resume continues with Range', async () => {
    const dir = tempDir();
    const d = dl();
    const f = file(dir, 'slow');
    await d.start([f]);
    await new Promise((r) => setTimeout(r, 150));
    const paused = idle(d);
    d.pause();
    await paused;
    expect(d.status()[0].state).toBe('paused');
    const have = statSync(`${f.dest}.part`).size;
    expect(have).toBeGreaterThan(0);
    const done = idle(d);
    d.resume();
    await done;
    expect(d.status()[0].state).toBe('done');
    expect(seen.filter((s) => s.path === '/slow').at(-1)?.range).toBe(`bytes=${have}-`);
    expect(readFileSync(f.dest).equals(blob)).toBe(true);
  });

  it('refuses to start when the disk is too small', async () => {
    const dir = tempDir();
    const d = dl({ freeBytes: async () => 1000 });
    const r = await d.start([file(dir, 'ok')]);
    expect(r).toMatchObject({ ok: false, error: 'no_space' });
    expect(d.status()).toHaveLength(0);
  });

  it('two files at a time', async () => {
    const dir = tempDir();
    const d = dl();
    let maxActive = 0;
    d.on('progress', (s: { state: string }[]) => (maxActive = Math.max(maxActive, s.filter((x) => x.state === 'downloading').length)));
    const done = idle(d);
    await d.start(['slow', 'ok', 'resume', 'no-range'].map((p, i) => file(dir, p, { id: `f${i}`, dest: join(dir, `f${i}`) })));
    await done;
    expect(maxActive).toBeLessThanOrEqual(2);
    expect(d.status().every((s) => s.state === 'done')).toBe(true);
  });
});
