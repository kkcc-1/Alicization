// The developer log (logging.uploadToServer): the uploader's batching, session grouping, retry back-off, memory cap,
// unsupported servers, 413 split, clock sync; the server-event picking of the pet. Fake transport and timers only.
import { describe, expect, it } from 'vitest';
import type { HttpRequest, HttpResponse } from '../../src/main/http';
import { BACKOFF_MS, BATCH_EVENTS, cleanEvent, DevlogUploader, MAX_QUEUED, newClientSession, ORPHAN_WAIT_MS, type DevlogEvent } from '../../src/main/devlog';
import { pickServerEvent, pickTrackSettings, SERVER_EVENT_FIELDS } from '@shared/devlog-events';
import { defaultConfig, sanitizeConfig } from '@shared/config';

type Reply = { status: number; body?: unknown } | Error;

function rig(opts: { replies?: (req: HttpRequest) => Reply; enabled?: boolean; endpoint?: boolean } = {}) {
  let now = 1_800_000_000_000;
  const reqs: { req: HttpRequest; body: Record<string, unknown> | null }[] = [];
  const local: DevlogEvent[] = [];
  let enabled = opts.enabled ?? true;
  const replies =
    opts.replies ??
    ((req: HttpRequest): Reply =>
      req.url.endsWith('/info') ? { status: 200, body: { features: ['devlog'] } } : { status: 200, body: { ok: true, stored: 1, server_ms: now + 2000 } });
  const http = async (req: HttpRequest): Promise<HttpResponse> => {
    reqs.push({ req, body: req.body ? (JSON.parse(String(req.body)) as Record<string, unknown>) : null });
    now += 10; // 10 ms round trip
    const r = replies(req);
    if (r instanceof Error) throw r;
    return { status: r.status, headers: {}, body: Buffer.from(JSON.stringify(r.body ?? {})), ms: 10 };
  };
  const up = new DevlogUploader({
    http,
    endpoint: () => (opts.endpoint === false ? null : { origin: 'http://srv.test', wsUrl: 'ws://srv.test/ws' }),
    cookie: () => ({ header: 'gate=tok', names: ['gate'], expiresAt: null }),
    enabled: () => enabled,
    appVersion: '0.1.2',
    clientSession: 'run-test',
    local: (e) => local.push(e),
    now: () => now,
    setTimer: () => 0,
    clearTimer: () => undefined,
  });
  return {
    up,
    reqs,
    posts: () => reqs.filter((r) => r.req.method === 'POST'),
    local,
    tick: (ms: number) => {
      now += ms;
    },
    now: () => now,
    setEnabled: (v: boolean) => {
      enabled = v;
    },
  };
}

describe('client run id and event cleaning', () => {
  it('makes an id the server accepts', () => {
    expect(newClientSession()).toMatch(/^[A-Za-z0-9_-]{1,64}$/);
  });
  it('keeps kind, fills ts, caps long strings, refuses non-objects', () => {
    expect(cleanEvent({ kind: 'a', x: 1 }, 5)).toEqual({ ts: 5, kind: 'a', x: 1 });
    expect(cleanEvent({ kind: '' }, 5)).toBeNull();
    expect(cleanEvent('x', 5)).toBeNull();
    expect(cleanEvent({ kind: 'k'.repeat(65) }, 5)).toBeNull();
    const long = cleanEvent({ kind: 'a', text: 'x'.repeat(5000) }, 5)!;
    expect((long.text as string).length).toBe(4001);
    const huge = cleanEvent({ kind: 'a', list: Array.from({ length: 2000 }, (_, i) => `item-${i}`) }, 5)!;
    expect(huge.truncated).toBeGreaterThan(16 * 1024);
    expect(huge.list).toBeUndefined();
  });
});

describe('DevlogUploader', () => {
  it('writes every event locally and uploads batches with the cookie, grouped by session', async () => {
    const r = rig();
    r.up.push({ kind: 'mic.settings', session_id: null });   // before the session: goes with the next one
    r.up.push({ kind: 'session.created', session_id: 's1', features: ['devlog'] });
    r.up.push({ kind: 'playback.start', session_id: 's1', response_id: 'r1' });
    r.up.push({ kind: 'session.created', session_id: 's2', features: ['devlog'] });
    r.up.push({ kind: 'playback.end', session_id: 's2', response_id: 'r2' });
    expect(r.local.map((e) => e.kind)).toEqual(['mic.settings', 'session.created', 'playback.start', 'session.created', 'playback.end']);
    await r.up.flush('timer');
    const posts = r.posts();
    // features came with session.created: no /info probe
    expect(r.reqs.some((q) => q.req.url.endsWith('/info'))).toBe(false);
    // the event recorded before any session goes with the session that follows it (s1); the clock.sync record of the
    // first round trip is sent in the same flush
    expect(posts.map((p) => p.body!.session_id)).toEqual(['s1', 's2', 's1']);
    expect((posts[0].body!.events as DevlogEvent[]).map((e) => e.kind)).toEqual(['mic.settings', 'session.created', 'playback.start']);
    expect((posts[2].body!.events as DevlogEvent[]).map((e) => e.kind)).toEqual(['clock.sync']);
    expect(posts[0].req.headers!.cookie).toBe('gate=tok');
    expect(posts[0].req.url).toBe('http://srv.test/api/devlog');
    expect(posts[0].body).toMatchObject({ app: 'alice-desktop', app_version: '0.1.2', client_session: 'run-test' });
    expect(r.up.status()).toMatchObject({ queued: 0, uploaded: 6, supported: true });
  });

  it('waits for a session before sending pre-session events, then gives up after 30 s', async () => {
    const r = rig();
    r.up.push({ kind: 'app.start' });
    r.up.push({ kind: 'session.created', features: ['devlog'] });   // no id: features only
    await r.up.flush('timer');
    expect(r.posts()).toHaveLength(0);
    r.tick(ORPHAN_WAIT_MS + 1);
    await r.up.flush('timer');
    expect(r.posts()).toHaveLength(1);
    expect(r.posts()[0].body!.session_id).toBeNull();
  });

  it('flushes at once when 200 events are waiting', async () => {
    const r = rig();
    r.up.push({ kind: 'session.created', session_id: 's1', features: ['devlog'] });
    for (let i = 0; i < BATCH_EVENTS; i++) r.up.push({ kind: 'server.event', session_id: 's1', i });
    await new Promise((res) => setTimeout(res, 0));
    await r.up.flush('manual');
    expect(r.posts().length).toBeGreaterThanOrEqual(1);
    expect((r.posts()[0].body!.events as unknown[]).length).toBe(BATCH_EVENTS);
  });

  it('backs off 1 / 2 / 5 / 10 s on failures and keeps the events', async () => {
    let fail = true;
    const r = rig({
      replies: (req) =>
        req.url.endsWith('/info') ? { status: 200, body: { features: ['devlog'] } } : fail ? new Error('ECONNRESET') : { status: 200, body: { ok: true, server_ms: 1 } },
    });
    r.up.push({ kind: 'x', session_id: 's1' });
    // try every 250 ms (the app's timer is 3 s; the back-off decides when a request actually goes out)
    const at: number[] = [];
    for (let k = 0; k < 400 && at.length < 6; k++) {
      const n = r.posts().length;
      await r.up.flush('timer');
      if (r.posts().length > n) at.push(r.now());
      r.tick(250);
    }
    const waits = at.slice(1).map((t, i) => Math.round((t - at[i]) / 250) * 250);
    expect(waits).toEqual([BACKOFF_MS[0], BACKOFF_MS[1], BACKOFF_MS[2], BACKOFF_MS[3], BACKOFF_MS[3]]);
    expect(r.up.status().queued).toBe(1);
    expect(r.up.status().lastError).toBe('ECONNRESET');
    fail = false;
    r.tick(20_000);
    await r.up.flush('timer');
    expect(r.up.status()).toMatchObject({ queued: 0, uploaded: 2, lastError: null }); // the event + its clock.sync
  });

  it('keeps at most 5,000 events and says how many were dropped', async () => {
    const r = rig({ replies: (req) => (req.url.endsWith('/info') ? { status: 200, body: { features: ['devlog'] } } : new Error('offline')) });
    r.up.push({ kind: 'session.created', session_id: 's1', features: ['devlog'] });
    for (let i = 0; i < MAX_QUEUED + 120; i++) r.up.push({ kind: 'server.event', session_id: 's1', i });
    expect(r.up.status().queued).toBe(MAX_QUEUED);
    expect(r.up.status().dropped).toBe(121);
    expect(r.local.length).toBe(MAX_QUEUED + 121); // the local file got everything
    await r.up.flush('manual'); // the request started at 200 events (it fails: back-off)
    r.tick(60_000);
    await r.up.flush('manual');
    const first = r.posts().at(-1)!.body!.events as DevlogEvent[];
    expect(first[0]).toMatchObject({ kind: 'devlog.dropped', n: 121 });
    // the oldest were dropped: the batch starts at event 120
    expect(first[1]).toMatchObject({ kind: 'server.event', i: 120 });
  });

  it('a server without the route: only the local file (and asked again on the next session)', async () => {
    const r = rig({ replies: (req) => (req.url.endsWith('/api/info') ? { status: 404 } : req.url.endsWith('/info') ? { status: 200, body: { protocol: 'v0' } } : { status: 404 }) });
    r.up.push({ kind: 'mic.settings', session_id: 's1' });
    await r.up.flush('timer');
    expect(r.up.status().supported).toBe(false);
    expect(r.reqs.map((q) => q.req.url.replace('http://srv.test', ''))).toEqual(['/api/info', '/info']);
    expect(r.posts()).toHaveLength(0);
    r.up.push({ kind: 'playback.start', session_id: 's1' });
    expect(r.up.status().queued).toBe(0);
    expect(r.local).toHaveLength(2);
    r.up.push({ kind: 'session.created', session_id: 's2', features: ['devlog', 'client_tools'] });
    expect(r.up.status().supported).toBe(true);
    expect(r.up.status().queued).toBe(1);
  });

  it('a 404 on the POST turns uploading off', async () => {
    const r = rig({ replies: (req) => (req.url.endsWith('/info') ? { status: 200, body: { features: ['devlog'] } } : { status: 404 }) });
    r.up.push({ kind: 'a', session_id: 's1' });
    await r.up.flush('timer');
    expect(r.up.status()).toMatchObject({ supported: false, queued: 0 });
  });

  it('413: halves the batch; a single refused event is dropped, not retried forever', async () => {
    const r = rig({
      replies: (req) => {
        if (req.url.endsWith('/info')) return { status: 200, body: { features: ['devlog'] } };
        const n = (JSON.parse(String(req.body)).events as unknown[]).length;
        return n > 2 ? { status: 413, body: { error: 'too_large' } } : { status: 200, body: { ok: true, server_ms: 1 } };
      },
    });
    for (let i = 0; i < 8; i++) r.up.push({ kind: 'e', session_id: 's1', i });
    await r.up.flush('manual');
    const sizes = r.posts().map((p) => (p.body!.events as unknown[]).length);
    expect(sizes.slice(0, 3)).toEqual([8, 4, 2]);
    expect(r.up.status().uploaded).toBeGreaterThanOrEqual(2);
  });

  it('records a clock.sync from the reply (server - client, half the round trip)', async () => {
    const r = rig();
    r.up.push({ kind: 'a', session_id: 's1' });
    await r.up.flush('manual');
    const sync = r.local.find((e) => e.kind === 'clock.sync')!;
    // the fake server's clock is 2 s ahead; the request took 10 ms
    expect(sync).toMatchObject({ rtt_ms: 10, session_id: 's1' });
    expect(Math.abs((sync.offset_ms as number) - 1995)).toBeLessThanOrEqual(10);
  });

  it('nothing happens while the switch is off; no endpoint = keep for later', async () => {
    const r = rig({ enabled: false });
    r.up.push({ kind: 'a', session_id: 's1' });
    expect(r.local).toHaveLength(0);
    await r.up.flush('manual');
    expect(r.reqs).toHaveLength(0);
    const r2 = rig({ endpoint: false });
    r2.up.push({ kind: 'a', session_id: 's1' });
    await r2.up.flush('manual');
    expect(r2.reqs).toHaveLength(0);
    expect(r2.up.status().queued).toBe(1);
  });

  it('flushAll sends everything waiting (app quit) and stops when the server is unreachable', async () => {
    const r = rig();
    r.up.push({ kind: 'session.created', session_id: 's1', features: ['devlog'] });
    for (let i = 0; i < 450; i++) r.up.push({ kind: 'e', session_id: 's1' });
    await r.up.flushAll(3000, 'quit');
    expect(r.up.status().queued).toBeLessThanOrEqual(1);
    const r2 = rig({ replies: (req) => (req.url.endsWith('/info') ? { status: 200, body: { features: ['devlog'] } } : new Error('down')) });
    r2.up.push({ kind: 'e', session_id: 's1' });
    await r2.up.flushAll(3000, 'quit');
    expect(r2.posts()).toHaveLength(1);
  });
});

describe('server events kept by the pet', () => {
  it('keeps the listed types with their ids, text and the server clock', () => {
    expect(pickServerEvent({ type: 'conversation.item.transcript', instance_id: 'i', turn_id: 't0', text: '你好', status: 'done', revision: 3, t_server: 12.5 })).toEqual({
      type: 'conversation.item.transcript',
      turn_id: 't0',
      text: '你好',
      status: 'done',
      t_server: 12.5,
    });
    expect(pickServerEvent({ type: 'overlap.decision', decision: 'interrupt', text: '停一下', p_interrupt: 0.99, audio_file: 'x_o1.pcm', lang: 'zh' })).toEqual({
      type: 'overlap.decision',
      decision: 'interrupt',
      text: '停一下',
      p_interrupt: 0.99,
      audio_file: 'x_o1.pcm',
    });
    expect(pickServerEvent({ type: 'response.text.delta', text: 'x' })).toBeNull();
    expect(pickServerEvent({ type: 'harness.tasks', tasks: [] })).toBeNull();
    expect(pickServerEvent(null)).toBeNull();
    // fields inside `extra` (older protocol builders) are found too
    expect(pickServerEvent({ type: 'playback.cancel', response_id: 'r', extra: { reason: 'short_phrase:停', since_onset_ms: 640 } })).toMatchObject({ reason: 'short_phrase:停', since_onset_ms: 640 });
    expect(Object.keys(SERVER_EVENT_FIELDS)).toContain('response.first_audio');
    const long = pickServerEvent({ type: 'response.text_done', response_id: 'r', text: 'あ'.repeat(3000) })!;
    expect((long.text as string).length).toBe(2001);
  });
  it('picks the mic settings that matter', () => {
    expect(pickTrackSettings({ echoCancellation: true, noiseSuppression: false, autoGainControl: false, sampleRate: 48000, deviceId: 'secret-ish', groupId: 'g' })).toEqual({
      echoCancellation: true,
      noiseSuppression: false,
      autoGainControl: false,
      sampleRate: 48000,
    });
  });
});

describe('config', () => {
  it('uploadToServer defaults to off and survives sanitising', () => {
    const base = defaultConfig('desk-test0000-0000-000000000000');
    expect(base.logging).toEqual({ logTranscript: false, uploadToServer: false });
    expect(sanitizeConfig({ logging: { uploadToServer: false } }, base).logging).toEqual({ logTranscript: false, uploadToServer: false });
    expect(sanitizeConfig({ logging: {} }, base).logging.uploadToServer).toBe(false);
    expect(sanitizeConfig({ logging: { uploadToServer: 'yes' } }, base).logging.uploadToServer).toBe(false);
  });
});

describe('asking the server', () => {
  const cases: [string, Record<string, { status: number; body?: unknown }>, boolean | null][] = [
    ['V19 + devlog: /api/info 404, /info lists devlog', { '/api/info': { status: 404 }, '/info': { status: 200, body: { features: ['devlog'] } } }, true],
    ['client tools + devlog: /api/info lists both', { '/api/info': { status: 200, body: { features: ['client_tools', 'devlog'] } }, '/info': { status: 200, body: {} } }, true],
    ['client tools only', { '/api/info': { status: 200, body: { features: ['client_tools'] } }, '/info': { status: 200, body: {} } }, false],
    ['older server', { '/api/info': { status: 404 }, '/info': { status: 200, body: { protocol: 'v0' } } }, false],
    ['gate refuses (cookie expired): not decided, retried later', { '/api/info': { status: 401 }, '/info': { status: 401 } }, null],
  ];
  for (const [name, routes, want] of cases) {
    it(name, async () => {
      const r = rig({ replies: (req) => routes[new URL(req.url).pathname] ?? { status: 200, body: { ok: true, server_ms: 1 } } });
      r.up.push({ kind: 'a', session_id: 's1' });
      await r.up.flush('timer');
      expect(r.up.status().supported).toBe(want);
      expect(r.posts().length > 0).toBe(!!want);
    });
  }
});
