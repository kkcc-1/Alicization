#!/usr/bin/env node
// A fake ALICE server for tests (no models, no GPU). Speaks just enough of protocol alicization.v0 and the
// client-tools contract (protocol-client-tools.md v1, incl. §4b cancel and §4c details).
//
//   node test/fake-server/server.mjs [--port 18974] [--password test-pass] [--old] [--no-devlog] [--auto-call desktop_clipboard_write]
//
//   GET  /health                -> {ok, instance_id, sessions}
//   POST /login                 -> 303 + Set-Cookie (cookie name deliberately NOT the real server's) / 401
//   GET  /api/info              -> {protocol, features: ["client_tools", "devlog"], ...}  (404 with --old)
//   POST /api/devlog            -> the developer log upload: {ok, stored, server_ms} (404 with --old / --no-devlog)
//   GET  /info                  -> legacy info
//   GET  /api/brains, /api/personas
//   WS   /ws                    -> session.created (capability block flat on the event), session.update handling,
//                                  client_tool.call after the tools are declared (--auto-call), records results
//   GET  /__test/state          -> everything recorded (handshake headers, session.updates, results) for assertions
//   POST /__test/call?name=..&args=<json>&timeout_ms=..   -> send a client_tool.call on the newest socket
//   POST /__test/cancel?call_id=..&reason=..              -> send client_tool.cancel
//   POST /__test/event          (JSON body)               -> send any event on the newest socket
//   POST /__test/close?code=4401                          -> close the newest socket with a code
import { createHash, randomBytes } from 'node:crypto';
import http from 'node:http';
import { WebSocketServer } from 'ws';

const args = process.argv.slice(2);
const opt = (n, d) => {
  const i = args.indexOf(n);
  return i >= 0 ? args[i + 1] : d;
};
const PORT = Number(opt('--port', process.env.FAKE_PORT ?? 18974));
const PASSWORD = opt('--password', process.env.FAKE_PASSWORD ?? 'test-pass');
const OLD = args.includes('--old');
const DEVLOG = !OLD && !args.includes('--no-devlog');
const AGENTS = args.includes('--agents');
const FEATURES = OLD ? [] : ['client_tools', ...(AGENTS ? ['client_agents'] : []), ...(DEVLOG ? ['devlog'] : [])];
const AUTO_CALL = opt('--auto-call', process.env.FAKE_AUTO_CALL ?? '');
const COOKIE = 'alice_test_session';
const TOKEN = createHash('sha256').update(`fake:${PASSWORD}`).digest('hex').slice(0, 32);
const INSTANCE = `srv-fake${randomBytes(2).toString('hex')}`;

const state = { agentFrames: [], handshakes: [], updates: [], results: [], calls: [], cancels: [], logins: [], clientEvents: [], devlog: [], devlogPosts: 0, sessions: 0 };
const sockets = [];

const BRAINS = {
  default: 'qwen38',
  current: 'qwen38',
  items: [
    { id: 'qwen38', arch: 'cascade', label: 'Qwen3.8 级联', note: '默认', available: true },
    { id: 'moss8b', arch: 'audio', label: 'MOSS-Audio 8B', available: false },
  ],
};
const PERSONAS = { default: 'alice', current: 'alice', items: [{ id: 'alice', label: 'ALICE', summary: 'test persona', is_default: true }], writable: false };
const CT = { version: 1, max_tools: 24, timeout_s: 20, max_result_bytes: 16384, name_prefix: 'desktop_' };

function cookieOk(header) {
  if (!PASSWORD) return true;
  return (header ?? '').split(';').some((p) => p.trim() === `${COOKIE}=${TOKEN}`);
}

function json(res, status, body, headers = {}) {
  res.writeHead(status, { 'content-type': 'application/json', ...headers });
  res.end(JSON.stringify(body));
}

function readBody(req) {
  return new Promise((r) => {
    const c = [];
    req.on('data', (d) => c.push(d));
    req.on('end', () => r(Buffer.concat(c).toString('utf8')));
  });
}

function newest() {
  return sockets.filter((s) => s.readyState === 1).at(-1) ?? null;
}

function sendCall(ws, name, args, timeoutMs = 20000) {
  const ev = { type: 'client_tool.call', instance_id: INSTANCE, call_id: `ct_${randomBytes(6).toString('hex')}`, name, arguments: args, turn_id: 't1', response_id: 'r1', timeout_ms: timeoutMs };
  state.calls.push({ ...ev, t: Date.now() });
  ws.send(JSON.stringify(ev));
  return ev;
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
  const p = url.pathname;
  if (p === '/health') return json(res, 200, { ok: true, instance_id: INSTANCE, sessions: state.sessions });
  if (p === '/login' && req.method === 'POST') {
    const body = new URLSearchParams(await readBody(req));
    const ok = PASSWORD && body.get('password') === PASSWORD;
    state.logins.push({ ok, t: Date.now() });
    if (!ok) {
      res.writeHead(401, { 'content-type': 'text/html' });
      return res.end('<p>wrong password</p>');
    }
    res.writeHead(303, { location: '/', 'set-cookie': `${COOKIE}=${TOKEN}; HttpOnly; Path=/; SameSite=Lax; Max-Age=2592000` });
    return res.end();
  }
  if (p.startsWith('/__test/')) {
    const ws = newest();
    if (p === '/__test/state') return json(res, 200, { ...state, instance: INSTANCE, open: sockets.filter((s) => s.readyState === 1).length });
    if (p === '/__test/reset') {
      for (const k of ['handshakes', 'updates', 'results', 'calls', 'cancels', 'logins', 'clientEvents', 'devlog']) state[k] = [];
      return json(res, 200, { ok: true });
    }
    if (!ws) return json(res, 409, { error: 'no open socket' });
    if (p === '/__test/call') {
      const ev = sendCall(ws, url.searchParams.get('name') ?? 'desktop_system_info', JSON.parse(url.searchParams.get('args') ?? '{}'), Number(url.searchParams.get('timeout_ms') ?? 20000));
      return json(res, 200, ev);
    }
    if (p === '/__test/cancel') {
      const ev = { type: 'client_tool.cancel', instance_id: INSTANCE, call_id: url.searchParams.get('call_id'), reason: url.searchParams.get('reason') ?? 'timeout' };
      state.cancels.push(ev);
      ws.send(JSON.stringify(ev));
      return json(res, 200, ev);
    }
    if (p === '/__test/event') {
      const ev = JSON.parse(await readBody(req));
      ws.send(JSON.stringify({ instance_id: INSTANCE, ...ev }));
      return json(res, 200, { ok: true });
    }
    if (p === '/__test/close') {
      ws.close(Number(url.searchParams.get('code') ?? 1011), url.searchParams.get('reason') ?? 'test close');
      return json(res, 200, { ok: true });
    }
  }
  // OpenAI-compatible endpoints for the API-mode connectivity tests (key: "test-key")
  if (p.startsWith('/v1/') && req.method === 'POST') {
    const body = await readBody(req);
    if (req.headers.authorization !== 'Bearer test-key') return json(res, 401, { error: { message: 'invalid api key' } });
    if (p === '/v1/chat/completions' && JSON.parse(body).stream) {
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"content":"你好。"}}]}\n\n');
      return res.end('data: [DONE]\n\n');
    }
    if (p === '/v1/chat/completions') return json(res, 200, { id: 'x', choices: [{ index: 0, message: { role: 'assistant', content: 'p' } }] });
    if (p === '/v1/audio/transcriptions') return json(res, 200, { text: '' });
    if (p === '/v1/audio/speech') {
      res.writeHead(200, { 'content-type': 'audio/mpeg' });
      return res.end(randomBytes(2048));
    }
    return json(res, 404, { error: { message: 'no such endpoint' } });
  }
  if (!cookieOk(req.headers.cookie)) return json(res, 401, { error: 'unauthorized' });
  if (p === '/api/info') {
    if (OLD) return json(res, 404, { detail: 'Not Found' });
    return json(res, 200, { instance_id: INSTANCE, pipeline: 'fake', protocol: 'alicization.v0', features: FEATURES, languages: { reply: ['en', 'ja', 'zh'], input: ['auto', 'ja', 'zh', 'en'] } });
  }
  if (p === '/api/devlog' && req.method === 'POST') {
    if (!DEVLOG) return json(res, 404, { detail: 'Not Found' });
    let body;
    try {
      body = JSON.parse(await readBody(req));
    } catch {
      return json(res, 400, { ok: false, error: 'bad_json' });
    }
    if (!body || !Array.isArray(body.events)) return json(res, 400, { ok: false, error: 'bad_events' });
    state.devlogPosts++;
    for (const e of body.events) state.devlog.push({ ...e, _session_id: body.session_id, _client_session: body.client_session, _app_version: body.app_version });
    return json(res, 200, { ok: true, stored: body.events.length, server_ms: Date.now() });
  }
  if (p === '/info') return json(res, 200, { instance_id: INSTANCE, pipeline: 'fake', protocol: 'alicization.v0' });
  if (p === '/api/brains') return json(res, 200, { ...BRAINS, personas: PERSONAS });
  if (p === '/api/personas') return json(res, 200, PERSONAS);
  json(res, 404, { detail: 'Not Found' });
});

const wss = new WebSocketServer({ noServer: true });
server.on('upgrade', (req, socket, head) => {
  const u = new URL(req.url, 'http://x');
  if (u.pathname !== '/ws') return socket.destroy();
  state.handshakes.push({ t: Date.now(), cookie: req.headers.cookie ?? null, origin: req.headers.origin ?? null, ua: req.headers['user-agent'] ?? '' });
  wss.handleUpgrade(req, socket, head, (ws) => {
    if (!cookieOk(req.headers.cookie)) {
      ws.close(4401, 'unauthorized');
      return;
    }
    state.sessions++;
    sockets.push(ws);
    const sessionId = `sess-${randomBytes(3).toString('hex')}`;
    const created = {
      type: 'session.created',
      instance_id: INSTANCE,
      session_id: sessionId,
      protocol: 'alicization.v0',
      audio: { input: { sample_rate: 16000, frame_ms: 80, encoding: 'pcm16' }, output: { sample_rate: 44100, encoding: 'pcm16' } },
      brains: BRAINS,
      personas: PERSONAS,
      ...(OLD ? {} : { features: FEATURES, client_tools: CT }),
    };
    if (AGENTS) created.client_agents = { version: 1, max_backends: 8 };
    ws.send(JSON.stringify(created));
    let autoCalled = false;
    ws.on('message', (data, isBinary) => {
      if (isBinary) return; // uplink audio
      let ev;
      try {
        ev = JSON.parse(String(data));
      } catch {
        return;
      }
      if (ev.type !== 'playback.ack') state.clientEvents.push({ type: ev.type, t: Date.now() });
      if (AGENTS && ev.type.startsWith('client_agent.')) {
        state.agentFrames.push(ev);
        if (ev.type === 'client_agent.hello') {
          ws.send(JSON.stringify({ type: 'client_agent.hello_ack', instance_id: INSTANCE, device_id: ev.device_id,
            boot_id: ev.boot_id, backends: ev.backends.map(b => b.name), acked_seq: ev.last_event_seq }));
        }
      }
      if (ev.type === 'session.update') {
        state.updates.push({ t: Date.now(), ...ev, audio: undefined, client: undefined });
        if (ev.client_tools !== undefined) {
          if (OLD) {
            ws.send(JSON.stringify({ type: 'error', instance_id: INSTANCE, code: 'client_tools_disabled', message: 'client tools are not enabled on this server' }));
            return;
          }
          const tools = ev.client_tools?.tools ?? [];
          const bad = tools.find((t) => !/^desktop_[a-z0-9_]{1,48}$/.test(t.name) || (t.description ?? '').length > 600);
          if (ev.client_tools && ev.client_tools.version !== 1) {
            ws.send(JSON.stringify({ type: 'error', instance_id: INSTANCE, code: 'bad_client_tools', message: 'version must be 1' }));
          } else if (bad) {
            ws.send(JSON.stringify({ type: 'error', instance_id: INSTANCE, code: 'bad_client_tools', message: `bad tool ${bad.name}` }));
          } else if (AUTO_CALL && !autoCalled && tools.some((t) => t.name === AUTO_CALL)) {
            autoCalled = true;
            setTimeout(() => sendCall(ws, AUTO_CALL, AUTO_CALL === 'desktop_clipboard_write' ? { text: 'from the fake server' } : {}), 400);
          }
        }
      } else if (ev.type === 'client_tool.result') {
        const call = state.calls.find((c) => c.call_id === ev.call_id);
        state.results.push({ ...ev, t: Date.now(), ms: call ? Date.now() - call.t : null, known: !!call });
      }
    });
    ws.on('close', () => {
      state.sessions = Math.max(0, state.sessions - 1);
    });
  });
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`fake server on http://127.0.0.1:${PORT} (password ${PASSWORD ? 'set' : 'off'}${OLD ? ', old' : ''}${AUTO_CALL ? `, auto-call ${AUTO_CALL}` : ''})`);
});
