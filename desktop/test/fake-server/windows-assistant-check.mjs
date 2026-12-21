// Optional Windows acceptance kit. No external server, shell, real adapter or model.
// The test service has no HTTP control API. Only its terminal can trigger fixed fixtures.
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { basename, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';

export async function startLab(parent, log = console.log) {
  mkdirSync(parent, { recursive: true });
  const root = mkdtempSync(join(parent, 'ALICE-lab-'));
  const profile = join(root, 'profile');
  const workspace = join(root, 'workspace');
  for (const folder of [profile, workspace]) mkdirSync(folder);
  const info = { protocol: 'alicization.v0', instance_id: randomUUID(), features: ['client_agents'], client_agents: { version: 1, max_backends: 1 } };
  const brains = { default: 'demo', current: 'demo', items: [{ id: 'demo', label: 'ALICE 模拟', available: true }] };
  const personas = { default: 'alice', current: 'alice', items: [{ id: 'alice', label: 'ALICE' }] };
  const routes = new Map([['/health', { ok: true }], ['/api/info', info], ['/api/brains', { ...brains, personas }], ['/api/personas', personas]]);
  const server = createServer((req, res) => {
    const body = req.method === 'GET' && routes.get(req.url);
    res.writeHead(body ? 200 : 404, { 'content-type': 'application/json' });
    res.end(JSON.stringify(body || {}));
  });
  const wss = new WebSocketServer({ server, path: '/ws', maxPayload: 262144 });
  let client, session, opening = false, round = 0;
  const send = (msg) => client?.readyState === 1 && client.send(JSON.stringify({ ...msg, instance_id: info.instance_id }));
  const command = (op, args = {}) => send({ type: 'client_agent.command', op, command_id: randomUUID(), backend: 'codex', ...args });
  const ask = () => command('prompt', { session_id: session, text: 'NEED_PERM' });
  // Only acknowledge events actually received by this lab, across reconnects and pet recreation.
  const received = new Map();
  wss.on('connection', (ws) => {
    let identity;
    ws.on('error', () => {});
    ws.send(JSON.stringify({ type: 'session.created', ...info, session_id: randomUUID(), brains, personas,
      audio: { input: { sample_rate: 16000, frame_ms: 80, encoding: 'pcm16' }, output: { sample_rate: 44100, encoding: 'pcm16' } } }));
    ws.on('message', (data, binary) => {
      if (binary) return;
      let ev;
      try { ev = JSON.parse(String(data)); } catch { return; }
      if (!ev || ev.instance_id !== info.instance_id) return;
      if (ev.type === 'client_agent.hello') {
        if (!Array.isArray(ev.backends) || !ev.backends.some(b => b.name === 'codex')) {
          if (client === ws) { client = session = undefined; log('OFF · 已撤销代理'); }
          return;
        }
        identity = JSON.stringify([ev.device_id, ev.boot_id]);
        client = ws;
        if (!ev.active_sessions?.some(s => s.session_id === session)) session = undefined;
        opening = false;
        send({ type: 'client_agent.hello_ack', device_id: ev.device_id, boot_id: ev.boot_id, backends: ['codex'], acked_seq: received.get(identity) ?? 0 });
        log('READY · 1 显示回复，2 打断，3 模拟授权，4 模拟断线。输入数字后按回车。');
      }
      if (ws !== client) return;
      if (ev.type === 'client_agent.receipt') {
        if (opening && ev.status === 'ok' && ev.session_id) {
          session = ev.session_id;
          opening = false;
          ask();
        } else if (ev.status === 'error' || ev.status === 'rejected') {
          opening = false;
          log('FAIL · 模拟请求未被接收');
        }
      }
      if (ev.type === 'client_agent.event') {
        if (!identity || !Number.isSafeInteger(ev.seq) || ev.seq <= (received.get(identity) ?? 0)) return;
        received.set(identity, ev.seq);
        if (ev.event_type !== 'turn_complete') return;
        const result = ev.payload?.summary || '';
        log(result.includes('模拟任务已获单次授权') ? 'ALLOW_ONCE' : result.includes('已拒绝模拟操作') ? 'DENIED' : 'NO_DECISION');
      }
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const url = 'http://127.0.0.1:' + server.address().port;
  writeFileSync(join(profile, 'config.json'), JSON.stringify({
    mode: 'server', setupComplete: true, server: { url }, general: { muted: true, language: 'zh' },
    agents: { enabled: true, trustedServer: url, workspaces: [workspace], backends: {
      codex: { enabled: true, command: process.execPath, args: [join(import.meta.dirname, 'approval-agent.mjs')] },
      claude: { enabled: false }, agy: { enabled: false },
    } },
  }));
  return { profile, input(key) {
    if (client?.readyState !== 1) return log('请等待 READY');
    if (key === '1') {
      const id = 'reply-' + ++round;
      send({ type: 'response.created', response_id: id, turn_id: 'test-' + round, epoch: round, audio_handle: round });
      send({ type: 'response.text.delta', response_id: id, epoch: round, clause_index: 0, text: '明天 10:30 和设计组开会。别忘了带上草图和更新后的时间表。' });
      send({ type: 'style.render', response_id: id, emotion: 'joy', clause_index: 0 });
    } else if (key === '2' && round) {
      send({ type: 'playback.cancel', response_id: 'reply-' + round, cancelled_epoch: round, new_epoch: round + 1, cancel_id: randomUUID() });
    } else if (key === '3' && !opening) {
      if (session) ask();
      else { opening = true; command('session_open'); }
    } else if (key === '4') client.close(1012, 'simulation');
  }, close() {
    for (const ws of wss.clients) ws.terminate();
    wss.close();
    server.close();
  } };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const exe = resolve(process.argv[2] || '.');
  if (process.platform !== 'win32' || basename(exe).toLowerCase() !== 'alice.exe') throw Error('请传入解压后的 ALICE.exe 路径');
  const lab = await startLab(join(process.env.LOCALAPPDATA, 'ALICE-Acceptance'));
  console.log('ALICE · 模拟模式，使用独立配置和模拟麦克风。请从托盘退出 ALICE 结束测试。');
  const terminal = createInterface({ input: process.stdin });
  terminal.on('line', line => lab.input(line.trim()));
  const child = spawn(exe, ['--settings', '--use-fake-device-for-media-stream'], {
    env: { ...process.env, ALICE_USER_DATA: lab.profile }, stdio: 'ignore', shell: false,
  });
  child.on('error', () => { console.error('无法启动 ALICE'); process.exitCode = 1; });
  child.once('close', () => { terminal.close(); lab.close(); });
}
