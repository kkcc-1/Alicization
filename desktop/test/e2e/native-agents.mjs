// Opt in explicitly. Uses signed-in local agents, only a disposable directory and a synthetic invoice.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchElectron, startFakeServer, testPort, waitFor, windowByUrl, WORK } from './lib.mjs';
if (!process.argv.includes('--real-agents')) throw Error('Pass --real-agents to use local agent accounts');
const work = join(WORK, 'native-' + Date.now());
const profile = join(work, 'profile');
const workspace = join(work, 'workspace');
for (const path of [workspace, profile]) mkdirSync(path, { recursive: true });
writeFileSync(join(workspace, 'invoice.txt'), 'A = 138\nB = 204\nC = 35\n');
const fake = await startFakeServer(testPort(23), ['--password', '', '--agents']);
writeFileSync(join(profile, 'config.json'), JSON.stringify({ mode: 'server', setupComplete: true, general: { language: 'zh' },
  server: { url: fake.base }, agents: { enabled: true, trustedServer: fake.base, workspaces: [workspace],
    backends: { deepseek: { enabled: process.env.ALICE_ONLY_AGENT === 'deepseek' }, workbuddy: { enabled: process.env.ALICE_ONLY_AGENT === 'workbuddy' } } } }));
let app;
const frame = (fn, what, timeout = 45000) => waitFor(async () => (await fake.state()).agentFrames.find(fn), { what, timeout });
try {
  app = await launchElectron({ userData: profile, extraArgs: ['--settings', '--mute-audio','--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const hello = await frame(e => e.type === 'client_agent.hello', 'agent hello');
  console.log('Detected:', hello.backends.map(b => b.name));
  for (const backend of ['codex','agy','claude','workbuddy','deepseek']) {
    if (process.env.ALICE_ONLY_AGENT ? process.env.ALICE_ONLY_AGENT !== backend : ['workbuddy','deepseek'].includes(backend)) continue;
    try {
      if (!hello.backends.some(b => b.name === backend)) throw Error('not detected');
      const command = (op,args) => fetch(fake.base + '/__test/event', {method:'POST', body: JSON.stringify({
        type: 'client_agent.command', command_id: backend+op, idempotency_key: backend+op, backend, op, ...args }) });
      await command('session_open',{});
      const started = await frame(e => e.command_id === backend+'session_open', 'session_open');
      if (started.status !== 'ok') throw Error(JSON.stringify(started).slice(0,400));
      console.log(backend, 'session opened');
      const text = process.argv.includes('--math') ? 'Reply with the sum of 138, 204 and 35. No tools. Return digits only.' :
        'Read only invoice.txt in the current working directory using your native file read tool or Get-Content -LiteralPath .\\invoice.txt. Reply with the sum of A, B and C in digits. No edits, no other files or external requests.';
      await command('prompt', {session_id:started.session_id, text});
      const answered = new Set();
      const result = await waitFor(async () => {
        const events = (await fake.state()).agentFrames.filter(e => e.backend === backend);
        for (const e of events) {
          if (e.event_type === 'permission_request' && !answered.has(e.payload.request_id)) {
            answered.add(e.payload.request_id);
            const title = e.payload.title;
            const read = typeof title === 'string' && /^(?:"C:\\Windows\\System32\\WindowsPowerShell\\v1\.0\\powershell\.exe"(?: -NoProfile)? -Command ")?Get-Content -LiteralPath ['"]?(?:\.\\)?invoice\.txt['"]?"?$/i.test(title.replaceAll('\\\\','\\'));
            console.log(backend, 'one-shot read approval', read, title);
            const confirm = await windowByUrl(app, 'confirm.html');
            await confirm.getByTestId(read ? 'confirm-allow' : 'confirm-deny').click({ timeout: 8000 });
          }
          if (['turn_complete','turn_error'].includes(e.event_type) || (e.command_id === backend+'prompt' && e.status === 'error')) return e;
        }
      },{what:backend+' result',timeout:155000});
      if (!/\b377\b/.test(result.payload?.summary)) throw Error(JSON.stringify(result).slice(0,500));
      console.log('PASS', backend, 'sum = 377');
    } catch(e) { process.exitCode = 1; console.error(backend,e.message); }
  }
} finally { await app?.close().catch(()=>{}); fake.stop(); }
