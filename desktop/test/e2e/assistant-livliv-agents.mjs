// Real Electron and LivLiv, loopback-only ALICE server, isolated local ACP fixture. No model accounts.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchElectron, sleep, startFakeServer, testPort, waitFor, windowByUrl, ROOT, WORK } from './lib.mjs';

const dir = join(WORK, 'assistant-livliv-' + Date.now());
const shots = join(dir, 'shots');
const profile = join(dir, 'profile');
const workspace = join(dir, 'workspace');
for (const folder of [shots, profile, workspace]) mkdirSync(folder, { recursive: true });
const errors = [];
let app;
const observe = page => page.on('pageerror', e => errors.push(e.message));
const fake = await startFakeServer(testPort(16), ['--password', '', '--agents']);
const event = async (ev) => {
  const res = await fetch(fake.base + '/__test/event', { method: 'POST', body: JSON.stringify(ev) });
  assert.equal(res.status, 200);
};
const frame = (fn, what) => waitFor(async () => (await fake.state()).agentFrames.find(fn), { what, timeout: 12000 });
const command = (command_id, op, args) => event({ type: 'client_agent.command', backend: 'codex', command_id, idempotency_key: command_id, op, ...args });
try {
  app = await launchElectron({ userData: join(dir, 'preview'), extraArgs: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const wizard = await windowByUrl(app, 'settings.html');
  observe(wizard);
  await wizard.getByTestId('language-zh').click();
  await wizard.locator('[data-testid=preview-open]').click();
  const dialog = wizard.getByRole('dialog');
  await dialog.locator('[data-character=livliv]').waitFor();
  for (const [name, mood] of [['惊喜','surprise'],['难过','sadness'],['生气','anger'],['开心','joy']]) {
    await dialog.getByRole('button', { name, exact: true }).click();
    await dialog.locator('[data-mood=' + mood + ']').waitFor();
    await sleep(350);
    await dialog.screenshot({ path: join(shots, mood + '.png') });
  }
  await dialog.getByRole('button', { name: '提醒', exact: true }).click();
  assert.match(await dialog.locator('mark').innerText(), /15:30/);
  await dialog.getByRole('button', { name: '固定气泡' }).click();
  assert.equal(await dialog.getByRole('button', { name: '任务', exact: true }).isDisabled(), true);
  await dialog.getByRole('button', { name: '取消固定' }).click();
  await dialog.getByRole('button', { name: '任务', exact: true }).click();
  await dialog.getByText('展开全文').click();
  assert.equal(await dialog.locator('mark').innerText(), '12 项测试通过');
  await dialog.getByRole('button', { name: '收起气泡' }).click();
  await dialog.getByRole('button', { name: '恢复气泡' }).click();
  await wizard.keyboard.press('Escape');
  await dialog.waitFor({ state: 'hidden' });
  await wizard.screenshot({ path: join(shots, 'welcome.png') });
  await app.close();
  console.log('PASS offline LivLiv preview, four expressions, reminder, highlight, pin, expand and dismiss');
  const cfg = { mode: 'server', setupComplete: true, general: { language: 'zh' }, server: { url: fake.base }, agents: {
    enabled: true, trustedServer: fake.base, workspaces: [workspace], backends: {
      codex: { enabled: true, command: process.execPath, args: [join(ROOT, 'test/fake-server/approval-agent.mjs')] },
      claude: { enabled: false }, agy: { enabled: false },
    },
  } };
  writeFileSync(join(profile, 'config.json'), JSON.stringify(cfg));
  app = await launchElectron({ userData: profile, extraArgs: ['--settings', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const pet = await windowByUrl(app, 'pet.html');
  const settings = await windowByUrl(app, 'settings.html');
  observe(pet);
  observe(settings);
  await pet.locator('[data-character=livliv]').waitFor();
  const hello = await frame(e => e.type === 'client_agent.hello', 'desktop hello');
  assert.deepEqual(hello.backends.map(b => b.name), ['codex']);
  await settings.screenshot({ path: join(shots,'overview.png') });
  await settings.locator('[data-testid=nav-conversation]').click();
  await settings.locator('[data-testid=tts-emotion]').click();
  await waitFor(async () => (await fake.state()).updates.some(u => u.tts_emotion === false));
  await settings.locator('[data-testid=tts-emotion]').click();
  await waitFor(async () => (await fake.state()).updates.at(-1)?.tts_emotion === true);
  await settings.locator('[data-testid=nav-agents]').click();
  await settings.getByText('已检测到适配器').waitFor();
  await settings.screenshot({ path: join(shots, 'agents.png') });
  await event({ type: 'proactive.suggestion', suggestion_id: 'sg', text: '喝点水吧。' });
  await pet.getByText('喝点水吧。').waitFor();
  await pet.getByRole('button', { name: '收起气泡' }).click();
  await event({ type: 'response.created', response_id: 'r1', turn_id: 't1', epoch: 1, audio_handle: 1 });
  await event({ type: 'response.text.delta', response_id: 'r1', clause_index: 0, text: '明天 10:30 和设计组开会。别忘了带上草图和更新后的时间表。会上先看首页原型，再讨论下周的交付顺序。结束前留十分钟，确认每个人的任务和下次见面的时间。' });
  await event({ type: 'style.render', response_id: 'r1', emotion: 'joy', clause_index: 0 });
  await pet.locator('[data-mood=joy]').waitFor();
  await event({ type: 'response.translation', response_id: 'prev', status: 'ok', text: 'stale' });
  await sleep(550);
  assert.match(await pet.locator('mark').innerText(), /10:30/);
  assert.doesNotMatch(await pet.locator('body').innerText(), /stale/);
  await pet.screenshot({ path: join(shots, 'live-reply.png'), omitBackground: true });
  await pet.getByText('展开全文').click();
  await pet.getByText('折叠').click();
  await pet.getByRole('button', { name: '固定气泡' }).click();
  await event({ type: 'response.text.delta', response_id: 'r1', clause_index: 1, text: '请带上新图纸。' });
  await pet.getByText(/新图纸/).waitFor();
  await event({ type: 'response.translation', response_id: 'r1', status: 'ok', text: 'Please bring the new drawing.' });
  await pet.getByText(/new drawing/).waitFor();
  await pet.getByText('查看原文').click();
  await pet.getByText(/新图纸/).waitFor();
  await event({ type: 'playback.cancel', response_id: 'r1', cancelled_epoch: 1, new_epoch: 2, cancel_id: 'c1' });
  await pet.locator('[data-mood=neutral]').waitFor();
  await pet.locator('[data-testid=bubble]').waitFor({ state: 'hidden' });
  console.log('PASS session → text + mood, stale translation ignored, interrupt returns to neutral');
  await command('outside', 'session_open', { cwd: dir });
  assert.equal((await frame(e => e.command_id === 'outside', 'outside')).status, 'rejected');
  await command('start', 'session_open', {});
  const session = await frame(e => e.command_id === 'start', 'session');
  assert.equal(session.status, 'ok', session.error);
  for (const [i, answer, expected] of [[1,'deny','已拒绝模拟操作'],[2,'allow','模拟任务已获单次授权']]) {
    await command('ask' + i, 'prompt', { session_id: session.session_id, text: 'NEED_PERM' });
    const confirm = await windowByUrl(app, 'confirm.html');
    const card = confirm.locator('[data-testid=confirm-card]');
    await card.waitFor({ timeout: 12000 });
    assert.equal(await card.locator('[data-testid=confirm-always]').count(), 0);
    if (i === 1) {
      await sleep(350);
      await card.screenshot({ path: join(shots, 'approval.png') });
    }
    if (i === 2) {
      await pet.evaluate(() => window.alice.tools.cancelAll('disconnected'));
      await sleep(200);
      assert.ok(await card.isVisible());
    }
    await card.locator('[data-testid=confirm-' + answer + ']').click();
    await frame(e => e.event_type === 'turn_complete' && e.payload.summary.includes(expected), answer);
    await card.waitFor({ state: 'hidden' });
  }
  await pet.getByText(/Codex · 已完成/).waitFor();
  await pet.screenshot({ path: join(shots, 'completed.png'), omitBackground: true });
  await command('voice', 'prompt', { session_id: session.session_id, text: 'NEED_PERM' });
  const card = (await windowByUrl(app, 'confirm.html')).locator('[data-testid=confirm-card]');
  await card.waitFor();
  const req = (await fake.state()).agentFrames.filter(e => e.event_type === 'permission_request').at(-1);
  await command('voice-answer', 'permission_respond', { request_id: req.payload.request_id, decision: 'deny' });
  const voice = await frame(e => e.command_id === 'voice-answer', 'voice permission');
  assert.equal(voice.status, 'delivered');
  await frame(e => e.event_type === 'permission_resolved' && e.payload.request_id === req.payload.request_id, 'voice resolution');
  await card.waitFor({ state: 'hidden' });
  console.log('PASS simulated voice decision withdraws local card');
  await settings.locator('[data-testid=agent-enable]').click();
  await frame(e => e.type === 'client_agent.hello' && !e.backends.length, 'withdrawal');
  await command('late', 'session_open', {});
  await sleep(300);
  const state = await fake.state();
  assert.equal(state.agentFrames.some(e => e.command_id === 'late' && e.status === 'ok'), false);
  assert.equal(state.devlog.length, 0);
  assert.deepEqual(errors, []);
  writeFileSync(join(dir, 'agent-frames.json'), JSON.stringify(state.agentFrames));
  console.log('PASS mock Codex ACP: hello, workspace rejection, open, deny, allow once, task result and disable. No devlog uploads.');
} finally {
  await app?.close().catch(() => {});
  fake.stop();
}
