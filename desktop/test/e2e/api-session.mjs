// Local-only acceptance. Exercise the real setup and IPC with a delayed streaming response.
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { launchElectron, waitFor, windowByUrl, WORK } from './lib.mjs';

const requests = [];
let aborted = 0, leaked = 0;
const server = createServer(async (req, res) => {
  if (req.url !== '/v1/chat/completions') {
    leaked++;
    res.writeHead(403).end();
    return;
  }
  assert.equal(req.headers.authorization, 'Bearer demo-only');
  let data = '';
  for await (const chunk of req) data += chunk;
  const body = JSON.parse(data);
  assert.equal(body.stream, true);
  if (body.messages.at(-1).content === 'Reply with OK.') {
    if (body.model === 'bad') {
      res.writeHead(400).end(JSON.stringify({ error: { message: 'test error demo-only ' + 'x'.repeat(260) + ' correct the model' } }));
    } else if (body.model === 'redirect') {
      res.writeHead(307, { location: '/foreign' }).end();
    } else if (body.model === 'empty') {
      res.writeHead(200).end('{"choices":[{"message":{"content":"","reasoning_content":"hidden"}}]}');
    } else if (body.model === 'partial') {
      res.writeHead(200).end('data: {"choices":[{"delta":{"content":"partial"}}]}\n\n');
    } else res.writeHead(200).end('{"choices":[{"message":{"content":"hi"}}]}');
    return;
  }
  const msgs = body.messages.slice(1);
  requests.push(msgs);
  res.writeHead(200, { 'content-type': 'text/event-stream' });
  res.write('data: {"choices":[{"delta":{"content":"第一句。"}}]}\n\n');
  if (msgs.at(-1).content === 'slow') {
    const timer = setTimeout(() => res.end('data: [DONE]\n\n'), 6000);
    res.once('close', () => { clearTimeout(timer); if (!res.writableEnded) aborted++; });
    return;
  }
  res.end('data: [DONE]\n\n');
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const base = 'http://127.0.0.1:' + server.address().port;
let app;
try {
  app = await launchElectron({ userData: join(WORK, 'api-session-' + Date.now()) });
  const w = await windowByUrl(app, 'settings.html');
  const el = id => w.getByTestId(id);
  const click = id => el(id).click();
  const probe = async () => {
    await click('api-llm-test');
    await w.waitForSelector('[data-testid=api-llm-test]:enabled');
  };
  await click('language-zh');
  await click('next');
  await click('mode-api');
  await click('next');
  assert.equal(await el('api-llm-model').inputValue(), 'deepseek-flash');
  await el('api-llm-base').fill('  ' + base + '/v1/  ');
  await el('api-llm-model').fill('  deepseek-flash ');
  await el('api-llm-key').fill(' demo-only ');
  await probe();
  await w.waitForSelector('[data-testid=chat-input]:enabled');
  assert.equal(await el('api-llm-model').inputValue(), 'deepseek-flash');
  assert.equal(await el('api-llm-base').inputValue(), base + '/v1');
  for (const model of ['bad', 'redirect', 'empty', 'partial', 'x'.repeat(257)]) {
    await el('api-llm-model').fill(model);
    assert(await el('next').isDisabled());
    assert.match(await el('api-llm-result').innerText(), /待验证/);
    await probe();
    const status = await el('api-llm-result').innerText();
    if (model === 'bad') assert.match(status, /correct the model/);
    if (model.length > 256) assert.match(status, /过长/);
    assert.doesNotMatch(status, /demo-only/);
    assert(await el('next').isDisabled());
    assert.equal((await w.evaluate(() => window.alice.api.profiles('llm'))).length, 1);
  }
  await el('api-llm-base').fill(base + '/other');
  assert.doesNotMatch(await el('api-llm-key').getAttribute('placeholder'), /已保存/);
  await probe();
  assert.match(await el('api-llm-result').innerText(), /重新输入/);
  assert.equal(leaked, 0);
  console.log('PASS invalid draft, redaction, URL change and redirect refused without sending credentials');
  await click('api-llm-reset');
  await w.waitForSelector('[data-testid=next]:enabled');
  assert.equal(await el('api-llm-base').inputValue(), base + '/v1');
  assert.equal(await el('api-llm-model').inputValue(), 'deepseek-flash');
  await probe();
  await click('next');
  await el('step-done').waitFor();
  await click('next');
  await el('nav-overview').waitFor();
  const send = async text => { await el('chat-input').fill(text); await click('chat-send'); };
  const times = [];
  for (let i = 0; i < 20; i++) {
    await send('slow');
    await el('chat').getByText(/第一句/).waitFor();
    const start = performance.now();
    await click('chat-stop');
    await el('chat-send').waitFor();
    await waitFor(() => aborted === i + 1, { interval: 10, timeout: 3000, what: 'server abort' });
    times.push(Math.round(performance.now() - start));
    assert.equal(await w.locator('[data-role]').count(), 0);
  }
  await send('one');
  await el('chat-timing').waitFor();
  assert.equal(requests.length, 21);
  assert.equal(requests.at(-1).length, 1);
  await el('chat-input').fill('unsent draft');
  await w.route('https://raw.githubusercontent.com/**', route => route.abort());
  await click('library-open');
  await el('library-preview').locator('[data-character=livliv]').waitFor();
  await w.keyboard.press('Escape');
  await el('character-library').waitFor({state:'hidden'});
  assert.equal(await el('chat-input').inputValue(), 'unsent draft');
  assert.match(await w.locator('[data-role=assistant]').innerText(), /第一句。$/);
  await click('change-language');
  await w.getByRole('button', { name: '取消', exact: true }).click();
  assert.equal(await el('chat-input').inputValue(), 'unsent draft');
  await click('change-language');
  await click('language-en');
  assert.equal(await el('chat-input').inputValue(), 'unsent draft');
  assert.match(await w.locator('[data-role=assistant]').innerText(), /第一句。$/);
  assert.match(await el('chat').innerText(), /Last 10 turns sent to/);
  await el('chat').getByRole('button', { name: 'About API chat', exact: true }).click();
  assert.match(await w.getByRole('dialog').innerText(), /Switching APIs/);
  await w.keyboard.press('Escape');
  assert.equal(await el('chat-input').inputValue(), 'unsent draft');
  await click('change-language');
  await click('language-zh');
  await el('language-screen').waitFor({ state: 'hidden' });
  assert.equal(await el('chat-input').inputValue(), 'unsent draft');
  console.log('PASS language change keeps chat messages and unsent draft');
  await send('two');
  await w.locator('[data-role=assistant]').nth(1).waitFor();
  assert.deepEqual(requests.at(-1).map(m => m.content), ['one', '第一句。', 'two']);
  await click('chat-clear');
  await send('three');
  await el('chat-timing').waitFor();
  assert.equal(requests.at(-1).length, 1);
  console.log('PASS 20/20 aborted, server observed closure, no duplicate requests, context reset. Max stop ms', Math.max(...times));
} finally {
  await app?.close().catch(() => {});
  server.closeAllConnections();
  server.close();
}
