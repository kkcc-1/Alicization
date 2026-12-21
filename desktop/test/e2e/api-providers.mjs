// Real Electron IPC + local HTTP fixtures; no external credentials or paid API requests.
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { launchElectron, waitFor, windowByUrl, WORK } from './lib.mjs';

const requests = [];
const presets = [
  ['deepseek', 'DeepSeek', '/deepseek/v1', 'deepseek-flash'],
  ['openai', 'OpenAI', '/openai/v1', 'gpt-6-luna'],
  ['anthropic', 'Claude（官方原生）', '/anthropic/v1', 'claude-haiku-5-5'],
  ['gemini', 'Gemini（官方原生）', '/gemini/v1beta', 'gemini-3.5-flash-lite'],
  ['dashscope', '阿里云百炼', '/dashscope/compatible-mode/v1', 'qwen3.8-flash'],
  ['ark', '火山方舟', '/ark/api/v3', 'doubao-seed-2-0-mini-260428'],
  ['siliconflow', '硅基流动', '/siliconflow/v1', 'deepseek-ai/DeepSeek-V4-Flash'],
  ['openrouter', 'OpenRouter', '/openrouter/api/v1', 'openai/gpt-6-luna'],
  ['custom', '自定义', '/custom/team/v1', ''],
  ['custom-anthropic', '自定义代理（Claude 协议）', '/custom-anthropic/team/v1', ''],
  ['custom-gemini', '自定义代理（Gemini 协议）', '/custom-gemini/team/v1beta', ''],
];
let aborted = 0;
const server = createServer(async (req, res) => {
  const provider = req.url.split('/')[1];
  const protocol = provider.endsWith('anthropic') ? 'anthropic' : provider.endsWith('gemini') ? 'gemini' : 'openai';
  assert.equal(req.headers[protocol === 'anthropic' ? 'x-api-key' : protocol === 'gemini' ? 'x-goog-api-key' : 'authorization'],
    (protocol === 'openai' ? 'Bearer ' : '') + 'key-' + provider);
  assert(!req.url.includes('key-'));
  let text = '';
  for await (const bytes of req) text += bytes;
  const body = JSON.parse(text);
  const model = presets.find(p => p[0] === provider)[3] || 'vendor/' + provider + ':test';
  if (protocol !== 'gemini') assert.equal(body.model, model);
  else assert(req.url.includes('/models/' + encodeURIComponent(model) + ':'));
  if (provider === 'openai') assert.equal(body.reasoning_effort, 'none');
  if (provider === 'openrouter') assert.equal(body.reasoning.effort, 'none');
  if (['anthropic', 'ark', 'deepseek'].includes(provider)) assert.equal(body.thinking.type, 'disabled');
  if (['dashscope', 'siliconflow'].includes(provider)) assert.equal(body.enable_thinking, false);
  const stream = protocol === 'gemini' ? req.url.includes('streamGenerateContent?alt=sse') : body.stream;
  assert.equal(stream, true);
  const history = protocol === 'gemini' ? body.contents.map(m => ({ role: m.role === 'model' ? 'assistant' : 'user', content: m.parts[0].text }))
    : body.messages.filter(m => m.role !== 'system');
  if (history.at(-1).content === 'Reply with OK.') assert.equal(history.length, 1);
  else requests.push({ provider, history });
  if (provider === 'custom') {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ choices: [{ message: { content: '回答。' }, finish_reason: 'stop' }] }));
    return;
  }
  res.writeHead(200, { 'content-type': 'text/event-stream' });
  const data = event => 'data: ' + JSON.stringify(event) + '\n\n';
  res.write(data(protocol === 'anthropic' ? { type: 'content_block_delta', delta: { type: 'text_delta', text: '回答。' } }
    : protocol === 'gemini' ? { candidates: [{ content: { parts: [{ text: '回答。' }] } }] }
      : { choices: [{ delta: { content: '回答。' } }] }));
  const finish = () => res.end(protocol === 'anthropic' ? data({ type: 'message_stop' })
    : protocol === 'gemini' ? data({ candidates: [{ finishReason: 'STOP' }] }) : 'data: [DONE]\n\n');
  if (history.at(-1).content === 'slow') {
    const timer = setTimeout(finish, 10000);
    res.once('close', () => { clearTimeout(timer); if (!res.writableEnded) aborted++; });
  } else finish();
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const base = 'http://127.0.0.1:' + server.address().port;
const userData = join(WORK, 'api-providers-' + Date.now());
let app;
try {
  app = await launchElectron({ userData });
  let w = await windowByUrl(app, 'settings.html');
  await w.getByTestId('language-zh').click();
  await w.getByTestId('next').click();
  await w.getByTestId('mode-api').click();
  await w.getByTestId('next').click();
  for (const [provider, label, path, fastModel] of presets) {
    await w.getByTestId('api-llm-provider').click();
    await w.getByRole('option', { name: label, exact: true }).click();
    assert.equal(await w.getByTestId('api-llm-model').inputValue(), fastModel);
    if (fastModel) {
      const choice = w.getByTestId('api-llm-model-choice');
      await choice.selectOption('');
      assert.equal(await w.getByTestId('api-llm-model').inputValue(), '');
      await choice.selectOption(fastModel);
      assert.equal(await w.getByTestId('api-llm-model').inputValue(), fastModel);
    }
    if (!fastModel) await w.getByTestId('api-llm-model').fill('vendor/' + provider + ':test');
    await w.getByTestId('api-llm-base').fill(base + path);
    await w.getByTestId('api-llm-key').fill('key-' + provider);
    await w.getByTestId('api-llm-test').click();
    await w.waitForFunction(() => !document.querySelector('[data-testid=next]').disabled);
  }
  const profiles = await w.evaluate(() => window.alice.api.profiles('llm'));
  assert.equal(profiles.length, presets.length);
  assert(!JSON.stringify(profiles).includes('key-'));
  const id = provider => profiles.find(p => p.endpoint.provider === provider).id;
  await w.getByTestId('next').click();
  await w.getByTestId('step-done').waitFor();
  await w.getByTestId('next').click();
  await w.getByTestId('nav-overview').waitFor();
  const send = async prompt => {
    await w.getByTestId('chat-input').fill(prompt);
    await w.getByTestId('chat-send').click();
  };
  for (const [i, [provider]] of presets.entries()) {
    await w.getByTestId('api-llm-profiles').selectOption(id(provider));
    await w.waitForFunction(() => !document.querySelector('[data-testid=chat-input]').disabled);
    await send('question-' + i);
    await w.waitForFunction(n => document.querySelectorAll('[data-role=assistant]').length === n, i + 1);
    assert.equal(requests.at(-1).provider, provider);
    assert.equal(requests.at(-1).history.length, Math.min(i, 10) * 2 + 1);
  }
  await send('slow');
  await waitFor(() => requests.at(-1)?.history.at(-1).content === 'slow');
  await w.getByTestId('api-llm-profiles').selectOption(id('anthropic'));
  await waitFor(() => aborted === 1);
  await w.waitForFunction(() => !document.querySelector('[data-testid=chat-input]').disabled);
  assert.equal(await w.locator('[data-role=assistant]').count(), presets.length);
  await send('after-switch');
  await w.waitForFunction(n => document.querySelectorAll('[data-role=assistant]').length === n, presets.length + 1);
  assert.equal(requests.at(-1).provider, 'anthropic');
  assert(!requests.at(-1).history.some(m => m.content === 'slow'));
  assert.equal(requests.at(-1).history.length, 21);
  assert.equal(requests.at(-1).history[0].content, 'question-' + (presets.length - 10));
  assert.match(await w.locator('[data-role=user]').first().innerText(), /question-0/);
  await app.close();
  app = await launchElectron({ userData });
  w = await windowByUrl(app, 'settings.html');
  await w.getByTestId('nav-overview').waitFor();
  assert.equal((await w.evaluate(() => window.alice.api.profiles('llm'))).length, presets.length);
  await w.getByTestId('api-llm-profiles').selectOption(id('gemini'));
  await w.waitForFunction(() => !document.querySelector('[data-testid=chat-input]').disabled);
  await send('after-restart');
  await w.getByTestId('chat-timing').waitFor();
  assert.equal(requests.at(-1).provider, 'gemini');
  assert.equal(requests.at(-1).history.length, 1);
  await w.screenshot({ path: join(userData, 'api-provider-switching.png') });
  await w.getByTestId('nav-connection').click();
  await w.getByTestId('api-llm-remove').click();
  await w.getByTestId('api-llm-remove').waitFor({ state: 'hidden' });
  assert(await w.evaluate(() => window.alice.api.ready()));
  const saved = () => w.evaluate(() => window.alice.api.profiles('llm'));
  assert(!(await saved()).some(p => p.id === id('gemini')));
  const next = profiles.find(p => p.id === id('custom')).endpoint;
  const tested = await w.evaluate(endpoint => window.alice.api.test('llm', endpoint, 'key-custom'), next);
  assert(tested.ok, tested.message);
  assert(!(await saved()).some(p => p.id === id('gemini')), 'testing a new provider restored the removed profile');
  await app.close();
  app = await launchElectron({ userData });
  w = await windowByUrl(app, 'settings.html');
  await w.getByTestId('nav-overview').waitFor();
  assert(!(await saved()).some(p => p.id === id('gemini')), 'restarting restored the removed profile');
  console.log('PASS fast defaults, editable models, OpenRouter, three proxy protocols, credential isolation, preserved history, cancellation, removal and restart');
  console.log('Evidence:', userData);
} finally {
  await app?.close().catch(() => {});
  server.closeAllConnections();
  server.close();
}
