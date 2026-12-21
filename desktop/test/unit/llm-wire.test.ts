import { describe, expect, it } from 'vitest';
import { defaultConfig } from '@shared/config';
import { chat } from '../../src/main/api-chat';
import { testApi } from '../../src/main/api-test';
import { llmDelta, llmRequest } from '../../src/main/llm-wire';
import { PROVIDERS, llmProtocol } from '@shared/providers';
import { applyConfigPatch, migrateConfig } from '@shared/config';

const ep = defaultConfig('demo').api.llm;
const history = [{ role: 'user' as const, content: '第一问' }, { role: 'assistant' as const, content: '第一答' }, { role: 'user' as const, content: '继续' }];
const sse = (event: unknown) => 'data: ' + JSON.stringify(event) + '\r\n\r\n';

describe('native LLM protocols', () => {
  it.each([
    ['custom', { choices: [{ message: { content: '  ', reasoning_content: 'private' } }] }],
    ['custom', { choices: [{ message: { content: 'partial' }, finish_reason: 'length' }] }],
    ['custom-anthropic', { type: 'message', content: [{ type: 'thinking', text: 'private' }] }],
    ['custom-anthropic', { type: 'message', content: [{ type: 'text', text: 'partial' }], stop_reason: 'max_tokens' }],
    ['custom-gemini', { candidates: [{ content: { parts: [{ thought: true, text: 'private' }] }, finishReason: 'STOP' }] }],
    ['custom-gemini', { candidates: [{ content: { parts: [{ text: 'partial' }] }, finishReason: 'MAX_TOKENS' }] }],
  ] as const)('rejects empty, private or incomplete JSON from %s in tests and chat', async (provider, value) => {
    const native = { ...ep, provider };
    const request = async () => Response.json(value);
    expect((await testApi('llm', native, 'key', request)).ok).toBe(false);
    await expect(chat(native, 'key', history, request, new AbortController().signal, () => {})).rejects.toThrow();
  });
  it.each([
    ['custom', { choices: [{ message: { content: 'OK', reasoning_content: 'private' } }] }],
    ['custom-anthropic', { type: 'message', content: [{ type: 'thinking', text: 'private' }, { type: 'text', text: 'OK' }] }],
    ['custom-gemini', { candidates: [{ content: { parts: [{ thought: true, text: 'private' }, { text: 'OK' }] }, finishReason: 'STOP' }] }],
  ] as const)('accepts only public text from a %s proxy returning JSON instead of SSE', async (provider, value) => {
    const native = { ...ep, provider };
    const request = async () => new Response(JSON.stringify(value, null, 2));
    expect((await testApi('llm', native, 'key', request)).ok).toBe(true);
    const parts: string[] = [];
    const result = await chat(native, 'key', history, request, new AbortController().signal, text => parts.push(text));
    expect(result.text).toBe('OK');
    expect(parts).toEqual(['OK']);
  });
  it('rejects oversized or malformed endpoints before sending any key', async () => {
    let calls = 0;
    for (const patch of [
      { model: 'm'.repeat(257) }, { baseUrl: 'https://proxy.example/' + 'x'.repeat(2048) },
      ...['?', '#', '/messages', '/chat/completions', '/models/alias:generateContent'].map(path => ({ baseUrl: ep.baseUrl + path })),
    ]) {
      expect((await testApi('llm', { ...ep, ...patch }, 'secret', async () => { calls++; return new Response(''); })).ok).toBe(false);
    }
    expect(calls).toBe(0);
  });
  it('probes a streaming-only endpoint and requires a complete answer', async () => {
    const event = { choices: [{ delta: { content: 'OK' } }] };
    const streamed = await testApi('llm', ep, 'key', async (_url, init) => {
      const body = JSON.parse(String(init.body));
      expect(body.stream).toBe(true);
      expect(body.max_tokens).toBeGreaterThan(1);
      return new Response(sse(event) + sse({ choices: [{ finish_reason: 'stop' }] }));
    });
    expect(streamed.ok).toBe(true);
    expect((await testApi('llm', ep, 'key', async () => new Response(sse(event)))).ok).toBe(false);
  });
  it('keeps existing model choices and arbitrary proxy aliases through save and reload', () => {
    for (const provider of ['openai', 'openrouter', 'custom', 'custom-anthropic', 'custom-gemini']) {
      const cfg = applyConfigPatch(defaultConfig('test-user'), { api: { llm: {
        provider, model: 'my/vendor-model:fast', baseUrl: 'https://proxy.example/team/v2', hasKey: true,
      } } });
      expect(migrateConfig(JSON.parse(JSON.stringify(cfg)), () => 'test-user').config.api.llm).toEqual(cfg.api.llm);
    }
  });
  it('only applies fast-mode controls to the supported official preset models', () => {
    for (const [provider, model, field, value] of [
      ['openai', 'gpt-6-luna', 'reasoning_effort', 'none'],
      ['openrouter', 'openai/gpt-6-luna', 'reasoning', { effort: 'none' }],
      ['anthropic', 'claude-haiku-5-5', 'thinking', { type: 'disabled' }],
      ['ark', 'doubao-seed-2-0-mini-260428', 'thinking', { type: 'disabled' }],
      ['siliconflow', 'deepseek-ai/DeepSeek-V4-Flash', 'enable_thinking', false],
      ['dashscope', 'qwen3.8-flash', 'enable_thinking', false],
    ] as const) {
      expect(JSON.parse(llmRequest({ ...ep, provider, model }, 'key', history, '').body)).toHaveProperty(field, value);
      expect(JSON.parse(llmRequest({ ...ep, provider, model: 'user-choice' }, 'key', history, '').body)).not.toHaveProperty(field);
    }
  });
  it.each(['custom', 'custom-anthropic', 'custom-gemini'])('uses the %s protocol at the exact custom base with unmodified aliases', provider => {
    const model = 'vendor/model:alias';
    const native = { ...ep, provider, model, baseUrl: 'https://proxy.example/tenant/v9/' };
    const req = llmRequest(native, 'proxy-key', history, 'persona');
    const body = JSON.parse(req.body);
    const protocol = llmProtocol(provider);
    expect(req.url).toBe('https://proxy.example/tenant/v9/' + (protocol === 'anthropic' ? 'messages'
      : protocol === 'gemini' ? 'models/vendor%2Fmodel%3Aalias:streamGenerateContent?alt=sse' : 'chat/completions'));
    if (protocol !== 'gemini') expect(body.model).toBe(model);
    expect(body).not.toHaveProperty('thinking');
    expect(body).not.toHaveProperty('enable_thinking');
    expect(body).not.toHaveProperty('reasoning');
    expect(body).not.toHaveProperty('reasoning_effort');
    expect(req.url).not.toContain('proxy-key');
  });
  it('provides editable fast suggestions for official APIs and full OpenRouter IDs', () => {
    for (const preset of PROVIDERS.llm.filter(p => !p.id.startsWith('custom'))) {
      expect(preset.model).not.toBe('');
      expect(preset.models).toContain(preset.model);
    }
    expect(PROVIDERS.llm.find(p => p.id === 'openrouter')?.model).toBe('openai/gpt-6-luna');
  });
  it('uses the current OpenAI token parameter without imposing it on compatible providers', () => {
    const body = JSON.parse(llmRequest({ ...ep, provider: 'openai' }, 'key', history, '').body);
    expect(body).toHaveProperty('max_completion_tokens', 4096);
    expect(body).not.toHaveProperty('max_tokens');
    expect(JSON.parse(llmRequest({ ...ep, provider: 'custom' }, 'key', history, '').body)).toHaveProperty('max_tokens');
  });
  it('uses Claude headers and top-level system while preserving complete conversation roles', () => {
    const request = llmRequest({ ...ep, provider: 'anthropic', baseUrl: 'https://api.anthropic.com/v1/' }, 'secret', history, 'persona');
    expect(request.url).toBe('https://api.anthropic.com/v1/messages');
    expect(request.headers).toMatchObject({ 'x-api-key': 'secret', 'anthropic-version': '2023-06-01' });
    expect(request.headers).not.toHaveProperty('Authorization');
    expect(JSON.parse(request.body)).toMatchObject({ messages: history, system: 'persona', stream: true });
  });
  it('uses Gemini header authentication, native roles, system instructions, and an escaped model path', () => {
    const request = llmRequest({ ...ep, provider: 'gemini', baseUrl: 'https://generativelanguage.googleapis.com/v1beta', model: 'models/gemini-test' }, 'secret', history, 'persona');
    expect(request.url).toBe('https://generativelanguage.googleapis.com/v1beta/models/gemini-test:streamGenerateContent?alt=sse');
    expect(request.url).not.toContain('secret');
    expect(request.headers).toMatchObject({ 'x-goog-api-key': 'secret' });
    expect(JSON.parse(request.body)).toMatchObject({ contents: history.map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: m.content }] })), systemInstruction: { parts: [{ text: 'persona' }] } });
  });
  it.each(['anthropic', 'gemini'])('streams public %s text across UTF-8 byte boundaries', async provider => {
    const native = { ...ep, provider, model: 'test-model' };
    const body = provider === 'anthropic'
      ? sse({ type: 'message_start', message: { model: 'actual-model' } }) + sse({ type: 'content_block_delta', delta: { type: 'thinking_delta', thinking: 'hidden' } }) +
        sse({ type: 'content_block_delta', delta: { type: 'text_delta', text: '你好。' } }) + sse({ type: 'message_delta', delta: { stop_reason: 'end_turn' } }) + sse({ type: 'message_stop' })
      : sse({ modelVersion: 'actual-model', candidates: [{ content: { parts: [{ thought: true, text: 'hidden' }, { text: '你好。' }] }, finishReason: 'STOP' }] });
    const parts: string[] = [];
    const result = await chat(native, 'secret', history, async () => new Response(new ReadableStream({ start(c) {
      for (const byte of Buffer.from(body)) c.enqueue(Uint8Array.of(byte));
      c.close();
    } })), new AbortController().signal, text => parts.push(text));
    expect(result).toMatchObject({ text: '你好。', model: 'actual-model' });
    expect(parts.join('')).toBe('你好。');
    const probe = provider === 'anthropic' ? { type: 'message', content: [{ type: 'text', text: 'OK' }] }
      : { candidates: [{ content: { parts: [{ text: 'OK' }] }, finishReason: 'STOP' }] };
    expect((await testApi('llm', native, 'secret', async url => {
      expect(url).toContain(provider === 'anthropic' ? '/messages' : ':streamGenerateContent?alt=sse');
      return Response.json(probe);
    })).ok).toBe(true);
    expect((await testApi('llm', native, 'secret', async () => Response.json({ choices: [] }))).ok).toBe(false);
    await expect(chat(native, 'secret', history, async () => new Response(body), AbortSignal.abort(), () => {})).rejects.toThrow();
  });
  it.each([
    ['anthropic', { type: 'message_delta', delta: { stop_reason: 'max_tokens' } }],
    ['anthropic', { type: 'error', error: { type: 'overloaded_error' } }],
    ['gemini', { candidates: [{ finishReason: 'MAX_TOKENS' }] }],
    ['gemini', { promptFeedback: { blockReason: 'SAFETY' } }],
  ])('rejects interrupted or blocked %s responses', (provider, event) => {
    expect(() => llmDelta({ ...ep, provider: String(provider) }, JSON.stringify(event))).toThrow();
  });
  it.each(['anthropic', 'gemini'])('rejects a truncated %s stream', async provider => {
    const event = provider === 'anthropic' ? { type: 'content_block_delta', delta: { type: 'text_delta', text: 'partial' } }
      : { candidates: [{ content: { parts: [{ text: 'partial' }] } }] };
    await expect(chat({ ...ep, provider }, 'key', history, async () => new Response(sse(event)), new AbortController().signal, () => {})).rejects.toThrow('未收到完整回复');
  });
  it('does not send DeepSeek-specific controls to unrelated providers', () => {
    const body = JSON.parse(llmRequest({ ...ep, provider: 'custom' }, 'key', history, '').body);
    expect(body).not.toHaveProperty('thinking');
    expect(body).not.toHaveProperty('temperature');
  });
});
