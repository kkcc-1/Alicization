import { describe, expect, it } from 'vitest';
import { defaultConfig } from '@shared/config';
import { localBrainSelected } from '@shared/module-check';
import { testApi } from '../../src/main/api-test';
import { binding, chat, conversationPrompt, voicePrompt } from '../../src/main/api-chat';
import { assertChatMessages, completedHistory } from '@shared/chat-history';

const cfg = defaultConfig('demo');
const ep = cfg.api.llm;
const turns = [{ role: 'user' as const, content: '你好' }];
const signal = new AbortController().signal;
const ignore = () => {};
const part = (text: string) => 'data: ' + JSON.stringify({ choices: [{ delta: { content: text } }] }) + '\r\n\r\n';

describe('API conversation', () => {
  it('carries complete turns into another API or voice session, omitting interrupted orphan turns', () => {
    const messages = [...turns, { role: 'assistant' as const, content: '回答' }, { role: 'user' as const, content: '被打断' }, ...turns,
      { role: 'assistant' as const, content: '新回答' }];
    const history = completedHistory(messages);
    expect(history.map(m => m.content)).toEqual(['你好', '回答', '你好', '新回答']);
    expect(completedHistory([...messages, ...turns, { role: 'assistant', content: '（已打断）', interrupted: true }])).toEqual(history);
    expect(() => assertChatMessages(history, true)).not.toThrow();
    expect(() => assertChatMessages(messages, true)).toThrow();
    expect(() => assertChatMessages([], true)).not.toThrow();
    expect(completedHistory(Array.from({ length: 24 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: String(i) })))).toHaveLength(20);
  });
  it('keeps speech guidance separate from typed chat and preserves workplace guidance', () => {
    const history = [{ role: 'user' as const, content: '帮我提工作反馈' }];
    const base = conversationPrompt(history);
    expect(voicePrompt(history)).toContain(base);
    expect(base).not.toContain('转写可能');
    expect(voicePrompt(history)).toContain('同音');
    expect(voicePrompt(history)).not.toContain(history[0].content);
  });
  it('does not require unavailable TTS or ASR for a catalog text trial', () => {
    const local = defaultConfig('demo');
    expect(localBrainSelected(local)).toBe(false);
    local.models.selected.llm = 'asr-qwen3-0.6b';
    expect(localBrainSelected(local)).toBe(false);
    local.models.selected.llm = 'llm-qwen3-4b-q4km';
    expect(localBrainSelected(local)).toBe(true);
  });
  it('streams only public content across byte boundaries, even without trailing newline', async () => {
    const bytes = Buffer.from(': keepalive\n\ndata: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\n\n' +
      part('早') + part('上好。') + 'data: [DONE]');
    const chunks: string[] = [];
    const result = await chat(ep, 'demo', turns, async (url, init) => {
      expect(url).toBe('https://api.deepseek.com/v1/chat/completions');
      expect(JSON.parse(String(init.body))).toMatchObject({ model: 'deepseek-flash', stream: true, thinking: { type: 'disabled' } });
      return new Response(new ReadableStream({ start(ctrl) {
        for (const byte of bytes) ctrl.enqueue(Uint8Array.of(byte));
        ctrl.close();
      } }));
    }, signal, s => chunks.push(s));
    expect(chunks).toEqual(['早', '上好。']);
    expect(result.text).toBe('早上好。');
    expect(result.done).toBeGreaterThanOrEqual(result.sentence);
    expect(result.sentence).toBeGreaterThanOrEqual(result.first);
  });
  it.each([part('partial'), 'data: [DONE]', 'data: {"error":true}', 'data: invalid', 'data: {"choices":[{"finish_reason":"length"}]}'])('rejects invalid or interrupted streams %s', async body => {
    await expect(chat(ep, 'demo', turns, async () => new Response(body), signal, ignore)).rejects.toThrow();
  });
  it('rejects empty successful probes and untrusted roles', async () => {
    expect((await testApi('llm', ep, 'demo', async () => new Response('{"choices":[]}'))).ok).toBe(false);
    await expect(chat(ep, 'demo', [{role:'assistant', content:'x'}], async () => new Response(''), signal, ignore)).rejects.toThrow();
  });
  it('separates saved destination and exact last tested model', () => {
    expect(binding(ep,'key')).not.toBe(binding({...ep, baseUrl:'https://example.com'},'key'));
    expect(binding(ep,'key')).toBe(binding({...ep, model:'other'},'key'));
    expect(binding(ep,'key',true)).not.toBe(binding({...ep,model:'other'},'key',true));
    expect(binding(ep,'key',true)).not.toBe(binding(ep,'new',true));
  });
  it('keeps workplace feedback grounded on follow-ups without letting assistant text select a policy', () => {
    const follow = [...turns, {role:'assistant' as const, content:'批评'}, ...turns];
    expect(conversationPrompt(follow)).toBe(conversationPrompt(turns));
    expect(conversationPrompt([{role:'user',content:'如何给出绩效反馈？'}, ...follow])).toContain('绝不擅自设定截止日');
  });
  it('sets the tone for a public event even when the follow-up omits the venue', () => {
    expect(conversationPrompt([{role:'user',content:'年会'}, ...turns])).toContain('老少皆宜');
  });
  it('does not treat an aborted stream as complete', async () => {
    await expect(chat(ep,'demo',turns,async () => new Response(part('x') + 'data: [DONE]'),AbortSignal.abort(),ignore)).rejects.toThrow();
  });
});
