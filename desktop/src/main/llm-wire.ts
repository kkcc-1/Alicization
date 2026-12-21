import type { ChatMessage } from '@shared/api';
import type { ApiEndpointConfig } from '@shared/config';
import { llmProtocol, trimBase } from '@shared/providers';

function fastOptions({ provider, model }: ApiEndpointConfig) {
  if (provider === 'deepseek' && model === 'deepseek-flash') return { thinking: { type: 'disabled' }, temperature: 0.25 };
  if (provider === 'ark' && model === 'doubao-seed-2-0-mini-260428') return { thinking: { type: 'disabled' } };
  if ((provider === 'dashscope' && model === 'qwen3.8-flash') ||
      (provider === 'siliconflow' && model === 'deepseek-ai/DeepSeek-V4-Flash')) return { enable_thinking: false };
  if (provider === 'openai' && model === 'gpt-6-luna') return { reasoning_effort: 'none' };
  if (provider === 'openrouter' && model === 'openai/gpt-6-luna') return { reasoning: { effort: 'none' } };
  return {};
}

export function llmRequest(ep: ApiEndpointConfig, key: string, messages: ChatMessage[], system: string, purpose: 'chat' | 'probe' = 'chat') {
  const base = trimBase(ep.baseUrl);
  const protocol = llmProtocol(ep.provider);
  const limit = purpose === 'probe' ? 1024 : 4096;
  const headers: Record<string, string> = { 'content-type': 'application/json' };
  if (protocol === 'anthropic') {
    return { url: base + '/messages', headers: { ...headers, 'x-api-key': key, 'anthropic-version': '2023-06-01' },
      body: JSON.stringify({ model: ep.model, messages, ...(system ? { system } : {}), stream: true, max_tokens: limit,
        ...(ep.provider === 'anthropic' && ep.model === 'claude-haiku-5-5' ? { thinking: { type: 'disabled' } } : {}) }) };
  }
  if (protocol === 'gemini') {
    const model = encodeURIComponent(ep.model.replace(/^models\//, ''));
    return { url: `${base}/models/${model}:streamGenerateContent?alt=sse`,
      headers: { ...headers, 'x-goog-api-key': key },
      body: JSON.stringify({ contents: messages.map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: m.content }] })),
        ...(system ? { systemInstruction: { parts: [{ text: system }] } } : {}),
        generationConfig: { maxOutputTokens: limit } }) };
  }
  return { url: base + '/chat/completions', headers: { ...headers, Authorization: 'Bearer ' + key },
    body: JSON.stringify({ model: ep.model, messages: [...(system ? [{ role: 'system', content: system }] : []), ...messages],
      stream: true, ...(ep.provider === 'openai' ? { max_completion_tokens: limit }
        : { max_tokens: ep.provider === 'openrouter' ? limit : 768 }),
      ...fastOptions(ep) }) };
}

type Block = { type?: string; text?: string; thought?: boolean };
interface WireEvent {
  error?: unknown;
  type?: string;
  stop_reason?: string;
  model?: string;
  modelVersion?: string;
  message?: { model?: string };
  content?: Block[];
  content_block?: Block;
  delta?: { type?: string; text?: string; stop_reason?: string };
  choices?: { delta?: { content?: string }; finish_reason?: string; message?: { content?: string; reasoning_content?: string } }[];
  candidates?: { content?: { parts?: Block[] }; finishReason?: string }[];
  promptFeedback?: { blockReason?: string };
}

/** Normalize only public text; thinking/signature/tool blocks must never become spoken text. */
export function llmDelta(ep: ApiEndpointConfig, data: string, format: 'sse' | 'json' = 'sse'): { text?: string; model?: string; done?: boolean } {
  const protocol = llmProtocol(ep.provider);
  if (protocol === 'openai' && data === '[DONE]') return { done: true };
  let event: WireEvent;
  try { event = JSON.parse(data); } catch { throw Error('流式响应格式错误。'); }
  if (!event || event.error || event.type === 'error') throw Error('对话服务中断，请重试。');
  const incomplete = () => { throw Error('回复未完成，请缩短问题后再试。'); };
  if (protocol === 'anthropic') {
    const reason = event.delta?.stop_reason ?? event.stop_reason;
    if (reason && !['end_turn', 'stop_sequence'].includes(reason)) incomplete();
    if (format === 'json') {
      if (event.type !== 'message' || !Array.isArray(event.content)) incomplete();
      return { model: event.model, done: true,
        text: event.content?.filter(b => b.type === 'text' && typeof b.text === 'string').map(b => b.text).join('') };
    }
    return { model: event.message?.model,
      text: event.type === 'content_block_delta' && event.delta?.type === 'text_delta' ? event.delta.text
        : event.type === 'content_block_start' && event.content_block?.type === 'text' ? event.content_block.text : undefined,
      done: event.type === 'message_stop' };
  }
  if (protocol === 'gemini') {
    if (event.promptFeedback?.blockReason) throw Error('服务商未返回回复，请调整问题后重试。');
    const candidate = event.candidates?.[0];
    if (candidate?.finishReason && candidate.finishReason !== 'STOP') incomplete();
    return { model: event.modelVersion,
      text: candidate?.content?.parts?.filter(p => !p.thought && typeof p.text === 'string').map(p => p.text).join(''),
      done: candidate?.finishReason === 'STOP' || format === 'json' };
  }
  const choice = event.choices?.[0];
  if (choice?.finish_reason && choice.finish_reason !== 'stop') incomplete();
  return { model: event.model, text: format === 'json' ? choice?.message?.content : choice?.delta?.content,
    done: format === 'json' || choice?.finish_reason === 'stop' };
}
