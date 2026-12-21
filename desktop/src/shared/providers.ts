// API provider presets. LLM supports OpenAI-compatible, Anthropic Messages and Gemini native APIs.
import type { ApiComponent, ApiEndpointConfig } from './config';

export const trimBase = (u: string) => u.trim().replace(/\/+$/, '');

/** Keep the tested, stored and displayed endpoint identical, without copying extra IPC fields. */
export function normalizeEndpoint(ep: ApiEndpointConfig): ApiEndpointConfig {
  return {
    provider: ep.provider.trim(), baseUrl: trimBase(ep.baseUrl), model: ep.model.trim(),
    hasKey: ep.hasKey, voice: ep.voice.trim(), referenceId: ep.referenceId.trim(),
  };
}

export interface ProviderPreset {
  id: string;
  label: string;
  baseUrl: string;
  model: string;
  /** Optional suggestions, never a whitelist. First/default model favors conversational latency. */
  models?: string[];
  /** TTS wire format */
  format?: 'openai' | 'fish';
  voice?: string;
  hint?: string;
}

export const PROVIDERS: Record<ApiComponent, ProviderPreset[]> = {
  llm: [
    { id: 'deepseek', label: 'DeepSeek', baseUrl: 'https://api.deepseek.com/v1', model: 'deepseek-flash', models: ['deepseek-flash', 'deepseek-v4-pro'] },
    { id: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: 'gpt-6-luna', models: ['gpt-6-luna', 'gpt-6.1-terra', 'gpt-6.2-sol', 'gpt-6.3-astra'] },
    { id: 'anthropic', label: 'Claude（官方原生）', baseUrl: 'https://api.anthropic.com/v1', model: 'claude-haiku-5-5', models: ['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5'], hint: '填写 Anthropic 控制台中的 Claude 模型 ID' },
    { id: 'gemini', label: 'Gemini（官方原生）', baseUrl: 'https://generativelanguage.googleapis.com/v1beta', model: 'gemini-3.5-flash-lite', models: ['gemini-3.5-flash-lite', 'gemini-3.6-flash', 'gemini-4-hydrogen'], hint: '填写 Google AI Studio 中的 Gemini 模型 ID' },
    { id: 'dashscope', label: '阿里云百炼', baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen3.8-flash', models: ['qwen3.8-flash', 'qwen3.7-plus', 'qwen4-max'] },
    { id: 'ark', label: '火山方舟', baseUrl: 'https://ark.cn-beijing.volces.com/api/v3', model: 'doubao-seed-2-0-mini-260428', models: ['doubao-seed-2-0-mini-260428', 'doubao-seed-2-0-lite-260428'], hint: '填模型名或接入点 ID（ep-…）' },
    { id: 'openrouter', label: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', model: 'openai/gpt-6-luna', models: ['openai/gpt-6-luna', 'anthropic/claude-haiku-5.5', 'google/gemini-3.5-flash-lite'], hint: '填写 OpenRouter 完整模型 ID，例如 openai/gpt-6-luna' },
    { id: 'siliconflow', label: '硅基流动', baseUrl: 'https://api.siliconflow.cn/v1', model: 'deepseek-ai/DeepSeek-V4-Flash', models: ['deepseek-ai/DeepSeek-V4-Flash', 'Pro/deepseek-ai/DeepSeek-V4'], hint: '填写控制台中的完整模型 ID' },
    { id: 'custom', label: '自定义', baseUrl: '', model: '', hint: 'OpenAI 兼容的 /chat/completions' },
    { id: 'custom-anthropic', label: '自定义代理（Claude 协议）', baseUrl: '', model: '', hint: '填写代理提供的模型 ID；接口会附加 /messages' },
    { id: 'custom-gemini', label: '自定义代理（Gemini 协议）', baseUrl: '', model: '', hint: '填写代理提供的模型 ID；使用原生 generateContent 接口' },
  ],
  asr: [
    { id: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: 'whisper-1' },
    { id: 'groq', label: 'Groq', baseUrl: 'https://api.groq.com/openai/v1', model: 'whisper-large-v3-turbo' },
    { id: 'custom', label: '自定义', baseUrl: '', model: '', hint: 'OpenAI 兼容的 /audio/transcriptions' },
  ],
  tts: [
    { id: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: 'gpt-4o-mini-tts', format: 'openai', voice: 'alloy' },
    { id: 'fish', label: 'Fish Audio', baseUrl: 'https://api.fish.audio', model: 's1', format: 'fish', hint: '在 Fish Audio 上选一个音色，填它的 reference_id' },
    { id: 'custom', label: '自定义', baseUrl: '', model: '', format: 'openai', hint: 'OpenAI 兼容的 /audio/speech' },
  ],
};

export function llmProtocol(provider: string): 'openai' | 'anthropic' | 'gemini' {
  if (provider === 'anthropic' || provider === 'custom-anthropic') return 'anthropic';
  if (provider === 'gemini' || provider === 'custom-gemini') return 'gemini';
  return 'openai';
}

export function presetFor(component: ApiComponent, id: string): ProviderPreset | undefined {
  return PROVIDERS[component].find((p) => p.id === id);
}

export function ttsFormat(provider: string): 'openai' | 'fish' {
  return provider === 'fish' ? 'fish' : 'openai';
}
