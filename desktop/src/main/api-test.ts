// "测试" buttons of the API mode: one cheap request per component, with latency.
//   LLM  OpenAI chat/completions, Anthropic messages, or Gemini generateContent
//   ASR  POST {base}/audio/transcriptions      (a built-in 0.5 s silent WAV; HTTP 200 = reachable)
//   TTS  POST {base}/audio/speech  or Fish Audio POST {base}/v1/tts  ("こんにちは"; the audio comes back to play)
import type { ApiTestResult } from '@shared/api';
import { STR_MAX, type ApiComponent, type ApiEndpointConfig } from '@shared/config';
import { hasApiRoute, httpBase } from '@shared/module-check';
import { trimBase, ttsFormat } from '@shared/providers';
import { redactString } from '@shared/redact';
import { llmRequest } from './llm-wire';
import { readLlmReply } from './api-chat';

export type FetchFn = (url: string, init: { method: string; headers: Record<string, string>; body: string | Uint8Array; signal: AbortSignal }) => Promise<Response>;

/** 16 kHz mono PCM16 WAV of silence. */
export function silentWav(seconds = 0.5, rate = 16000): Uint8Array {
  const n = Math.round(seconds * rate);
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const w = (o: number, s: string) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF');
  v.setUint32(4, 36 + n * 2, true);
  w(8, 'WAVE');
  w(12, 'fmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  w(36, 'data');
  v.setUint32(40, n * 2, true);
  return new Uint8Array(buf);
}

function multipart(fields: Record<string, string>, file: { name: string; filename: string; type: string; data: Uint8Array }): { body: Uint8Array; type: string } {
  const boundary = `----alice${Math.random().toString(16).slice(2)}`;
  const enc = new TextEncoder();
  const parts: Uint8Array[] = [];
  for (const [k, v] of Object.entries(fields)) {
    parts.push(enc.encode(`--${boundary}\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n`));
  }
  parts.push(enc.encode(`--${boundary}\r\nContent-Disposition: form-data; name="${file.name}"; filename="${file.filename}"\r\nContent-Type: ${file.type}\r\n\r\n`));
  parts.push(file.data);
  parts.push(enc.encode(`\r\n--${boundary}--\r\n`));
  const len = parts.reduce((n, p) => n + p.length, 0);
  const body = new Uint8Array(len);
  let o = 0;
  for (const p of parts) {
    body.set(p, o);
    o += p.length;
  }
  return { body, type: `multipart/form-data; boundary=${boundary}` };
}


async function errorText(res: Response): Promise<string> {
  try {
    const t = redactString(await res.text());
    try {
      const j = JSON.parse(t) as { error?: { message?: string } | string; message?: string };
      const m = typeof j.error === 'string' ? j.error : j.error?.message ?? j.message;
      if (m) return redactString(String(m)).slice(0, 1200);
    } catch {
      /* not json */
    }
    return t.slice(0, 1200);
  } catch {
    return '';
  }
}

export async function testApi(component: ApiComponent, cfg: ApiEndpointConfig, key: string | null, fetchFn: FetchFn, timeoutMs = 20000): Promise<ApiTestResult> {
  const base = trimBase(cfg.baseUrl);
  if (cfg.provider.length > STR_MAX.provider || cfg.model.length > STR_MAX.model || base.length > STR_MAX.url ||
      cfg.voice.length > STR_MAX.voice || cfg.referenceId.length > STR_MAX.voice) {
    return { ok: false, status: null, ms: 0, message: `配置字段过长，模型 ID 最多 ${STR_MAX.model} 个字符，地址最多 ${STR_MAX.url} 个字符，音色最多 ${STR_MAX.voice} 个字符。` };
  }
  const url = httpBase(base);
  if (!url) return { ok: false, status: null, ms: 0, message: 'Base URL 需要 HTTP(S)，请移除账号、查询参数和片段' };
  const fish = component === 'tts' && ttsFormat(cfg.provider) === 'fish';
  if (hasApiRoute(url, fish)) return { ok: false, status: null, ms: 0, message: '请填写基础地址，程序会自动附加具体接口路径。' };
  if (!key) return { ok: false, status: null, ms: 0, message: '还没有填 API Key' };
  if (!cfg.model.trim() && !fish) return { ok: false, status: null, ms: 0, message: '还没有填模型名' };
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  const t0 = Date.now();
  const auth = { Authorization: `Bearer ${key}` };
  try {
    let res: Response;
    if (component === 'llm') {
      const start = performance.now();
      const request = llmRequest(cfg, key, [{ role: 'user', content: 'Reply with OK.' }], 'Answer briefly.', 'probe');
      res = await fetchFn(request.url, {
        method: 'POST',
        headers: request.headers,
        body: request.body,
        signal: ctrl.signal,
      });
      const ms = Date.now() - t0;
      if (!res.ok) return { ok: false, status: res.status, ms, message: `HTTP ${res.status} ${await errorText(res)}`.trim() };
      try {
        const reply = await readLlmReply(cfg, res, ctrl.signal, () => {}, start);
        return { ok: true, status: res.status, ms: reply.first, message: 'ok' };
      } catch (error) {
        if (ctrl.signal.aborted) throw error;
        return { ok: false, status: res.status, ms: Date.now() - t0, message: '未收到完整的文字回复，请检查接口协议和模型。' };
      }
    }
    if (component === 'asr') {
      const mp = multipart({ model: cfg.model, response_format: 'json' }, { name: 'file', filename: 'silence.wav', type: 'audio/wav', data: silentWav() });
      res = await fetchFn(`${base}/audio/transcriptions`, { method: 'POST', headers: { ...auth, 'content-type': mp.type }, body: mp.body, signal: ctrl.signal });
      const ms = Date.now() - t0;
      if (!res.ok) return { ok: false, status: res.status, ms, message: `HTTP ${res.status} ${await errorText(res)}`.trim() };
      await res.arrayBuffer().catch(() => undefined);
      return { ok: true, status: res.status, ms, message: 'ok' };
    }
    // tts
    if (fish) {
      res = await fetchFn(`${base}/v1/tts`, {
        method: 'POST',
        headers: { ...auth, 'content-type': 'application/json', ...(cfg.model ? { model: cfg.model } : {}) },
        body: JSON.stringify({ text: 'こんにちは', format: 'mp3', ...(cfg.referenceId ? { reference_id: cfg.referenceId } : {}) }),
        signal: ctrl.signal,
      });
    } else {
      res = await fetchFn(`${base}/audio/speech`, {
        method: 'POST',
        headers: { ...auth, 'content-type': 'application/json' },
        body: JSON.stringify({ model: cfg.model, input: 'こんにちは', voice: cfg.voice || 'alloy', response_format: 'mp3' }),
        signal: ctrl.signal,
      });
    }
    const ms = Date.now() - t0;
    if (!res.ok) return { ok: false, status: res.status, ms, message: `HTTP ${res.status} ${await errorText(res)}`.trim() };
    const audio = new Uint8Array(await res.arrayBuffer());
    if (audio.length < 64) return { ok: false, status: res.status, ms, message: '返回的音频是空的' };
    const mime = res.headers.get('content-type')?.split(';')[0] || 'audio/mpeg';
    return { ok: true, status: res.status, ms, message: 'ok', audioBase64: Buffer.from(audio).toString('base64'), audioMime: mime };
  } catch (e) {
    const ms = Date.now() - t0;
    if (ctrl.signal.aborted) return { ok: false, status: null, ms, message: '超时（20 秒没有回应）' };
    return { ok: false, status: null, ms, message: `连不上：${redactString(e instanceof Error ? e.message : String(e))}` };
  } finally {
    clearTimeout(timer);
  }
}
