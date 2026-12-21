import { spawn } from 'node:child_process';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { app } from 'electron';
import type { ChatMessage, ChatReply, DuplexAck, DuplexEvent } from '@shared/api';
type LivePacket = Omit<DuplexEvent, 'pcm'> & { pcm?: string; request?: string; messages?: ChatMessage[] };
type ReplyStream = (history: ChatMessage[], signal: AbortSignal, delta: (text: string) => void) => Promise<ChatReply>;

export const gpuHome = process.platform === 'win32' && process.env.ALICE_GPU_HOME;
type Info = { gpu: string; asr: string; tts: string; memoryMiB: number; warmupMs: number };
type Answer = { result: string; ms: number };
type Pending = { resolve: (v: Answer) => void; reject: (e: Error) => void };
let active: ReturnType<typeof launch> | undefined;

function launch(home: string) {
  const env: NodeJS.ProcessEnv = {};
  for (const key of ['SystemRoot','PATH','TEMP','TMP','TMPDIR','CUDA_CACHE_PATH','XDG_CACHE_HOME','NUMBER_OF_PROCESSORS']) {
    env[key] = process.env[key];
  }
  const worker = app.isPackaged ? join(process.resourcesPath, 'gpu-speech.py') : join(app.getAppPath(), 'resources', 'gpu-speech.py');
  const proc = spawn(join(home, 'venv', 'Scripts', 'python.exe'), ['-I', '-B', '-X', 'utf8', '-u', worker, home], {
    cwd: home, windowsHide: true, stdio: ['pipe','pipe','ignore'],
    env: { ...env, HF_HOME: join(home, 'hf'), TORCH_HOME: join(home, 'torch'), HF_HUB_OFFLINE: '1' },
  });
  let seq = 0;
  let receiver: { id: string; receive: (ev: LivePacket) => void; reject: (e: Error) => void } | undefined;
  const write = (id: string, fields: object) => {
    if (proc.stdin.writable) proc.stdin.write(JSON.stringify({ live: id, ...fields }) + '\n');
  };
  const waiting = new Map<number, Pending>();
  let fail: (e: Error) => void;
  let done: (info: Info) => void;
  const ready = new Promise<Info>((resolve, reject) => { done = resolve; fail = reject; });
  const startup = setTimeout(() => shutdown(), 210000);
  function shutdown() {
    clearTimeout(startup);
    if (active?.proc === proc) active = undefined;
    const error = Error('GPU 语音服务中断，请检查显存、模型和 Python 环境后重试。');
    fail(error);
    receiver?.reject(error);
    receiver = undefined;
    for (const entry of waiting.values()) entry.reject(error);
    waiting.clear();
    if (proc.exitCode === null && !proc.killed) proc.kill();
  }
  proc.on('error', shutdown);
  proc.stdin.on('error', shutdown);
  proc.once('exit', shutdown);
  createInterface({ input: proc.stdout }).on('line', raw => {
    try {
      const response = JSON.parse(raw);
      if (response.ready) {
        clearTimeout(startup);
        done(response);
        return;
      }
      if (response.live) {
        if (receiver?.id === response.live) receiver?.receive(response);
        return;
      }
      const callback = waiting.get(response.id);
      if (!callback) return;
      waiting.delete(response.id);
      if (response.error) callback.reject(Error('GPU 语音处理失败，请换一句再试。'));
      else callback.resolve(response);
    } catch { shutdown(); }
  });
  async function listen(id: string, signal: AbortSignal, stream: ReplyStream, publish: (ev: DuplexEvent) => void) {
    await ready;
    signal.throwIfAborted();
    const requests = new Map<string, AbortController>();
    function receive({ request, messages, pcm, ...ev }: LivePacket) {
      if (signal.aborted) return;
      if (ev.kind === 'ask' && request && messages) {
        const controller = new AbortController();
        requests.set(request, controller);
        const reply = (fields: object) => {
          if (!signal.aborted && requests.get(request) === controller) write(id, { request, ...fields });
        };
        const timeout = setTimeout(() => controller.abort(), 25000);
        void stream(messages, controller.signal, text => reply({ text }))
          .then(r => reply({ done: true, model: r.model, ms: r.first }))
          .catch(() => reply({ error: true }))
          .finally(() => { clearTimeout(timeout); requests.delete(request); });
      } else if (ev.kind === 'abort' && request) {
        requests.get(request)?.abort();
        requests.delete(request);
      } else {
        publish(pcm ? { ...ev, pcm: new Uint8Array(Buffer.from(pcm, 'base64')) } : ev);
      }
    }
    let stop = () => {};
    try {
      await new Promise<void>((resolve, reject) => {
        receiver = { id, receive, reject };
        stop = resolve;
        signal.addEventListener('abort', stop, { once: true });
        write(id, { open: true });
      });
    } finally {
      signal.removeEventListener('abort', stop);
      for (const c of requests.values()) c.abort();
      if (receiver?.id === id) {
        write(id, { close: true });
        receiver = undefined;
      }
    }
  }
  function feed(id: string, packet: Uint8Array | DuplexAck) {
    if (!receiver || receiver.id !== id) return;
    if (packet instanceof Uint8Array) {
      if (packet.byteLength === 1024) write(id, { pcm: Buffer.from(packet).toString('base64') });
    } else if (packet && typeof packet.response_id === 'string' && packet.response_id.length < 128 &&
        Number.isSafeInteger(packet.epoch) && Number.isSafeInteger(packet.rendered_samples) &&
        packet.rendered_samples >= 0 && ['ended','cancelled','progress'].includes(packet.reason)) {
      write(id, { ack: packet });
    }
  }
  return { proc, ready, shutdown, listen, feed, async call(op: 'asr' | 'tts', data: string, signal: AbortSignal) {
    await ready;
    signal.throwIfAborted();
    const id = ++seq;
    const abort = () => {
      waiting.get(id)?.reject(Error('已停止'));
      waiting.delete(id);
    };
    try {
      return await new Promise<Answer>((resolve, reject) => {
        waiting.set(id, { resolve, reject });
        signal.addEventListener('abort', abort, { once: true });
        proc.stdin.write(JSON.stringify({ id, op, data }) + '\n');
      });
    } finally {
      signal.removeEventListener('abort', abort);
    }
  } };
}

export function gpuSpeech() {
  if (!gpuHome) throw Error('请通过 GPU 启动器打开 ALICE。');
  return active ??= launch(gpuHome);
}
export function closeGpu() { active?.shutdown(); }

export async function recognizeGpu(pcm: Uint8Array, signal: AbortSignal) {
  if (!(pcm instanceof Uint8Array) || !pcm.length || pcm.length % 2 || pcm.length > 32 * 32000) throw Error('录音长度无效。');
  const answer = await gpuSpeech().call('asr', Buffer.from(pcm).toString('base64'), signal);
  if (!answer.result.trim()) throw Error('没听清，请再说一遍。');
  return answer;
}
export async function speakGpu(text: string, signal: AbortSignal) {
  if (typeof text !== 'string' || !text.trim() || text.length > 1500) throw Error('请分段朗读，单次最多 1500 字。');
  const answer = await gpuSpeech().call('tts', text, signal);
  return { wav: new Uint8Array(Buffer.from(answer.result, 'base64')), ms: answer.ms };
}
