// Run one bounded, offline text completion using an installed llama.cpp executable.
import { execFile } from 'node:child_process';
import { join } from 'node:path';
import { promisify } from 'node:util';
import type { ModelManager } from './models';

const exec = promisify(execFile);
const prompt = '<|im_start|>user\n用一句中文问候我。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n';

async function decode(path: string): Promise<string> {
  const env = { ...process.env };
  // Environment presets may point llama.cpp at a remote URL or a different model.
  for (const key of Object.keys(env)) if (key.startsWith('LLAMA_ARG_')) delete env[key];
  // Finder does not inherit a terminal's PATH. Homebrew installs to one of these two prefixes.
  if (process.platform === 'darwin') {
    env.PATH = [env.PATH, '/opt/homebrew/bin', '/usr/local/bin'].filter(Boolean).join(':');
  }
  const args = ['-m', path, '--offline', '--no-conversation', '--no-display-prompt', '--no-warmup',
    '-c', '4096', '-n', '48', '--temp', '0', '-p', prompt];
  const { stdout } = await exec('llama-completion', args, {
    env, timeout: 180_000, killSignal: 'SIGKILL', maxBuffer: 512 * 1024, windowsHide: true, encoding: 'utf8',
  });
  return stdout.trim();
}

let running = false;

export async function testLocalBrain(
  models: Pick<ModelManager, 'catalog' | 'installed' | 'modelDir'>, id: string, run = decode,
): Promise<{ ok: boolean; message: string }> {
  const entry = models.catalog.models.find((m) => m.id === id && m.component === 'llm');
  const gguf = entry?.files.find((f) => f.path.endsWith('.gguf'));
  if (!entry || !gguf || !models.installed().some((m) => m.id === id && m.revision === entry.revision)) {
    return { ok: false, message: '先下载并校验所选 GGUF 模型。' };
  }
  if (running) return { ok: false, message: '已有一个本机大脑正在试运行。' };
  running = true;
  try {
    const output = await run(join(models.modelDir(id), gguf.path));
    const reply = output.replace(/\s*\[end of text\]\s*$/i, '').trim();
    if (!reply) return { ok: false, message: '模型已退出，未生成回复。' };
    return { ok: true, message: `本机大脑回复：${reply.slice(0, 280)}` };
  } catch (e) {
    const err = e as NodeJS.ErrnoException & { killed?: boolean };
    if (err.code === 'ENOENT') return { ok: false, message: '请安装 llama.cpp，并将 llama-completion 所在目录加入 PATH 后重启桌面端。' };
    if (err.killed) return { ok: false, message: '试运行超过时限或输出上限，已停止。' };
    return { ok: false, message: `llama-completion 运行失败（${err.code ?? '未知'}）。请检查 llama.cpp 版本、模型与可用内存。` };
  } finally {
    running = false;
  }
}
