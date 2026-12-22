// The local V28 companion uses the normal authenticated /ws engine. The key goes
// through a private stdin pipe, never into a command, config file or the renderer.
import { spawn, type ChildProcess } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { unzipSync } from 'fflate';
import type { LiveCheck, LiveStatus } from '@shared/api';
import { Downloader, sha256File, type FetchLike, type DlFile } from './downloader';
import { detectHardware } from './hardware';
import { normalizeServerUrl, type ServerClient, type ServerEndpoint, type SessionCookie } from './server-client';

const UV_ZIP = 'https://github.com/astral-sh/uv/releases/download/0.13.16/uv-x86_64-pc-windows-msvc.zip';
const UV_SHA = '340717c4fb84fe07e4ffe8fa44c2108626992f7a0c8607dfe780ff7cb915c351';
const UV_BIN = 'f54ba9ab20247e7cf5953e4922e6aaffc608b638427597a1086f56f75dfae072';
type ModelFile = Pick<DlFile, 'path' | 'sha256' | 'size'> & { folder: string; repo: string; revision: string };
type Bootstrap = Pick<DlFile, 'url' | 'size' | 'sha256'> & { entry: string; bin: string };

export function liveModels(root: string, mac: boolean): ModelFile[] {
  const files: ModelFile[] = JSON.parse(readFileSync(join(root, 'live-models.json'), 'utf8'));
  const presets: ModelFile[] = JSON.parse(readFileSync(join(root, 'live-voices.json'), 'utf8'));
  if (!mac) return files.concat(presets);
  const speech: ModelFile[] = JSON.parse(readFileSync(join(root, 'live-mac-models.json'), 'utf8'));
  return speech.concat(presets, files.filter(f => ['vad-silero', 'turn-smart-turn-v3'].includes(f.folder)));
}

export function liveBootstrap(root: string, mac: boolean, arch: string): Bootstrap {
  if (!mac) return { entry: 'uv.exe', bin: UV_BIN, url: UV_ZIP, size: 16127513, sha256: UV_SHA };
  if (arch !== 'arm64' && arch !== 'x64') throw Error('unsupported Mac architecture');
  return JSON.parse(readFileSync(join(root, 'live-mac-uv.json'), 'utf8'))[arch];
}

// MLX Metal wheels require Apple Silicon and macOS 15 or later.
export function supportsMacSpeech(version: string) {
  return Number(version.split('.')[0]) >= 15;
}

export class LiveRuntime {
  status: LiveStatus = { stage: 'idle' };
  session?: { endpoint: ServerEndpoint; cookie: SessionCookie };
  private current?: AbortController;
  private process?: ChildProcess;
  private draining?: Promise<void>;
  private dl?: Downloader;
  private readonly env: NodeJS.ProcessEnv = {};
  private readonly mac = process.platform === 'darwin';

  private get python() { return join(this.home, this.mac ? 'venv/bin/python' : 'venv/Scripts/python.exe'); }

  constructor(private root: string, private home: string, private state: string, private fetch: FetchLike,
              private client: ServerClient, private onExit: () => void) {
    // No inherited API keys, provider overrides, Python paths or development switches.
    for (const k of ['HOME', 'LANG', 'SystemRoot', 'PATH', 'TEMP', 'TMP', 'TMPDIR', 'NUMBER_OF_PROCESSORS', 'CUDA_VISIBLE_DEVICES',
      'CUDA_CACHE_PATH', 'APPDATA', 'LOCALAPPDATA', 'USERPROFILE', 'PROCESSOR_ARCHITECTURE', 'COMSPEC']) {
      if (process.env[k]) this.env[k] = process.env[k];
    }
    Object.assign(this.env, {
      UV_PYTHON_INSTALL_DIR: join(home, 'python'), UV_PYTHON_BIN_DIR: join(home, 'bin'),
      UV_CACHE_DIR: process.env.UV_CACHE_DIR || join(home, 'cache/uv'), UV_NO_CONFIG: '1',
      UV_NO_MODIFY_PATH: '1', UV_LINK_MODE: 'copy', UV_NO_PROGRESS: '1', HF_HOME: join(home, 'cache/hf'),
      TORCH_HOME: join(home, 'cache/torch'), XDG_CACHE_HOME: join(home, 'cache'),
      NUMBA_CACHE_DIR: join(home, 'cache/numba'), MPLCONFIGDIR: join(home, 'cache/plot'),
      GRADIO_ANALYTICS_ENABLED: 'False', PYTHONUTF8: '1',
    });
  }

  stop() {
    this.current?.abort();
    this.current = undefined;
    this.dl?.cancel();
    this.dl = undefined;
    const child = this.process;
    if (child && child.exitCode === null && child.signalCode === null) {
      this.draining = new Promise<void>(resolve => {
        const timer = setTimeout(() => child.kill(), 16_000);
        timer.unref();
        child.once('close', () => { clearTimeout(timer); resolve(); });
      });
    }
    child?.stdin?.end();
    // The ready host drains its session on pipe EOF. Cancel setup immediately.
    if (!this.session) this.process?.kill();
    this.process = undefined;
    this.session = undefined;
    this.status = { stage: 'idle' };
  }

  private async download(files: DlFile[], signal: AbortSignal) {
    const dl = this.dl = new Downloader({ fetch: this.fetch });
    const start = await dl.start(files, () => !signal.aborted);
    if (!start.ok) throw Error(start.error);
    while (!dl.idle) {
      signal.throwIfAborted();
      const items = dl.status();
      const bad = items.find(it => it.state === 'error');
      if (bad) throw Error(bad.path);
      this.status.percent = Math.floor(100 * items.reduce((n, it) => n + it.received, 0) / items.reduce((n, it) => n + it.size, 0));
      await delay(400, undefined, { signal });
    }
    if (dl.status().some(it => it.state !== 'done')) throw Error('incomplete');
    signal.throwIfAborted();
  }

  private async install(signal: AbortSignal) {
    const python = this.python;
    const req = join(this.root, this.mac ? 'live-mac-requirements.txt' : 'live-requirements.txt');
    const stamp = join(this.home, 'packages.sha256');
    const hash = await sha256File(req);
    signal.throwIfAborted();
    if (existsSync(python) && existsSync(stamp) && readFileSync(stamp, 'utf8').trim() === hash) return python;
    const uv = join(this.home, this.mac ? 'uv' : 'uv.exe');
    const { entry, bin: digest, size, sha256, url } = liveBootstrap(this.root, this.mac, process.arch);
    if (!existsSync(uv) || await sha256File(uv) !== digest) {
      const zip = join(this.home, 'uv-0.13.16.zip');
      await this.download([{ id: 'uv', modelId: 'uv', label: 'uv', path: 'uv.zip', dest: zip,
        size, sha256, url }], signal);
      const bin = unzipSync(readFileSync(zip), { filter: f => f.name === entry })[entry];
      if (!bin || createHash('sha256').update(bin).digest('hex') !== digest) throw Error('uv');
      writeFileSync(uv, bin);
    }
    if (this.mac) chmodSync(uv, 0o700);
    const run = (args: string[]) => new Promise<void>((resolve, reject) => {
      signal.throwIfAborted();
      const child = spawn(uv, args, { cwd: this.home, env: this.env, signal, stdio: 'ignore', windowsHide: true });
      child.once('error', reject);
      child.once('exit', code => code === 0 ? resolve() : reject(Error('uv')));
    });
    this.status = { stage: 'packages' };
    if (!existsSync(python)) await run(['venv', '--managed-python', '--python', '3.12.16', join(this.home, 'venv')]);
    await run(['pip', 'install', '--python', python, ...(this.mac ? ['--only-binary', ':all:'] : []), '-r', req]);
    signal.throwIfAborted();
    writeFileSync(stamp, hash);
    return python;
  }

  private modelFiles() {
    const files = liveModels(this.root, this.mac);
    return files.map(f => ({
      ...f, id: f.folder + '/' + f.path, label: f.folder, modelId: f.folder,
      url: f.folder === 'test_voice'
        ? 'https://raw.githubusercontent.com/' + f.repo + '/' + f.revision + '/voices/test_voice/' + f.path
        : 'https://huggingface.co/' + f.repo + '/resolve/' + f.revision + '/' + f.path,
      dest: join(this.home, 'models', f.folder, f.path),
    }));
  }

  async check(): Promise<LiveCheck> {
    const hardware = await detectHardware(this.home, { platform: process.platform, chromiumGpu: async () => null,
      runNvidiaSmi: this.mac ? async () => null : undefined });
    const gpu = hardware.gpus.find(g => g.source === 'nvidia-smi' && (g.vramMB || 0) >= 22 * 1024);
    const runtimeBytes = existsSync(this.python) && existsSync(join(this.home, 'packages.sha256')) ? 0 : (this.mac ? 3 : 12) * 2 ** 30;
    const remainingBytes = Downloader.remainingBytes(this.modelFiles());
    const needed = remainingBytes + runtimeBytes + 200 * 2 ** 20;
    return { gpu: gpu?.name ?? null, remainingBytes,
      diskOK: hardware.disk.freeMB === null || hardware.disk.freeMB * 2 ** 20 >= needed };
  }

  async start(authorize: (signal: AbortSignal) => Promise<string>) {
    if (this.current) return;
    const controller = this.current = new AbortController();
    const { signal } = controller;
    try {
      this.status = { stage: this.mac ? 'runtime' : 'gpu' };
      if (this.mac && (process.arch !== 'arm64' || !supportsMacSpeech(process.getSystemVersion()))) throw Error('macVersion');
      await this.draining;
      signal.throwIfAborted();
      const check = await this.check();
      signal.throwIfAborted();
      if (!this.mac && !check.gpu) throw Error('gpu');
      if (!check.diskOK) throw Error('no_space');
      this.status = { stage: 'key' };
      const key = await authorize(signal);
      signal.throwIfAborted();
      const models = join(this.home, 'models');
      const downloads = this.modelFiles();
      this.status = { stage: 'packages' };
      mkdirSync(this.home, { recursive: true });
      const python = await this.install(signal);
      signal.throwIfAborted();
      this.status = { stage: 'models' };
      await this.download(downloads, signal);
      signal.throwIfAborted();
      this.status = { stage: 'runtime' };
      const password = randomBytes(32).toString('hex');
      const child = this.process = spawn(python, ['-I', '-B', '-X', 'utf8', '-u', join(this.root, 'desktop_live.py'), models, this.state],
        { cwd: this.home, env: this.env, windowsHide: true, stdio: ['pipe', 'pipe', 'ignore'] });
      child.once('exit', () => {
        if (this.process !== child || !this.session) return;
        this.stop();
        this.status = { stage: 'failed', component: 'runtime' };
        this.onExit();
      });
      let asrGraph: boolean | undefined;
      const port = await new Promise<number>((resolve, reject) => {
        const timer = setTimeout(() => reject(Error('timeout')), 900000);
        timer.unref();
        const fail = () => { clearTimeout(timer); reject(Error('host')); };
        child.once('error', fail);
        child.once('exit', fail);
        child.stdin.on('error', fail);
        createInterface({ input: child.stdout }).on('line', line => {
          if (signal.aborted) return;
          try {
            const ev = JSON.parse(line);
            if (ev.stage === 'asr' && typeof ev.graph === 'boolean') asrGraph = ev.graph;
            if (ev.stage === 'failed') return fail();
            if (ev.stage === 'ready' && Number.isInteger(ev.port) && ev.port > 0 && ev.port < 65536) {
              clearTimeout(timer);
              return resolve(ev.port);
            }
            if (['runtime', 'gpu', 'memory', 'fish', 'voice', 'asr', 'flash', 'companion'].includes(ev.stage)) {
              this.status = { stage: ev.stage, free: ev.free };
            }
          } catch { /* Ignore non-protocol output from third-party libraries. */ }
        });
        child.stdin.write(JSON.stringify({ key, password }) + '\n');
      });
      signal.throwIfAborted();
      this.status = { stage: 'login' };
      const endpoint = normalizeServerUrl('http://127.0.0.1:' + port);
      const login = await this.client.login(endpoint, password);
      signal.throwIfAborted();
      if (!login.ok || !login.cookie || child.exitCode !== null) throw Error('login');
      this.session = { endpoint, cookie: login.cookie };
      this.status = { stage: 'ready', asrGraph };
    } catch (error) {
      if (signal.aborted) return;
      const { stage, free } = this.status;
      this.stop();
      const reason = error instanceof Error ? error.message : '';
      const component = reason === 'no_space' ? 'disk' : ['microphone', 'macVersion'].includes(reason) ? reason : stage;
      this.status = { stage: 'failed', component, free };
    }
  }
}
