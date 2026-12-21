// Hardware check for the local mode: NVIDIA GPU name and VRAM (nvidia-smi, falling back to Chromium's GPU info),
// RAM, free disk space where models go, and a model tier recommendation.
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import os from 'node:os';
import { join } from 'node:path';
import type { GpuInfo, HardwareReport } from '@shared/api';
import { defaultFreeBytes } from './downloader';

export function parseNvidiaSmi(out: string): GpuInfo[] {
  const gpus: GpuInfo[] = [];
  for (const line of out.split(/\r?\n/)) {
    const m = /^\s*(.+?)\s*,\s*(\d+)\s*MiB\s*$/i.exec(line);
    if (m) gpus.push({ name: m[1], vramMB: Number(m[2]), source: 'nvidia-smi' });
  }
  return gpus;
}

export function tierFor(vramMB: number | null): HardwareReport['recommendedTier'] {
  if (vramMB === null) return 'none';
  // cards report a little under their nominal size (a "24 GB" RTX 4090 says 24564 MiB)
  const gb = vramMB / 1024;
  if (gb >= 31.5) return 'large';
  if (gb >= 23.5) return 'medium';
  if (gb >= 19.5) return 'small';
  return 'none';
}

/** Default model picks per tier (catalog ids). */
export const TIER_PICKS: Record<HardwareReport['recommendedTier'], { asr: string; llm: string; tts: string }> = {
  none: { asr: 'asr-qwen3-0.6b', llm: 'llm-qwen3-4b-q4km', tts: '' },
  small: { asr: 'asr-qwen3-0.6b', llm: 'llm-qwen3-4b-q4km', tts: '' },
  medium: { asr: 'asr-qwen3-0.6b', llm: 'llm-qwen3-8b-q4km', tts: '' },
  large: { asr: 'asr-qwen3-1.7b', llm: 'llm-qwen3-14b-q4km', tts: '' },
};

function run(file: string, args: string[], timeoutMs: number): Promise<string | null> {
  return new Promise((resolve) => {
    execFile(file, args, { timeout: timeoutMs, windowsHide: true }, (err, stdout) => resolve(err ? null : String(stdout)));
  });
}

export interface HardwareDeps {
  platform: NodeJS.Platform;
  /** Electron app.getGPUInfo('complete') */
  chromiumGpu: () => Promise<unknown>;
  runNvidiaSmi?: () => Promise<string | null>;
  freeBytes?: (dir: string) => Promise<number | null>;
  totalBytes?: (dir: string) => Promise<number | null>;
}

export async function detectHardware(dir: string, d: HardwareDeps): Promise<HardwareReport> {
  const smi =
    d.runNvidiaSmi ??
    (async () => {
      const args = ['--query-gpu=name,memory.total', '--format=csv,noheader'];
      const candidates = d.platform === 'win32'
        ? ['nvidia-smi', join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'nvidia-smi.exe'), 'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe']
        : ['nvidia-smi'];
      for (const c of candidates) {
        if (c.includes('\\') && !existsSync(c)) continue;
        const out = await run(c, args, 5000);
        if (out) return out;
      }
      return null;
    });
  let gpus: GpuInfo[] = [];
  const appleUnified = d.platform === 'darwin' && os.cpus().some((cpu) => /^Apple M\d/i.test(cpu.model));
  const out = appleUnified ? null : await smi().catch(() => null);
  if (out) gpus = parseNvidiaSmi(out);
  if (!gpus.length) {
    try {
      const info = (await d.chromiumGpu()) as { gpuDevice?: { vendorId?: number; deviceString?: string; active?: boolean }[]; auxAttributes?: { glRenderer?: string } };
      const dev = info?.gpuDevice?.find((g) => g.active) ?? info?.gpuDevice?.[0];
      const name = dev?.deviceString || info?.auxAttributes?.glRenderer || '';
      if (name) gpus = [{ name, vramMB: null, source: 'chromium' }];
    } catch {
      /* no GPU info */
    }
  }
  const nvidia = gpus.filter((g) => g.source === 'nvidia-smi');
  const best = nvidia.reduce<number | null>((m, g) => (g.vramMB !== null && (m === null || g.vramMB > m) ? g.vramMB : m), null);
  const free = await (d.freeBytes ?? defaultFreeBytes)(dir);
  const tier = tierFor(best);
  return {
    platform: d.platform,
    gpus,
    totalRamMB: Math.round(os.totalmem() / 2 ** 20),
    freeRamMB: Math.round(os.freemem() / 2 ** 20),
    disk: { path: dir, freeMB: free === null ? null : Math.round(free / 2 ** 20), totalMB: null },
    recommendedTier: tier,
    note: appleUnified ? 'apple-unified' : nvidia.length ? '' : 'no-nvidia',
  };
}
