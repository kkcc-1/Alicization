// "导出诊断包": a zip for bug reports. Logs (already redacted when written, redacted again here), the config without
// secrets, system / runtime info, the last self-test, versions and the web-asset manifest. Crash dumps are only
// LISTED (a minidump holds process memory, which can include secrets).
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { strToU8, zipSync, type Zippable } from 'fflate';
import { redactString } from '@shared/redact';

export interface DiagnosticsInput {
  logsDir: string;
  crashDir: string | null;
  config: Record<string, unknown>;
  system: Record<string, unknown>;
  selfTest: unknown;
  versions: Record<string, unknown>;
  extra?: Record<string, unknown>;
  /** only session logs of the last N days */
  sessionDays?: number;
  now?: Date;
}

const MAX_FILE = 8 * 1024 * 1024;

export function buildDiagnosticsZip(input: DiagnosticsInput): { zip: Uint8Array; files: string[] } {
  const now = input.now ?? new Date();
  const files: Zippable = {};
  const names: string[] = [];
  const addText = (name: string, text: string) => {
    files[name] = [strToU8(redactString(text)), { level: 6 }];
    names.push(name);
  };
  const addJson = (name: string, v: unknown) => addText(name, JSON.stringify(v, null, 2));

  if (existsSync(input.logsDir)) {
    const cutoff = now.getTime() - (input.sessionDays ?? 3) * 24 * 3600 * 1000;
    for (const n of readdirSync(input.logsDir).sort()) {
      const p = join(input.logsDir, n);
      const st = statSync(p);
      if (!st.isFile()) continue;
      if (!/\.(log|jsonl)$/.test(n) && n !== 'config-status.json') continue;
      if (n.startsWith('session-') && st.mtimeMs < cutoff) continue;
      let buf = readFileSync(p);
      if (buf.length > MAX_FILE) buf = buf.subarray(buf.length - MAX_FILE);
      addText(`logs/${n}`, buf.toString('utf8'));
    }
  }
  addJson('config.json', input.config);
  addJson('system.json', input.system);
  addJson('selftest.json', input.selfTest ?? null);
  addJson('versions.json', input.versions);
  if (input.extra) for (const [k, v] of Object.entries(input.extra)) addJson(`${k}.json`, v);
  const dumps =
    input.crashDir && existsSync(input.crashDir)
      ? walk(input.crashDir).map((p) => ({ file: p.slice(input.crashDir!.length + 1), bytes: statSync(p).size, mtime: statSync(p).mtime.toISOString() }))
      : [];
  addJson('crash-dumps.json', { note: 'minidumps are listed, not included (they can contain memory with secrets)', dumps });
  addText(
    'README.txt',
    [
      'ALICE diagnostics',
      `created ${now.toISOString()}`,
      '',
      'logs/          main.log, renderer.log, errors.jsonl, tools.jsonl, recent session-*.jsonl (secrets masked as ***)',
      'config.json    settings without passwords / keys / cookies',
      'system.json    OS, CPU, memory, GPU, displays',
      'selftest.json  last desktop-tool self-test',
      'versions.json  app / Electron / Chromium / Node versions and the bundled web assets',
    ].join('\n'),
  );
  return { zip: zipSync(files), files: names };
}

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const n of readdirSync(dir)) {
    const p = join(dir, n);
    const st = statSync(p);
    if (st.isDirectory()) out.push(...walk(p));
    else out.push(p);
  }
  return out;
}
