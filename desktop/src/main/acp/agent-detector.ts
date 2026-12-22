// Native CLI and ACP stdio discovery. Custom agents always require an explicit executable.
// Adapted from Qwen-Live-Harness (Apache-2.0, agent-detector.ts), hardened to NEVER run `npx -y` at runtime
// and extended with native `agy acp --stdio`.

import { accessSync, constants, readFileSync, realpathSync, statSync } from 'node:fs';
import { delimiter, isAbsolute, join, relative, sep } from 'node:path';

export type AgentBackendName = 'claude' | 'codex' | 'agy' | 'deepseek' | 'workbuddy' | 'custom';

export interface BackendOverrideConfig {
  enabled: boolean;
  command: string;
  args: string[];
}

export interface DetectedAgentBackend {
  name: AgentBackendName | 'codex_desktop';
  native?: 'claude' | 'codex';
  available: boolean;
  argv: string[];
  sessionMode: string;
  reason?: string;
}

const DEFAULT_MODES: Record<AgentBackendName, string> = {
  claude: 'default',
  codex: 'read-only',
  agy: 'default',
  deepseek: 'default',
  workbuddy: 'default',
  custom: 'default',
};

const CANDIDATE_BINS: Record<AgentBackendName, readonly string[]> = {
  claude: ['claude', 'claude-agent-acp', 'claude-code-acp'],
  codex: ['codex', 'codex-acp'],
  agy: ['agy'],
  deepseek: ['dsh'],
  workbuddy: ['codebuddy', 'cbc'],
  custom: [],
};

const DEFAULT_ARGS: Record<AgentBackendName, readonly string[]> = {
  claude: [],
  codex: [],
  agy: ['acp', '--stdio'],
  deepseek: ['acp'],
  workbuddy: ['--acp'],
  custom: [],
};

function isExecutable(p: string, platform: NodeJS.Platform): boolean {
  if (process.platform === 'win32' && !/^[a-z]:[\\/]/i.test(p)) return false;
  if (platform === 'win32' && !/\.(exe|com)$/i.test(p)) return false;
  try {
    accessSync(p, platform === 'win32' ? constants.F_OK : constants.X_OK);
    return statSync(p).isFile();
  } catch {
    return false;
  }
}

function pathDirs(env: NodeJS.ProcessEnv, platform: NodeJS.Platform) {
  return (env.PATH ?? env.Path ?? '').split(platform === 'win32' ? ';' : delimiter)
    .map(p => platform === 'win32' ? p.replace(/^"(.+)"$/, '$1') : p)
    .filter(p => isAbsolute(p) && (process.platform !== 'win32' || /^[a-z]:[\\/]/i.test(p)));
}

export function resolveExecutableOnPath(
  name: string,
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): string | null {
  if (!name) return null;
  if (isAbsolute(name)) return isExecutable(name, platform) ? name : null;
  const exts = platform === 'win32' && !/\.(exe|com)$/i.test(name) ? ['.exe', '.com'] : [''];
  for (const dir of pathDirs(env, platform)) {
    for (const ext of exts) {
      const candidate = join(dir, name + ext);
      if (isExecutable(candidate, platform)) return candidate;
    }
  }
  return null;
}

// A global npm install puts <bin>.cmd on PATH. Read just its literal entry path.
// Never execute the wrapper, interpolate arguments, or invoke a shell.
function npmWindowsArgv(bin: string, env: NodeJS.ProcessEnv): string[] | null {
  for (const dir of pathDirs(env, 'win32')) {
    try {
      const shim = join(dir, bin + '.cmd');
      const info = statSync(shim);
      if (!info.isFile() || info.size > 16384) continue;
      const match = /"%(?:dp0%|~dp0)[\\/]?(node_modules[\\/][@a-z0-9._+\\/-]+)"\s+%\*/i.exec(readFileSync(shim, 'utf8'));
      if (!match) continue;
      const parts = match[1].split(/[\\/]/);
      if (parts.some(part => !part || part === '..' || part === '.')) continue;
      const root = realpathSync(join(dir, 'node_modules'));
      const entry = realpathSync(join(dir, ...parts));
      const rel = relative(root, entry);
      if (isAbsolute(rel) || rel.startsWith('..' + sep) || !statSync(entry).isFile()) continue;
      if (/\.exe$/i.test(entry)) return [entry];
      // Tencent's npm launcher is an extensionless Node script.
      const buddy = /^(?:codebuddy|cbc)$/.test(bin)
        && parts.join('/') === 'node_modules/@tencent-ai/codebuddy-code/bin/codebuddy';
      if (!buddy && !/\.[cm]?js$/i.test(entry)) continue;
      const node = resolveExecutableOnPath('node.exe', env, 'win32');
      if (node) return [node, entry];
    } catch {
      // Missing or inaccessible npm installation. Check the next absolute PATH entry.
    }
  }
  return null;
}

/**
 * Discover installed local ACP backends. Only accepts explicit absolute executables or already-installed binaries
 * on PATH; never downloads packages via `npx -y`.
 */
export function detectLocalAgents(
  overrides: Partial<Record<AgentBackendName, Partial<BackendOverrideConfig>>> = {},
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): DetectedAgentBackend[] {
  const names = Object.keys(CANDIDATE_BINS) as AgentBackendName[];
  const out: DetectedAgentBackend[] = [];
  for (const name of names) {
    const ov = overrides[name];
    if (ov?.enabled === false || (['deepseek', 'workbuddy', 'custom'].includes(name) && !ov?.enabled)) {
      out.push({ name, available: false, argv: [], sessionMode: DEFAULT_MODES[name], reason: 'disabled in config' });
      continue;
    }
    if (ov?.command) {
      const cmd = ov.command.trim();
      if (!isAbsolute(cmd)) {
        out.push({
          name,
          available: false,
          argv: [],
          sessionMode: DEFAULT_MODES[name],
          reason: `configured command must be an absolute path (got ${cmd})`,
        });
        continue;
      }
      if (!isExecutable(cmd, platform)) {
        out.push({
          name,
          available: false,
          argv: [],
          sessionMode: DEFAULT_MODES[name],
          reason: `configured executable not found: ${cmd}`,
        });
        continue;
      }
      const args = Array.isArray(ov.args) && ov.args.length > 0 ? ov.args : [...DEFAULT_ARGS[name]];
      out.push({ name, available: true, argv: [cmd, ...args], sessionMode: DEFAULT_MODES[name] });
      continue;
    }
    let found: string[] | null = null;
    let native: DetectedAgentBackend['native'];
    for (const bin of CANDIDATE_BINS[name]) {
      const resolved = resolveExecutableOnPath(bin, env, platform);
      found = resolved ? [resolved] : platform === 'win32' ? npmWindowsArgv(bin, env) : null;
      if (!found && bin === 'codex' && platform === 'darwin') {
        const cli = ['/Applications/Codex.app', '/Applications/ChatGPT.app']
          .flatMap(app => ['codex', 'codex-cli/bin/codex'].map(bin => join(app, 'Contents/Resources', bin)))
          .find(path => isExecutable(path, platform));
        if (cli) found = [cli];
      }
      if (found) {
        if (bin === 'claude' || bin === 'codex') native = bin;
        break;
      }
    }
    if (found) {
      out.push({ name, native, available: true, argv: [...found, ...DEFAULT_ARGS[name]], sessionMode: DEFAULT_MODES[name] });
    } else {
      out.push({
        name,
        available: false,
        argv: [],
        sessionMode: DEFAULT_MODES[name],
        reason: `not installed (${CANDIDATE_BINS[name].join(' / ')} not on PATH)`,
      });
    }
  }
  return out;
}
