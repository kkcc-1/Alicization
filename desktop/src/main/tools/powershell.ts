// PowerShell is used ONLY to run the fixed script templates below. A template is never edited at run time: it goes to
// powershell.exe as -EncodedCommand (UTF-16LE base64 of the constant text) and every parameter travels in an
// environment variable ALICE_ARG_<NAME>, which the script reads as data ($env:ALICE_ARG_<NAME>). Nothing the user or
// the model says is ever concatenated into a command line or a script.
import { execFile } from 'node:child_process';
import { join } from 'node:path';

const UTF8_OUT = "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }";

export const PS_TEMPLATES = {
  /** version, edition and language mode (ConstrainedLanguage blocks Add-Type, i.e. the media keys) */
  probe: [
    UTF8_OUT,
    "$ErrorActionPreference = 'Stop'",
    '$r = [ordered]@{ version = $PSVersionTable.PSVersion.ToString(); edition = [string]$PSVersionTable.PSEdition; languageMode = [string]$ExecutionContext.SessionState.LanguageMode }',
    '$r | ConvertTo-Json -Compress',
  ].join('\n'),

  /** press a media / volume virtual key ALICE_ARG_VK (decimal) ALICE_ARG_REPEAT times */
  media: [
    UTF8_OUT,
    "$ErrorActionPreference = 'Stop'",
    '$vk = [byte]([int]$env:ALICE_ARG_VK)',
    '$n = [int]$env:ALICE_ARG_REPEAT',
    'if ($n -lt 1) { $n = 1 }',
    'if ($n -gt 10) { $n = 10 }',
    "$sig = '[DllImport(\"user32.dll\")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, System.UIntPtr dwExtraInfo);'",
    "$k = Add-Type -MemberDefinition $sig -Name 'AliceMediaKeys' -Namespace 'AliceDesktop' -PassThru",
    'for ($i = 0; $i -lt $n; $i++) {',
    '  $k::keybd_event($vk, 0, 1, [System.UIntPtr]::Zero)',
    '  $k::keybd_event($vk, 0, 3, [System.UIntPtr]::Zero)',
    '  Start-Sleep -Milliseconds 40',
    '}',
    "'{\"ok\":true}'",
  ].join('\n'),

  /** battery level / AC state (no arguments) */
  battery: [
    UTF8_OUT,
    "$ErrorActionPreference = 'SilentlyContinue'",
    '$b = Get-CimInstance -ClassName Win32_Battery | Select-Object -First 1',
    "if ($null -eq $b) { '{\"present\":false}' } else { [ordered]@{ present = $true; percent = [int]$b.EstimatedChargeRemaining; status = [int]$b.BatteryStatus } | ConvertTo-Json -Compress }",
  ].join('\n'),

  /** Start menu apps including Store apps: [{n: name, id: AppID}] (no arguments) */
  startApps: [
    UTF8_OUT,
    "$ErrorActionPreference = 'Stop'",
    '$apps = @(Get-StartApps | ForEach-Object { [ordered]@{ n = [string]$_.Name; id = [string]$_.AppID } })',
    'ConvertTo-Json -InputObject $apps -Compress -Depth 3',
  ].join('\n'),
} as const;

export type PsTemplate = keyof typeof PS_TEMPLATES;

export interface PsInvocation {
  file: string;
  args: string[];
  env: Record<string, string>;
}

const PARAM_NAME = /^[A-Z][A-Z0-9_]{0,31}$/;

export function powershellPath(env: NodeJS.ProcessEnv = process.env): string {
  const root = env.SystemRoot || env.windir || 'C:\\Windows';
  return join(root, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
}

/** Build the exact invocation (pure: unit-tested to never carry a parameter value in args or script). */
export function buildPowerShellInvocation(
  template: PsTemplate,
  params: Record<string, string | number> = {},
  env: NodeJS.ProcessEnv = process.env,
): PsInvocation {
  const script = PS_TEMPLATES[template];
  if (typeof script !== 'string') throw new Error(`unknown template ${String(template)}`);
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(params)) {
    if (!PARAM_NAME.test(k)) throw new Error(`bad parameter name ${k}`);
    const s = String(v);
    if (s.length > 4096 || s.includes('\0')) throw new Error(`bad parameter value for ${k}`);
    out[`ALICE_ARG_${k}`] = s;
  }
  const encoded = Buffer.from(script, 'utf16le').toString('base64');
  return {
    file: powershellPath(env),
    args: ['-NoLogo', '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-EncodedCommand', encoded],
    env: out,
  };
}

export interface PsResult {
  ok: boolean;
  stdout: string;
  stderr: string;
  code: number | null;
  ms: number;
  error?: string;
}

export type PowerShellRunner = (template: PsTemplate, params?: Record<string, string | number>, timeoutMs?: number) => Promise<PsResult>;

export const runPowerShell: PowerShellRunner = (template, params = {}, timeoutMs = 10000) => {
  const inv = buildPowerShellInvocation(template, params);
  const t0 = Date.now();
  return new Promise((resolve) => {
    execFile(
      inv.file,
      inv.args,
      { env: { ...process.env, ...inv.env }, timeout: timeoutMs, windowsHide: true, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 },
      (err, stdout, stderr) => {
        const ms = Date.now() - t0;
        const code = err && typeof (err as NodeJS.ErrnoException & { code?: unknown }).code === 'number' ? ((err as unknown as { code: number }).code) : err ? null : 0;
        resolve({
          ok: !err,
          stdout: String(stdout ?? '').trim(),
          stderr: String(stderr ?? '').trim().slice(0, 2000),
          code,
          ms,
          error: err ? err.message.slice(0, 500) : undefined,
        });
      },
    );
  });
};

/** Last JSON object / array on stdout (PowerShell may print warnings before it). */
export function parsePsJson<T = unknown>(stdout: string): T | null {
  const lines = stdout.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    const l = lines[i];
    if (l.startsWith('{') || l.startsWith('[')) {
      try {
        return JSON.parse(l) as T;
      } catch {
        /* keep looking */
      }
    }
  }
  return null;
}

/** Media action -> Windows virtual-key code (whitelist; the only values that ever reach ALICE_ARG_VK). */
export const MEDIA_VK: Record<string, number> = {
  play_pause: 0xb3,
  next: 0xb0,
  previous: 0xb1,
  volume_up: 0xaf,
  volume_down: 0xae,
  mute: 0xad,
};
