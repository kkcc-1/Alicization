// desktop_open_app: find an app by the name the user said. Sources: Start menu shortcuts (.lnk under %ProgramData% and
// %APPDATA% \Microsoft\Windows\Start Menu\Programs), Get-StartApps (adds Store apps), and built-in aliases for a few
// system tools. Only a resolved shortcut, a whitelisted system program or a scanned Store app is ever launched.
import { existsSync, readdirSync, statSync } from 'node:fs';
import { basename, extname, join } from 'node:path';

export interface AppEntry {
  name: string;
  kind: 'lnk' | 'builtin' | 'uri' | 'appx';
  /** .lnk path, exe path, URI, or AppUserModelID */
  target: string;
  source: 'start-menu-common' | 'start-menu-user' | 'alias' | 'start-apps';
}

export interface BuiltinApp {
  names: string[];
  kind: 'builtin' | 'uri';
  /** exe under %SystemRoot% (relative) or a URI */
  target: string;
  label: string;
}

export const BUILTIN_APPS: BuiltinApp[] = [
  { label: '记事本', names: ['notepad', 'notepad.exe', '记事本', '記事本', 'メモ帳', 'めもちょう'], kind: 'builtin', target: 'System32\\notepad.exe' },
  { label: '计算器', names: ['calculator', 'calc', '计算器', '計算機', '電卓', 'でんたく'], kind: 'builtin', target: 'System32\\calc.exe' },
  { label: '设置', names: ['settings', 'windows settings', '设置', '系统设置', '設定', 'せってい'], kind: 'uri', target: 'ms-settings:' },
  { label: '文件资源管理器', names: ['explorer', 'file explorer', '文件资源管理器', '资源管理器', '我的电脑', 'エクスプローラー', 'エクスプローラ'], kind: 'builtin', target: 'explorer.exe' },
  { label: '任务管理器', names: ['task manager', 'taskmgr', '任务管理器', 'タスクマネージャー'], kind: 'builtin', target: 'System32\\taskmgr.exe' },
  { label: '画图', names: ['paint', 'mspaint', '画图', 'ペイント'], kind: 'builtin', target: 'System32\\mspaint.exe' },
];

const SKIP = /(uninstall|卸载|解除安装|アンインストール|readme|help|manual|帮助|ヘルプ|website|web site|license)/i;

export function normalizeAppName(s: string): string {
  return s
    .normalize('NFKC')
    .toLowerCase()
    .replace(/\.(lnk|exe)$/i, '')
    .replace(/[\s\-_.・·'"’`()（）[\]【】「」『』]/g, '');
}

/** Recursively list .lnk files (depth ≤ 4, at most `max`). */
export function scanShortcutDir(dir: string, source: AppEntry['source'], max = 3000): AppEntry[] {
  const out: AppEntry[] = [];
  const walk = (d: string, depth: number) => {
    if (depth > 4 || out.length >= max) return;
    let names: string[];
    try {
      names = readdirSync(d);
    } catch {
      return;
    }
    for (const n of names) {
      if (out.length >= max) return;
      const p = join(d, n);
      let st;
      try {
        st = statSync(p);
      } catch {
        continue;
      }
      if (st.isDirectory()) walk(p, depth + 1);
      else if (extname(n).toLowerCase() === '.lnk') {
        const name = basename(n, extname(n));
        if (!SKIP.test(name)) out.push({ name, kind: 'lnk', target: p, source });
      }
    }
  };
  if (existsSync(dir)) walk(dir, 0);
  return out;
}

export function startMenuDirs(env: NodeJS.ProcessEnv): { dir: string; source: AppEntry['source'] }[] {
  const rel = join('Microsoft', 'Windows', 'Start Menu', 'Programs');
  const out: { dir: string; source: AppEntry['source'] }[] = [];
  if (env.ProgramData) out.push({ dir: join(env.ProgramData, rel), source: 'start-menu-common' });
  if (env.APPDATA) out.push({ dir: join(env.APPDATA, rel), source: 'start-menu-user' });
  return out;
}

export type ResolveResult =
  | { kind: 'match'; entry: AppEntry }
  | { kind: 'candidates'; names: string[] }
  | { kind: 'not_found' };

/**
 * Pure matching: alias -> exact name -> unique partial match -> candidate list (≤ 8, shortest names first).
 * Entries with the same normalised name (common + user Start menu, or .lnk + Store app) count once.
 */
export function resolveApp(query: string, entries: AppEntry[], builtins: BuiltinApp[], systemRoot: string): ResolveResult {
  const q = normalizeAppName(query);
  if (!q) return { kind: 'not_found' };
  for (const b of builtins) {
    if (b.names.some((n) => normalizeAppName(n) === q)) {
      const target = b.kind === 'uri' ? b.target : join(systemRoot, b.target);
      return { kind: 'match', entry: { name: b.label, kind: b.kind, target, source: 'alias' } };
    }
  }
  const byName = new Map<string, AppEntry>();
  for (const e of entries) {
    const k = normalizeAppName(e.name);
    if (!k) continue;
    const prev = byName.get(k);
    // prefer a real shortcut over a Store-app id with the same name
    if (!prev || (prev.kind === 'appx' && e.kind === 'lnk')) byName.set(k, e);
  }
  const exact = byName.get(q);
  if (exact) return { kind: 'match', entry: exact };
  const partial = [...byName.entries()].filter(([k]) => k.includes(q) || (q.length >= 3 && q.includes(k) && k.length >= 3));
  if (partial.length === 1) return { kind: 'match', entry: partial[0][1] };
  if (partial.length > 1) {
    const names = partial
      .map(([, e]) => e.name)
      .sort((a, b) => a.length - b.length || a.localeCompare(b))
      .slice(0, 8);
    return { kind: 'candidates', names };
  }
  return { kind: 'not_found' };
}

/** Store app ids from Get-StartApps look like "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App" or a path-like id. */
export function isSafeAppId(id: string): boolean {
  return /^[A-Za-z0-9._\-!{}\\: ]{3,260}$/.test(id) && !/["'`;&|<>]/.test(id);
}
