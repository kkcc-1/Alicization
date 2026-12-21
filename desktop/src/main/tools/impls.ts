// What each desktop tool actually does. Platform gating and policies are in executor.ts; this file only acts.
// Results are small JSON objects written for the brain (English keys); nothing here runs an arbitrary command.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import os from 'node:os';
import { join, relative, sep } from 'node:path';
import type { ToolOutcome } from '@shared/client-tools';
import { KNOWN_FOLDERS, MEDIA_ACTIONS, type KnownFolder } from '@shared/tools-spec';
import { BUILTIN_APPS, isSafeAppId, resolveApp, scanShortcutDir, startMenuDirs, type AppEntry } from './apps';
import { MEDIA_VK, parsePsJson, type PowerShellRunner } from './powershell';
import type { ReminderService } from './reminders';

export interface ToolContext {
  platform: NodeJS.Platform;
  env: NodeJS.ProcessEnv;
  openExternal: (url: string) => Promise<void>;
  /** '' on success, an error message otherwise (Electron shell.openPath) */
  openPath: (p: string) => Promise<string>;
  spawnDetached: (file: string, args: string[]) => void;
  /** Electron ≥ 45 clipboard is asynchronous (W3C-style) */
  clipboard: { readText(): Promise<string>; writeText(t: string): Promise<void>; formats(): Promise<string[]> };
  notify: (title: string, body: string) => boolean;
  folderPath: (f: KnownFolder) => string;
  powershell: PowerShellRunner;
  reminders: ReminderService;
  screens: () => number;
  appVersion: string;
  /** Get-StartApps cache (refreshed at most every 10 minutes) */
  startApps?: () => Promise<AppEntry[]>;
  /** Windows: target of a .lnk (Electron shell.readShortcutLink); null when unreadable */
  readShortcutTarget?: (lnk: string) => string | null;
}

const ok = (data: Record<string, unknown> = {}): ToolOutcome => ({ status: 'ok', data, error: null });
const err = (error: string, data: Record<string, unknown> = {}): ToolOutcome => ({ status: 'error', data, error });

export type ToolImpl = (args: Record<string, unknown>, ctx: ToolContext) => Promise<ToolOutcome>;

export function listStartMenu(ctx: ToolContext): AppEntry[] {
  const all = startMenuDirs(ctx.env).flatMap(({ dir, source }) => scanShortcutDir(dir, source));
  if (!ctx.readShortcutTarget) return all;
  // resolve each shortcut: drop uninstallers and shortcuts whose target cannot be read (broken links)
  return all.filter((e) => {
    const target = ctx.readShortcutTarget!(e.target);
    if (target === null) return false;
    return !/(^|[\\/])(unins\w*|uninstall\w*)\.exe$/i.test(target);
  });
}

export async function openResolved(entry: AppEntry, ctx: ToolContext): Promise<string | null> {
  if (entry.kind === 'uri') {
    await ctx.openExternal(entry.target);
    return null;
  }
  if (entry.kind === 'appx') {
    if (!isSafeAppId(entry.target)) return 'unsafe app id';
    ctx.spawnDetached(join(ctx.env.SystemRoot || 'C:\\Windows', 'explorer.exe'), [`shell:AppsFolder\\${entry.target}`]);
    return null;
  }
  const r = await ctx.openPath(entry.target);
  return r || null;
}

const FOLDER_LABEL: Record<KnownFolder, string> = {
  downloads: 'Downloads', documents: 'Documents', desktop: 'Desktop', pictures: 'Pictures', music: 'Music', videos: 'Videos',
};

export const TOOL_IMPLS: Record<string, ToolImpl> = {
  async desktop_open_url(args, ctx) {
    let u: URL;
    try {
      u = new URL(String(args.url ?? ''));
    } catch {
      return err('not a valid URL');
    }
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return err('only http and https URLs can be opened');
    if (u.username || u.password) return err('URLs with credentials are not opened');
    await ctx.openExternal(u.toString());
    return ok({ opened: u.toString() });
  },

  async desktop_open_app(args, ctx) {
    const name = String(args.name ?? '').trim();
    if (!name) return err('name is required');
    let entries = listStartMenu(ctx);
    if (ctx.startApps) entries = entries.concat(await ctx.startApps().catch(() => []));
    const r = resolveApp(name, entries, BUILTIN_APPS, ctx.env.SystemRoot || 'C:\\Windows');
    if (r.kind === 'not_found') return err(`no installed app matches "${name}"`, { found: false });
    if (r.kind === 'candidates') return ok({ opened: null, candidates: r.names, note: 'several apps match: ask the user which one, then call again with the exact name' });
    const e = await openResolved(r.entry, ctx);
    if (e) return err(`could not start ${r.entry.name}: ${e}`);
    return ok({ opened: r.entry.name });
  },

  async desktop_open_folder(args, ctx) {
    const f = String(args.folder ?? '') as KnownFolder;
    if (!(KNOWN_FOLDERS as readonly string[]).includes(f)) return err(`folder must be one of ${KNOWN_FOLDERS.join(', ')}`);
    const p = ctx.folderPath(f);
    const e = await ctx.openPath(p);
    if (e) return err(`could not open the ${f} folder: ${e}`);
    return ok({ opened: f });
  },

  async desktop_media(args, ctx) {
    const action = String(args.action ?? '');
    if (!(MEDIA_ACTIONS as readonly string[]).includes(action)) return err(`action must be one of ${MEDIA_ACTIONS.join(', ')}`);
    const vk = MEDIA_VK[action];
    const steps = action === 'volume_up' || action === 'volume_down' ? Math.min(10, Math.max(1, Math.round(Number(args.steps ?? 2)) || 2)) : 1;
    const r = await ctx.powershell('media', { VK: vk, REPEAT: steps }, 10000);
    if (!r.ok || !parsePsJson<{ ok?: boolean }>(r.stdout)?.ok) {
      const constrained = /ConstrainedLanguage|Add-Type|language mode/i.test(r.stderr + (r.error ?? ''));
      return err(constrained ? 'media keys are blocked by PowerShell Constrained Language Mode on this PC' : 'sending the media key failed', {
        detail: (r.stderr || r.error || '').slice(0, 300),
      });
    }
    return ok({ action, steps });
  },

  async desktop_notify(args, ctx) {
    const title = String(args.title ?? '').trim().slice(0, 60) || 'ALICE';
    const body = String(args.body ?? '').trim().slice(0, 240);
    if (!body) return err('body is required');
    if (!ctx.notify(title, body)) return { status: 'unavailable', data: {}, error: 'notifications are not supported here' };
    return ok({ shown: true });
  },

  async desktop_reminder(args, ctx) {
    const action = String(args.action ?? '');
    if (action === 'list') {
      return ok({ reminders: ctx.reminders.list().map((r) => ({ id: r.id, text: r.text, at: new Date(r.due).toISOString() })) });
    }
    if (action === 'cancel') {
      const id = String(args.id ?? '');
      return ctx.reminders.cancel(id) ? ok({ cancelled: id }) : err(`no pending reminder ${id}`);
    }
    if (action === 'set') {
      const r = ctx.reminders.set(String(args.text ?? ''), {
        inMinutes: typeof args.in_minutes === 'number' ? args.in_minutes : undefined,
        at: typeof args.at === 'string' ? args.at : undefined,
      });
      if (!r.ok) return err(r.error);
      const local = new Date(r.reminder.due);
      return ok({
        id: r.reminder.id,
        at: local.toISOString(),
        local_time: `${String(local.getHours()).padStart(2, '0')}:${String(local.getMinutes()).padStart(2, '0')}`,
        note: 'shown as a system notification while the app is running',
      });
    }
    return err('action must be set, list or cancel');
  },

  async desktop_clipboard_read(_args, ctx) {
    const t = (await ctx.clipboard.readText()) ?? '';
    return ok({ text: t.slice(0, 2000), truncated: t.length > 2000, length: t.length });
  },

  async desktop_clipboard_write(args, ctx) {
    const t = String(args.text ?? '');
    if (!t) return err('text is required');
    if (t.length > 10000) return err('text is longer than 10000 characters');
    await ctx.clipboard.writeText(t);
    return ok({ written: t.length });
  },

  async desktop_system_info(_args, ctx) {
    const now = new Date();
    const data: Record<string, unknown> = {
      os: `${ctx.platform === 'win32' ? 'Windows' : ctx.platform === 'darwin' ? 'macOS' : 'Linux'} ${os.release()}`,
      arch: os.arch(),
      local_time: now.toString(),
      iso_time: now.toISOString(),
      time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone,
      screens: ctx.screens(),
      memory_total_gb: Math.round((os.totalmem() / 2 ** 30) * 10) / 10,
      memory_free_gb: Math.round((os.freemem() / 2 ** 30) * 10) / 10,
      uptime_hours: Math.round(os.uptime() / 360) / 10,
      app_version: ctx.appVersion,
    };
    if (ctx.platform === 'win32') {
      const b = await ctx.powershell('battery', {}, 8000);
      const j = parsePsJson<{ present?: boolean; percent?: number; status?: number }>(b.stdout);
      if (j) data.battery = j.present ? { percent: j.percent, plugged_in: j.status === 2 || j.status === 6 || j.status === 7 || j.status === 8 || j.status === 9 } : null;
    } else if (ctx.platform === 'linux') {
      try {
        const bat = readdirSync('/sys/class/power_supply').find((n) => n.startsWith('BAT'));
        if (bat) {
          const cap = Number(readFileSync(`/sys/class/power_supply/${bat}/capacity`, 'utf8'));
          const st = readFileSync(`/sys/class/power_supply/${bat}/status`, 'utf8').trim();
          data.battery = { percent: cap, plugged_in: st !== 'Discharging' };
        } else data.battery = null;
      } catch {
        data.battery = null;
      }
    }
    return ok(data);
  },

  async desktop_find_files(args, ctx) {
    const q = String(args.query ?? '').normalize('NFKC').toLowerCase().trim();
    if (q.length < 1) return err('query is required');
    const results: { name: string; folder: string }[] = [];
    let visited = 0;
    const SKIP_DIRS = /^(node_modules|\.git|\.cache|appdata|\$recycle\.bin|system volume information)$/i;
    for (const f of ['desktop', 'documents', 'downloads'] as const) {
      const root = ctx.folderPath(f);
      const walk = (d: string, depth: number) => {
        if (depth > 4 || results.length >= 20 || visited > 20000) return;
        let names: string[];
        try {
          names = readdirSync(d);
        } catch {
          return;
        }
        for (const n of names) {
          if (results.length >= 20 || visited > 20000) return;
          visited++;
          if (n.startsWith('.') || SKIP_DIRS.test(n)) continue;
          const p = join(d, n);
          let st;
          try {
            st = statSync(p);
          } catch {
            continue;
          }
          if (st.isDirectory()) walk(p, depth + 1);
          else if (n.normalize('NFKC').toLowerCase().includes(q)) {
            const rel = relative(root, d).split(sep).filter(Boolean).join('/');
            results.push({ name: n, folder: rel ? `${FOLDER_LABEL[f]}/${rel}` : FOLDER_LABEL[f] });
          }
        }
      };
      walk(root, 0);
    }
    return ok({ files: results, count: results.length, limited: results.length >= 20 });
  },
};

/** Human-readable (Chinese) summary for the confirmation card: "她想" + this. */
export function describeCall(name: string, args: Record<string, unknown>): { summary: string; detail?: string } {
  const s = (v: unknown, n = 40) => {
    const t = String(v ?? '');
    return t.length > n ? `${t.slice(0, n)}…` : t;
  };
  switch (name) {
    case 'desktop_open_app':
      return { summary: `打开「${s(args.name)}」` };
    case 'desktop_open_url':
      return { summary: '打开一个网页', detail: s(args.url, 80) };
    case 'desktop_open_folder':
      return { summary: `打开「${s(args.folder)}」文件夹` };
    case 'desktop_media':
      return { summary: `按媒体键：${s(args.action)}` };
    case 'desktop_notify':
      return { summary: '发一条系统通知', detail: s(args.body, 80) };
    case 'desktop_reminder':
      return { summary: args.action === 'set' ? `设一个提醒：${s(args.text)}` : args.action === 'cancel' ? '取消一个提醒' : '查看提醒' };
    case 'desktop_clipboard_read':
      return { summary: '读取剪贴板里的文字' };
    case 'desktop_clipboard_write':
      return { summary: '把一段文字放到剪贴板', detail: s(args.text, 80) };
    case 'desktop_system_info':
      return { summary: '查看电脑的基本信息' };
    case 'desktop_find_files':
      return { summary: `在桌面 / 文档 / 下载里找「${s(args.query)}」` };
    default:
      return { summary: `使用工具 ${name}` };
  }
}
