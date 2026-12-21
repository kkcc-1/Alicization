// Self-test for the desktop tools: one side-effect-free probe per tool (plus PowerShell itself and the server's
// client_tools feature), and a "试一下" action per tool that does something real but harmless.
import { existsSync } from 'node:fs';
import type { SelfTestItem, SelfTestReport } from '@shared/api';
import { KNOWN_FOLDERS } from '@shared/tools-spec';
import { TOOL_SPECS, isToolSupported, toolSpec } from '@shared/tools-spec';
import { listStartMenu, TOOL_IMPLS, type ToolContext } from './impls';
import { parsePsJson } from './powershell';

export interface SelfTestDeps {
  ctx: () => ToolContext;
  notificationSupported: () => boolean;
  /** last known server feature list (null = never connected) */
  serverFeatures: () => string[] | null;
  /** remindersPath writable */
  canWrite: () => boolean;
}

type Probe = () => Promise<Omit<SelfTestItem, 'id' | 'ms'>>;

function unavailable(id: string, platform: string): Omit<SelfTestItem, 'id' | 'ms'> {
  const spec = toolSpec(id);
  return { status: 'unavailable', detail: `这台电脑（${platform}）不支持；只在 ${spec?.platforms.join(' / ') ?? 'Windows'} 上可用` };
}

export function selfTestIds(): string[] {
  return ['powershell', 'server_feature', ...TOOL_SPECS.map((t) => t.name)];
}

export class SelfTester {
  private psCache: { at: number; mode: string | null; ok: boolean; version?: string; detail: string } | null = null;

  constructor(private readonly d: SelfTestDeps) {}

  private async psProbe(): Promise<{ ok: boolean; mode: string | null; version?: string; detail: string }> {
    if (this.psCache && Date.now() - this.psCache.at < 60_000) return this.psCache;
    const ctx = this.d.ctx();
    const r = await ctx.powershell('probe', {}, 12000);
    const j = parsePsJson<{ version?: string; languageMode?: string; edition?: string }>(r.stdout);
    const res = j
      ? { ok: true, mode: j.languageMode ?? null, version: j.version, detail: `PowerShell ${j.version ?? '?'}（${j.edition ?? ''}），${j.languageMode ?? '?'}` }
      : { ok: false, mode: null, detail: `PowerShell 无法运行：${(r.error || r.stderr || '没有输出').slice(0, 160)}` };
    this.psCache = { at: Date.now(), ...res };
    return res;
  }

  private probes(): Record<string, Probe> {
    const ctx = this.d.ctx();
    const win = ctx.platform === 'win32';
    return {
      powershell: async () => {
        if (!win) return { status: 'unavailable', detail: '只在 Windows 上需要' };
        const p = await this.psProbe();
        if (!p.ok) return { status: 'fail', detail: p.detail };
        if (p.mode && p.mode !== 'FullLanguage') return { status: 'warn', detail: `${p.detail}：受限语言模式下 Add-Type 不能用，媒体键会失败`, data: { languageMode: p.mode } };
        return { status: 'ok', detail: p.detail, data: { languageMode: p.mode, version: p.version } };
      },
      server_feature: async () => {
        const f = this.d.serverFeatures();
        if (f === null) return { status: 'warn', detail: '还没连过服务器' };
        return f.includes('client_tools')
          ? { status: 'ok', detail: '服务器会把电脑操作交给这台电脑执行' }
          : { status: 'fail', detail: '服务器没有开启电脑操作（client_tools），她只能聊天' };
      },
      desktop_open_url: async () => ({ status: 'ok', detail: '用默认浏览器打开 http / https 网址' }),
      desktop_open_app: async () => {
        if (!win) return unavailable('desktop_open_app', ctx.platform);
        const n = listStartMenu(ctx).length;
        let store = 0;
        if (ctx.startApps) store = (await ctx.startApps().catch(() => [])).length;
        if (n === 0 && store === 0) return { status: 'fail', detail: '开始菜单里一个快捷方式都没扫到' };
        return { status: 'ok', detail: `开始菜单 ${n} 个快捷方式${store ? `，应用列表 ${store} 个` : ''}，另有内置别名（记事本、计算器、设置等）`, data: { shortcuts: n, startApps: store } };
      },
      desktop_open_folder: async () => {
        const missing = KNOWN_FOLDERS.filter((f) => !existsSync(ctx.folderPath(f)));
        if (missing.length === KNOWN_FOLDERS.length) return { status: 'fail', detail: '已知文件夹都不存在' };
        return missing.length
          ? { status: 'warn', detail: `这些文件夹不存在：${missing.join('、')}`, data: { missing } }
          : { status: 'ok', detail: '下载、文档、桌面、图片、音乐、视频都在' };
      },
      desktop_media: async () => {
        if (!win) return unavailable('desktop_media', ctx.platform);
        const p = await this.psProbe();
        if (!p.ok) return { status: 'fail', detail: p.detail };
        if (p.mode !== 'FullLanguage') return { status: 'fail', detail: `PowerShell 处于 ${p.mode}，Add-Type 被禁用，媒体键发不出去` };
        return { status: 'ok', detail: '可以发送媒体键（播放 / 暂停、切歌、音量）' };
      },
      desktop_notify: async () =>
        this.d.notificationSupported() ? { status: 'ok', detail: '系统通知可用' } : { status: 'fail', detail: '系统不支持通知（或被关掉了）' },
      desktop_reminder: async () => {
        if (!this.d.notificationSupported()) return { status: 'warn', detail: '提醒要靠系统通知显示，但通知不可用' };
        return this.d.canWrite() ? { status: 'ok', detail: `程序开着时到点弹通知；现在有 ${ctx.reminders.list().length} 个待提醒` } : { status: 'fail', detail: '提醒列表写不进本机' };
      },
      desktop_clipboard_read: async () => {
        try {
          await ctx.clipboard.readText();
          return { status: 'ok', detail: '可以读取剪贴板文字' };
        } catch (e) {
          return { status: 'fail', detail: `读不了剪贴板：${(e as Error).message}` };
        }
      },
      desktop_clipboard_write: async () => {
        // round trip: read the original, write a probe, read it back, put the original back
        const formats = await ctx.clipboard.formats().catch(() => [] as string[]);
        const nonText = formats.filter((f) => !/^text\//.test(f));
        if (nonText.length) return { status: 'ok', detail: `剪贴板里现在有非文字内容（${nonText.slice(0, 2).join('、')}），为了不覆盖它跳过了写入往返测试`, data: { skipped: true } };
        try {
          const orig = await ctx.clipboard.readText();
          const probe = `alice-selftest-${Date.now()}`;
          await ctx.clipboard.writeText(probe);
          const back = await ctx.clipboard.readText();
          await ctx.clipboard.writeText(orig);
          const restored = (await ctx.clipboard.readText()) === orig;
          if (back !== probe) return { status: 'fail', detail: '写进去的文字读不回来' };
          return restored ? { status: 'ok', detail: '读写往返正常，原内容已恢复' } : { status: 'warn', detail: '读写正常，但原内容没能完全恢复' };
        } catch (e) {
          return { status: 'fail', detail: `剪贴板读写失败：${(e as Error).message}` };
        }
      },
      desktop_system_info: async () => ({ status: 'ok', detail: `系统、时间、内存、${ctx.screens()} 个屏幕${win ? '、电量' : ''}` }),
      desktop_find_files: async () => {
        if (!win) return unavailable('desktop_find_files', ctx.platform);
        const roots = (['desktop', 'documents', 'downloads'] as const).filter((f) => existsSync(ctx.folderPath(f)));
        return roots.length ? { status: 'ok', detail: `会在 ${roots.length} 个文件夹里按文件名找（不读内容）` } : { status: 'fail', detail: '桌面、文档、下载都找不到' };
      },
    };
  }

  async runOne(id: string): Promise<SelfTestItem> {
    const t0 = Date.now();
    const probe = this.probes()[id];
    if (!probe) return { id, status: 'fail', detail: 'unknown check', ms: 0 };
    try {
      const r = await probe();
      return { id, ms: Date.now() - t0, ...r };
    } catch (e) {
      return { id, status: 'fail', detail: (e as Error).message, ms: Date.now() - t0 };
    }
  }

  async runAll(onItem: (i: SelfTestItem) => void): Promise<SelfTestReport> {
    this.psCache = null;
    const items: SelfTestItem[] = [];
    for (const id of selfTestIds()) {
      onItem({ id, status: 'running', detail: '', ms: 0 });
      const it = await this.runOne(id);
      items.push(it);
      onItem(it);
    }
    return { at: new Date().toISOString(), platform: this.d.ctx().platform, items };
  }

  /** "试一下": one real but harmless action. */
  async tryTool(id: string): Promise<SelfTestItem> {
    const ctx = this.d.ctx();
    const t0 = Date.now();
    const spec = toolSpec(id);
    if (spec && !isToolSupported(spec, ctx.platform)) return { id, ms: 0, ...unavailable(id, ctx.platform) };
    const run = async (args: Record<string, unknown>) => TOOL_IMPLS[id](args, ctx);
    const actions: Record<string, () => Promise<Omit<SelfTestItem, 'id' | 'ms'>>> = {
      powershell: async () => this.runOne('powershell'),
      server_feature: async () => this.runOne('server_feature'),
      desktop_open_url: async () => res(await run({ url: 'https://example.com/' }), '已在浏览器打开 example.com'),
      desktop_open_app: async () => res(await run({ name: 'notepad' }), '已打开记事本'),
      desktop_open_folder: async () => res(await run({ folder: 'downloads' }), '已打开「下载」文件夹'),
      desktop_media: async () => {
        const up = await run({ action: 'volume_up', steps: 1 });
        if (up.status !== 'ok') return res(up, '');
        return res(await run({ action: 'volume_down', steps: 1 }), '音量先升一格再降一格（应该听到 / 看到音量变化）');
      },
      desktop_notify: async () => res(await run({ title: 'ALICE', body: '这是一条测试通知。' }), '已发出测试通知'),
      desktop_reminder: async () => res(await run({ action: 'set', text: '这是一条测试提醒', in_minutes: 0.1 }), '6 秒后会弹出测试提醒'),
      desktop_clipboard_read: async () => {
        const r = await run({});
        return r.status === 'ok' ? { status: 'ok', detail: `读到 ${String(r.data.length)} 个字（不显示内容）` } : res(r, '');
      },
      desktop_clipboard_write: async () => this.runOne('desktop_clipboard_write'),
      desktop_system_info: async () => {
        const r = await run({});
        return r.status === 'ok' ? { status: 'ok', detail: `${String(r.data.os)}，${String(r.data.time_zone)}`, data: r.data } : res(r, '');
      },
      desktop_find_files: async () => {
        const r = await run({ query: '.' });
        return r.status === 'ok' ? { status: 'ok', detail: `找到 ${String(r.data.count)} 个文件名里带「.」的文件（只列名字）` } : res(r, '');
      },
    };
    const fn = actions[id];
    if (!fn) return { id, status: 'fail', detail: 'unknown tool', ms: 0 };
    try {
      return { id, ms: Date.now() - t0, ...(await fn()) };
    } catch (e) {
      return { id, status: 'fail', detail: (e as Error).message, ms: Date.now() - t0 };
    }
  }
}

function res(r: { status: string; error: string | null }, okText: string): Omit<SelfTestItem, 'id' | 'ms'> {
  if (r.status === 'ok') return { status: 'ok', detail: okText };
  if (r.status === 'unavailable') return { status: 'unavailable', detail: r.error ?? '' };
  return { status: 'fail', detail: r.error ?? '失败' };
}
