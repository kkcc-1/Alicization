import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import type { ClientToolCall } from '@shared/client-tools';
import type { ToolPolicy } from '@shared/config';
import { TOOL_SPECS, checkArguments, toolSpec } from '@shared/tools-spec';
import { JsonlWriter } from '../../src/main/jsonl';
import { ConfirmBroker, ToolExecutor } from '../../src/main/tools/executor';
import { TOOL_IMPLS, describeCall, type ToolContext } from '../../src/main/tools/impls';
import { BUILTIN_APPS, normalizeAppName, resolveApp, type AppEntry } from '../../src/main/tools/apps';
import { ReminderService, parseAt } from '../../src/main/tools/reminders';
import { tempDir } from './helpers';

function ctx(platform: NodeJS.Platform, over: Partial<ToolContext> = {}): ToolContext {
  let clip = 'original';
  return {
    platform,
    env: {},
    openExternal: vi.fn(async () => undefined),
    openPath: vi.fn(async () => ''),
    spawnDetached: vi.fn(),
    clipboard: { readText: async () => clip, writeText: async (t) => void (clip = t), formats: async () => ['text/plain'] },
    notify: () => true,
    folderPath: (f) => `/home/u/${f}`,
    powershell: vi.fn(async () => ({ ok: true, stdout: '{"ok":true}', stderr: '', code: 0, ms: 5 })),
    reminders: new ReminderService({ path: join(tempDir(), 'r.json'), fire: () => undefined }),
    screens: () => 2,
    appVersion: '0.1.0',
    ...over,
  };
}

function call(name: string, args: Record<string, unknown> = {}, id = `ct_${Math.random().toString(36).slice(2)}`): ClientToolCall {
  return { call_id: id, name, arguments: args, turn_id: 't', response_id: 'r', timeout_ms: 20000, instance_id: null };
}

function exec(platform: NodeJS.Platform, policies: Record<string, ToolPolicy> = {}, confirm = new ConfirmBroker(), c = ctx(platform)) {
  const dir = tempDir();
  const set: Record<string, ToolPolicy> = { ...policies };
  const ex = new ToolExecutor({
    platform,
    impls: TOOL_IMPLS,
    ctx: () => c,
    getPolicy: (n) => set[n] ?? toolSpec(n)!.defaultPolicy,
    setPolicy: (n, p) => (set[n] = p),
    confirm,
    log: new JsonlWriter(join(dir, 'tools.jsonl')),
  });
  return { ex, set, confirm, logPath: join(dir, 'tools.jsonl'), c };
}

describe('tool specs', () => {
  it('every spec is a valid client tool declaration', () => {
    for (const s of TOOL_SPECS) {
      expect(s.name).toMatch(/^desktop_[a-z0-9_]{1,48}$/);
      expect(s.description.length).toBeLessThanOrEqual(600);
      expect(JSON.stringify(s.parameters).length).toBeLessThanOrEqual(4096);
      expect(s.timeoutS).toBeGreaterThanOrEqual(1);
      expect(s.timeoutS).toBeLessThanOrEqual(60);
      expect(TOOL_IMPLS[s.name]).toBeTypeOf('function');
      expect(describeCall(s.name, {}).summary.length).toBeGreaterThan(0);
    }
  });

  it('argument checks: required, types, enums, ranges, extra keys', () => {
    const media = toolSpec('desktop_media')!;
    expect(checkArguments(media, { action: 'next' })).toBeNull();
    expect(checkArguments(media, {})).toMatch(/missing/);
    expect(checkArguments(media, { action: 'shutdown' })).toMatch(/one of/);
    expect(checkArguments(media, { action: 'volume_up', steps: 99 })).toMatch(/≤/);
    expect(checkArguments(media, { action: 'next', cmd: 'x' })).toMatch(/unknown argument/);
    expect(checkArguments(media, null)).toMatch(/object/);
  });
});

describe('policies', () => {
  it('allow runs without asking', async () => {
    const { ex, logPath } = exec('linux');
    const out = await ex.run(call('desktop_system_info'));
    expect(out.status).toBe('ok');
    const line = JSON.parse(readFileSync(logPath, 'utf8').trim());
    expect(line).toMatchObject({ tool: 'desktop_system_info', policy: 'allow', decision: 'auto', status: 'ok' });
    expect(typeof line.ms).toBe('number');
  });

  it('off answers denied without asking or running', async () => {
    const confirm = new ConfirmBroker();
    const ask = vi.spyOn(confirm, 'ask');
    const c = ctx('linux');
    const { ex } = exec('linux', { desktop_clipboard_write: 'off' }, confirm, c);
    const out = await ex.run(call('desktop_clipboard_write', { text: 'x' }));
    expect(out.status).toBe('denied');
    expect(out.error).toMatch(/the user declined/);
    expect(ask).not.toHaveBeenCalled();
    expect(await c.clipboard.readText()).toBe('original');
  });

  it('ask -> allow runs; ask -> deny says "the user declined"; ask -> always switches the policy to allow', async () => {
    const confirm = new ConfirmBroker();
    const { ex, set, c } = exec('linux', {}, confirm);
    confirm.onChange((reqs) => reqs.forEach((r) => confirm.respond(r.id, r.id.endsWith('a') ? 'allow' : r.id.endsWith('d') ? 'deny' : 'always')));
    expect((await ex.run(call('desktop_clipboard_write', { text: 'one' }, 'c1a'))).status).toBe('ok');
    expect(await c.clipboard.readText()).toBe('one');
    const denied = await ex.run(call('desktop_clipboard_write', { text: 'two' }, 'c2d'));
    expect(denied).toMatchObject({ status: 'denied', error: 'the user declined' });
    expect(await c.clipboard.readText()).toBe('one');
    expect((await ex.run(call('desktop_clipboard_read', {}, 'c3w'))).status).toBe('ok');
    expect(set.desktop_clipboard_read).toBe('allow');
  });

  it('ask with no answer times out (status timeout) after the confirmation timeout', async () => {
    vi.useFakeTimers();
    try {
      const confirm = new ConfirmBroker();
      const { ex, logPath } = exec('linux', {}, confirm);
      const p = ex.run(call('desktop_clipboard_read', {}, 'slow'));
      await vi.advanceTimersByTimeAsync(14_900);
      expect(confirm.list()).toHaveLength(1);
      await vi.advanceTimersByTimeAsync(200);
      const out = await p;
      expect(out.status).toBe('timeout');
      expect(confirm.list()).toHaveLength(0);
      expect(JSON.parse(readFileSync(logPath, 'utf8').trim()).decision).toBe('timeout');
    } finally {
      vi.useRealTimers();
    }
  });

  it('answers for unknown / already settled cards are ignored', () => {
    const confirm = new ConfirmBroker();
    expect(confirm.respond('nope', 'allow')).toBe(false);
  });

  it('server cancel while asking (§4b): card closed, tool never runs, outcome marked withdrawn, cancel logged', async () => {
    const confirm = new ConfirmBroker();
    const write = vi.fn();
    const c = ctx('linux', {});
    c.clipboard.writeText = async (t) => write(t);
    const { ex, logPath } = exec('linux', {}, confirm, c);
    const p = ex.run(call('desktop_clipboard_write', { text: 'never' }, 'cx'));
    await Promise.resolve();
    expect(confirm.list().map((r) => r.id)).toEqual(['cx']);
    const r = ex.cancel('cx', 'reply_cancelled');
    expect(r).toEqual({ wasWaiting: true, state: 'waiting_confirmation' });
    const out = await p;
    expect(out).toMatchObject({ status: 'unavailable', withdrawn: true });
    expect(write).not.toHaveBeenCalled();
    expect(confirm.list()).toHaveLength(0);
    const lines = readFileSync(logPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    expect(lines[0]).toMatchObject({ event: 'cancel', call_id: 'cx', reason: 'reply_cancelled', state: 'waiting_confirmation' });
    expect(lines[1]).toMatchObject({ call_id: 'cx', decision: 'cancelled', withdrawn: 'reply_cancelled' });
  });

  it('server cancel after the result is only logged', async () => {
    const { ex, logPath } = exec('linux');
    await ex.run(call('desktop_system_info', {}, 'done1'));
    expect(ex.cancel('done1', 'timeout')).toEqual({ wasWaiting: false, state: 'not_pending' });
    const lines = readFileSync(logPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    expect(lines.at(-1)).toMatchObject({ event: 'cancel', state: 'not_pending' });
  });

  it('bad arguments are an error, before any card', async () => {
    const confirm = new ConfirmBroker();
    const ask = vi.spyOn(confirm, 'ask');
    const { ex } = exec('win32', {}, confirm);
    const out = await ex.run(call('desktop_open_app', { name: 3 }));
    expect(out.status).toBe('error');
    expect(ask).not.toHaveBeenCalled();
  });

  it('unknown tools are unavailable', async () => {
    const { ex } = exec('win32');
    expect((await ex.run(call('desktop_format_disk'))).status).toBe('unavailable');
  });
});

describe('platform support', () => {
  for (const platform of ['linux', 'darwin'] as NodeJS.Platform[]) {
    it(`${platform}: Windows-only tools answer unavailable without asking`, async () => {
      const confirm = new ConfirmBroker();
      const ask = vi.spyOn(confirm, 'ask');
      const c = ctx(platform);
      const { ex } = exec(platform, { desktop_open_app: 'allow', desktop_media: 'allow', desktop_find_files: 'allow' }, confirm, c);
      for (const [n, a] of [['desktop_open_app', { name: 'notepad' }], ['desktop_media', { action: 'next' }], ['desktop_find_files', { query: 'a' }]] as const) {
        const out = await ex.run(call(n, a));
        expect(out.status, n).toBe('unavailable');
        expect(out.error).toMatch(/not available on this computer/);
      }
      expect(ask).not.toHaveBeenCalled();
      expect(c.powershell).not.toHaveBeenCalled();
    });

    it(`${platform}: cross-platform tools work`, async () => {
      const c = ctx(platform);
      const { ex } = exec(platform, { desktop_clipboard_write: 'allow', desktop_clipboard_read: 'allow' }, new ConfirmBroker(), c);
      expect((await ex.run(call('desktop_open_url', { url: 'https://example.com' }))).status).toBe('ok');
      expect(c.openExternal).toHaveBeenCalledWith('https://example.com/');
      expect((await ex.run(call('desktop_open_folder', { folder: 'downloads' }))).status).toBe('ok');
      expect((await ex.run(call('desktop_notify', { body: 'hi' }))).status).toBe('ok');
      expect((await ex.run(call('desktop_clipboard_write', { text: 'abc' }))).status).toBe('ok');
      expect((await ex.run(call('desktop_clipboard_read'))).data.text).toBe('abc');
      expect((await ex.run(call('desktop_reminder', { action: 'set', text: 'tea', in_minutes: 5 }))).status).toBe('ok');
      expect((await ex.run(call('desktop_system_info'))).data.screens).toBe(2);
    });
  }
});

describe('tool behaviour', () => {
  it('open_url only accepts http(s) without credentials', async () => {
    const c = ctx('win32');
    for (const u of ['file:///C:/Windows/System32/cmd.exe', 'javascript:alert(1)', 'ms-settings:', 'https://u:p@x.example', 'not a url']) {
      expect((await TOOL_IMPLS.desktop_open_url({ url: u }, c)).status, u).toBe('error');
    }
    expect(c.openExternal).not.toHaveBeenCalled();
  });

  it('open_folder only opens known folders', async () => {
    const c = ctx('win32');
    expect((await TOOL_IMPLS.desktop_open_folder({ folder: 'C:\\Windows' }, c)).status).toBe('error');
    expect((await TOOL_IMPLS.desktop_open_folder({ folder: 'desktop' }, c)).status).toBe('ok');
    expect(c.openPath).toHaveBeenCalledWith('/home/u/desktop');
  });

  it('media passes only a whitelisted virtual-key code to the PowerShell template', async () => {
    const c = ctx('win32');
    await TOOL_IMPLS.desktop_media({ action: 'volume_up', steps: 3 }, c);
    expect(c.powershell).toHaveBeenCalledWith('media', { VK: 0xaf, REPEAT: 3 }, 10000);
    const out = await TOOL_IMPLS.desktop_media({ action: 'rm -rf' }, c);
    expect(out.status).toBe('error');
  });

  it('media reports Constrained Language Mode', async () => {
    const c = ctx('win32', { powershell: vi.fn(async () => ({ ok: false, stdout: '', stderr: 'Cannot add type. Definition of new types is not supported in this language mode.', code: 1, ms: 3 })) });
    const out = await TOOL_IMPLS.desktop_media({ action: 'next' }, c);
    expect(out).toMatchObject({ status: 'error' });
    expect(out.error).toMatch(/Constrained Language Mode/);
  });

  it('clipboard read is cut to 2000 characters', async () => {
    const c = ctx('win32', { clipboard: { readText: async () => 'あ'.repeat(5000), writeText: async () => undefined, formats: async () => [] } });
    const out = await TOOL_IMPLS.desktop_clipboard_read({}, c);
    expect((out.data.text as string).length).toBe(2000);
    expect(out.data.truncated).toBe(true);
  });

  it('result data never uses the keys the server renames (status / error)', async () => {
    const c = ctx('win32');
    for (const [n, a] of [['desktop_system_info', {}], ['desktop_reminder', { action: 'list' }], ['desktop_open_folder', { folder: 'music' }]] as const) {
      const out = await TOOL_IMPLS[n](a, c);
      expect(Object.keys(out.data)).not.toContain('status');
      expect(Object.keys(out.data)).not.toContain('error');
    }
  });
});

describe('app resolution (desktop_open_app)', () => {
  const entries: AppEntry[] = [
    { name: 'WeChat', kind: 'lnk', target: 'C:\\SM\\WeChat.lnk', source: 'start-menu-user' },
    { name: '微信', kind: 'lnk', target: 'C:\\SM\\微信.lnk', source: 'start-menu-user' },
    { name: 'Visual Studio Code', kind: 'lnk', target: 'C:\\SM\\Code.lnk', source: 'start-menu-common' },
    { name: 'Visual Studio 2022', kind: 'lnk', target: 'C:\\SM\\VS.lnk', source: 'start-menu-common' },
    { name: 'Spotify', kind: 'appx', target: 'SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify', source: 'start-apps' },
    { name: 'Spotify', kind: 'lnk', target: 'C:\\SM\\Spotify.lnk', source: 'start-menu-user' },
  ];
  it('aliases for system tools in several languages', () => {
    for (const q of ['メモ帳', '记事本', 'Notepad', 'notepad.exe']) {
      const r = resolveApp(q, entries, BUILTIN_APPS, 'C:\\Windows');
      expect(r.kind).toBe('match');
      if (r.kind === 'match') expect(r.entry.target).toBe(join('C:\\Windows', 'System32\\notepad.exe'));
    }
    const s = resolveApp('設定', entries, BUILTIN_APPS, 'C:\\Windows');
    expect(s.kind === 'match' && s.entry.target).toBe('ms-settings:');
  });
  it('exact, unique partial, candidates, not found', () => {
    expect(resolveApp('微信', entries, BUILTIN_APPS, 'C:\\Windows')).toMatchObject({ kind: 'match', entry: { name: '微信' } });
    expect(resolveApp('wechat', entries, BUILTIN_APPS, 'C:\\Windows')).toMatchObject({ kind: 'match', entry: { name: 'WeChat' } });
    expect(resolveApp('code', entries, BUILTIN_APPS, 'C:\\Windows')).toMatchObject({ kind: 'match', entry: { name: 'Visual Studio Code' } });
    const c = resolveApp('visual studio', entries, BUILTIN_APPS, 'C:\\Windows');
    expect(c).toEqual({ kind: 'candidates', names: ['Visual Studio 2022', 'Visual Studio Code'] });
    expect(resolveApp('photoshop', entries, BUILTIN_APPS, 'C:\\Windows')).toEqual({ kind: 'not_found' });
  });
  it('a shortcut wins over a Store app id with the same name', () => {
    expect(resolveApp('spotify', entries, BUILTIN_APPS, 'C:\\Windows')).toMatchObject({ kind: 'match', entry: { kind: 'lnk' } });
  });
  it('normalisation', () => {
    expect(normalizeAppName('Ｗｅｃｈａｔ.lnk')).toBe('wechat');
    expect(normalizeAppName(' Visual  Studio-Code ')).toBe('visualstudiocode');
  });
});

describe('reminders', () => {
  it('parseAt: HH:MM today or tomorrow, ISO', () => {
    const now = new Date(2026, 10, 13, 10, 0, 0).getTime();
    expect(new Date(parseAt('10:30', now)!).getDate()).toBe(13);
    expect(new Date(parseAt('09:00', now)!).getDate()).toBe(14);
    expect(parseAt('25:00', now)).toBeNull();
    expect(parseAt('2026-11-13T12:00:00Z', now)).toBe(Date.parse('2026-11-13T12:00:00Z'));
  });

  it('set / list / cancel, fire at the time, restore after restart, missed ones fire once', () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date(2026, 10, 13, 10, 0, 0));
      const path = join(tempDir(), 'reminders.json');
      const fired: [string, boolean][] = [];
      const s = new ReminderService({ path, fire: (r, missed) => fired.push([r.text, missed]) });
      const a = s.set('tea', { inMinutes: 1 });
      const b = s.set('call mom', { at: '11:00' });
      expect(a.ok && b.ok).toBe(true);
      expect(s.set('', { inMinutes: 1 }).ok).toBe(false);
      expect(s.set('x', { inMinutes: 60 * 24 * 8 }).ok).toBe(false);
      expect(s.list().map((r) => r.text)).toEqual(['tea', 'call mom']);
      vi.advanceTimersByTime(61_000);
      expect(fired).toEqual([['tea', false]]);
      s.dispose();
      // "restart" 2 hours later: call mom is overdue -> missed
      vi.setSystemTime(new Date(2026, 10, 13, 12, 0, 0));
      const s2 = new ReminderService({ path, fire: (r, missed) => fired.push([r.text, missed]) });
      expect(s2.restore()).toEqual({ restored: 0, missed: 1 });
      expect(fired.at(-1)).toEqual(['call mom', true]);
      const c = s2.set('later', { inMinutes: 30 });
      expect(c.ok && s2.cancel(c.reminder.id)).toBe(true);
      expect(s2.list()).toHaveLength(0);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('start menu scan', () => {
  it('drops uninstallers and unreadable shortcuts when targets can be resolved', async () => {
    const { mkdirSync, writeFileSync } = await import('node:fs');
    const root = tempDir();
    const progs = join(root, 'Microsoft', 'Windows', 'Start Menu', 'Programs');
    mkdirSync(join(progs, 'Tools'), { recursive: true });
    for (const n of ['WeChat.lnk', 'Tools/Uninstall Foo.lnk', 'Tools/Foo.lnk', 'Broken.lnk', 'readme.txt']) writeFileSync(join(progs, n), '');
    const { listStartMenu } = await import('../../src/main/tools/impls');
    const c = ctx('win32', {
      env: { ProgramData: root },
      readShortcutTarget: (p: string) => (p.endsWith('Broken.lnk') ? null : p.endsWith('Foo.lnk') ? 'C:\\Foo\\unins000.exe' : 'C:\\App\\app.exe'),
    });
    expect(listStartMenu(c).map((e) => e.name).sort()).toEqual(['WeChat']);
    expect(listStartMenu({ ...c, readShortcutTarget: undefined }).map((e) => e.name).sort()).toEqual(['Broken', 'Foo', 'WeChat']);
  });
});

describe('declared tool set', () => {
  it('declares every tool not turned off, including ones this OS cannot run (they answer unavailable)', async () => {
    const { toolsToDeclare, defaultPolicies: dp } = await import('@shared/tools-spec');
    expect(toolsToDeclare(dp()).map((t) => t.name)).toEqual(TOOL_SPECS.map((t) => t.name));
    const some = toolsToDeclare({ ...dp(), desktop_media: 'off', desktop_clipboard_read: 'off' }).map((t) => t.name);
    expect(some).not.toContain('desktop_media');
    expect(some).not.toContain('desktop_clipboard_read');
    expect(some).toContain('desktop_open_app');
    expect(toolsToDeclare({}).length).toBe(TOOL_SPECS.length);
  });

  it('tools.jsonl records the configured policy even when the tool cannot run here', async () => {
    const { ex, logPath } = exec('linux', { desktop_open_app: 'ask' });
    const out = await ex.run(call('desktop_open_app', { name: 'メモ帳' }));
    expect(out.status).toBe('unavailable');
    const line = JSON.parse(readFileSync(logPath, 'utf8').trim());
    expect(line).toMatchObject({ tool: 'desktop_open_app', policy: 'ask', decision: 'n/a', status: 'unavailable' });
  });
});
