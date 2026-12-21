import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { applyConfigPatch, CONFIG_VERSION, configForDiagnostics, defaultConfig, migrateConfig, newUserId, PET_MAX } from '@shared/config';
import { defaultPolicies } from '@shared/tools-spec';
import { ConfigStore } from '../../src/main/config-store';
import { tempDir } from './helpers';

const uid = () => 'desk-test0000-0000-000000000000';

describe('config schema', () => {
  it('defaults: version, user id, all tool policies', () => {
    const c = defaultConfig(uid(), defaultPolicies());
    expect(c.version).toBe(CONFIG_VERSION);
    expect(c.setupComplete).toBe(false);
    expect(c.mode).toBe('server');
    expect(c.server.url).toBe('http://127.0.0.1:18880');
    expect(c.tools.policies.desktop_open_url).toBe('allow');
    expect(c.tools.policies.desktop_open_app).toBe('ask');
    expect(c.logging.logTranscript).toBe(false);
  });

  it('new user ids are stable-format and random', () => {
    const a = newUserId();
    expect(a).toMatch(/^desk-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{12}$/);
    expect(newUserId()).not.toBe(a);
  });

  it('migrates a v1 (flat prototype) config', () => {
    const m = migrateConfig(
      { version: 1, mode: 'server', serverUrl: 'https://h.example', petBounds: { x: 10, y: 20, width: 300, height: 400 }, toolPolicies: { desktop_media: 'off', bogus: 'allow' }, alwaysOnTop: false },
      uid,
      defaultPolicies(),
    );
    expect(m.from).toBe(1);
    expect(m.config.version).toBe(CONFIG_VERSION);
    expect(m.config.server.url).toBe('https://h.example');
    expect(m.config.setupComplete).toBe(true);
    expect(m.config.pet).toMatchObject({ x: 10, y: 20, width: 300, height: 400, alwaysOnTop: false });
    expect(m.config.tools.policies.desktop_media).toBe('off');
    expect(m.config.tools.policies).not.toHaveProperty('bogus');
    expect(m.notes.join(' ')).toMatch(/v1 -> v2/);
  });

  it('migrates v2 (launchAtLogin / logTranscript moved)', () => {
    const m = migrateConfig({ version: 2, mode: 'api', userId: 'desk-keepme', pet: { launchAtLogin: true }, conversation: { logTranscript: true, replyLanguage: 'zh' } }, uid);
    expect(m.config.general.launchAtLogin).toBe(true);
    expect(m.config.logging.logTranscript).toBe(true);
    expect(m.config.conversation.replyLanguage).toBe('zh');
    expect(m.config.userId).toBe('desk-keepme');
    expect(m.config.mode).toBe('api');
  });

  it('sanitises bad values and keeps a newer file instead of refusing it', () => {
    const m = migrateConfig({ version: 99, mode: 'nonsense', pet: { width: 99999, x: 'a' }, conversation: { replyLanguage: 'fr' }, future: 1 }, uid);
    expect(m.from).toBe(99);
    expect(m.config.mode).toBe('server');
    expect(m.config.pet.width).toBe(PET_MAX.width);
    expect(m.config.pet.x).toBeNull();
    expect(m.config.conversation.replyLanguage).toBe('');
    expect(m.config).not.toHaveProperty('future');
    expect(m.notes.join(' ')).toMatch(/newer version/);
  });

  it('patches deep-merge and re-validate', () => {
    const c = defaultConfig(uid(), defaultPolicies());
    const d = applyConfigPatch(c, { tools: { policies: { desktop_media: 'off' } }, pet: { width: 400 } });
    expect(d.tools.policies.desktop_media).toBe('off');
    expect(d.tools.policies.desktop_open_url).toBe('allow');
    expect(d.pet.width).toBe(400);
    expect(d.pet.height).toBe(c.pet.height);
  });

  it('diagnostics copy strips URL credentials and queries', () => {
    const c = applyConfigPatch(defaultConfig(uid()), { server: { url: 'https://u:p@h.example/x?token=abc' } });
    const d = configForDiagnostics(c) as { server: { url: string } };
    expect(d.server.url).not.toContain('abc');
    expect(d.server.url).not.toContain('u:p');
  });
});

describe('ConfigStore', () => {
  it('keeps the previous language in memory and on disk after a failed write', () => {
    const path = join(tempDir(), 'config.json');
    const store = new ConfigStore({ path, defaultPolicies: defaultPolicies() });
    const before = store.getRaw();
    let notifications = 0;
    store.onChange(() => notifications++);
    mkdirSync(path + '.tmp');
    expect(() => store.update({ general: { language: 'ja' } })).toThrow();
    expect(store.get().general.language).toBeNull();
    expect(store.getRaw()).toEqual(before);
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual(before);
    expect(notifications).toBe(0);
  });

  it('edits only the language when onboarding with a partial configuration', () => {
    const path = join(tempDir(), 'config.json');
    writeFileSync(path, JSON.stringify({ general: { theme: 'dark', future: true }, audio: { inputFrameMs: 20 } }));
    const store = new ConfigStore({ path, defaultPolicies: defaultPolicies() });
    const before = store.getRaw();
    store.update({ general: { language: 'en' } });
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual({ ...before, general: { theme: 'dark', future: true, language: 'en' } });
  });

  it('writes, reloads, and migrates on load', () => {
    const dir = tempDir();
    const path = join(dir, 'config.json');
    writeFileSync(path, JSON.stringify({ version: 1, serverUrl: 'https://a.example' }));
    const s = new ConfigStore({ path, defaultPolicies: defaultPolicies() });
    expect(s.loadedFrom).toBe(1);
    expect(s.get().server.url).toBe('https://a.example');
    expect(JSON.parse(readFileSync(path, 'utf8')).version).toBe(CONFIG_VERSION);
    let seen = 0;
    s.onChange(() => seen++);
    s.update({ mode: 'server', conversation: { translate: false } });
    expect(seen).toBe(1);
    const again = new ConfigStore({ path, defaultPolicies: defaultPolicies() });
    expect(again.get().conversation.translate).toBe(false);
    expect(again.get().userId).toBe(s.get().userId);
  });

  it('a corrupt file is moved aside and defaults are used', () => {
    const dir = tempDir();
    const path = join(dir, 'config.json');
    writeFileSync(path, '{ not json');
    const notes: string[] = [];
    const s = new ConfigStore({ path, defaultPolicies: defaultPolicies(), onNote: (n) => notes.push(n) });
    expect(s.get().setupComplete).toBe(false);
    expect(readdirSync(dir).some((f) => f.startsWith('config.json.corrupt-'))).toBe(true);
    expect(existsSync(path)).toBe(true);
    expect(notes[0]).toMatch(/unreadable/);
  });
});
