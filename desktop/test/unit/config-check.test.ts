// config.json written by hand / by an AI agent: partial files, invalid values and unknown fields are reported with
// their paths (never silently changed), JSON syntax errors are located without quoting the file, encodings.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CONFIG_VERSION, migrateConfig, PET_MAX } from '@shared/config';
import { checkConfigFile, planSecretImport, suggest } from '@shared/config-check';
import { defaultPolicies } from '@shared/tools-spec';
import { ConfigStore, decodeConfigBytes, describeJsonError, jsonErrorOffset } from '../../src/main/config-store';
import { tempDir } from './helpers';

const uid = () => 'desk-test0000-0000-000000000000';
const eff = (raw: unknown) => migrateConfig(raw, uid, defaultPolicies()).config;
const byPath = (issues: { path: string; code: string; message: string }[]) => Object.fromEntries(issues.map((i) => [i.path, i]));

describe('partial config (no version field)', () => {
  it('is read as the current format, missing fields take defaults', () => {
    const raw = { mode: 'server', setupComplete: true, server: { url: 'https://h.example' }, conversation: { replyLanguage: 'zh' } };
    const m = migrateConfig(raw, uid, defaultPolicies());
    expect(m.from).toBe(CONFIG_VERSION);
    expect(m.notes).toEqual([]);
    expect(m.config).toMatchObject({ mode: 'server', setupComplete: true, server: { url: 'https://h.example', hasPassword: false }, conversation: { replyLanguage: 'zh', inputLanguage: '', translate: true } });
    expect(m.config.tools.policies.desktop_open_url).toBe('allow');
    expect(m.config.pet.width).toBe(320);
    expect(checkConfigFile(raw, m.config)).toEqual({ errors: [], warnings: [] });
  });

  it('a flat 0.0.x file without a version is still migrated as v1', () => {
    const m = migrateConfig({ serverUrl: 'https://old.example', toolPolicies: { desktop_media: 'off' } }, uid, defaultPolicies());
    expect(m.from).toBe(1);
    expect(m.config.server.url).toBe('https://old.example');
    expect(m.config.tools.policies.desktop_media).toBe('off');
  });
});

describe('checkConfigFile: everything changed or ignored is reported with its path', () => {
  it('invalid values, wrong types, ranges, unknown fields', () => {
    const raw = {
      mode: 'server',
      conversation: { replyLanguage: 'cn', replylanguag: 'zh', translate: 'yes' },
      pet: { width: 9999, height: 300.5 },
      tools: { policies: { desktop_media: 'always', desktop_bogus: 'allow' } },
      shortcuts: { togglePet: 7 },
      userId: 'x',
      general: { theme: 'pink' },
      extra: 1,
    };
    const r = checkConfigFile(raw, eff(raw));
    expect(r.errors).toEqual([]);
    const w = byPath(r.warnings);
    expect(w['conversation.replyLanguage'].code).toBe('enum');
    expect(w['conversation.replyLanguage'].message).toContain('"cn" 不是允许的值');
    expect(w['conversation.replyLanguage'].message).toContain('"ja" / "zh" / "en"');
    expect(w['conversation.replyLanguage'].message).toContain('生效的值是 ""');
    expect(w['conversation.replylanguag']).toMatchObject({ code: 'unknown_field' });
    expect(w['conversation.replylanguag'].message).toContain('是不是 "replyLanguage"');
    expect(w['conversation.translate'].message).toMatch(/要布尔值.*字符串.*生效的值是 true/);
    expect(w['pet.width'].message).toContain(`超出范围 220–${PET_MAX.width}；生效的值是 ${PET_MAX.width}`);
    expect(w['pet.height'].code).toBe('type');
    expect(w['tools.policies.desktop_media'].code).toBe('enum');
    expect(w['tools.policies.desktop_bogus'].code).toBe('unknown_field');
    expect(w['shortcuts.togglePet'].message).toContain('生效的值是 "Alt+Shift+X"');
    expect(w.userId.code).toBe('pattern');
    expect(w['general.theme'].code).toBe('enum');
    expect(w.extra.code).toBe('unknown_field');
  });

  it('a secret outside `secrets` is an error and its value is never echoed', () => {
    const raw = { password: 'hunter2-secret', server: { url: 'https://h.example', password: 'hunter2-secret' }, api: { llm: { apiKey: 'sk-zzzzzzzzzzzzzzzz' } } };
    const r = checkConfigFile(raw, eff(raw));
    expect(r.errors.map((e) => `${e.path}:${e.code}`).sort()).toEqual(['api.llm.apiKey:misplaced_secret', 'password:misplaced_secret', 'server.password:misplaced_secret']);
    const text = JSON.stringify(r);
    expect(text).not.toContain('hunter2');
    expect(text).not.toContain('sk-zzz');
  });

  it('a value the schema accepts but the sanitiser changes is still reported (catch-all)', () => {
    const raw = { server: { last: { checkedAt: 'x' } } };
    const r = checkConfigFile(raw, eff(raw));
    expect(r.warnings.map((w) => `${w.path}:${w.code}`)).toEqual(['server.last:changed']);
  });

  it('the secrets block is not part of this check; old formats are not nagged about', () => {
    expect(checkConfigFile({ secrets: { bogus: 1 } }, eff({}))).toEqual({ errors: [], warnings: [] });
    const v2 = { version: 2, pet: { launchAtLogin: true } };
    expect(checkConfigFile(v2, eff(v2))).toEqual({ errors: [], warnings: [] });
    expect(checkConfigFile([], eff({})).errors[0].code).toBe('not_object');
  });

  it('a newer version is a warning', () => {
    const raw = { version: 9 };
    expect(checkConfigFile(raw, eff(raw)).warnings.map((w) => w.code)).toEqual(['newer_version']);
  });

  it('suggestions', () => {
    expect(suggest('replylanguage', ['replyLanguage', 'inputLanguage'])).toBe('replyLanguage');
    expect(suggest('persona', ['personaId', 'brain'])).toBe('personaId');
    expect(suggest('volume', ['personaId', 'brain'])).toBe(null);
    expect(suggest('personald', ['personaId', 'brain'])).toBe('personaId');
  });
});

describe('planSecretImport', () => {
  it('valid keys are stored and stripped; mistakes stay in the file with an error', () => {
    const p = planSecretImport({
      'server.password': 'pw-1234',
      'api.llm.key': null,
      'server.pasword': 'typo-value',
      'server.cookie': 'c',
      server: { password: 'nested' },
      'models.hfToken': '<向用户要>',
      'api.asr.key': 12,
      'api.tts.key': '  ',
    });
    expect(p.set).toEqual([{ key: 'server.password', value: 'pw-1234' }]);
    expect(p.clear).toEqual(['api.llm.key']);
    expect(p.strip).toEqual(['server.password', 'api.llm.key']);
    expect(p.dropBlock).toBe(false);
    const e = byPath(p.errors);
    expect(e['secrets["server.pasword"]'].message).toContain('是不是 "server.password"');
    expect(e['secrets["server.cookie"]'].message).toContain('内部');
    expect(e['secrets.server'].message).toContain('"server.password"');
    expect(e['secrets["models.hfToken"]'].code).toBe('placeholder');
    expect(e['secrets["api.asr.key"]'].code).toBe('type');
    expect(e['secrets["api.tts.key"]'].code).toBe('empty');
    expect(JSON.stringify(p.errors)).not.toMatch(/pw-1234|typo-value|nested/);
  });

  it('all valid -> the whole block goes; null / not-an-object', () => {
    expect(planSecretImport({ 'server.password': 'abcd' }).dropBlock).toBe(true);
    expect(planSecretImport({}).dropBlock).toBe(true);
    expect(planSecretImport(null)).toMatchObject({ dropBlock: true, warnings: [{ code: 'empty' }] });
    expect(planSecretImport('pw')).toMatchObject({ dropBlock: false, errors: [{ path: 'secrets', code: 'type' }] });
    expect(planSecretImport(undefined)).toMatchObject({ set: [], errors: [], dropBlock: false });
  });
});

describe('reading the file', () => {
  it('locates JSON syntax errors without quoting the file', () => {
    const cases: [string, string][] = [
      ['{"a": 1,}', '最后一项后面不能有逗号'],
      ['{"a": 1 // c\n}', '注释'],
      ["{'a': 1}", '单引号'],
      ['{"a": 1 "b": 2}', '少了逗号'],
      ['{"a": "C:\\Users"}', '反斜杠'],
      ['{"a": ', '提前结束'],
      ['{a: 1}', '双引号'],
    ];
    for (const [text, hint] of cases) {
      const off = jsonErrorOffset(text);
      expect(off, text).not.toBeNull();
      expect(describeJsonError(text, off!).hint, text).toContain(hint);
    }
    const multi = '{\n  "mode": "server",\n  "server": { "url": "x" }\n  "conversation": {}\n}';
    const d = describeJsonError(multi, jsonErrorOffset(multi)!);
    expect([d.line, d.column]).toEqual([4, 3]);
  });

  it('agrees with JSON.parse on what is valid', () => {
    const samples = ['{}', '[]', '{"a":[1,2,{"b":null}],"c":"\\u00e9\\n","d":-1.5e3,"e":true,"f":false}', '"x"', '0', ' {"a" : 1 } ', '{"a":01}', '[1,]', '{"a":"\t"}', '-', '1.', '{"a":1}}', '', '\uFEFF{}'];
    for (const s of samples) {
      let ok = true;
      try {
        JSON.parse(s);
      } catch {
        ok = false;
      }
      expect(jsonErrorOffset(s) === null, JSON.stringify(s)).toBe(ok);
    }
  });

  it('UTF-8 with BOM, UTF-16 LE / BE (PowerShell 5 writes these)', () => {
    const json = '{"conversation":{"replyLanguage":"zh"},"x":"中文"}';
    const bom = Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from(json, 'utf8')]);
    expect(decodeConfigBytes(bom)).toEqual({ text: json, encoding: 'utf8-bom' });
    const le = Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(json, 'utf16le')]);
    expect(decodeConfigBytes(le)).toEqual({ text: json, encoding: 'utf16le' });
    const be = Buffer.from(json, 'utf16le');
    be.swap16();
    expect(decodeConfigBytes(Buffer.concat([Buffer.from([0xfe, 0xff]), be]))).toEqual({ text: json, encoding: 'utf16be' });
    expect(decodeConfigBytes(Buffer.from(json, 'utf16le')).encoding).toBe('utf16le');
    expect(decodeConfigBytes(Buffer.from(json, 'utf8'))).toEqual({ text: json, encoding: 'utf8' });
  });
});

describe('ConfigStore with a hand-written file', () => {
  it('keeps the file as written (invalid fields too), adds only a userId, and the userId is stable', () => {
    const dir = tempDir();
    const path = join(dir, 'config.json');
    const raw = { mode: 'server', setupComplete: true, server: { url: 'https://h.example' }, conversation: { replyLanguage: 'cn' } };
    writeFileSync(path, `\uFEFF${JSON.stringify(raw)}`);
    const s = new ConfigStore({ path, defaultPolicies: defaultPolicies() });
    expect(s.info).toMatchObject({ exists: true, encoding: 'utf8-bom', parseError: null, userIdAdded: true, from: CONFIG_VERSION });
    expect(s.get().conversation.replyLanguage).toBe('');
    const onDisk = JSON.parse(readFileSync(path, 'utf8'));
    expect(onDisk).toEqual({ ...raw, userId: s.get().userId });
    const again = new ConfigStore({ path, defaultPolicies: defaultPolicies() });
    expect(again.get().userId).toBe(s.get().userId);
    expect(again.info.userIdAdded).toBe(false);
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual(onDisk);
  });

  it('editRaw changes one field and leaves the rest as written', () => {
    const dir = tempDir();
    const path = join(dir, 'config.json');
    writeFileSync(path, JSON.stringify({ userId: 'desk-keep', pet: { width: 99999 }, unknown: 1 }));
    const s = new ConfigStore({ path, defaultPolicies: defaultPolicies() });
    s.editRaw((r) => {
      r.server = { hasPassword: true };
    });
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual({ userId: 'desk-keep', pet: { width: 99999 }, unknown: 1, server: { hasPassword: true } });
    expect(s.get().server.hasPassword).toBe(true);
    expect(s.get().pet.width).toBe(PET_MAX.width);
  });

  it('--check-config leaves a broken file in place, writes nothing, and never quotes it', () => {
    const dir = tempDir();
    const path = join(dir, 'config.json');
    const text = '{"secrets": {"server.password": "pw-do-not-echo"} "mode": "server"}';
    writeFileSync(path, text);
    const notes: string[] = [];
    const s = new ConfigStore({ path, defaultPolicies: defaultPolicies(), checkOnly: true, onNote: (n) => notes.push(n) });
    expect(s.info.parseError).toMatchObject({ line: 1, hint: '两项之间少了逗号' });
    expect(readFileSync(path, 'utf8')).toBe(text);
    expect(readdirSync(dir)).toEqual(['config.json']);
    expect(notes.join(' ')).not.toContain('pw-do-not-echo');
    expect(s.get().setupComplete).toBe(false);
  });

  it('--check-config with no file creates none', () => {
    const dir = tempDir();
    const s = new ConfigStore({ path: join(dir, 'config.json'), defaultPolicies: defaultPolicies(), checkOnly: true });
    expect(s.info.exists).toBe(false);
    expect(existsSync(join(dir, 'config.json'))).toBe(false);
  });

  it('read-only (another instance runs) never writes', () => {
    const dir = tempDir();
    const path = join(dir, 'config.json');
    writeFileSync(path, JSON.stringify({ version: 1, serverUrl: 'https://a.example' }));
    const s = new ConfigStore({ path, defaultPolicies: defaultPolicies(), readOnly: true });
    s.editRaw((r) => (r.x = 1));
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual({ version: 1, serverUrl: 'https://a.example' });
  });
});

describe('cross-module settings', () => {
  it('verifies the model role, with parked local selections ignored in server mode', () => {
    const raw = { mode: 'local', models: { selected: { asr: 'asr-qwen3-0.6b', llm: 'asr-qwen3-0.6b' } } };
    const r = checkConfigFile(raw, eff(raw));
    expect(r.errors.map(i => [i.path, i.code])).toEqual([['models.selected.llm', 'model_component']]);
    const server = { ...raw, mode: 'server' };
    expect(checkConfigFile(server, eff(server))).toEqual({ errors: [], warnings: [] });
  });

  it('locates incompatible API transports and duplicate paths without putting credentials into diagnostics', () => {
    const raw = { mode: 'api', api: {
      asr: { baseUrl: 'wss://local.invalid/realtime?ticket=fixture-value' },
      llm: { baseUrl: 'https://host.invalid/v1/chat/completions' },
      tts: { provider: 'fish', baseUrl: 'https://api.fish.audio/v1' },
    } };
    const r = checkConfigFile(raw, eff(raw));
    expect(r.errors.map(i => [i.path, i.code])).toEqual([
      ['api.asr.baseUrl', 'api_base'], ['api.llm.baseUrl', 'api_route'], ['api.tts.baseUrl', 'api_route'],
    ]);
    expect(JSON.stringify(r)).not.toContain('fixture-value');
    const valid = { mode: 'api', api: { llm: { baseUrl: 'http://localhost:8080/v1' }, tts: { provider: 'fish', baseUrl: 'https://api.fish.audio' } } };
    expect(checkConfigFile(valid, eff(valid))).toEqual({ errors: [], warnings: [] });
  });

  it('explains an unused TTS reference and rejects a custom download source without an address', () => {
    const raw = { mode: 'api', models: { source: 'custom', customBase: '' }, api: { tts: { provider: 'custom', referenceId: 'speaker' } } };
    const r = checkConfigFile(raw, eff(raw));
    expect(r.errors.map(i => i.code)).toEqual(['mirror_base']);
    expect(r.warnings.map(i => i.code)).toEqual(['voice_format']);
  });
});
