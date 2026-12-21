import { describe, expect, it } from 'vitest';
import { applyConfigPatch, defaultConfig, migrateConfig, sanitizeConfig } from '@shared/config';
import { checkConfigFile } from '@shared/config-check';
import { dictionaries, dictionary } from '@shared/i18n';
import { uiMessages } from '@shared/i18n/ui';

function shape(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(shape);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, child]) => [key, shape(child)]));
  return typeof value;
}

describe('interface language', () => {
  it('requires an explicit choice on fresh and legacy installs', () => {
    const cfg = defaultConfig('test-user');
    expect(cfg.general.language).toBeNull();
    const legacy = { ...cfg, setupComplete: true, general: { theme: 'dark', muted: true, launchAtLogin: true } };
    expect(migrateConfig(legacy, () => 'test-user').config.general).toEqual({ ...legacy.general, language: null });
  });
  it('persists all supported choices without changing conversation settings or wizard progress', () => {
    const base = defaultConfig('test-user');
    base.setupStep = 3;
    base.conversation.replyLanguage = 'ja';
    for (const language of ['zh', 'ja', 'en'] as const) {
      const cfg = applyConfigPatch(base, { general: { language } });
      const restored = migrateConfig(JSON.parse(JSON.stringify(cfg)), () => 'test-user').config;
      expect(restored.general.language).toBe(language);
      expect(restored.setupStep).toBe(3);
      expect(restored.conversation).toEqual(base.conversation);
      expect(checkConfigFile(cfg, base).errors).toEqual([]);
    }
  });
  it('rejects unsupported values and preserves the last valid choice', () => {
    const base = applyConfigPatch(defaultConfig('test-user'), { general: { language: 'en' } });
    expect(sanitizeConfig({ general: { language: 'fr' } }, base).general.language).toBe('en');
    const checked = checkConfigFile({ general: { language: 'fr' } }, base);
    expect([...checked.errors, ...checked.warnings]).toContainEqual(expect.objectContaining({ path: 'general.language', code: 'enum' }));
  });
  it('ships complete dictionaries and interpolation functions', () => {
    for (const language of ['en', 'ja'] as const) expect(shape(dictionaries[language])).toEqual(shape(dictionaries.zh));
    expect(dictionary('en').wizard.welcome.title).toBe('Welcome to ALICE');
    expect(dictionary('ja').wizard.welcome.title).toBe('ALICE へようこそ');
    expect(dictionary('en').wizard.api.latency(123.4)).toBe('Connected in 123 ms');
    expect(dictionary('ja').confirm.timeoutHint(5)).toContain('5 秒');
    for (const [source, translations] of Object.entries(uiMessages)) {
      const placeholders = (text: string) => text.match(/\{\d+\}/g)?.sort() ?? [];
      for (const translation of translations) {
        expect(translation.trim(), source).not.toBe('');
        expect(placeholders(translation), source).toEqual(placeholders(source));
      }
    }
  });
});
