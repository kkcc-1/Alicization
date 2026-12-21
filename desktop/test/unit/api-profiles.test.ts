import { describe, expect, it } from 'vitest';
import { defaultConfig, SECRET_KEYS } from '@shared/config';
import { binding } from '../../src/main/api-chat';
import { ApiProfiles } from '../../src/main/api-profiles';

const ep = defaultConfig('demo').api.llm;
function store() {
  const values = new Map<string, string>();
  return { values, get: (key: string) => values.get(key) ?? null,
    set: (key: string, value: string | null) => { if (value) values.set(key, value); else values.delete(key); return true; } };
}

describe('saved API profiles', () => {
  it('imports bound legacy credentials once, even when the last saved profile is removed', () => {
    const secrets = store();
    const api = defaultConfig('demo').api;
    for (const c of ['llm', 'asr', 'tts'] as const) {
      api[c].hasKey = true;
      secrets.set(SECRET_KEYS.apiKey(c), 'old-key');
    }
    secrets.set('verified:llm', binding(api.llm, 'old-key', true));
    secrets.set('destination:asr', binding(api.asr, 'old-key'));
    secrets.set('destination:tts', binding(api.tts, 'wrong-key'));
    const profiles = new ApiProfiles(secrets);
    profiles.importLegacy(api);
    expect(profiles.list('tts')).toHaveLength(0);
    for (const c of ['llm', 'asr'] as const) {
      const [profile] = profiles.list(c);
      expect(profiles.get(profile.id).verified).toBe(true);
      profiles.remove(profile.id);
    }
    new ApiProfiles(secrets).importLegacy(api);
    expect(profiles.list('llm')).toHaveLength(0);
    expect(profiles.list('asr')).toHaveLength(0);
  });
  it('restores each destination and credential independently across instances, never listing keys', () => {
    const secrets = store();
    const profiles = new ApiProfiles(secrets);
    profiles.save('llm', ep, 'first-key');
    profiles.save('llm', { ...ep, provider: 'anthropic', baseUrl: 'https://api.anthropic.com/v1', model: 'claude-test' }, 'second-key');
    profiles.save('tts', ep, 'speech-key');
    const restored = new ApiProfiles(secrets);
    const list = restored.list('llm');
    expect(list).toHaveLength(2);
    expect(JSON.stringify(list)).not.toMatch(/first-key|second-key|speech-key/);
    expect(restored.get(list[0].id)).toMatchObject({ endpoint: { ...ep, hasKey: true }, key: 'first-key', verified: true });
    expect(restored.get(list[1].id)).toMatchObject({ key: 'second-key', verified: true });
  });
  it('updates credentials for the same endpoint, preserves separate models, and deletes only the selected profile', () => {
    const profiles = new ApiProfiles(store());
    profiles.save('llm', ep, 'old');
    profiles.save('llm', { ...ep, baseUrl: ep.baseUrl + '/' }, 'new');
    profiles.save('llm', { ...ep, model: 'other' }, 'another');
    const [one, two] = profiles.list('llm');
    expect(profiles.get(one.id).key).toBe('new');
    profiles.remove(one.id);
    expect(() => profiles.get(one.id)).toThrow();
    expect(profiles.get(two.id).key).toBe('another');
  });
  it('does not trust a modified saved destination or a failed credential probe', () => {
    const secrets = store();
    const profiles = new ApiProfiles(secrets);
    profiles.save('llm', ep, 'key');
    const [p] = profiles.list('llm');
    profiles.invalidate('llm', ep, 'wrong-key');
    expect(profiles.get(p.id).verified).toBe(true);
    profiles.invalidate('llm', ep, 'key');
    expect(profiles.get(p.id).verified).toBe(false);
    profiles.save('llm', ep, 'key');
    secrets.set('api-profiles:index', JSON.stringify([{ ...p, endpoint: { ...ep, baseUrl: 'https://other.invalid' } }]));
    expect(profiles.list('llm')).toEqual([]);
    expect(() => profiles.get(p.id)).toThrow();
  });
});
