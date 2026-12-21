import { createHash } from 'node:crypto';
import type { ApiProfile } from '@shared/api';
import { SECRET_KEYS, type ApiComponent, type ApiEndpointConfig, type AppConfig } from '@shared/config';
import { trimBase } from '@shared/providers';
import { binding } from './api-chat';
import type { SecretStore } from './secrets';

const INDEX = 'api-profiles:index';
const keyName = (id: string) => `api-profiles:key:${id}`;
const proofName = (id: string) => `api-profiles:verified:${id}`;
const profileId = (component: ApiComponent, ep: ApiEndpointConfig) => createHash('sha256')
  .update(JSON.stringify([component, ep.provider, trimBase(ep.baseUrl), ep.model])).digest('hex');

/** Profiles and credentials share the existing OS-encrypted store. Keys never leave the main process. */
export class ApiProfiles {
  constructor(private readonly secrets: Pick<SecretStore, 'get' | 'set'>) {}

  /** An existing index, including an intentionally empty one, supersedes single-endpoint migration. */
  importLegacy(api: AppConfig['api']): void {
    if (this.secrets.get(INDEX) !== null) return;
    for (const component of ['llm', 'asr', 'tts'] as const) {
      const ep = api[component];
      const key = this.secrets.get(SECRET_KEYS.apiKey(component));
      if (!key || !ep.hasKey) continue;
      const proof = component === 'llm' ? 'verified:llm' : 'destination:' + component;
      if (this.secrets.get(proof) === binding(ep, key, component === 'llm')) this.save(component, ep, key);
    }
  }

  private all(): ApiProfile[] {
    try {
      const value: unknown = JSON.parse(this.secrets.get(INDEX) ?? '[]');
      return Array.isArray(value) ? value.filter((p): p is ApiProfile =>
        p && typeof p.id === 'string' && /^[a-f0-9]{64}$/.test(p.id) &&
        ['llm', 'asr', 'tts'].includes(p.component) && p.endpoint &&
        ['provider', 'baseUrl', 'model', 'voice', 'referenceId'].every(k => typeof p.endpoint[k] === 'string') &&
        profileId(p.component, p.endpoint) === p.id) : [];
    } catch { return []; }
  }

  list(component: ApiComponent): ApiProfile[] {
    return this.all().filter(p => p.component === component && !!this.secrets.get(keyName(p.id)));
  }

  save(component: ApiComponent, endpoint: ApiEndpointConfig, key: string): void {
    const id = profileId(component, endpoint);
    const profiles = this.all().filter(p => p.id !== id);
    profiles.push({ id, component, endpoint: { ...endpoint, hasKey: true } });
    this.secrets.set(keyName(id), key);
    this.secrets.set(proofName(id), binding(endpoint, key, true));
    this.secrets.set(INDEX, JSON.stringify(profiles));
  }

  get(id: string) {
    const profile = this.all().find(p => p.id === id);
    const key = profile && this.secrets.get(keyName(id));
    if (!profile || !key) throw Error('这套 API 配置已删除或密钥不可用，请重新配置。');
    return { ...profile, key, verified: this.secrets.get(proofName(id)) === binding(profile.endpoint, key, true) };
  }

  invalidate(component: ApiComponent, endpoint: ApiEndpointConfig, key: string): void {
    const id = profileId(component, endpoint);
    if (this.secrets.get(keyName(id)) === key) this.secrets.set(proofName(id), null);
  }

  remove(id: string): void {
    if (!this.all().some(p => p.id === id)) return;
    this.secrets.set(INDEX, JSON.stringify(this.all().filter(p => p.id !== id)));
    this.secrets.set(keyName(id), null);
    this.secrets.set(proofName(id), null);
  }
}
