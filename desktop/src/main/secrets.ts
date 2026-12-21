// Secrets (server password, login cookie, API keys, HF token) encrypted with Electron safeStorage (DPAPI on Windows,
// Keychain on macOS, libsecret / kwallet on Linux) in <userData>/secrets.json. Values never go back to a renderer.
// When the OS offers no encryption, secrets live in memory only for this run (and the UI says so).
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { registerSecret } from '@shared/redact';

export interface Cipher {
  available(): boolean;
  /** 'os' = real OS-backed encryption; 'basic' = obfuscation only (Linux without a keyring) */
  kind(): 'os' | 'basic' | 'unavailable';
  encrypt(plain: string): Buffer;
  decrypt(data: Buffer): string;
}

// Origin bindings are public routing information, even though they travel with the encrypted credential.
const keyIsOrigin = (key: string) => key === 'server.passwordOrigin';
export class SecretStore {
  private memory = new Map<string, string>();
  private persisted: Record<string, string> = Object.create(null);

  constructor(
    private readonly path: string,
    private readonly cipher: Cipher,
    private readonly onError?: (msg: string, err?: unknown) => void,
  ) {
    if (existsSync(path)) {
      try {
        const raw = JSON.parse(readFileSync(path, 'utf8')) as unknown;
        if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
          for (const [k, v] of Object.entries(raw)) if (typeof v === 'string') this.persisted[k] = v;
        }
      } catch (e) {
        this.onError?.('secrets file unreadable', e);
      }
    }
    // register every stored value with the redactor so it can never reach a log
    for (const k of Object.keys(this.persisted)) {
      const v = this.get(k);
      if (v && !keyIsOrigin(k)) registerSecret(v);
    }
  }

  get kind(): 'os' | 'basic' | 'unavailable' {
    return this.cipher.available() ? this.cipher.kind() : 'unavailable';
  }

  has(key: string): boolean {
    return this.get(key) !== null;
  }

  get(key: string): string | null {
    if (this.memory.has(key)) return this.memory.get(key) ?? null;
    const enc = this.persisted[key];
    if (!enc || !this.cipher.available()) return null;
    try {
      const v = this.cipher.decrypt(Buffer.from(enc, 'base64'));
      this.memory.set(key, v);
      return v;
    } catch (e) {
      this.onError?.(`cannot decrypt ${key}`, e);
      return null;
    }
  }

  /**
   * Store (or with null / '' delete) a secret. Returns true when the change reached secrets.json, false when the
   * value only lives in memory for this run (no OS encryption, or the file could not be written).
   */
  set(key: string, value: string | null): boolean {
    if (value === null || value === '') {
      this.memory.delete(key);
      delete this.persisted[key];
      return this.flush();
    }
    if (!keyIsOrigin(key)) registerSecret(value);
    this.memory.set(key, value);
    const discardOld = () => {
      if (Object.hasOwn(this.persisted, key)) {
        delete this.persisted[key];
        this.flush();
      }
      return false;
    };
    if (this.kind !== 'os') return discardOld();
    try {
      this.persisted[key] = this.cipher.encrypt(value).toString('base64');
    } catch (e) {
      this.onError?.(`cannot encrypt ${key}; kept in memory only`, e);
      return discardOld();
    }
    return this.flush();
  }

  private flush(): boolean {
    try {
      mkdirSync(dirname(this.path), { recursive: true });
      const tmp = `${this.path}.tmp`;
      writeFileSync(tmp, JSON.stringify(this.persisted), { encoding: 'utf8', mode: 0o600 });
      renameSync(tmp, this.path);
      return true;
    } catch (e) {
      this.onError?.('cannot write secrets file', e);
      return false;
    }
  }
}
