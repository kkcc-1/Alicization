import { createHash, verify } from 'node:crypto';
import { readdirSync, readFileSync, lstatSync } from 'node:fs';
import { join } from 'node:path';

// Only the publisher holds the private key. Neither a server nor the renderer supplies a key or executable URL.
export const UPDATE_KEY = '';
export const DEFAULT_FEED = 'http://127.0.0.1:39721/';
export const MAX_ZIP = 512 * 1024 * 1024;
export interface Release {
  product: 'alice-win-x64';
  version: string;
  revision: number;
  notes: string;
  push: boolean;
  size: number;
  sha256: string;
  tree: string;
}
export interface SignedRelease { body: string; signature: string }
export const digest = (input: Uint8Array | string) => createHash('sha256').update(input).digest('hex');
export const validVersion = (v: unknown): v is string =>
  typeof v === 'string' && /^(?:0|[1-9]\d{0,5})(?:\.(?:0|[1-9]\d{0,5})){2}$/.test(v);
export function newer(version: string, current: string) {
  if (!validVersion(version) || !validVersion(current)) return false;
  const a = version.split('.').map(Number), b = current.split('.').map(Number);
  for (let i = 0; i < 3; i++) if (a[i] !== b[i]) return a[i] > b[i];
  return false;
}
export function verifyRelease(raw: string, publicKey = UPDATE_KEY): Release {
  if (raw.length > 32768) throw Error('oversize');
  const { body, signature } = JSON.parse(raw) as SignedRelease;
  if (typeof body !== 'string' || typeof signature !== 'string' ||
      !verify(null, Buffer.from(body), publicKey, Buffer.from(signature, 'base64'))) throw Error('signature');
  const r = JSON.parse(body) as Release;
  if (r.product !== 'alice-win-x64' || !validVersion(r.version) || typeof r.notes !== 'string' || r.notes.length > 1000 ||
      typeof r.push !== 'boolean' || !Number.isSafeInteger(r.revision) || r.revision <= 0 ||
      !Number.isSafeInteger(r.size) || r.size <= 0 || r.size > MAX_ZIP ||
      ![r.sha256, r.tree].every(h => typeof h === 'string' && /^[a-f0-9]{64}$/.test(h))) throw Error('manifest');
  return r;
}
export function treeDigest(root: string) {
  const hashes: string[] = [];
  function walk(rel: string) {
    for (const name of readdirSync(join(root, rel))) {
      const child = rel ? rel + '/' + name : name;
      const path = join(root, child);
      const stat = lstatSync(path);
      if (stat.isSymbolicLink()) throw Error('link');
      if (stat.isDirectory()) walk(child);
      else if (stat.isFile()) hashes.push(child + '\0' + digest(readFileSync(path)));
      else throw Error('unexpected file');
    }
  }
  walk('');
  return digest(hashes.sort().join('\n'));
}
export function feedUrl(value = DEFAULT_FEED) {
  const u = new URL(value);
  if (u.username || u.password || u.search || u.hash ||
      !(u.protocol === 'https:' || (u.protocol === 'http:' && ['127.0.0.1', '[::1]'].includes(u.hostname)))) {
    throw Error('invalid feed');
  }
  return u.href.endsWith('/') ? u.href : u.href + '/';
}
