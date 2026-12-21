import { useSyncExternalStore } from 'react';
import { loadLivLivModule } from '@/types/web-modules';

// Same verified candidates and revision as scripts/fetch_livliv_character.py.
// Only p01 ships in the installer. Never use an arbitrary URL from settings or a model.
export const REVISION = '58a5a4fc6463347009382daf9aa320645f61aba2';
export const CHARACTER_ROOT = 'https://raw.githubusercontent.com/livliv-dev/player/' + REVISION + '/characters/';
export const catalog = {
  p01: 'Kujira', p02: 'Kujira Q', char06: 'Aoi', char07: 'Sora', d01: 'Yui',
  d02: 'Leo', f05: 'Tsubaki', f06: 'Neve', f07: 'Juno', f08: 'Viola',
  k01: 'Sena', k02: 'Elio', s01: 'Hana', v01: 'Aster', v03: 'Mira',
  v04: 'Kai', v05: 'Lilith', v06: 'Usa', v07: 'Stella', w01: 'Max',
} as const;
export const DEFAULT_CHARACTER = 'p01';
export type ModelFiles = Map<string, Blob>;
export interface Selection { id: string; name: string; files?: ModelFiles }
export const bundled: Selection = { id: DEFAULT_CHARACTER, name: catalog.p01 };
const storeKey = 'alice.character';
const isLocal = (id: string) => /^local-[a-f0-9]{64}$/.test(id);

function current() {
  try {
    const id = localStorage.getItem(storeKey);
    if (id && (Object.hasOwn(catalog, id) || isLocal(id))) return id;
  } catch { /* storage unavailable */ }
  return DEFAULT_CHARACTER;
}

function listen(notify: () => void) {
  window.addEventListener('storage', notify);
  window.addEventListener(storeKey, notify);
  return () => {
    window.removeEventListener('storage', notify);
    window.removeEventListener(storeKey, notify);
  };
}

export const useCharacterId = () => useSyncExternalStore(listen, current);

export function chooseCharacter(id: string) {
  if (id === DEFAULT_CHARACTER) localStorage.removeItem(storeKey);
  else localStorage.setItem(storeKey, id);
  // Other ALICE windows receive the browser storage event.
  window.dispatchEvent(new Event(storeKey));
}

let database: Promise<IDBDatabase> | undefined;
function openLibrary() {
  database ??= new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open('alice-livliv', 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore('models');
      req.result.createObjectStore('names');
      req.result.createObjectStore('avatars');
    };
    req.onerror = () => reject(req.error);
    req.onsuccess = () => resolve(req.result);
  }).catch(error => { database = undefined; throw error; });
  return database;
}

function result<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export async function cachedNames(): Promise<Map<string, string>> {
  const db = await openLibrary();
  const store = db.transaction('names').objectStore('names');
  const [keys, names] = await Promise.all([result(store.getAllKeys()), result(store.getAll())]);
  return new Map(keys.map((key, i) => [String(key), names[i]]));
}

export async function readCharacter(id: string): Promise<Selection | undefined> {
  if (id === DEFAULT_CHARACTER) return bundled;
  const db = await openLibrary();
  const tx = db.transaction(['models', 'names']);
  const [files, name] = await Promise.all([result(tx.objectStore('models').get(id)), result(tx.objectStore('names').get(id))]);
  return files instanceof Map && name ? { id, name, files } : undefined;
}

// Publish only after the renderer successfully loaded a real preview.
export async function saveCharacter({ id, name, files }: Selection) {
  if (!files || id === DEFAULT_CHARACTER) return;
  const db = await openLibrary();
  const tx = db.transaction(['models', 'names'], 'readwrite');
  const done = new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error);
  });
  tx.objectStore('models').put(files, id);
  tx.objectStore('names').put(name, id);
  await done;
}

export async function avatar(id: string, signal: AbortSignal) {
  const db = await openLibrary();
  const hit: Blob | undefined = await result(db.transaction('avatars').objectStore('avatars').get(id));
  if (hit) return hit;
  if (!Object.hasOwn(catalog, id) || id === DEFAULT_CHARACTER) return;
  const response = await fetch(CHARACTER_ROOT + id + '/avatar.webp', {
    signal: AbortSignal.any([signal, AbortSignal.timeout(12000)]), credentials: 'omit', redirect: 'error',
  });
  if (!response.ok) return;
  const blob = await response.blob();
  if (blob.size > 256 * 1024 || !blob.type.startsWith('image/')) return;
  db.transaction('avatars', 'readwrite').objectStore('avatars').put(blob, id);
  return blob;
}

export async function downloadCharacter(id: string, abort: AbortSignal, progress: (percent: number) => void): Promise<Selection> {
  if (id === DEFAULT_CHARACTER) return bundled;
  if (!Object.hasOwn(catalog, id)) throw Error('Unknown character');
  const { ensureRuntime } = await loadLivLivModule();
  const player = await ensureRuntime();
  const signal = AbortSignal.any([abort, AbortSignal.timeout(90000)]);
  const [files, license, credits] = await Promise.all([
    player.modelFiles(CHARACTER_ROOT + id + '/model.json', {
      signal, onProgress: e => progress(Math.round(e.progress * 100)),
    }),
    ...['LICENSE.md', 'CREDITS.md'].map(async name => {
      const response = await fetch(CHARACTER_ROOT + name, { signal, credentials: 'omit', redirect: 'error' });
      if (!response.ok) throw Error('Missing notice');
      return response.blob();
    }),
  ]);
  files.set('UPSTREAM_LICENSE.md', license);
  files.set('UPSTREAM_CREDITS.md', credits);
  return { id, name: catalog[id as keyof typeof catalog], files };
}

export async function importCharacter(file: File, signal: AbortSignal): Promise<Selection> {
  if (!/\.livliv$/i.test(file.name) || file.size > 64 * 1024 * 1024) throw Error('Invalid package');
  const { ensureRuntime } = await loadLivLivModule();
  const player = await ensureRuntime();
  const bytes = await file.arrayBuffer();
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  const id = 'local-' + Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
  // The player enforces ZIP path, entry count and decompressed size limits. No file is executed.
  const files = await player.modelFiles(new Blob([bytes]), { signal });
  const name = file.name.replace(/\.livliv$/i, '').slice(0, 72) || 'LivLiv';
  return { id, name, files };
}
