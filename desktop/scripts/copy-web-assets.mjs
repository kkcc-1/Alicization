#!/usr/bin/env node
// Copy the shared browser client pieces from ../web into src/renderer/public/web (gitignored), so the desktop app
// runs the exact same engine / worklets / Live2D code as the web page without a second copy in git.
// Writes public/web/manifest.json (sha256 of every copied file) for the diagnostics bundle.
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const web = resolve(root, '..', 'web');
const out = resolve(root, 'src/renderer/public/web');

// [source relative to web/, required]
const ITEMS = [
  ['js/engine.js', true],
  ['js/live2d.js', true],
  ['js/presets.js', true],
  ['worklets/capture.js', true],
  ['worklets/playback.js', true],
  ['vendor/livliv', true],
  ['assets/kujira', true],
];

if (!existsSync(web)) {
  console.error(`copy-web-assets: ${web} not found (run from the repository's desktop/ folder)`);
  process.exit(1);
}
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const [rel, required] of ITEMS) {
  const src = join(web, rel);
  if (!existsSync(src)) {
    if (required) { console.error(`copy-web-assets: missing ${src}`); process.exit(1); }
    continue;
  }
  const dst = join(out, rel);
  mkdirSync(dirname(dst), { recursive: true });
  cpSync(src, dst, { recursive: true });
}

function walk(dir) {
  const files = [];
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) files.push(...walk(p));
    else files.push(p);
  }
  return files;
}
const files = walk(out).filter((p) => !p.endsWith('manifest.json')).sort();
const manifest = {
  generated: new Date().toISOString(),
  files: files.map((p) => ({
    path: relative(out, p).split('\\').join('/'),
    size: statSync(p).size,
    sha256: createHash('sha256').update(readFileSync(p)).digest('hex'),
  })),
};
writeFileSync(join(out, 'manifest.json'), JSON.stringify(manifest, null, 1));
console.log(`copy-web-assets: ${manifest.files.length} files -> ${relative(root, out)}`);
