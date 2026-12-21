// Node 24+, independent read-only feed. Publish locally or on the trusted build machine and sync the feed directory.
import { createServer } from 'node:http';
import { createReadStream, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync, copyFileSync, mkdtempSync, rmSync } from 'node:fs';
import { resolve, join, basename } from 'node:path';
import { tmpdir } from 'node:os';
import { sign, randomUUID } from 'node:crypto';
import { digest, newer, validVersion, verifyRelease, treeDigest } from '../src/main/update-format.ts';

const [action, input, message] = process.argv.slice(2);
if (!process.env.ALICE_FEED_DIR) throw Error('Set ALICE_FEED_DIR outside the checkout');
const root = resolve(process.env.ALICE_FEED_DIR);
const manifest = join(root, 'latest.json');
const load = () => existsSync(manifest) ? readFileSync(manifest, 'utf8') : null;
const zipName = hash => hash + '.zip';
mkdirSync(root, { recursive: true });
if (action === 'serve') {
  const waits = new Map();
  let current;
  function refresh() {
    try {
      const raw = load();
      if (!raw || current?.raw === raw) return;
      const { revision } = verifyRelease(raw);
      current = { revision, raw };
      for (const respond of waits.values()) respond();
    } catch { console.error('Invalid release ignored'); }
  }
  refresh();
  setInterval(refresh, 1000).unref();
  const server = createServer((req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    if (req.method !== 'GET') return res.writeHead(405).end();
    let url;
    try { url = new URL(req.url, 'http://127.0.0.1'); }
    catch { return res.writeHead(400).end(); }
    if (url.pathname === '/latest.json' || url.pathname === '/watch') {
      const send = () => {
        if (current) res.writeHead(200, { 'Content-Type': 'application/json' }).end(current.raw);
        else res.writeHead(204).end();
      };
      if (url.pathname === '/watch' && Number(url.searchParams.get('after')) === (current?.revision ?? 0)) {
        if (waits.size >= 1000) return res.writeHead(503).end();
        const timer = setTimeout(() => res.writeHead(204).end(), 25000);
        waits.set(res, send);
        res.on('close', () => { clearTimeout(timer); waits.delete(res); });
      } else send();
      return;
    }
    if (!/^\/[0-9a-f]{64}\.zip$/.test(url.pathname)) return res.writeHead(404).end();
    const path = join(root, url.pathname.slice(1));
    if (!existsSync(path)) return res.writeHead(404).end();
    res.writeHead(200, { 'Content-Type': 'application/zip', 'Content-Length': statSync(path).size });
    const stream = createReadStream(path);
    stream.on('error', () => res.destroy()).pipe(res);
    res.on('close', () => stream.destroy());
  });
  server.listen(Number(process.env.ALICE_FEED_PORT || 39721), '127.0.0.1', () =>
    console.log('ALICE feed on 127.0.0.1:' + server.address().port));
} else if (['publish', 'push'].includes(action)) {
  if (!process.env.ALICE_SIGN_KEY) throw Error('Set ALICE_SIGN_KEY to your signing key path');
  const key = resolve(process.env.ALICE_SIGN_KEY);
  const old = load();
  const prev = old && verifyRelease(old);
  let release;
  if (action === 'publish') {
    const { unzipSync } = await import('fflate');
    const zip = resolve(input);
    const version = /^ALICE-(.+)-win-x64\.zip$/.exec(basename(zip))?.[1];
    if (!validVersion(version) || (prev && !newer(version, prev.version))) throw Error('Build a higher x.y.z version first');
    const bytes = readFileSync(zip);
    const sha256 = digest(bytes);
    const files = unzipSync(bytes);
    if (!files['ALICE.exe'] || !files['resources/app.asar']) throw Error('Incomplete Windows client');
    const temp = mkdtempSync(join(tmpdir(), 'alice-publish-'));
    let tree;
    try {
      for (const [name, data] of Object.entries(files)) {
        if (/[:\\]/.test(name) || name.startsWith('/') || name.split('/').includes('..')) throw Error('Unsafe filename');
        if (name.endsWith('/')) continue;
        const path = join(temp, name);
        mkdirSync(join(path, '..'), { recursive: true });
        writeFileSync(path, data, { flag: 'wx' });
      }
      const { extractFile } = await import('@electron/asar');
      const pkg = JSON.parse(extractFile(join(temp, 'resources/app.asar'), 'package.json').toString());
      if (pkg.name !== 'alice-desktop' || pkg.version !== version) throw Error('Package name or version mismatch');
      tree = treeDigest(temp);
    } finally {
      rmSync(temp, { recursive: true, force: true });
    }
    release = { product: 'alice-win-x64', version, size: bytes.length, sha256, tree, notes: message || '', push: false };
    const dest = join(root, zipName(sha256));
    if (!existsSync(dest)) copyFileSync(zip, dest);
    if (digest(readFileSync(dest)) !== sha256) throw Error('Artifact mismatch');
  } else {
    if (!prev) throw Error('Publish a version first');
    if (digest(readFileSync(join(root, zipName(prev.sha256)))) !== prev.sha256) throw Error('Missing or damaged ZIP');
    release = { ...prev, push: true, notes: input || prev.notes };
  }
  release.revision = Math.max(Date.now(), (prev?.revision || 0) + 1);
  const body = JSON.stringify(release);
  const signature = sign(null, Buffer.from(body), readFileSync(key)).toString('base64');
  const raw = JSON.stringify({ body, signature });
  verifyRelease(raw);
  const temp = manifest + '.' + randomUUID();
  writeFileSync(temp, raw, { flag: 'wx' });
  renameSync(temp, manifest);
  console.log(action, release.version, release.revision);
} else throw Error('Use serve, publish <zip> [notes], or push [notes]');
