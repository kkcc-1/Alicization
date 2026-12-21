// Real Electron, a fresh profile, no API key. Optional ALICE_LIVLIV_ONLINE=1 exercises the upstream catalog.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { zipSync } from 'fflate';
import { launchElectron, ROOT, WORK, windowByUrl, startFakeServer, testPort } from './lib.mjs';

const online = process.env.ALICE_LIVLIV_ONLINE === '1';
const dir = join(WORK, 'library-' + Date.now());
const userData = join(dir, 'profile');
mkdirSync(userData, { recursive: true });
console.log('Library checks', dir);
writeFileSync(join(userData, 'config.json'), JSON.stringify({mode:'api', setupComplete:true, general:{ language:'zh' }}));
const errors = [];
let app, page, fake;
const el = id => page.getByTestId(id);
const click = id => el(id).click();
async function open() {
  app = await launchElectron({ userData, extraArgs: online ? [] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  page = await windowByUrl(app, 'settings.html');
  page.on('pageerror', e => errors.push(e.message));
  page.setDefaultTimeout(15000);
  await el('page-overview').waitFor();
}
const live = id => page.locator('.session-banner [data-model-id="' + id + '"][data-character=livliv]').waitFor({ timeout: 60000 });
async function preview() {
  const field = el('library-preview');
  await field.locator('[data-character=livliv], [role=alert]').first().waitFor({ timeout: 95000 });
  if (await field.getByRole('alert').count()) throw Error(await field.innerText());
}
async function shot(name) {
  await page.waitForTimeout(600);
  await page.screenshot({ path:join(dir, name+'.png'), scale:'css' });
}
try {
  await open();
  if (!online) await page.context().setOffline(true);
  await live('p01');
  await shot('overview');
  await click('library-open');
  await preview();
  assert.equal(await page.locator('.library-tile').count(), 20);
  assert.equal(await page.locator('[data-testid=character-p03],[data-testid=character-d03]').count(), 0);
  if (online) {
    await page.waitForFunction(() => document.querySelectorAll('.library-avatar img').length === 20);
    await shot('gallery');
    const id = process.env.ALICE_LIVLIV_ID ?? 'v05';
    await click('character-'+id);
    await preview();
    await shot('download');
    await click('character-apply');
    await live(id);
    await shot('applied');
    console.log('PASS upstream gallery and preview', id);
    await app.close();
    await open();
    await page.context().setOffline(true);
    await live(id);
    await click('library-open');
    await preview();
    await click('character-p01');
    await preview();
    await click('character-apply');
    await live('p01');
    await click('library-open');
    await click('character-'+id);
    await preview();
    await page.keyboard.press('Escape');
    await el('character-library').waitFor({state:'hidden'});
    await live('p01');
    await click('library-open');
    console.log('PASS offline restart, reset, reopen and cancel');
  }
  await el('character-import').setInputFiles({name:'broken.livliv',mimeType:'application/octet-stream',buffer:Buffer.from('invalid')});
  await el('library-preview').getByRole('alert').waitFor();
  await live('p01');
  const root = join(ROOT, '../web/assets/kujira');
  const files = {};
  for (const entry of readdirSync(root, {recursive:true,withFileTypes:true})) {
    if (!entry.isFile()) continue;
    const file = join(entry.parentPath, entry.name);
    files[file.slice(root.length+1).replaceAll('\\','/')] = readFileSync(file);
  }
  const bytes = zipSync(files, {level:0});
  await el('character-import').setInputFiles({name:'My Kujira.livliv',mimeType:'application/octet-stream',buffer:Buffer.from(bytes)});
  await el('library-preview').locator('[data-character=livliv]').waitFor();
  await click('character-apply');
  await el('character-library').waitFor({state:'hidden'});
  const localId = await page.evaluate(()=>localStorage.getItem('alice.character'));
  assert.match(localId,/^local-[a-f0-9]{64}$/);
  await live(localId);
  await page.reload();
  await live(localId);
  await click('nav-pet');
  await click('preview-open');
  await el('assistant-preview').locator('[data-model-id="'+localId+'"][data-character=livliv]').waitFor();
  await page.keyboard.press('Escape');
  fake = await startFakeServer(testPort(18), ['--password','']);
  await page.route('https://raw.githubusercontent.com/**', route => route.abort());
  await page.context().setOffline(false);
  await page.evaluate(url => window.alice.config.update({ mode:'server', server:{url} }),fake.base);
  const pet = await windowByUrl(app, 'pet.html');
  await pet.locator('[data-model-id="'+localId+'"][data-character=livliv]').waitFor();
  await click('library-open');
  await click('character-p01');
  await preview();
  await click('character-apply');
  await pet.locator('[data-model-id=p01][data-character=livliv]').waitFor();
  console.log('PASS live character switch in an existing pet window');
  await click('nav-overview');
  await live('p01');
  assert.deepEqual(errors,[]);
  console.log('PASS invalid file recovery, local import, reload, preview and default');
} finally {
  await app?.close().catch(() => {});
  fake?.stop();
}
