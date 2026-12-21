// Native first-run gate and disk persistence. Uses isolated test profiles.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, rmdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchElectron, startFakeServer, testPort, windowByUrl, WORK } from './lib.mjs';

const userData = join(WORK, 'language-native-' + Date.now());
let app;
try {
  app = await launchElectron({ userData });
  let settings = await windowByUrl(app, 'settings.html');
  await settings.getByTestId('language-screen').waitFor();
  assert.equal(app.windows().some(w => w.url().includes('pet.html')), false);
  const blocked = join(userData, 'config.json.tmp');
  mkdirSync(blocked);
  try {
    await settings.getByTestId('language-en').click();
    await settings.getByRole('alert').waitFor();
    assert.equal(await settings.evaluate(async () => (await window.alice.config.get()).general.language), null);
    assert.equal(JSON.parse(readFileSync(join(userData, 'config.json'), 'utf8')).general.language, null);
  } finally {
    rmdirSync(blocked);
  }
  await settings.getByTestId('language-ja').focus();
  await settings.keyboard.press('Enter');
  await settings.getByRole('heading', { name: 'ALICE へようこそ' }).waitFor();
  let stored = JSON.parse(readFileSync(join(userData, 'config.json'), 'utf8'));
  assert.equal(stored.general.language, 'ja');
  assert.equal(stored.setupComplete, false);
  await app.close();
  app = await launchElectron({ userData });
  settings = await windowByUrl(app, 'settings.html');
  await settings.getByRole('heading', { name: 'ALICE へようこそ' }).waitFor();
  assert.equal(await settings.getByTestId('language-screen').count(), 0);
  const server = await startFakeServer(testPort(17), ['--password', 'test-pass']);
  try {
    const el = id => settings.getByTestId(id);
    await el('next').click();
    await el('mode-server').click();
    await el('next').click();
    await el('server-url').fill(server.base);
    await el('server-password').fill('wrong-password');
    await el('server-test').click();
    await settings.locator('[data-step=login][data-state=fail]').waitFor();
    await el('change-language').click();
    await el('language-en').click();
    assert.match(await el('server-steps').innerText(), /Incorrect password/);
    await el('server-password').fill('test-pass');
    await el('server-test').click();
    await el('server-summary').waitFor({ timeout: 15000 });
    assert.match(await el('server-steps').innerText(), /Password accepted/);
    assert.doesNotMatch(await el('server-steps').innerText(), /\p{Script=Han}/u);
    await el('change-language').click();
    await el('language-ja').click();
    assert.match(await el('server-steps').innerText(), /認証成功/);
    assert.equal(await el('next').isEnabled(), true);
    await el('next').click();
    await el('step-tools').waitFor();
    console.log('PASS native server check, language switching and wizard progression');
  } finally {
    server.stop();
  }
  await app.close();
  app = null;
  console.log('PASS native first run, keyboard selection and persistence after process restart');

  const legacyDir = userData + '-legacy';
  mkdirSync(legacyDir, { recursive: true });
  delete stored.general.language;
  stored.setupComplete = true;
  stored.mode = 'api';
  stored.conversation.replyLanguage = 'ja';
  writeFileSync(join(legacyDir, 'config.json'), JSON.stringify(stored));
  app = await launchElectron({ userData: legacyDir });
  settings = await windowByUrl(app, 'settings.html');
  await settings.getByTestId('language-screen').waitFor();
  await settings.getByTestId('language-en').click();
  await settings.getByTestId('nav-overview').waitFor();
  assert.equal(await settings.getByTestId('nav-audio').innerText(), 'Audio settings');
  stored = JSON.parse(readFileSync(join(legacyDir, 'config.json'), 'utf8'));
  assert.equal(stored.general.language, 'en');
  assert.equal(stored.conversation.replyLanguage, 'ja');
  assert.equal(stored.setupComplete, true);
  await settings.getByTestId('change-language').click();
  await settings.getByRole('button', { name: 'Cancel', exact: true }).click();
  await settings.getByTestId('nav-overview').waitFor();
  console.log('PASS legacy config upgrade, settings language and cancel');
  await app.close();
  app = null;

  const invalidDir = userData + '-invalid';
  mkdirSync(invalidDir);
  const invalidFile = join(invalidDir, 'config.json');
  writeFileSync(invalidFile, JSON.stringify({
    setupComplete: true, mode: 'server', server: { url: 'http://127.0.0.1:1' },
    general: { theme: 'dark' }, audio: { inputFrameMs: 20 }, pet: { visible: true },
  }));
  app = await launchElectron({ userData: invalidDir });
  settings = await windowByUrl(app, 'settings.html');
  await settings.getByTestId('language-en').click();
  await settings.getByTestId('page-config').waitFor();
  assert.equal(JSON.parse(readFileSync(invalidFile, 'utf8')).audio.inputFrameMs, 20);
  assert.equal(app.windows().some(w => w.url().includes('pet.html')), false);
  assert.equal(await settings.evaluate(async () => (await window.alice.config.status()).errors.some(e => e.path === 'audio.inputFrameMs')), true);
  console.log('PASS language choice preserves invalid settings for correction and does not start voice');
} finally {
  await app?.close().catch(() => {});
}
