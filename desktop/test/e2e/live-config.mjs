// Atomic editor saves, rejected partial writes, and an origin change in the real Electron main/renderer.
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchElectron, startFakeServer, testPort, waitFor, windowByUrl, WORK } from './lib.mjs';

const first = await startFakeServer(testPort(14), ['--password', 'first-fixture-password']);
const second = await startFakeServer(testPort(15), ['--password', 'second-fixture-password']);
const profile = join(WORK, 'live-config-' + Date.now());
mkdirSync(profile, { recursive: true });
const path = join(profile, 'config.json');
const base = { setupComplete: true, general: { language: 'zh' }, mode: 'server', server: { url: first.base }, logging: { uploadToServer: false } };
function replace(value) {
  writeFileSync(path + '.editor', typeof value === 'string' ? value : JSON.stringify(value));
  renameSync(path + '.editor', path);
}
let app;
try {
  replace({ ...base, secrets: { 'server.password': 'first-fixture-password' } });
  app = await launchElectron({ userData: profile, extraArgs: ['--settings'], env: { ALICE_TEST_BASIC_SAFESTORAGE: '1' } });
  const settings = await windowByUrl(app, 'settings.html');
  await waitFor(async () => (await first.state()).updates.length);
  const identity = await settings.evaluate(async () => (await window.alice.config.get()).userId);
  const pet = await windowByUrl(app, 'pet.html');
  const handshakes = (await first.state()).handshakes.length;
  replace({ ...base, general: { theme: 'dark' }, conversation: { replyLanguage: 'en' } });
  await waitFor(async () => (await first.state()).updates.some(u => u.reply_language === 'en'));
  assert.equal(await settings.evaluate(async () => (await window.alice.config.get()).userId), identity);
  assert.equal(JSON.parse(readFileSync(path)).userId, identity);
  assert.equal(JSON.parse(readFileSync(path)).general.language, 'zh');
  await settings.getByTestId('change-language').click();
  await settings.getByTestId('language-ja').click();
  await pet.locator('html[lang=ja]').waitFor({ state: 'attached' });
  assert.equal(JSON.parse(readFileSync(path)).conversation.replyLanguage, 'en');
  assert.equal(pet.isClosed(), false);
  assert.equal((await first.state()).handshakes.length, handshakes);

  replace('{');
  await waitFor(() => settings.evaluate(async () => (await window.alice.config.status()).errors.some(e => e.code === 'invalid_json')));
  assert.equal(await settings.evaluate(async () => (await window.alice.config.get()).general.theme), 'dark');
  const saved = await settings.evaluate(async () => {
    try { await window.alice.config.update({ general: { theme: 'light' } }); return true; }
    catch { return false; }
  });
  assert.equal(saved, false);
  assert.equal(readFileSync(path, 'utf8'), '{');

  replace({ ...base, audio: { inputFrameMs: 20, inputChunkSamples: 320 } });
  await waitFor(() => settings.evaluate(async () => (await window.alice.config.status()).errors.some(e => e.path === 'audio.inputFrameMs')));
  assert.equal(await settings.evaluate(async () => (await window.alice.config.get()).audio.inputFrameMs), 80);
  replace({ ...base, server: { url: second.base }, secrets: { 'server.password': 'second-fixture-password' } });
  await waitFor(async () => (await second.state()).updates.length);
  await waitFor(async () => (await first.state()).open === 0);
  assert.equal(await settings.evaluate(async () => (await window.alice.config.status()).state), 'applied');
  assert.equal(JSON.parse(readFileSync(path)).secrets, undefined);
  const secondState = await second.state();
  assert.equal(secondState.logins.some(l => !l.ok), false);
  const firstCookie = (await first.state()).handshakes.find(h => h.cookie)?.cookie;
  assert(firstCookie && secondState.handshakes.every(h => h.cookie !== firstCookie));
  console.log('Live config passed: atomic edit, session.update, stable identity, rejected JSON/frame size, corrected origin/credential and new session.');
} finally {
  await app?.close().catch(() => {});
  first.stop();
  second.stop();
}
