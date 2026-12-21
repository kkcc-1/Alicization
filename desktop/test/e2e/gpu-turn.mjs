// Explicit live, opt-in test. The user supplies a local test profile with a verified Flash API key
// and a mono WAV fixture. Only the recognized text goes to the configured chat provider.
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { existsSync } from 'node:fs';
import { launchElectron, windowByUrl } from './lib.mjs';

for (const key of ['ALICE_GPU_HOME', 'ALICE_TEST_EXE', 'ALICE_TEST_PROFILE', 'ALICE_TEST_WAV']) {
  assert(process.env[key] && existsSync(process.env[key]), 'Set ' + key);
}
const fixture = resolve(process.env.ALICE_TEST_WAV);
const app = await launchElectron({
  userData: resolve(process.env.ALICE_TEST_PROFILE),
  extraArgs: ['--mute-audio', '--use-file-for-fake-audio-capture=' + fixture + '%noloop'],
});
try {
  const page = await windowByUrl(app, 'settings.html');
  const control = id => page.getByTestId(id);
  await control('voice-turn').waitFor({ timeout: 130000 });
  const info = await page.evaluate(() => window.alice.api.gpu());
  assert.equal(info.asr, 'cuda:0');
  assert.equal(info.tts, 'cuda:0');
  assert.match(await control('chat').innerText(), /deepseek-flash/);
  await control('voice-turn').click();
  await control('voice-latency').waitFor({ timeout: 65000 });
  await control('chat-timing').waitFor();
  assert.equal(await page.locator('[data-role=user]').count(), 1);
  if (process.env.ALICE_EXPECT_TEXT) {
    assert((await page.locator('[data-role=user]').innerText()).includes(process.env.ALICE_EXPECT_TEXT));
  }
  assert.equal(await page.locator('[data-role=assistant]').count(), 1);
  const latency = await control('voice-latency').innerText();
  assert.match(latency, /[1-9]\d+ ms/);
  assert.match(await control('voice-latency').getAttribute('data-model'), /^deepseek-flash/);
  await control('chat-stop').click({ timeout: 2500 });
  await control('chat-send').waitFor();
  await control('chat-clear').click();
  assert.equal(await page.locator('[data-role]').count(), 0);
  await control('voice-turn').click();
  await control('chat-stop').click();
  await control('chat-send').waitFor();
  assert.equal(await page.locator('[data-role=user]').count(), 0);
  console.log(info.gpu, latency, 'PASS stop playback, clear and cancel microphone');
} finally {
  await app.close().catch(() => {});
}
