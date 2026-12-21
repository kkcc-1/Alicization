// Exercise Chromium's real WebGL loss path without resetting the display driver.
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { launchElectron, windowByUrl, WORK } from './lib.mjs';

const app = await launchElectron({ userData: join(WORK, 'recovery-' + Date.now()), extraArgs: ['--mute-audio'] });
try {
  const page = await windowByUrl(app, 'settings.html');
  await page.getByTestId('language-en').click();
  await page.getByTestId('live-requirements').waitFor();
  const player = page.locator('[data-character=livliv]').first();
  await player.waitFor();
  const model = await player.getAttribute('data-model-id');
  for (let i = 0; i < 2; i++) {
    const canvas = await player.locator('canvas').elementHandle();
    await canvas.evaluate(node => {
      const gl = node.getContext('webgl2') || node.getContext('webgl');
      gl.getExtension('WEBGL_lose_context').loseContext();
    });
    await canvas.waitForElementState('hidden', { timeout: 7000 });
    await player.waitFor();
    assert.equal(await player.getAttribute('data-model-id'), model);
    await page.waitForFunction(old => {
      const node = document.querySelector('[data-character=livliv] canvas');
      if (!node || node === old) return false;
      const copy = document.createElement('canvas');
      copy.width = copy.height = 64;
      const ctx = copy.getContext('2d');
      ctx.drawImage(node, 0, 0, 64, 64);
      return ctx.getImageData(0, 0, 64, 64).data.some((x, i) => i % 4 === 3 && x > 10);
    }, canvas, { timeout: 8000 });
    await canvas.dispose();
  }
  const actual = await page.evaluate(() => window.alice.shortcuts.status());
  const config = await page.evaluate(() => window.alice.config.get());
  console.log('PASS recovered two lost contexts with visible pixels');
  if (process.argv.includes('--non-interactive')) {
    console.log('SKIP native global shortcuts (non-interactive Windows session)');
  } else {
    for (const [name, key] of Object.entries(config.shortcuts)) {
      assert.ok(actual[name].ok, name);
      assert.ok([key, 'Ctrl+' + key].includes(actual[name].accelerator));
    }
    console.log('PASS native shortcuts', Object.values(actual).map(s => s.accelerator));
  }
  await page.getByTestId('quick-api').click();
  await page.getByTestId('api-llm-key').waitFor();
  assert.equal(await page.evaluate(() => window.alice.config.get().then(c => c.mode)), 'api');
  assert.equal(await page.evaluate(() => window.alice.live.status().then(s => s.stage)), 'idle');
  console.log('PASS direct API configuration without starting GPU or microphone');
} finally {
  await app.close();
}
