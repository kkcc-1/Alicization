// Test the extracted application with a blank, isolated profile and no API calls.
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { launchElectron, windowByUrl, WORK } from './lib.mjs';

assert.ok(process.env.ALICE_TEST_EXE, 'Set ALICE_TEST_EXE to the packaged executable');
const userData = join(WORK, 'first-run-' + Date.now());
const app = await launchElectron({ userData, extraArgs: ['--mute-audio'] });
try {
  const page = await windowByUrl(app, 'settings.html');
  const el = name => page.getByTestId(name);
  await el('language-screen').waitFor();
  for (const language of ['zh', 'ja', 'en']) await el('language-' + language).waitFor();
  const info = await page.evaluate(() => window.alice.app.info());
  assert.ok(info.isPackaged);
  assert.equal(info.platform, process.platform);
  assert.equal(info.arch, process.env.ARCH || process.arch);
  assert.equal(app.windows().some(w => w.url().includes('pet.html')), false);
  await el('language-zh').click();
  await el('step-welcome').waitFor();
  assert.equal(await el('fish-credit').count(),0);
  await el('wizard-credits').click();
  await el('fish-credit').waitFor();
  await page.keyboard.press('Escape');
  await el('fish-credit').waitFor({state:'hidden'});
  await page.locator('[data-character=livliv]').waitFor();
  await el('next').click();
  await el('mode-api').click();
  await el('next').click();
  await el('api-llm-key').waitFor();
  assert.equal(await el('api-llm-key').inputValue(), '');
  assert.equal(await el('api-llm-model').inputValue(), 'deepseek-flash');
  const cfg = await page.evaluate(() => window.alice.config.get());
  assert.equal(cfg.general.language, 'zh');
  assert.equal(cfg.api.llm.hasKey, false);
  console.log('PASS', info.version, info.platform, info.arch, 'language selection, LivLiv and DeepSeek defaults');
} finally {
  await app.close();
}
