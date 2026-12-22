// Native settings, isolated profiles. Only the saved-key flag is simulated, no voice or paid API calls.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchElectron, windowByUrl, WORK } from './lib.mjs';

const dir = join(WORK, 'compact-' + Date.now());
const shots = process.env.ALICE_COMPACT_SHOTS;
if (shots) mkdirSync(shots, { recursive: true });
const errors = [];
for (const mode of ['api', 'live']) {
  const userData = join(dir, mode);
  mkdirSync(userData, { recursive: true });
  writeFileSync(join(userData, 'config.json'), JSON.stringify({
    general: { language: 'zh' }, setupComplete: true, mode: mode === 'live' ? 'server' : 'api', server: { live: mode === 'live' },
  }));
  const app = await launchElectron({ userData, extraArgs: ['--settings', '--mute-audio', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  try {
    const page = await windowByUrl(app, 'settings.html');
    page.on('pageerror', err => errors.push(err.message));
    page.setDefaultTimeout(30000);
    const el = id => page.getByTestId(id);
    const click = id => el(id).click();
    const shot = async name => {
      if (!shots) return;
      await page.waitForTimeout(450);
      await page.screenshot({ path: join(shots, name + '.png'), scale: 'css' });
    };
    const fits = async id => {
      const visible = await el(id).evaluate(node => {
        const r = node.getBoundingClientRect(), parent = node.closest('main').getBoundingClientRect();
        return r.height > 0 && r.top >= parent.top && r.bottom <= parent.bottom && r.left >= parent.left && r.right <= parent.right;
      });
      assert.ok(visible, id + ' should be on screen');
    };
    await el('page-overview').waitFor();
    if (mode === 'api') {
      await fits('chat-input');
      if (process.platform === 'win32') {
        assert.equal(await el('live-toggle').getAttribute('aria-expanded'), 'false');
        await click('live-toggle');
        await el('live-key').fill('not-a-key');
        assert.ok(await el('companion-start').isEnabled());
        await el('live-key').fill('');
        await click('live-toggle');
        assert.ok(await el('live-key').isHidden());
      }
      await page.locator('.settings-details summary').click();
      assert.equal(await page.locator('.signal-module:visible').count(), 4);
      await page.locator('.settings-details summary').click();
      await page.locator('[data-character=livliv]').first().waitFor();
      await shot('api');
      await click('sidebar-toggle');
      assert.equal(await el('sidebar-toggle').getAttribute('aria-expanded'), 'false');
      await el('nav-audio').hover();
      await page.getByRole('tooltip').waitFor();
      await page.reload();
      await el('nav-audio').waitFor();
      assert.equal(await el('sidebar-toggle').getAttribute('aria-expanded'), 'false');
      for (const locale of ['zh', 'en', 'ja']) {
        if (locale !== 'zh') {
          await click('change-language');
          await click('language-' + locale);
        }
        await click('nav-audio');
        await el('page-audio').waitFor();
        assert.ok(await el('nav-audio').getAttribute('aria-label'));
        await page.emulateMedia({ colorScheme: locale === 'ja' ? 'dark' : 'light' });
        const help = el('page-audio').locator('button[aria-haspopup=dialog]').nth(1);
        const toggle = el('page-audio').getByRole('switch').first();
        const original = await toggle.getAttribute('aria-checked');
        await help.focus();
        await page.keyboard.press('Enter');
        const dialog = page.getByRole('dialog');
        await dialog.waitFor();
        assert.ok((await dialog.innerText()).length > 10);
        await fits('page-audio');
        await shot('help-' + locale);
        await page.keyboard.press('Escape');
        await dialog.waitFor({ state: 'hidden' });
        await page.waitForFunction(() => document.activeElement?.getAttribute('aria-haspopup') === 'dialog');
        assert.equal(await toggle.getAttribute('aria-checked'), original);
        await help.click();
        await page.locator('.section-heading h2').click({ position: { x: 3, y: 8 } });
        await dialog.waitFor({ state: 'hidden' });
        const summary = el('page-audio').locator('summary');
        await summary.focus();
        await page.keyboard.press('Space');
        await el('page-audio').locator('dl').waitFor();
        await page.keyboard.press('Space');
        await el('page-audio').locator('dl').waitFor({ state:'hidden' });
        await shot('audio-' + locale);
      }
      await click('sidebar-toggle');
      await click('nav-config');
      await el('page-config').locator('summary').click();
      await el('page-config').locator('dl').waitFor();
      console.log('PASS API, icon sidebar, persistence, help, Escape, focus, details, zh/en/ja');
    } else {
      await el('live-key').waitFor();
      await app.evaluate(({ ipcMain }) => {
        ipcMain.removeHandler('alice:live.status');
        ipcMain.handle('alice:live.status', () => ({ stage: 'idle', saved: true }));
      });
      await el('change-live-key').waitFor();
      assert.ok(await el('live-key').isHidden());
      assert.ok(await el('companion-start').isEnabled());
      await fits('companion-start');
      await click('change-live-key');
      await el('live-key').fill('not-a-key');
      await click('change-live-key');
      assert.equal(await el('live-key').inputValue(), '');
      await page.locator('[data-character=livliv]').first().waitFor();
      await shot('live');
      await click('sidebar-toggle');
      assert.deepEqual(await el('live-presets').locator('span').allTextContents(), ['中文', 'English', '日本語']);
      assert.match(await el('companion-start').innerText(), /预设音色|preset voices|プリセット音声/);
      assert.ok(await page.locator('#live-preset-terms').isVisible());
      await shot('live-compact');
      const help = el('live-panel').locator('button[aria-haspopup=dialog]');
      await help.click();
      const chain = process.platform === 'darwin'
        ? /SenseVoice.*DeepSeek Flash.*Qwen3-TTS/
        : /Qwen3-ASR.*DeepSeek Flash.*Fish S2 Pro/;
      assert.match(await el('live-chain').innerText(), chain);
      await shot('live-help');
      await page.keyboard.press('Escape');
      await page.emulateMedia({ colorScheme: 'dark' });
      await shot('live-dark');
      console.log('PASS saved key replacement/cancel, Live help and primary action visibility');
    }
  } finally {
    await app.close();
  }
}
assert.deepEqual(errors, []);
