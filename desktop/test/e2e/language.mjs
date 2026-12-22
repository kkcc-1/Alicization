// Built renderer, offline: first-run selection, persistence, switching, failure recovery and layout.
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { launchChromium, ROOT, WORK } from './lib.mjs';

const origin = 'http://alice.local';
const web = join(ROOT, 'out/web');
const output = process.env.ALICE_LANGUAGE_SHOTS ?? join(WORK, 'language');
mkdirSync(output, { recursive: true });
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.webp': 'image/webp', '.png': 'image/png' };
const browser = await launchChromium();
const errors = [];
async function page(options = {}) {
  const context = await browser.newContext({ viewport: { width: 1080, height: 720 }, reducedMotion: 'reduce', ...options });
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    const file = resolve(web, '.' + decodeURIComponent(url.pathname));
    if (url.origin !== origin || !file.startsWith(web) || !existsSync(file)) return route.fulfill({ status: 404, body: '' });
    return route.fulfill({ contentType: types[extname(file)] ?? 'application/octet-stream', body: readFileSync(file) });
  });
  const pg = await context.newPage();
  pg.on('pageerror', error => errors.push(error.message));
  return pg;
}
async function visible(pg, id) { await pg.getByTestId(id).waitFor({ state: 'visible' }); }
try {
  for (const [locale, title] of [['zh', '欢迎使用 ALICE'], ['ja', 'ALICE へようこそ'], ['en', 'Welcome to ALICE']]) {
    const pg = await page();
    await pg.goto(origin + '/settings.html');
    await visible(pg, 'language-screen');
    assert.equal(await pg.locator('.language-choice').count(), 3);
    assert.equal(await pg.locator('[data-testid=step-welcome]').count(), 0);
    if (locale === 'en') await pg.screenshot({ path: join(output, 'language-light.png') });
    await pg.getByTestId('language-' + locale).click();
    await pg.getByRole('heading', { name: title, exact: true }).waitFor();
    assert.equal(await pg.locator('html').getAttribute('lang'), locale === 'zh' ? 'zh-CN' : locale);
    await pg.reload();
    await pg.getByRole('heading', { name: title, exact: true }).waitFor();
    assert.equal(await pg.getByTestId('language-screen').count(), 0);
    if (locale !== 'zh') {
      await pg.locator('[data-character=livliv]').waitFor();
      await pg.screenshot({ path: join(output, 'welcome-' + locale + '.png') });
    }
    await visible(pg, 'live-panel');
    await pg.getByTestId('live-panel').locator('button[aria-haspopup=dialog]').click();
    assert.match(await pg.getByTestId('live-chain').innerText(), process.platform === 'darwin' ? /SenseVoice.*DeepSeek Flash.*Qwen3-TTS/ : /Qwen3-ASR 1\.7B.*DeepSeek Flash.*Fish S2 Pro/);
    await pg.keyboard.press('Escape');
    assert.equal(await pg.locator('input[type=password]').count(), 1);
    assert.equal(await pg.getByTestId('companion-start').isDisabled(), true);
    await pg.getByTestId('live-key').fill('test-only');
    assert.equal(await pg.getByTestId('companion-start').isEnabled(), true);
    await pg.getByTestId('live-key').fill('');
    await pg.getByTestId('next').click();
    await visible(pg, 'step-mode');
    await pg.getByTestId('change-language').click();
    await pg.getByTestId('language-ja').click();
    await visible(pg, 'step-mode');
    await pg.getByRole('heading', { name: '利用方法を選ぶ', exact: true }).waitFor();
    if (locale === 'en') {
      await pg.getByTestId('mode-server').click();
      await pg.getByTestId('next').click();
      await pg.getByTestId('server-url').fill('https://pending.example');
      await pg.getByTestId('server-password').fill('wrong');
      await pg.getByTestId('change-language').click();
      await pg.getByRole('dialog').waitFor();
      await pg.keyboard.press('Escape');
      await pg.getByRole('dialog').waitFor({ state: 'hidden' });
      assert.equal(await pg.getByTestId('server-url').inputValue(), 'https://pending.example');
      assert.equal(await pg.getByTestId('server-password').inputValue(), 'wrong');
      await pg.getByTestId('server-test').click();
      await pg.locator('[data-step=login][data-state=fail]').waitFor();
      await pg.getByTestId('change-language').click();
      await pg.getByTestId('language-en').click();
      assert.match(await pg.getByTestId('server-steps').innerText(), /Incorrect password/);
      await pg.getByTestId('server-password').fill('correct');
      await pg.getByTestId('server-test').click();
      await visible(pg, 'server-summary');
      assert.match(await pg.getByTestId('server-steps').innerText(), /Password accepted/);
      assert.doesNotMatch(await pg.getByTestId('server-steps').innerText(), /\p{Script=Han}/u);
      await pg.getByTestId('change-language').click();
      await pg.getByTestId('language-ja').click();
      await visible(pg, 'server-summary');
      assert.equal(await pg.getByTestId('next').isEnabled(), true);
      assert.match(await pg.getByTestId('server-steps').innerText(), /認証成功/);
      console.log('PASS draft, failed and successful server tests survive language changes');
    }
    await pg.goto(origin + '/settings.html?setup=done');
    await visible(pg, 'nav-overview');
    await pg.getByTestId('change-language').click();
    await pg.getByTestId('language-en').click();
    assert.equal(await pg.getByTestId('nav-audio').innerText(), 'Audio settings');
    assert.equal(await pg.getByTestId('nav-tools').innerText(), 'Desktop tools');
    await pg.screenshot({ path: join(output, 'settings-en.png') });
    const cfg = await pg.evaluate(() => JSON.parse(localStorage.getItem('alice-mock-config-v1')));
    assert.equal(cfg.general.language, 'en');
    assert.equal(cfg.conversation.replyLanguage, '');
    if (locale === 'en') {
      await pg.goto(origin + '/settings.html?setup=done&mode=api&page=connection');
      await pg.getByTestId('api-llm-test').click();
      await pg.getByTestId('api-llm-result').getByText('Enter an API key.').waitFor();
      await pg.getByTestId('api-llm-model').fill('user/draft');
      await pg.getByTestId('change-language').click();
      await pg.getByRole('button', { name: 'Cancel', exact: true }).click();
      assert.equal(await pg.getByTestId('api-llm-model').inputValue(), 'user/draft');
    }
    await pg.context().close();
    console.log('PASS selection, persistence, resumed wizard and settings: ' + locale);
  }
  for (const [name, options] of [['minimum', { viewport: { width: 880, height: 600 } }], ['dark', { colorScheme: 'dark' }], ['narrow', { viewport: { width: 390, height: 844 } }]]) {
    const pg = await page(options);
    await pg.goto(origin + '/settings.html');
    await visible(pg, 'language-screen');
    assert.equal(await pg.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1), false);
    await pg.screenshot({ path: join(output, 'language-' + name + '.png'), fullPage: true });
    await pg.context().close();
  }
  const pg = await page();
  await pg.goto(origin + '/settings.html');
  await visible(pg, 'language-screen');
  await pg.evaluate(() => {
    const original = Storage.prototype.setItem;
    let fail = true;
    Storage.prototype.setItem = function (key, value) {
      if (key === 'alice-mock-config-v1' && fail) { fail = false; throw new Error('Test: storage unavailable'); }
      return original.call(this, key, value);
    };
  });
  await pg.getByTestId('language-en').click();
  await pg.getByRole('alert').waitFor();
  await visible(pg, 'language-screen');
  await pg.getByTestId('language-en').click();
  await pg.getByRole('heading', { name: 'Welcome to ALICE' }).waitFor();
  console.log('PASS save failure recovery and responsive layouts');
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
