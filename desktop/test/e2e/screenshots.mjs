#!/usr/bin/env node
// Screenshots of every wizard step, every settings page, the pet states and the confirmation overlay, light and dark,
// at 1080x720 and at the minimum size, from the browser-mock build (out/web) in headless Chromium.
//
//   npm run build:web && node test/e2e/screenshots.mjs [outDir]
//
// Files are served through Playwright routing (no port needed). Reduced motion is on so frames are deterministic.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { extname, join } from 'node:path';
import { launchChromium, ROOT, sleep, WORK } from './lib.mjs';

const OUT = process.argv[2] ?? join(WORK, 'screenshots');
const WEB = join(ROOT, 'out/web');
const ORIGIN = 'http://alice.local';
mkdirSync(OUT, { recursive: true });
if (!existsSync(join(WEB, 'settings.html'))) throw new Error('run npm run build:web first');

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.moc3': 'application/octet-stream', '.txt': 'text/plain' };
const SIZES = { full: { width: 1080, height: 720 }, min: { width: 880, height: 600 } };
const THEMES = ['light', 'dark'];
const shots = [];
const problems = [];

const browser = await launchChromium();

async function page(theme, size) {
  const ctx = await browser.newContext({ viewport: size, colorScheme: theme, reducedMotion: 'reduce', deviceScaleFactor: 1, locale: 'zh-CN' });
  await ctx.route(`${ORIGIN}/**`, async (route) => {
    const u = new URL(route.request().url());
    const p = join(WEB, decodeURIComponent(u.pathname));
    if (!p.startsWith(WEB) || !existsSync(p)) return route.fulfill({ status: 404, body: 'not found' });
    return route.fulfill({ status: 200, contentType: TYPES[extname(p)] ?? 'application/octet-stream', body: readFileSync(p) });
  });
  const pg = await ctx.newPage();
  pg.on('pageerror', (e) => problems.push(`${pg.url()}: ${e.message}`));
  return pg;
}

async function snap(pg, name) {
  // let fades finish (reduced motion keeps opacity transitions, ~150-300 ms)
  await sleep(400);
  // horizontal overflow check: nothing may be wider than the window
  const overflow = await pg.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
  if (overflow) problems.push(`${name}: horizontal overflow`);
  const file = join(OUT, `${name}.png`);
  await pg.screenshot({ path: file });
  shots.push(file);
}

async function wizard(theme, sizeName) {
  const size = SIZES[sizeName];
  const tag = `${theme}-${sizeName}`;
  // server path
  let pg = await page(theme, size);
  await pg.goto(`${ORIGIN}/settings.html?reset=1`);
  await pg.getByTestId('language-zh').click();
  await pg.waitForSelector('[data-testid=step-welcome]');
  await sleep(1500); // Live2D model load
  await snap(pg, `wizard-1-welcome-${tag}`);
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-mode]');
  await snap(pg, `wizard-2-mode-empty-${tag}`);
  await pg.click('[data-testid=mode-server]');
  await sleep(300);
  await snap(pg, `wizard-2-mode-picked-${tag}`);
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-server]');
  await pg.fill('[data-testid=server-url]', 'https://alice.example.com');
  await pg.fill('[data-testid=server-password]', 'wrong');
  await pg.click('[data-testid=server-test]');
  await pg.waitForSelector('[data-step=login][data-state=fail]');
  await snap(pg, `wizard-3-server-fail-${tag}`);
  await pg.fill('[data-testid=server-password]', 'secret');
  await pg.click('[data-testid=server-test]');
  await pg.waitForSelector('[data-step=ws][data-state=ok]');
  await snap(pg, `wizard-3-server-ok-${tag}`);
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-tools]');
  await pg.click('[data-testid=selftest-all]');
  await pg.waitForSelector('[data-testid=selftest-all]:not([disabled])', { timeout: 15000 });
  await snap(pg, `wizard-5-tools-${tag}`);
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-done]');
  await snap(pg, `wizard-6-done-server-${tag}`);
  await pg.context().close();

  // local path: hardware + models, download, honest ending
  pg = await page(theme, size);
  await pg.goto(`${ORIGIN}/settings.html?reset=1&mode=local&vram=24`);
  await pg.getByTestId('language-zh').click();
  await pg.waitForSelector('[data-testid=step-welcome]');
  await pg.click('[data-testid=next]');
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-local]');
  await pg.waitForSelector('[data-testid=tier-note]');
  await sleep(300);
  await snap(pg, `wizard-3-local-${tag}`);
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-download]');
  await snap(pg, `wizard-4-download-plan-${tag}`);
  await pg.click('[data-testid=license-fish-audio-research]');
  await pg.click('[data-testid=dl-start]');
  await sleep(1200);
  await snap(pg, `wizard-4-download-progress-${tag}`);
  await pg.click('[data-testid=dl-skip]').catch(() => undefined);
  await pg.waitForSelector('[data-testid=step-tools]');
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-done]');
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=not-ready]');
  await snap(pg, `wizard-6-done-local-not-ready-${tag}`);
  await pg.context().close();

  // api path
  pg = await page(theme, size);
  await pg.goto(`${ORIGIN}/settings.html?reset=1&mode=api`);
  await pg.getByTestId('language-zh').click();
  await pg.waitForSelector('[data-testid=step-welcome]');
  await pg.click('[data-testid=next]');
  await pg.click('[data-testid=next]');
  await pg.waitForSelector('[data-testid=step-api]');
  await pg.fill('[data-testid=api-llm-key]', 'sk-test-0000');
  await pg.click('[data-testid=api-llm-test]');
  await pg.locator('[data-testid=step-api] details > summary').click();
  await pg.fill('[data-testid=api-asr-key]', 'bad');
  await pg.click('[data-testid=api-asr-test]');
  await pg.waitForSelector('[data-testid=api-asr-result] .text-destructive', { timeout: 5000 });
  await snap(pg, `wizard-3-api-${tag}`);
  await pg.context().close();
}

const PAGES = ['overview', 'connection', 'audio', 'config', 'conversation', 'pet', 'tools', 'models', 'shortcuts', 'logs', 'about'];
async function settings(theme, sizeName) {
  const size = SIZES[sizeName];
  const tag = `${theme}-${sizeName}`;
  const pg = await page(theme, size);
  await pg.goto(`${ORIGIN}/settings.html?reset=1&setup=done&mode=server`);
  await pg.getByTestId('language-zh').click();
  await pg.waitForSelector('[data-testid=page-overview]');
  for (const p of PAGES) {
    await pg.click(`[data-testid=nav-${p}]`);
    await pg.waitForSelector(`[data-testid=page-${p}]`);
    if (p === 'tools') {
      await pg.click('[data-testid=selftest-all]');
      await pg.waitForSelector('[data-testid=selftest-all]:not([disabled])', { timeout: 15000 });
    }
    if (p === 'logs') await pg.click('[data-testid=error-list] li:nth-child(2) button');
    await sleep(250);
    await snap(pg, `settings-${p}-${tag}`);
  }
  await pg.context().close();
}

const PET_STATES = ['idle', 'listening', 'user', 'thinking', 'speaking', 'tool', 'error', 'offline', 'muted'];
async function pet(theme) {
  for (const [sizeName, size] of [['default', { width: 320, height: 440 }], ['min', { width: 220, height: 300 }]]) {
    for (const s of sizeName === 'min' ? ['speaking', 'tool'] : PET_STATES) {
      const pg = await page(theme, size);
      await pg.goto(`${ORIGIN}/pet.html?demo=${s}&still=1${s === 'speaking' ? '&hover=1' : ''}`);
      await pg.waitForSelector('[data-testid=status-ring]');
      await sleep(1800);
      // a desktop-ish backdrop behind the transparent window
      await pg.addStyleTag({ content: `html.transparent-page{background:${theme === 'dark' ? '#1e2430' : '#dfe6ee'} !important}` });
      await snap(pg, `pet-${s}-${sizeName}-${theme}`);
      await pg.context().close();
    }
  }
  const pg = await page(theme, { width: 320, height: 330 });
  await pg.goto(`${ORIGIN}/confirm.html?confirm=1&confirm2=1`);
  await pg.waitForSelector('[data-testid=confirm-card]');
  await sleep(400);
  await pg.addStyleTag({ content: `html.transparent-page{background:${theme === 'dark' ? '#1e2430' : '#dfe6ee'} !important}` });
  await snap(pg, `confirm-${theme}`);
  await pg.context().close();
}

for (const theme of THEMES) {
  for (const s of Object.keys(SIZES)) {
    await wizard(theme, s);
    await settings(theme, s);
  }
  await pet(theme);
}
await browser.close();
writeFileSync(join(OUT, 'index.json'), JSON.stringify({ count: shots.length, problems, shots: shots.map((s) => s.split('/').pop()) }, null, 1));
console.log(`${shots.length} screenshots in ${OUT}; problems: ${problems.length ? problems.join(' | ') : 'none'}`);
process.exit(problems.length ? 1 : 0);
