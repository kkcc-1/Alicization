// Shared helpers for the end-to-end / screenshot scripts: paths, fake server, Electron launch (headless ozone +
// SwiftShader, no Xvfb needed), Chromium launch for the browser-mock build.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { _electron, chromium } from 'playwright-core';

export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const WORK = process.env.ALICE_TEST_DIR ?? join(ROOT, 'out', 'test-work');

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Test ports: ALICE_TEST_PORT_BASE (default 18970) + offset; see test/unit/helpers.ts for the offsets. */
export function testPort(offset) {
  const base = Number(process.env.ALICE_TEST_PORT_BASE ?? 18970);
  return (Number.isFinite(base) ? base : 18970) + offset;
}

/**
 * Headless test machines often lack CJK fonts. ALICE_TEST_FONT_DIR (a folder with e.g. Noto Sans CJK SC) is added
 * through a private fontconfig file for the browsers started by the tests only; the app never ships a font.
 */
export function testFontEnv() {
  const dir = process.env.ALICE_TEST_FONT_DIR;
  if (!dir || !existsSync(dir)) return {};
  mkdirSync(WORK, { recursive: true });
  const conf = join(WORK, 'fonts.conf');
  writeFileSync(
    conf,
    `<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>\n  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>\n  <dir>${dir}</dir>\n  <cachedir>${join(WORK, 'fontcache')}</cachedir>\n</fontconfig>\n`,
  );
  return { FONTCONFIG_FILE: conf };
}

export async function waitFor(fn, { timeout = 20000, interval = 150, what = 'condition' } = {}) {
  const t0 = Date.now();
  let last;
  while (Date.now() - t0 < timeout) {
    try {
      last = await fn();
      if (last) return last;
    } catch (e) {
      last = e;
    }
    await sleep(interval);
  }
  throw new Error(`timed out waiting for ${what} (last: ${last instanceof Error ? last.message : JSON.stringify(last)?.slice(0, 300)})`);
}

export async function startFakeServer(port, extra = []) {
  const proc = spawn(process.execPath, [join(ROOT, 'test/fake-server/server.mjs'), '--port', String(port), ...extra], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((res, rej) => {
    proc.stdout.on('data', (d) => String(d).includes('fake server on') && res());
    proc.on('exit', (c) => rej(new Error(`fake server exited ${c}`)));
  });
  const base = `http://127.0.0.1:${port}`;
  return {
    base,
    proc,
    state: async () => (await fetch(`${base}/__test/state`)).json(),
    post: async (path) => (await fetch(`${base}${path}`, { method: 'POST' })).json(),
    stop: () => proc.kill('SIGTERM'),
  };
}

export function electronPath() {
  return process.env.ALICE_TEST_EXE || join(ROOT, 'node_modules/electron/dist', process.platform === 'win32' ? 'electron.exe' : 'electron');
}

export const HEADLESS_ARGS = [
  '--no-sandbox',
  '--ozone-platform=headless',
  '--ozone-override-screen-size=1920,1080',
  '--use-gl=angle',
  '--use-angle=swiftshader',
  '--enable-unsafe-swiftshader',
  '--use-fake-device-for-media-stream',
  '--use-fake-ui-for-media-stream',
  '--autoplay-policy=no-user-gesture-required',
];

export async function launchElectron({ userData, env = {}, extraArgs = [] }) {
  mkdirSync(userData, { recursive: true });
  // Forcing SwiftShader disables WebGL on Apple Silicon. Keep the system Metal backend.
  if (process.platform === 'darwin') {
    extraArgs = extraArgs.filter(arg => !['--use-angle=swiftshader', '--enable-unsafe-swiftshader'].includes(arg));
  }
  return _electron.launch({
    executablePath: electronPath(),
    args: [...(process.env.ALICE_TEST_EXE ? [] : [ROOT]), ...(process.platform === 'linux' ? HEADLESS_ARGS : HEADLESS_ARGS.slice(-3)), ...extraArgs],
    cwd: ROOT,
    env: { ...process.env, ...testFontEnv(), ALICE_USER_DATA: userData, ALICE_LOG_CONSOLE: '', ALICE_NO_TRAY: '1', ...env },
    timeout: 60000,
  });
}

/** A Playwright-managed Chromium (ALICE_CHROMIUM overrides; otherwise the newest chromium-* under PLAYWRIGHT_BROWSERS_PATH). */
export function chromiumPath() {
  if (process.env.ALICE_CHROMIUM) return process.env.ALICE_CHROMIUM;
  const base = process.env.PLAYWRIGHT_BROWSERS_PATH ?? join(homedir(), '.cache', 'ms-playwright');
  const dirs = existsSync(base) ? readdirSync(base).filter((d) => /^chromium-\d+$/.test(d)).sort() : [];
  for (const d of dirs.reverse()) {
    const p = join(base, d, 'chrome-linux64', 'chrome');
    if (existsSync(p)) return p;
  }
  throw new Error(`no Playwright Chromium under ${base} (set ALICE_CHROMIUM)`);
}

export async function launchChromium() {
  return chromium.launch({
    executablePath: chromiumPath(),
    env: { ...process.env, ...testFontEnv() },
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--autoplay-policy=no-user-gesture-required'],
  });
}

export async function windowByUrl(app, part, timeout = 20000) {
  return waitFor(() => app.windows().find((w) => w.url().includes(part)), { timeout, what: `window ${part}` });
}
