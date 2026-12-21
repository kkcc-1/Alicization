#!/usr/bin/env node
// Build the Windows packages (NSIS installer + zip, x64) with electron-builder - also on Linux / macOS without wine.
//
// electron-builder makes the NSIS uninstaller by compiling a stub installer and RUNNING it (under wine off Windows).
// On macOS Catalina+ it instead extracts the uninstaller from the stub with its own pure-JS reader
// (app-builder-lib nsisUtil.UninstallerReader). We take that same path on Linux by answering its platform check,
// so no wine is needed. The pinned builder edits the Windows icon and version resources with resedit.
import { createRequire } from 'node:module';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const root = join(dirname(fileURLToPath(import.meta.url)), '..');

if (process.platform !== 'win32') {
  const macosVersion = require(join(root, 'node_modules/app-builder-lib/out/util/macosVersion.js'));
  macosVersion.isMacOsCatalina = () => true;
}

const { build, Platform, Arch } = require('electron-builder');
const sign = process.env.ALICE_SIGN_WINDOWS === '1';
const files = await build({
  projectDir: root,
  config: {
    extends: join(root, 'electron-builder.yml'),
    ...(process.env.ALICE_DIST_DIR ? { directories: { output: process.env.ALICE_DIST_DIR } } : {}),
    ...(sign ? { forceCodeSigning: true, win: { signExecutable: true } } : {}),
  },
  targets: Platform.WINDOWS.createTarget(['nsis', 'zip'], Arch.x64),
  publish: 'never',
});
console.log(files.map((f) => `  ${f}`).join('\n'));
if (process.env.ALICE_PUBLISH_LOCAL === '1') {
  const zip = files.find(f => f.endsWith('-win-x64.zip'));
  if (!zip) throw Error('No Windows ZIP produced');
  const tool = join(root, 'scripts/updates.mjs');
  execFileSync(process.execPath, [tool, 'publish', zip, process.env.ALICE_RELEASE_NOTES || ''], { stdio: 'inherit' });
  if (process.env.ALICE_PUSH_UPDATE === '1') execFileSync(process.execPath, [tool, 'push'], { stdio: 'inherit' });
}
