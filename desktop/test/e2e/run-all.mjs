#!/usr/bin/env node
// `npm run test:e2e`: every Electron end-to-end script in turn (needs `npm run build` first). Exit 1 if any fails.
import { spawnSync } from 'node:child_process';
import { join } from 'node:path';
import { ROOT } from './lib.mjs';

const scripts = ['language-electron.mjs', 'compact-settings.mjs', 'character-library.mjs', 'electron-e2e.mjs', 'api-session.mjs', 'api-providers.mjs', 'check-config-e2e.mjs', 'live-config.mjs', 'assistant-livliv-agents.mjs', 'windows-assistant-check.mjs'];
let failed = 0;
for (const s of scripts) {
  console.log(`\n=== ${s}`);
  const r = spawnSync(process.execPath, [join(ROOT, 'test', 'e2e', s)], { stdio: 'inherit', cwd: ROOT, env: process.env });
  if (r.status !== 0) failed++;
}
console.log(`\n${scripts.length - failed}/${scripts.length} e2e scripts passed`);
process.exit(failed ? 1 : 0);
