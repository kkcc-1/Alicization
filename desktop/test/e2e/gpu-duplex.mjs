// Opt-in live test. Supply a continuous voice track with at least one
// mid-reply interruption, a follow-up, and a verified real API profile.
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { existsSync, readFileSync } from 'node:fs';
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
  const el = id => page.getByTestId(id);
  await el('live-start').waitFor({ timeout: 210000 });
  const info = await page.evaluate(() => window.alice.api.gpu());
  assert.equal(info.asr, 'cuda:0');
  assert.equal(info.tts, 'cuda:0');
  assert(info.duplex);
  const wav = readFileSync(fixture);
  const fmt = wav.indexOf('fmt '), data = wav.indexOf('data');
  assert(fmt >= 0 && data > fmt && wav.readUInt16LE(fmt + 8) === 1);
  const length = wav.readUInt32LE(data + 4) / wav.readUInt32LE(fmt + 16);
  console.log('Ready', info.gpu, 'fixture seconds', length);
  await page.evaluate(() => {
    window.record = { sessions: 0, cancelled: 0, errors: 0, answers: [], delays: [], models: [] };
    window.alice.api.onLive(e => {
      const r = window.record;
      if (e.kind === 'open') r.sessions++;
      if (e.kind === 'playback.cancel') r.cancelled++;
      if (e.kind === 'failure' || e.kind === 'error') r.errors++;
      if (e.kind === 'transcript') console.log('ASR', e.text);
      if (e.kind === 'response.done') r.answers.push(e.text);
      if (e.kind === 'timing') r.models.push(e.model);
    });
    new MutationObserver(() => {
      const el = document.querySelector('[data-testid=voice-latency]');
      if (el && !el.dataset.seen) {
        el.dataset.seen = '1';
        window.record.delays.push(Number(el.textContent.match(/(\d+) ms/)[1]));
      }
    }).observe(document.querySelector('[data-testid=chat]'), { subtree: true, childList: true });
  });
  page.on('console', e => { if (e.text().startsWith('ASR ')) console.log(e.text()); });
  await el('live-start').click();
  await el('live-end').waitFor();
  await page.waitForFunction(() => window.record.sessions === 1, undefined, { timeout: 5000 });
  console.log('Microphone open');
  await page.waitForTimeout(length * 1000 + 1100);
  const record = await page.evaluate(() => window.record);
  console.log(JSON.stringify(record));
  assert.equal(record.sessions, 1);
  assert.equal(record.errors, 0);
  assert(record.cancelled > 0);
  assert(record.models.some(m => /^deepseek-flash/.test(m)));
  assert(record.delays.length >= Number(process.env.ALICE_EXPECT_REPLIES || 2));
  await el('live-end').click();
  await el('live-start').waitFor();
  await el('live-start').click();
  await page.waitForFunction(() => window.record.sessions === 2);
  await el('live-end').click();
  await el('live-start').waitFor();
  console.log('PASS continuous microphone, playback interruption, stop, reopen');
} finally { await app.close().catch(() => {}); }
