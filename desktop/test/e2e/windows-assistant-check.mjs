import { join } from 'node:path';
import { startLab } from '../fake-server/windows-assistant-check.mjs';
import { launchElectron, waitFor, windowByUrl, WORK } from './lib.mjs';
const results = [];
const lab = await startLab(WORK, message => { console.log(message); results.push(message); });
let app;
try {
  app = await launchElectron({ userData: lab.profile, extraArgs: ['--settings'] });
  const pet = await windowByUrl(app, 'pet.html');
  await waitFor(() => results.some(m => m.startsWith('READY')), { what: 'lab ready' });
  lab.input('1');
  await pet.locator('[data-mood=joy]').waitFor();
  await pet.getByText(/10:30/).waitFor();
  lab.input('2');
  await pet.locator('[data-mood=neutral]').waitFor();
  const decisions = () => results.filter(m => ['DENIED','ALLOW_ONCE','NO_DECISION'].includes(m));
  const expected = [];
  const accept = process.argv.includes('--accept-fixtures');
  for (const answer of (accept ? ['allow','allow','allow'] : ['deny','allow','deny'])) {
    lab.input('3');
    const confirm = await windowByUrl(app, 'confirm.html');
    const card = confirm.locator('[data-testid=confirm-card]');
    await card.waitFor();
    if (expected.length === 2) {
      const settings = await windowByUrl(app, 'settings.html');
      await settings.evaluate(async () => {
        const cfg = await window.alice.config.get();
        await window.alice.config.update({ audio: { echoCancellation: !cfg.audio.echoCancellation } });
      });
      await waitFor(() => pet.isClosed() && results.filter(m => m.startsWith('READY')).length >= 3, { what: 'audio restart' });
      console.log('PASS permission remains available after AEC restart');
    } else if (expected.length === 1) {
      lab.input('4');
      await waitFor(() => results.filter(m => m.startsWith('READY')).length >= 2, { what: 'lab reconnect' });
    }
    if (accept) {
      await card.screenshot({ path: join(WORK, 'accept-' + (expected.length + 1) + '.png') });
      console.log('CLICK', expected.length + 1, await card.getByTestId('confirm-allow').innerText());
    }
    await card.locator('[data-testid=confirm-' + answer + ']').click();
    expected.push(answer === 'deny' ? 'DENIED' : 'ALLOW_ONCE');
    await waitFor(() => decisions().length >= expected.length, { what: expected.join(', ') });
    if (decisions().join() !== expected.join()) throw Error('Unexpected replay: ' + decisions().join());
    await card.waitFor({ state: 'hidden' });
    if (accept) {
      const livePet = await windowByUrl(app, 'pet.html');
      await livePet.getByText(/模拟任务已获单次授权/).waitFor({ timeout: 4000 }).catch(() => {});
      await livePet.screenshot({ path: join(WORK, 'accepted-' + expected.length + '.png') });
    }
  }
  console.log('PASS local acceptance kit including disconnect during pending permission');
} finally {
  await app?.close().catch(() => {});
  lab.close();
}
