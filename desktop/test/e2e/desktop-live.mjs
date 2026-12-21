// Real V28 round trip. Opt-in only: isolated profile with a verified key,
// generated speech fixture, no physical microphone. One billable Flash turn.
import { launchElectron, windowByUrl, waitFor } from './lib.mjs';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';

for (const key of ['ALICE_LIVE_HOME','ALICE_TEST_PROFILE','ALICE_TEST_WAV']) {
  assert(process.env[key] && existsSync(process.env[key]), 'Set ' + key);
}
const profile = resolve(process.env.ALICE_TEST_PROFILE);
const fixture = resolve(process.env.ALICE_TEST_WAV);
const app = await launchElectron({userData:profile, env:{ ALICE_TEST_HOOKS:'1' },
  extraArgs:['--mute-audio','--use-file-for-fake-audio-capture='+fixture+'%noloop']});
try {
  const page = await windowByUrl(app,'settings.html');
  const el = id => page.getByTestId(id);
  await el('language-zh').click();
  await el('live-panel').waitFor();
  const preferences = await page.evaluate(async () => (await window.alice.config.get()).conversation);
  const status = () => page.evaluate(() => window.alice.live.status());
  assert.equal((await status()).saved, true);
  await page.waitForTimeout(750);
  await page.screenshot({path:join(profile,'live-start.png'),scale:'css'});
  assert.equal(await page.locator('input[type=password]').count(),1);
  await el('companion-start').click();
  let last;
  const result=await waitFor(async()=>{
    const s=await status();
    if(s.stage!==last)console.log('stage',s.stage,s.component??'',s.free??'');
    last=s.stage;
    return ['ready','failed'].includes(s.stage) && s;
  },{timeout:680000,interval:750,what:'V28'});
  assert.equal(result.stage,'ready');
  const pet=await windowByUrl(app,'pet.html');
  const cfg=await page.evaluate(()=>window.alice.config.get());
  assert.ok(cfg.server.live && cfg.mode==='server' && cfg.conversation.brain==='flash');
  for (const field of ['inputLanguage', 'replyLanguage', 'ttsEmotion']) {
    assert.equal(cfg.conversation[field], preferences[field], field);
  }
  await waitFor(()=>pet.evaluate(()=>window.__alicePet?.sessionId()),{timeout:35000,what:'WebSocket session'});
  const created=await pet.evaluate(()=>window.__alicePet.createdEvent());
  console.log('session',created.protocol,created.brains?.default,created.brains?.current);
  await page.screenshot({path:join(profile,'live-desk.png'),scale:'css'});
  const received=await waitFor(()=>pet.evaluate(()=>window.__alicePet.records().some(r=>
    r.rendered>0 && r.finalSent && !r.cancelled && r.text?.length)),{timeout:90000,what:'completed synthesized audio'}).catch(()=>false);
  console.log('test input count, reply lengths, samples',await pet.evaluate(()=> [window.__alicePet.users().length,window.__alicePet.records().map(r=>[r.text?.length,r.rendered,r.status])]));
  assert.ok(received);
  assert.ok(await pet.evaluate(()=>window.__alicePet.users().some(u=>u.text?.trim())));
  assert.equal(created.brains.current, 'flash');
  await el('companion-stop').click();
  await waitFor(()=>pet.isClosed(),{timeout:10000,what:'microphone closed'});
  console.log('PASS V28 local WebSocket, audio input, DeepSeek Flash, rendered PCM, stop');
}finally{await app.close()}
