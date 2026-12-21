import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { launchElectron, startFakeServer, testPort, waitFor, windowByUrl, WORK, sleep } from './lib.mjs';

const userData = join(WORK,'pet-size-'+Date.now());
mkdirSync(userData, {recursive:true});
const fake = await startFakeServer(testPort(32), ['--password','']);
const boot = () => launchElectron({ userData, extraArgs:['--settings','--mute-audio','--use-angle=swiftshader','--enable-unsafe-swiftshader'] });
let app;
const bounds = () => app.evaluate(({BrowserWindow}) => BrowserWindow.getAllWindows().find(w => w.webContents.getURL().includes('pet.html'))?.getBounds());
async function width(test) {
  await waitFor(async () => {
    const b = await bounds();
    if (!test(b?.width)) throw Error(JSON.stringify(b));
    return true;
  }, {what:'pet bounds', timeout:9000});
  console.log('pet', await bounds());
}
try {
  writeFileSync(join(userData,'config.json'),JSON.stringify({mode:'server',setupComplete:true,general:{language:'zh'},server:{url:fake.base}}));
  app = await boot();
  const pet = await windowByUrl(app,'pet.html');
  const settings = await windowByUrl(app,'settings.html');
  await settings.getByTestId('nav-about').click();
  await settings.getByTestId('fish-credit').waitFor();
  await settings.screenshot({path:join(userData,'about.png')});
  await settings.getByTestId('nav-pet').click();
  console.log('initial', await bounds(), await app.evaluate(({screen})=>screen.getPrimaryDisplay().workArea));
  await settings.getByTestId('pet-scale').fill('125');
  await width(v=>Math.abs(v-400)<=2);
  assert.ok(Math.abs((await bounds()).height-550)<=2);
  await settings.screenshot({path:join(userData,'pet-settings.png')});
  await pet.getByTestId('pet').waitFor();
  await pet.locator('.cursor-grab').first().dispatchEvent('wheel',{deltaY:120,ctrlKey:true});
  await width(v=>Math.abs(v-384)<=3);
  await pet.mouse.move(100,100);
  const grip = pet.getByTestId('pet-grip');
  await grip.waitFor({timeout:6000});
  await pet.screenshot({path:join(userData,'pet.png'),omitBackground:true});
  await grip.press('ArrowUp');
  await width(v=>Math.abs(v-400)<=3);
  await pet.mouse.move(24,24);
  await pet.mouse.down();
  await pet.mouse.move(62,50);
  await pet.mouse.up();
  await width(v=>v>320 && v<399);
  await sleep(800);
  const saved = await bounds();
  await app.close();
  app = await boot();
  await windowByUrl(app,'pet.html');
  await width(v=>Math.abs(v-saved.width)<=2);
  assert.ok(Math.abs((await bounds()).height-saved.height)<=2);
  console.log('PASS real pet window, slider, Ctrl-wheel, keyboard, drag and restart',userData);
} finally { await app?.close().catch(()=>{}); fake.stop(); }
