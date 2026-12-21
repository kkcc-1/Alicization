import { describe, expect, it } from 'vitest';
import { generateKeyPairSync, sign } from 'node:crypto';
import { writeFileSync, mkdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { feedUrl, newer, treeDigest, verifyRelease, MAX_ZIP } from '../../src/main/update-format';
import { applyConfigPatch, defaultConfig, LIVE_AGENT_ORIGIN, petSize } from '@shared/config';
import { tempDir } from './helpers';
import { activeUpdate } from '../../src/main/updates';

it('requires fresh desktop consent after disabling the agent or removing the last workspace', () => {
  const cfg = applyConfigPatch(defaultConfig('test'), {
    mode:'server', server:{live:true}, agents:{enabled:true,trustedServer:LIVE_AGENT_ORIGIN, workspaces:['work'],computerUse:true}
  });
  expect(cfg.agents.computerUse).toBe(true);
  for (const agents of [{enabled:false}, {workspaces:[]}, {backends:{codex:{enabled:false}}}])
    expect(applyConfigPatch(cfg, {agents}).agents.computerUse).toBe(false);
});

const pair = generateKeyPairSync('ed25519');
const publicKey = pair.publicKey.export({type:'spki',format:'pem'}).toString();
function signed(override: Record<string, unknown> = {}) {
  const body = JSON.stringify({product:'alice-win-x64', version:'0.3.4',revision:42,size:123,sha256:'a'.repeat(64),
    tree:'b'.repeat(64),notes:'New',push:true,...override});
  return JSON.stringify({ body, signature: sign(null, Buffer.from(body), pair.privateKey).toString('base64') });
}

describe('Windows update integrity', () => {
  it('keeps the original client when activation data is damaged', () => {
    const root = tempDir();
    writeFileSync(join(root, 'active.json'), signed());
    expect(activeUpdate(root,'0.3.3')).toBeNull();
  });
  if (process.env.ALICE_TEST_UPDATE_ROOT) {
    it('resolves the activated Windows E2E package from an older shortcut only', () => {
      const root = process.env.ALICE_TEST_UPDATE_ROOT!;
      const active = verifyRelease(readFileSync(join(root,'active.json'),'utf8'));
      expect(activeUpdate(root,'0.3.3')).toBe(join(root,active.sha256,'ALICE.exe'));
      expect(activeUpdate(root,active.version)).toBeNull();
    });
  }
  it('accepts only a signed, bounded release from the trusted key', () => {
    expect(verifyRelease(signed(),publicKey).version).toBe('0.3.4');
    expect(() => verifyRelease(signed())).toThrow();
    expect(() => verifyRelease(signed().replace('New','Spoof'),publicKey)).toThrow();
    for (const override of [{version:'0.3.4-beta'}, {product:'other'}, {sha256:'../abc'}, {size:MAX_ZIP+1}, {revision:-1}]) {
      expect(() => verifyRelease(signed(override),publicKey)).toThrow();
    }
  });
  it('compares numbers, rejects downgrade and refuses insecure or credentialed URLs', () => {
    expect(newer('0.3.10','0.3.9')).toBe(true);
    expect(newer('0.3.1','0.3.2')).toBe(false);
    expect(newer('0.3.2','0.3.2')).toBe(false);
    expect(feedUrl('http://127.0.0.1:21456')).toBe('http://127.0.0.1:21456/');
    expect(feedUrl('https://updates.example.org/v1')).toBe('https://updates.example.org/v1/');
    for (const u of ['http://updates.example.org','file:///abc','https://user:secret@example.org','https://example.org/?q=1']) {
      expect(() => feedUrl(u)).toThrow();
    }
  });
  it('checks the whole extracted tree including unexpected files and changed contents', () => {
    const root = tempDir();
    mkdirSync(join(root,'resources'),{recursive:true});
    const path = join(root,'resources','test.dat');
    writeFileSync(path,'one');
    const initial = treeDigest(root);
    writeFileSync(path,'two');
    expect(treeDigest(root)).not.toBe(initial);
    writeFileSync(path,'one');
    expect(treeDigest(root)).toBe(initial);
    writeFileSync(join(root,'extra.dll'),'extra');
    expect(treeDigest(root)).not.toBe(initial);
  });
});

it('requires separate opt-in when crossing the boundary between a server and local Live', () => {
  const cfg = defaultConfig('desk-test0000-0000-000000000000');
  const server = applyConfigPatch(cfg,{agents:{enabled:true,trustedServer:cfg.server.url}});
  expect(server.agents.enabled).toBe(true);
  const live = applyConfigPatch(server,{server:{live:true}});
  expect(live.agents.enabled).toBe(false);
  const allowed = applyConfigPatch(live,{agents:{enabled:true,trustedServer:LIVE_AGENT_ORIGIN}});
  expect(allowed.agents.enabled).toBe(true);
  expect(applyConfigPatch(allowed,{server:{live:false}}).agents.enabled).toBe(false);
});
it('scales the character proportionally within its window bounds', () => {
  expect(petSize(125)).toEqual({width:400,height:550});
  expect(petSize(-10)).toEqual({width:221,height:304});
  expect(petSize(999)).toEqual({width:698,height:959});
});
