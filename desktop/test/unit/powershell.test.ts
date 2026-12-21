// PowerShell templates never carry user / model text: parameters only travel in ALICE_ARG_* environment variables.
import { describe, expect, it } from 'vitest';
import { buildPowerShellInvocation, MEDIA_VK, parsePsJson, PS_TEMPLATES, powershellPath, type PsTemplate } from '../../src/main/tools/powershell';

const NASTY = [`"; Remove-Item -Recurse C:\\ ; "`, `'); Start-Process calc; ('`, '$(Invoke-Expression "whoami")', '`n; exit 1', 'メモ帳 & del *', 'a"b\'c;d|e'];

describe('PowerShell templates', () => {
  it('the script is the constant template whatever the parameters are', () => {
    for (const t of Object.keys(PS_TEMPLATES) as PsTemplate[]) {
      const base = buildPowerShellInvocation(t, {});
      for (const v of NASTY) {
        const inv = buildPowerShellInvocation(t, { VK: v, REPEAT: v, NAME: v });
        expect(inv.args).toEqual(base.args);
        const script = Buffer.from(inv.args[inv.args.length - 1], 'base64').toString('utf16le');
        expect(script).toBe(PS_TEMPLATES[t]);
        expect(script).not.toContain(v);
        for (const a of inv.args) expect(a).not.toContain(v);
        expect(inv.env.ALICE_ARG_VK).toBe(v);
        expect(inv.env.ALICE_ARG_NAME).toBe(v);
      }
    }
  });

  it('uses -EncodedCommand with a non-interactive, profile-less PowerShell from System32', () => {
    const inv = buildPowerShellInvocation('probe', {}, { SystemRoot: 'C:\\Windows' });
    expect(inv.file).toBe(powershellPath({ SystemRoot: 'C:\\Windows' }));
    expect(inv.file).toMatch(/System32.WindowsPowerShell.v1\.0.powershell\.exe$/);
    expect(inv.args).toEqual(expect.arrayContaining(['-NoProfile', '-NonInteractive', '-EncodedCommand']));
    expect(inv.args.indexOf('-EncodedCommand')).toBe(inv.args.length - 2);
  });

  it('templates read parameters only through $env:ALICE_ARG_*', () => {
    expect(PS_TEMPLATES.media).toContain('$env:ALICE_ARG_VK');
    expect(PS_TEMPLATES.media).toContain('$env:ALICE_ARG_REPEAT');
    expect(PS_TEMPLATES.media).not.toMatch(/Invoke-Expression|iex\b|Start-Process|-Command/i);
  });

  it('rejects bad parameter names and values', () => {
    expect(() => buildPowerShellInvocation('media', { 'vk; rm': 1 })).toThrow(/name/);
    expect(() => buildPowerShellInvocation('media', { VK: 'a\0b' })).toThrow(/value/);
    expect(() => buildPowerShellInvocation('media', { VK: 'x'.repeat(5000) })).toThrow(/value/);
    expect(() => buildPowerShellInvocation('nope' as PsTemplate, {})).toThrow(/unknown template/);
  });

  it('media keys are a fixed whitelist of virtual-key codes', () => {
    expect(MEDIA_VK).toEqual({ play_pause: 0xb3, next: 0xb0, previous: 0xb1, volume_up: 0xaf, volume_down: 0xae, mute: 0xad });
  });

  it('parses the last JSON line of the output', () => {
    expect(parsePsJson('WARNING: x\n{"a":1}\n')).toEqual({ a: 1 });
    expect(parsePsJson('[{"n":"メモ帳","id":"x"}]')).toEqual([{ n: 'メモ帳', id: 'x' }]);
    expect(parsePsJson('nothing')).toBeNull();
  });
});
