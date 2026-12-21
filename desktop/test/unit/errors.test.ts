import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { clearRegisteredSecrets, registerSecret } from '@shared/redact';
import { ErrorRecorder } from '../../src/main/errors';
import { JsonlWriter } from '../../src/main/jsonl';
import { tempDir } from './helpers';

const meta = { appVersion: '0.1.0', os: 'test-os', sessionId: () => 'sess-x' };

describe('errors.jsonl', () => {
  it('writes one line per error with every field, redacted', () => {
    const dir = tempDir();
    const path = join(dir, 'errors.jsonl');
    registerSecret('super-secret-pw');
    const mirrored: string[] = [];
    const rec = new ErrorRecorder(new JsonlWriter(path), meta, (r) => mirrored.push(r.message));
    rec.record({ source: 'login', code: 'bad_password', message: 'login failed with super-secret-pw', context: { url: 'https://h/x?token=abc', password: 'p' } });
    rec.fromError('tool', new Error('boom Bearer abcdefghijk'), 'desktop_media');
    const lines = readFileSync(path, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    expect(lines).toHaveLength(2);
    for (const k of ['ts', 'level', 'source', 'code', 'message', 'stack', 'context', 'app_version', 'os', 'session_id']) expect(lines[0]).toHaveProperty(k);
    expect(lines[0].source).toBe('login');
    expect(lines[0].session_id).toBe('sess-x');
    expect(JSON.stringify(lines)).not.toContain('super-secret-pw');
    expect(JSON.stringify(lines)).not.toContain('token=abc');
    expect(lines[0].context.password).toBe('***');
    expect(lines[1].stack).toContain('Error');
    expect(lines[1].message).not.toContain('abcdefghijk');
    expect(mirrored).toHaveLength(2);
    clearRegisteredSecrets();
  });

  it('unknown sources fall back to main; the ring keeps the newest 200, newest first, and reloads from disk', () => {
    const dir = tempDir();
    const path = join(dir, 'errors.jsonl');
    const rec = new ErrorRecorder(new JsonlWriter(path), meta);
    for (let i = 0; i < 230; i++) rec.record({ source: (i === 0 ? 'nope' : 'ws') as never, message: `e${i}` });
    const recent = rec.recent();
    expect(recent).toHaveLength(200);
    expect(recent[0].message).toBe('e229');
    const again = new ErrorRecorder(new JsonlWriter(path), meta);
    expect(again.recent()[0].message).toBe('e229');
    const first = JSON.parse(readFileSync(path, 'utf8').split('\n')[0]);
    expect(first.source).toBe('main');
  });

  it('jsonl rotates when the file grows past its limit', () => {
    const dir = tempDir();
    const w = new JsonlWriter(join(dir, 'tools.jsonl'), 300);
    for (let i = 0; i < 20; i++) w.append({ i, pad: 'x'.repeat(40) });
    expect(readFileSync(join(dir, 'tools.1.jsonl'), 'utf8').length).toBeGreaterThan(0);
    expect(w.tail(3).at(-1)?.i).toBe(19);
  });
});
