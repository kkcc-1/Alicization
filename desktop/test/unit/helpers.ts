import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

/** A fresh temp dir under $TMPDIR (the test scripts point TMPDIR inside the workspace). */
export function tempDir(prefix = 'alice-'): string {
  return mkdtempSync(join(process.env.ALICE_TEST_TMP ?? tmpdir(), prefix));
}

/**
 * Test ports: base + offset (base 18970 unless ALICE_TEST_PORT_BASE is set, e.g. 18730 when another project on the
 * machine already listens in 18970-18979). Offsets: 1 / 2 config-status unit test, 4 / 5 e2e fake servers (current /
 * old), 7 downloader, 8 / 9 server-client.
 */
export function testPort(offset: number): number {
  const base = Number(process.env.ALICE_TEST_PORT_BASE ?? 18970);
  return (Number.isFinite(base) ? base : 18970) + offset;
}
