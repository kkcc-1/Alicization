// Append-only JSONL files (errors.jsonl, tools.jsonl, session-YYYYMMDD.jsonl). Every record is redacted before it is
// serialised; a file that grows past `maxBytes` is renamed to <name>.<n>.jsonl (kept by the retention sweep).
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, statSync } from 'node:fs';
import { dirname } from 'node:path';
import { redact } from '@shared/redact';

export class JsonlWriter {
  private size = -1;

  constructor(
    readonly path: string,
    private readonly maxBytes = 5 * 1024 * 1024,
  ) {}

  append(record: Record<string, unknown>): void {
    const line = JSON.stringify(redact(record)) + '\n';
    try {
      mkdirSync(dirname(this.path), { recursive: true });
      if (this.size < 0) this.size = existsSync(this.path) ? statSync(this.path).size : 0;
      if (this.size + line.length > this.maxBytes && this.size > 0) this.rotate();
      appendFileSync(this.path, line, 'utf8');
      this.size += Buffer.byteLength(line);
    } catch {
      // logging must never throw into the caller
    }
  }

  private rotate(): void {
    let n = 1;
    const stem = this.path.replace(/\.jsonl$/, '');
    while (existsSync(`${stem}.${n}.jsonl`)) n++;
    renameSync(this.path, `${stem}.${n}.jsonl`);
    this.size = 0;
  }

  /** Last `n` parsed records (bad lines skipped). */
  tail(n: number): Record<string, unknown>[] {
    if (!existsSync(this.path)) return [];
    let text: string;
    try {
      const st = statSync(this.path);
      const max = 2 * 1024 * 1024;
      const buf = readFileSync(this.path);
      text = (st.size > max ? buf.subarray(buf.length - max) : buf).toString('utf8');
    } catch {
      return [];
    }
    const out: Record<string, unknown>[] = [];
    for (const line of text.split('\n').slice(-n - 1)) {
      if (!line.trim()) continue;
      try {
        out.push(JSON.parse(line) as Record<string, unknown>);
      } catch {
        /* partial first line after the cut */
      }
    }
    return out.slice(-n);
  }
}
