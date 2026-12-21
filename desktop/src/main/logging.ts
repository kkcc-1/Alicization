// Log files under <userData>/logs (Windows: %APPDATA%\ALICE\logs):
//   main.log, renderer.log      electron-log, 5 MB each, 5 generations kept (main.log, main.1.log ... main.4.log)
//   errors.jsonl                every error (ErrorRecorder)
//   tools.jsonl                 every client tool call (ToolExecutor)
//   session-YYYYMMDD.jsonl      connection / reconnect / latency statistics (no conversation text unless enabled)
// Everything is redacted on the way out. Files older than 14 days are removed at start-up.
import { existsSync, readdirSync, renameSync, rmSync, statSync } from 'node:fs';
import { join } from 'node:path';
import log from 'electron-log/main';
import { redact } from '@shared/redact';
import { JsonlWriter } from './jsonl';

export const LOG_MAX_BYTES = 5 * 1024 * 1024;
export const LOG_GENERATIONS = 5;
export const RETENTION_DAYS = 14;

type ElectronLogger = typeof log;

export interface Loggers {
  main: ElectronLogger;
  renderer: ElectronLogger;
  logsDir: string;
}

/** Rotate a log file into <stem>.1.log ... <stem>.(n-1).log (oldest dropped). */
export function rotateGenerations(path: string, generations = LOG_GENERATIONS): void {
  const stem = path.replace(/\.log$/, '');
  const name = (i: number) => (i === 0 ? path : `${stem}.${i}.log`);
  const last = name(generations - 1);
  if (existsSync(last)) rmSync(last, { force: true });
  for (let i = generations - 2; i >= 0; i--) {
    if (existsSync(name(i))) renameSync(name(i), name(i + 1));
  }
}

function configure(logger: ElectronLogger, file: string): void {
  logger.transports.file.resolvePathFn = () => file;
  logger.transports.file.maxSize = LOG_MAX_BYTES;
  logger.transports.file.archiveLogFn = (old) => {
    try {
      rotateGenerations(old.path);
    } catch {
      /* keep logging into the full file rather than crash */
    }
  };
  logger.transports.file.format = '[{y}-{m}-{d} {h}:{i}:{s}.{ms}] [{level}]{scope} {text}';
  logger.transports.console.level = process.env.ALICE_LOG_CONSOLE ? 'debug' : 'warn';
  logger.hooks.push((message) => {
    message.data = message.data.map((d: unknown) => redact(d));
    return message;
  });
}

export function setupLogging(logsDir: string): Loggers {
  const renderer = log.create({ logId: 'renderer' }) as ElectronLogger;
  configure(log, join(logsDir, 'main.log'));
  configure(renderer, join(logsDir, 'renderer.log'));
  return { main: log, renderer, logsDir };
}

/** Delete log / dump files older than `days` (by mtime). Returns the removed file names. */
export function sweepOldFiles(dirs: string[], days = RETENTION_DAYS, now = Date.now()): string[] {
  const removed: string[] = [];
  const cutoff = now - days * 24 * 3600 * 1000;
  for (const dir of dirs) {
    if (!existsSync(dir)) continue;
    for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      try {
        const st = statSync(p);
        if (!st.isFile()) continue;
        if (st.mtimeMs < cutoff) {
          rmSync(p, { force: true });
          removed.push(name);
        }
      } catch {
        /* raced with another writer */
      }
    }
  }
  return removed;
}

export function dayStamp(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}`;
}

/** session-YYYYMMDD.jsonl, re-opened when the date changes. */
export class SessionLog {
  private writer: JsonlWriter | null = null;
  private day = '';
  sessionId: string | null = null;

  constructor(private readonly logsDir: string) {}

  write(event: string, data: Record<string, unknown> = {}): void {
    const d = dayStamp();
    if (d !== this.day || !this.writer) {
      this.day = d;
      this.writer = new JsonlWriter(join(this.logsDir, `session-${d}.jsonl`));
    }
    if (typeof data.session_id === 'string') this.sessionId = data.session_id;
    this.writer.append({ ts: new Date().toISOString(), event, ...data });
  }
}
