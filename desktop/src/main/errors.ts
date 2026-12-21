// errors.jsonl: one line per error {ts, level, source, code, message, stack, context, app_version, os, session_id}.
// Keeps the last 200 in memory for the "日志与诊断" page (seeded from the file at start-up).
import type { ErrorRecord, ErrorSource, ReportedError } from '@shared/api';
import { redact, redactString, truncateDeep } from '@shared/redact';
import { JsonlWriter } from './jsonl';

const SOURCES: ErrorSource[] = ['main', 'settings', 'pet', 'confirm', 'ws', 'login', 'download', 'tool', 'engine'];
const RING = 200;

export interface ErrorMeta {
  appVersion: string;
  os: string;
  sessionId: () => string | null;
}

export class ErrorRecorder {
  private ring: ErrorRecord[] = [];
  private listeners = new Set<(r: ErrorRecord) => void>();

  constructor(
    private readonly writer: JsonlWriter,
    private readonly meta: ErrorMeta,
    private readonly mirror?: (r: ErrorRecord) => void,
  ) {
    for (const r of writer.tail(RING)) this.ring.push(r as unknown as ErrorRecord);
  }

  record(e: ReportedError): ErrorRecord {
    const rec: ErrorRecord = {
      ts: new Date().toISOString(),
      level: e.level === 'warn' || e.level === 'fatal' ? e.level : 'error',
      source: SOURCES.includes(e.source) ? e.source : 'main',
      code: e.code ? String(e.code).slice(0, 80) : null,
      message: redactString(String(e.message ?? '').slice(0, 2000)),
      stack: e.stack ? redactString(String(e.stack).slice(0, 8000)) : null,
      context: e.context ? (truncateDeep(redact(e.context), 500) as Record<string, unknown>) : null,
      app_version: this.meta.appVersion,
      os: this.meta.os,
      session_id: this.meta.sessionId(),
    };
    this.writer.append(rec as unknown as Record<string, unknown>);
    this.ring.push(rec);
    if (this.ring.length > RING) this.ring.splice(0, this.ring.length - RING);
    this.mirror?.(rec);
    for (const l of this.listeners) l(rec);
    return rec;
  }

  /** Convenience for caught exceptions. */
  fromError(source: ErrorSource, err: unknown, code?: string, context?: Record<string, unknown>): ErrorRecord {
    const e = err instanceof Error ? err : new Error(typeof err === 'string' ? err : JSON.stringify(err));
    return this.record({ source, code: code ?? (e as NodeJS.ErrnoException).code ?? e.name, message: e.message, stack: e.stack ?? null, context });
  }

  recent(): ErrorRecord[] {
    return [...this.ring].reverse();
  }

  clearView(): void {
    this.ring = [];
  }

  onRecord(cb: (r: ErrorRecord) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }
}
