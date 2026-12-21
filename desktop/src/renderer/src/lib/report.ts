// Uncaught errors / unhandled rejections of a renderer go to errors.jsonl through the bridge.
import type { ErrorSource } from '@shared/api';
import { alice } from '../bridge';

export function installErrorReporting(source: ErrorSource): void {
  window.addEventListener('error', (e) => {
    alice().logs.report({
      source,
      code: 'uncaught_error',
      message: String(e.message || e.error || 'error'),
      stack: e.error instanceof Error ? (e.error.stack ?? null) : null,
      context: { file: e.filename, line: e.lineno, col: e.colno },
    });
  });
  window.addEventListener('unhandledrejection', (e) => {
    const r = e.reason as unknown;
    alice().logs.report({
      source,
      code: 'unhandled_rejection',
      message: r instanceof Error ? r.message : String(r),
      stack: r instanceof Error ? (r.stack ?? null) : null,
    });
  });
}

export function reportError(source: ErrorSource, code: string, err: unknown, context?: Record<string, unknown>): void {
  alice().logs.report({
    source,
    code,
    message: err instanceof Error ? err.message : String(err),
    stack: err instanceof Error ? (err.stack ?? null) : null,
    context: context ?? null,
  });
}
