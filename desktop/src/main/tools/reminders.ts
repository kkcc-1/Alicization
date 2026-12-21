// desktop_reminder: reminders fired as system notifications while the app runs. Pending reminders are kept in
// <userData>/reminders.json and re-armed after a restart; those that came due while the app was closed are shown
// once as "missed".
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { randomBytes } from 'node:crypto';

export interface Reminder {
  id: string;
  text: string;
  due: number;
  created: number;
}

export interface ReminderDeps {
  path: string;
  fire: (r: Reminder, missed: boolean) => void;
  now?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (t: unknown) => void;
}

const MAX_PENDING = 50;
const MAX_AHEAD_MS = 7 * 24 * 3600 * 1000;
/** setTimeout fires immediately above 2^31-1 ms: re-arm in chunks */
const MAX_TIMER = 2 ** 31 - 1;

/** 'HH:MM' (today, or tomorrow when already past) or an ISO 8601 date-time -> epoch ms. */
export function parseAt(at: string, now: number): number | null {
  const s = at.trim();
  const hm = /^(\d{1,2})[:：](\d{2})$/.exec(s);
  if (hm) {
    const h = Number(hm[1]);
    const m = Number(hm[2]);
    if (h > 23 || m > 59) return null;
    const d = new Date(now);
    d.setHours(h, m, 0, 0);
    let t = d.getTime();
    if (t <= now) t += 24 * 3600 * 1000;
    return t;
  }
  const t = Date.parse(s);
  return Number.isFinite(t) ? t : null;
}

export class ReminderService {
  private items = new Map<string, Reminder>();
  private timers = new Map<string, unknown>();
  private readonly now: () => number;
  private readonly setTimer: (fn: () => void, ms: number) => unknown;
  private readonly clearTimer: (t: unknown) => void;

  constructor(private readonly d: ReminderDeps) {
    this.now = d.now ?? (() => Date.now());
    this.setTimer = d.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimer = d.clearTimer ?? ((t) => clearTimeout(t as ReturnType<typeof setTimeout>));
  }

  /** Load reminders saved by a previous run: future ones are re-armed, overdue ones fire once as missed. */
  restore(): { restored: number; missed: number } {
    if (!existsSync(this.d.path)) return { restored: 0, missed: 0 };
    let list: Reminder[];
    try {
      list = JSON.parse(readFileSync(this.d.path, 'utf8')) as Reminder[];
    } catch {
      return { restored: 0, missed: 0 };
    }
    let restored = 0;
    let missed = 0;
    const now = this.now();
    for (const r of Array.isArray(list) ? list : []) {
      if (!r || typeof r.id !== 'string' || typeof r.text !== 'string' || typeof r.due !== 'number') continue;
      if (r.due <= now) {
        missed++;
        this.d.fire(r, true);
        continue;
      }
      this.items.set(r.id, r);
      this.arm(r);
      restored++;
    }
    this.save();
    return { restored, missed };
  }

  set(text: string, opts: { inMinutes?: number; at?: string }): { ok: true; reminder: Reminder } | { ok: false; error: string } {
    const t = (text || '').trim().slice(0, 240);
    if (!t) return { ok: false, error: 'text is required' };
    const now = this.now();
    let due: number | null = null;
    if (typeof opts.inMinutes === 'number' && Number.isFinite(opts.inMinutes)) due = now + Math.round(opts.inMinutes * 60_000);
    else if (typeof opts.at === 'string' && opts.at) due = parseAt(opts.at, now);
    if (due === null) return { ok: false, error: 'give in_minutes or a valid at' };
    if (due <= now) return { ok: false, error: 'that time has already passed' };
    if (due - now > MAX_AHEAD_MS) return { ok: false, error: 'reminders can be at most 7 days ahead' };
    if (this.items.size >= MAX_PENDING) return { ok: false, error: 'too many pending reminders' };
    const r: Reminder = { id: `r${randomBytes(3).toString('hex')}`, text: t, due, created: now };
    this.items.set(r.id, r);
    this.arm(r);
    this.save();
    return { ok: true, reminder: r };
  }

  list(): Reminder[] {
    return [...this.items.values()].sort((a, b) => a.due - b.due);
  }

  cancel(id: string): boolean {
    const had = this.items.delete(id);
    const t = this.timers.get(id);
    if (t !== undefined) this.clearTimer(t);
    this.timers.delete(id);
    if (had) this.save();
    return had;
  }

  dispose(): void {
    for (const t of this.timers.values()) this.clearTimer(t);
    this.timers.clear();
  }

  private arm(r: Reminder): void {
    const wait = Math.max(0, r.due - this.now());
    const t = this.setTimer(() => {
      if (r.due - this.now() > 1000) {
        this.arm(r); // long wait chunk elapsed
        return;
      }
      this.timers.delete(r.id);
      if (!this.items.delete(r.id)) return;
      this.save();
      this.d.fire(r, false);
    }, Math.min(wait, MAX_TIMER));
    this.timers.set(r.id, t);
  }

  private save(): void {
    try {
      mkdirSync(dirname(this.d.path), { recursive: true });
      const tmp = `${this.d.path}.tmp`;
      writeFileSync(tmp, JSON.stringify(this.list()), 'utf8');
      renameSync(tmp, this.d.path);
    } catch {
      /* best effort */
    }
  }
}
