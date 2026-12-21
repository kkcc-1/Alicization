// Global shortcuts (show / hide the character, mute, interrupt). A shortcut another program holds cannot be
// registered: the settings page shows the conflict and keeps the previous one.
import type { ShortcutResult } from '@shared/api';
import { DEFAULT_SHORTCUTS } from '@shared/config';

export type ShortcutName = 'togglePet' | 'toggleMute' | 'interrupt';

export interface GlobalShortcutLike {
  register(accelerator: string, cb: () => void): boolean;
  unregister(accelerator: string): void;
  isRegistered(accelerator: string): boolean;
}

const MODIFIERS = /^(Command|Cmd|Control|Ctrl|CommandOrControl|CmdOrCtrl|Alt|Option|AltGr|Shift|Super|Meta)$/i;
const KEY = /^([A-Z0-9]|F([1-9]|1\d|2[0-4])|Space|Tab|Backspace|Delete|Insert|Return|Enter|Up|Down|Left|Right|Home|End|PageUp|PageDown|Escape|Esc|Plus|Minus|[`~!@#$%^&*()\-=[\]\\;',./]|num[0-9]|numadd|numsub|nummult|numdiv|numdec|MediaPlayPause|MediaNextTrack|MediaPreviousTrack|VolumeUp|VolumeDown|VolumeMute)$/i;

/** At least one modifier (other than Shift alone) and exactly one key. */
export function isValidAccelerator(acc: string): boolean {
  const parts = acc.split('+').map((p) => p.trim()).filter(Boolean);
  if (parts.length < 2) return false;
  const key = parts[parts.length - 1];
  const mods = parts.slice(0, -1);
  if (!mods.every((m) => MODIFIERS.test(m))) return false;
  if (mods.every((m) => /^shift$/i.test(m))) return false;
  return KEY.test(key);
}

export class Shortcuts {
  private current: Partial<Record<ShortcutName, string>> = {};
  private state: Record<string, ShortcutResult> = {};

  constructor(
    private readonly gs: GlobalShortcutLike,
    private readonly actions: Record<ShortcutName, () => void>,
    private readonly temporaryDefaults = process.platform === 'win32',
  ) {}

  /** Register all from config; failures are reported per name. */
  applyAll(map: Record<ShortcutName, string>): Record<string, ShortcutResult> {
    const names = Object.keys(map) as ShortcutName[];
    // Never substitute keys chosen by the user. Explicit edits use set() below.
    for (const name of names) this.set(name, map[name]);
    if (this.temporaryDefaults) {
      for (const name of names) {
        const preferred = map[name];
        if (this.state[name]?.error !== 'conflict' || preferred !== DEFAULT_SHORTCUTS[name]) continue;
        const alternate = 'Ctrl+' + preferred;
        if (names.some(n => map[n].replace(/CommandOrControl/i, 'Ctrl').toLowerCase() === alternate.toLowerCase())) continue;
        const result = this.set(name, alternate);
        this.state[name] = result.ok ? { ...result, preferred } : { ok: false, accelerator: preferred, error: 'conflict' };
      }
    }
    return this.status();
  }

  needsRetry(): boolean {
    return Object.values(this.state).some(r => r.preferred || r.error === 'conflict');
  }

  set(name: ShortcutName, accelerator: string): ShortcutResult {
    const acc = accelerator.trim();
    if (!isValidAccelerator(acc)) {
      const r: ShortcutResult = { ok: false, accelerator: acc, error: 'invalid' };
      this.state[name] = r;
      return r;
    }
    const prev = this.current[name];
    if (prev === acc && this.gs.isRegistered(acc)) {
      const r = { ok: true, accelerator: acc };
      this.state[name] = r;
      return r;
    }
    const taken = Object.entries(this.current).some(([k, v]) => k !== name && v?.toLowerCase() === acc.toLowerCase());
    let ok = false;
    if (!taken) {
      try {
        ok = this.gs.register(acc, this.actions[name]);
      } catch {
        ok = false;
      }
    }
    if (!ok) {
      const r: ShortcutResult = { ok: false, accelerator: acc, error: 'conflict' };
      this.state[name] = r;
      return r;
    }
    if (prev && prev !== acc) {
      try {
        this.gs.unregister(prev);
      } catch {
        /* ignore */
      }
    }
    this.current[name] = acc;
    const r = { ok: true, accelerator: acc };
    this.state[name] = r;
    return r;
  }

  status(): Record<string, ShortcutResult> {
    return { ...this.state };
  }
}
