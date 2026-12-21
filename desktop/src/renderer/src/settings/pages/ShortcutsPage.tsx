import { useEffect, useState } from 'react';
import { Keyboard } from 'lucide-react';
import type { ShortcutResult } from '@shared/api';
import { DEFAULT_SHORTCUTS, type AppConfig } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Card, Row, SectionTitle } from '@/components/brand';
import { FieldError } from '@/components/field-error';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { cn } from '@/lib/utils';

type Name = 'togglePet' | 'toggleMute' | 'interrupt';

/** KeyboardEvent -> Electron accelerator ("Alt+Shift+X"); null while only modifiers are held. */
export function toAccelerator(e: KeyboardEvent): string | null {
  const mods: string[] = [];
  if (e.ctrlKey) mods.push('CommandOrControl');
  if (e.metaKey && !e.ctrlKey) mods.push('Super');
  if (e.altKey) mods.push('Alt');
  if (e.shiftKey) mods.push('Shift');
  const k = e.key;
  if (['Control', 'Shift', 'Alt', 'Meta', 'OS'].includes(k)) return null;
  let key: string;
  if (/^[a-z0-9]$/i.test(k)) key = k.toUpperCase();
  else if (/^F\d{1,2}$/.test(k)) key = k;
  else if (k === ' ') key = 'Space';
  else if (k.startsWith('Arrow')) key = k.slice(5);
  else if (['Enter', 'Tab', 'Backspace', 'Delete', 'Insert', 'Home', 'End', 'PageUp', 'PageDown', 'Escape'].includes(k)) key = k;
  else if (e.code.startsWith('Key')) key = e.code.slice(3);
  else if (e.code.startsWith('Digit')) key = e.code.slice(5);
  else return null;
  return [...mods, key].join('+');
}

const pretty = (a: string) => a.replace('CommandOrControl', 'Ctrl').split('+').join(' + ');

function Recorder({ name, value, status, onSet }: { name: Name; value: string; status?: ShortcutResult; onSet: (n: Name, a: string) => Promise<ShortcutResult> }) {
  const [rec, setRec] = useState(false);
  const [editError, setErr] = useState<string | null>(null);
  const err = editError ?? (status && !status.ok ? (status.error === 'conflict' ? t.settings.shortcuts.conflict : t.settings.shortcuts.invalid) : null);
  const [shake, setShake] = useState(0);
  useEffect(() => {
    if (!rec) return;
    const onKey = async (e: KeyboardEvent) => {
      e.preventDefault();
      if (e.key === 'Escape') {
        setRec(false);
        return;
      }
      const acc = toAccelerator(e);
      if (!acc) return;
      setRec(false);
      const r = await onSet(name, acc);
      if (!r.ok) {
        setErr(r.error === 'conflict' ? t.settings.shortcuts.conflict : t.settings.shortcuts.invalid);
        setShake((s) => s + 1);
      } else setErr(null);
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [rec, name, onSet]);
  return (
    <div className="text-right">
      <button
        key={shake}
        type="button"
        onClick={() => setRec(true)}
        className={cn(
          'inline-flex h-8 min-w-40 items-center justify-center gap-2 rounded-full border px-3 font-mono text-xs transition-colors duration-150',
          rec ? 'border-primary bg-accent text-foreground' : 'hover:bg-muted',
          err && 'shake border-destructive',
        )}
      >
        <Keyboard className="size-3.5 text-muted-foreground" />
        {rec ? t.settings.shortcuts.record : pretty(value)}
      </button>
      {status?.preferred && <p data-testid={'temporary-' + name} className="mt-1 text-xs text-muted-foreground">
        {t.settings.shortcuts.temporary} {pretty(status.accelerator)}
      </p>}
      <FieldError message={err} />
    </div>
  );
}

export function ShortcutsPage({ cfg }: { cfg: AppConfig }) {
  const [status, setStatus] = useState<Record<string, ShortcutResult>>({});
  useEffect(() => {
    const refresh = () => void alice().shortcuts.status().then(setStatus);
    refresh();
    const timer = setInterval(refresh, 2000);
    return () => clearInterval(timer);
  }, []);
  const set = async (n: Name, a: string) => {
    const r = await alice().shortcuts.set(n, a);
    setStatus((s) => ({ ...s, [n]: r }));
    return r;
  };
  return (
    <div className="space-y-5" data-testid="page-shortcuts">
      <SectionTitle
        right={
          <Button
            variant="ghost"
            size="sm"
            onClick={async () => {
              for (const n of Object.keys(DEFAULT_SHORTCUTS) as Name[]) await set(n, DEFAULT_SHORTCUTS[n]);
            }}
          >
            {t.settings.shortcuts.reset}
          </Button>
        }
      >
        {t.settings.shortcuts.title}
      </SectionTitle>
      <Card className="divide-y py-2">
        {(['togglePet', 'toggleMute', 'interrupt'] as const).map((n) => (
          <Row key={n} label={t.settings.shortcuts[n]}>
            <Recorder name={n} value={cfg.shortcuts[n]} status={status[n]} onSet={set} />
          </Row>
        ))}
      </Card>
    </div>
  );
}
