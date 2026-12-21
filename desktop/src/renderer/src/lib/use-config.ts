import { useCallback, useEffect, useState } from 'react';
import type { AppConfig, DeepPartial } from '@shared/config';
import { alice } from '../bridge';

/** Current config (live: updated on every change from any window) and an updater. */
export function useConfig(): [AppConfig | null, (patch: DeepPartial<AppConfig>) => Promise<AppConfig>] {
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  useEffect(() => {
    let alive = true;
    let changed = false;
    void alice()
      .config.get()
      .then((c) => alive && !changed && setCfg(c));
    const off = alice().config.onChange((c) => { changed = true; setCfg(c); });
    return () => {
      alive = false;
      off();
    };
  }, []);
  const update = useCallback(async (patch: DeepPartial<AppConfig>) => {
    const c = await alice().config.update(patch);
    setCfg(c);
    return c;
  }, []);
  return [cfg, update];
}

/** Respects prefers-reduced-motion. */
export function useReducedMotion(): boolean {
  const [r, setR] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  useEffect(() => {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const on = () => setR(mq.matches);
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, []);
  return r;
}
