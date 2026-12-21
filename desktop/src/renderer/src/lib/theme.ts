// Light / dark follows the system (or the user's choice) through the .dark class on <html>.
import type { ThemePref } from '@shared/config';

let pref: ThemePref = 'system';
const mq = window.matchMedia('(prefers-color-scheme: dark)');

function apply(): void {
  const dark = pref === 'dark' || (pref === 'system' && mq.matches);
  document.documentElement.classList.toggle('dark', dark);
  document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
}

export function initTheme(p: ThemePref = 'system'): void {
  pref = p;
  apply();
  mq.addEventListener('change', apply);
}

export function setThemePref(p: ThemePref): void {
  pref = p;
  apply();
}
