import { useSyncExternalStore } from 'react';
import type { UiLanguage } from '@shared/config';
import { dictionary } from '@shared/i18n';
import { uiMessages } from '@shared/i18n/ui';
import { translateUi } from '@shared/i18n/translate';

let language: UiLanguage = 'zh';
const listeners = new Set<() => void>();
export let t = dictionary(language);
export const getLanguage = () => language;
export function tr(source: keyof typeof uiMessages, ...values: (string | number)[]): string {
  return translateUi(source, language, ...values);
}
export const authored = (source: string) => translateUi(source, language);
export function setLanguage(next: UiLanguage | null) {
  const resolved = next ?? 'zh';
  document.documentElement.lang = resolved === 'zh' ? 'zh-CN' : resolved;
  if (resolved === language) return;
  language = resolved;
  t = dictionary(language);
  listeners.forEach(listener => listener());
}
export function useLanguage() {
  return useSyncExternalStore(listener => {
    listeners.add(listener);
    return () => { listeners.delete(listener); };
  }, getLanguage);
}
