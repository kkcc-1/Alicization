import type { UiLanguage } from '../config';
import { uiMessages } from './ui';

/** Only for authored app copy. Never apply to user messages, model replies or arbitrary server data. */
export function translateUi(source: string, language: UiLanguage | null, ...values: (string | number)[]): string {
  const translations = Object.hasOwn(uiMessages, source) ? uiMessages[source as keyof typeof uiMessages] : null;
  const template = !language || language === 'zh' || !translations ? source : translations[language === 'en' ? 0 : 1];
  return template.replace(/\{(\d+)\}/g, (token, index: string) => String(values[Number(index)] ?? token));
}
