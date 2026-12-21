import type { UiLanguage } from '../config';
import { zh } from './zh';
import { en } from './en';
import { ja } from './ja';

export const dictionaries = { zh, ja, en };
export function dictionary(language: UiLanguage | null) {
  return dictionaries[language ?? 'zh'];
}
