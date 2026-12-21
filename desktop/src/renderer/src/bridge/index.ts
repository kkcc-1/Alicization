// window.alice comes from the preload in Electron; in a plain browser (npm run dev:web) the mock stands in, so the UI
// can be developed and screenshotted without Electron.
import type { AliceApi } from '@shared/api';
import { createMock } from './mock';

declare global {
  interface Window {
    alice?: AliceApi;
  }
}

let api: AliceApi | null = null;

export function alice(): AliceApi {
  if (api) return api;
  api = window.alice ?? createMock();
  return api;
}
