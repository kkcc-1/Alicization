import { StrictMode, cloneElement, type ReactElement } from 'react';
import { createRoot } from 'react-dom/client';
import { MotionConfig } from 'motion/react';
import type { ErrorSource } from '@shared/api';
import '../styles/globals.css';
import { alice } from '../bridge';
import { installErrorReporting } from '../lib/report';
import { initTheme, setThemePref } from '../lib/theme';
import { setLanguage, useLanguage } from '../i18n';

function LocalizedRoot({ node }: { node: ReactElement }) {
  useLanguage();
  // A new element rerenders the tree without remounting windows or interrupting conversations.
  return cloneElement(node);
}

export function boot(source: ErrorSource, node: ReactElement): void {
  installErrorReporting(source);
  initTheme();
  let receivedChange = false;
  alice().config.onChange(c => {
    receivedChange = true;
    setThemePref(c.general.theme);
    setLanguage(c.general.language);
  });
  void alice()
    .config.get()
    .then((c) => {
      if (!receivedChange) {
        setThemePref(c.general.theme);
        setLanguage(c.general.language);
      }
    })
    .catch(() => undefined);
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <MotionConfig reducedMotion="user"><LocalizedRoot node={node} /></MotionConfig>
    </StrictMode>,
  );
}
