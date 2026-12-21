// Shown next to password / key fields when the OS offers no encryption for secrets (Linux without a keyring):
// they then live in memory for this run only. Windows (DPAPI) and macOS (Keychain) never show it.
import { useEffect, useState } from 'react';
import { ShieldAlert } from 'lucide-react';
import { alice } from '@/bridge';
import { t } from '@/i18n';

export function SecretNotice() {
  const [kind, setKind] = useState<string | null>(null);
  useEffect(() => {
    void alice()
      .app.info()
      .then((i) => setKind(i.safeStorage));
  }, []);
  if (!kind || kind === 'os') return null;
  return (
    <p className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs">
      <ShieldAlert className="mt-px size-3.5 shrink-0 text-warning" />
      {kind === 'basic' ? t.secrets.basic : t.secrets.unavailable}
    </p>
  );
}
