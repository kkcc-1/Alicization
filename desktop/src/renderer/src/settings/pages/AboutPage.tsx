import { tr } from '@/i18n';
import { useEffect, useState } from 'react';
import type { AppInfo } from '@shared/api';
import { Button } from '@/components/ui/button';
import { UpdateSettings } from '@/components/updates';
import { Card, Logo, SectionTitle } from '@/components/brand';
import { alice } from '@/bridge';
import { t } from '@/i18n';

const DEPS: [string, string][] = [
  ['Electron', 'MIT'],
  ['React', 'MIT'],
  ['Tailwind CSS', 'MIT'],
  ['shadcn/ui · Radix UI', 'MIT'],
  ['lucide-react', 'ISC'],
  ['motion', 'MIT'],
  ['electron-log', 'MIT'],
  ['fflate', 'MIT'],
  ['@livliv-dev/player 0.6.2', 'Apache-2.0'],
];

export function AboutPage({ creditsOnly = false }: { creditsOnly?: boolean }) {
  const [info, setInfo] = useState<AppInfo | null>(null);
  useEffect(() => {
    void alice().app.info().then(setInfo);
  }, []);
  return (
    <div className="space-y-5" data-testid="page-about">
      {!creditsOnly && <SectionTitle>{t.settings.about.title}</SectionTitle>}
      <Card className="flex items-center gap-4">
        <Logo size={56} />
        <div>
          <div className="text-lg font-semibold">{t.app.name}</div>
          <div className="text-sm text-muted-foreground">
            {t.settings.about.version} {info?.version ?? '…'} · {t.app.tagline}
          </div>
        </div>
      </Card>
      {!creditsOnly && <UpdateSettings />}
      <Card className="space-y-3 text-sm">
        <h3 className="font-semibold">{tr("版权说明")}</h3>
        <div data-testid="fish-credit">
          <strong>Built with Fish Audio</strong>
          <p className="mt-1 text-xs text-muted-foreground">Alice-TTS · Fish S2 Pro · Fish Audio Research License · {tr("仅限非商业用途与研究")}</p>
        </div>
        <div>
          <div className="text-xs text-muted-foreground">{t.settings.about.license}</div>
          <div>{t.settings.about.licenseValue}</div>
        </div>
        <div>
          <div className="text-xs text-muted-foreground">{t.settings.about.character}</div>
          <div>{t.settings.about.characterCredit}</div>
          <div className="mt-1 text-xs text-muted-foreground">{t.settings.about.livliv}</div>
        </div>
        <div>
          <div className="text-xs text-muted-foreground">{t.settings.about.runtime}</div>
          <div className="font-mono text-xs" data-selectable>
            Electron {info?.electron} · Chromium {info?.chrome} · Node {info?.node} · {info?.platform} {info?.arch}
          </div>
        </div>
      </Card>
      {!creditsOnly && <Button variant="outline" data-testid="app-quit" onClick={() => void alice().app.quit()}>{tr("退出 ALICE")}</Button>}
      <div>
        <h3 className="mb-2 text-sm font-semibold">{t.settings.about.thirdParty}</h3>
        <Card className="p-0">
          <ul className="divide-y text-sm">
            {DEPS.map(([n, l]) => (
              <li key={n} className="flex justify-between px-4 py-2">
                <span>{n}</span>
                <span className="text-muted-foreground">{l}</span>
              </li>
            ))}
            <li className="flex justify-between px-4 py-2">
              <span>Kujira · LivLiv 2.5D</span>
              <span className="text-muted-foreground">CC BY-NC-SA 4.0</span>
            </li>
          </ul>
        </Card>
        <p className="mt-2 text-xs text-muted-foreground">{tr("完整的第三方声明见安装目录里的 THIRD_PARTY_NOTICES.md。")}</p>
      </div>
    </div>
  );
}
