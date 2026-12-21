import { tr } from '@/i18n';
import { useEffect, useState } from 'react';
import type { ToolCallLog } from '@shared/api';
import { Card, SectionTitle } from '@/components/brand';
import { ToolsPanel } from '@/components/tools-panel';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { cn } from '@/lib/utils';

const DECISION = (): Record<ToolCallLog['decision'], string> => ({
  auto: tr("自动允许"),
  allow: tr("允许"),
  always: tr("总是允许"),
  deny: tr("拒绝"),
  timeout: tr("超时"),
  cancelled: tr("已取消"),
  policy_off: tr("已关闭"),
  'n/a': '—',
});

export function ToolsPage() {
  const [recent, setRecent] = useState<ToolCallLog[]>([]);
  useEffect(() => {
    void alice().tools.recent().then(setRecent);
    const id = setInterval(() => void alice().tools.recent().then(setRecent), 5000);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="space-y-5" data-testid="page-tools">
      <SectionTitle>{t.settings.tools.title}</SectionTitle>
      <ToolsPanel dense />
      <div>
        <h3 className="mb-2 text-sm font-semibold">{t.settings.tools.recent}</h3>
        <Card className="p-0">
          {recent.length === 0 ? (
            <p className="px-4 py-6 text-center text-sm text-muted-foreground">{t.settings.tools.noCalls}</p>
          ) : (
            <table className="w-full text-xs">
              <thead className="text-muted-foreground">
                <tr className="border-b">
                  <th className="px-4 py-2 text-left font-medium">{t.settings.tools.cols.time}</th>
                  <th className="px-2 py-2 text-left font-medium">{t.settings.tools.cols.tool}</th>
                  <th className="px-2 py-2 text-left font-medium">{t.settings.tools.cols.decision}</th>
                  <th className="px-2 py-2 text-left font-medium">{t.settings.tools.cols.status}</th>
                  <th className="px-4 py-2 text-right font-medium">{t.settings.tools.cols.ms}</th>
                </tr>
              </thead>
              <tbody>
                {recent.slice(0, 50).map((r) => (
                  <tr key={`${r.call_id}-${r.ts}`} className="border-b last:border-0" title={r.error ?? JSON.stringify(r.args)}>
                    <td className="px-4 py-2 text-muted-foreground tabular-nums">{new Date(r.ts).toLocaleString(document.documentElement.lang, { hour12: false })}</td>
                    <td className="px-2 py-2">{t.toolNames[r.tool] ?? r.tool}</td>
                    <td className="px-2 py-2">{DECISION()[r.decision] ?? r.decision}</td>
                    <td className={cn('px-2 py-2 font-medium', r.status === 'ok' ? 'text-success' : r.status === 'error' ? 'text-destructive' : 'text-muted-foreground')}>{r.status}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{r.ms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      </div>
    </div>
  );
}
