// Desktop tools: one row per tool with its availability, the policy switch (允许 / 每次问我 / 关闭), the self-test
// result as it comes in, and "试一下".
import { useEffect, useState } from 'react';
import { FlaskConical, ScanSearch } from 'lucide-react';
import type { SelfTestItem, ToolInfo } from '@shared/api';
import type { ToolPolicy } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Segmented } from '@/components/segmented';
import { StatusIcon, type RowState } from '@/components/status-icon';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { cn } from '@/lib/utils';

const toRow = (s: SelfTestItem['status']): RowState =>
  s === 'ok' ? 'ok' : s === 'warn' ? 'warn' : s === 'fail' ? 'fail' : s === 'unavailable' ? 'unavailable' : 'running';

export function ToolsPanel({ dense = false }: { dense?: boolean }) {
  const [tools, setTools] = useState<ToolInfo[]>([]);
  const [results, setResults] = useState<Record<string, SelfTestItem>>({});
  const [running, setRunning] = useState(false);
  const [trying, setTrying] = useState<string | null>(null);

  useEffect(() => {
    void alice().tools.list().then(setTools);
    void alice().tools.lastSelfTest().then((r) => {
      if (r) setResults(Object.fromEntries(r.items.map((i) => [i.id, i])));
    });
    return alice().tools.onSelfTestItem((i) => setResults((prev) => ({ ...prev, [i.id]: i })));
  }, []);

  const runAll = async () => {
    setRunning(true);
    try {
      const r = await alice().tools.selfTest();
      setResults(Object.fromEntries(r.items.map((i) => [i.id, i])));
    } finally {
      setRunning(false);
    }
  };

  const tryOne = async (id: string) => {
    setTrying(id);
    try {
      const r = await alice().tools.tryTool(id);
      setResults((prev) => ({ ...prev, [id]: r }));
    } finally {
      setTrying(null);
    }
  };

  const setPolicy = async (name: string, p: ToolPolicy) => setTools(await alice().tools.setPolicy(name, p));

  const extra = ['powershell', 'server_feature'].filter((id) => alice().platform === 'win32' || id === 'server_feature');

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs text-muted-foreground">{t.wizard.tools.subtitle}</p>
        <Button size="sm" variant="outline" onClick={() => void runAll()} disabled={running} data-testid="selftest-all">
          <ScanSearch className={cn(running && 'spin-arc')} />
          {t.wizard.tools.checkAll}
        </Button>
      </div>
      <ul className={cn('@container divide-y rounded-xl border', dense && 'text-sm')} data-testid="tool-list">
        {extra.map((id) => {
          const r = results[id];
          return (
            <li key={id} className="flex items-center gap-3 px-3 py-2.5" data-tool={id}>
              <StatusIcon state={r ? toRow(r.status) : 'pending'} />
              <div className="min-w-0 flex-1">
                <div className="text-sm font-medium">{t.selfTest.names[id]}</div>
                <div className={cn('truncate text-xs', r?.status === 'fail' ? 'text-destructive' : 'text-muted-foreground')} title={r?.detail}>
                  {r?.detail || '—'}
                </div>
              </div>
            </li>
          );
        })}
        {tools.map((tool) => {
          const r = results[tool.name];
          const state: RowState = !tool.supported ? 'unavailable' : r ? toRow(r.status) : 'pending';
          const detail = !tool.supported ? (tool.reason ?? '') : r?.detail || t.selfTest.availability[tool.availability];
          return (
            <li key={tool.name} className={cn('flex flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-2.5', !tool.supported && 'opacity-60')} data-tool={tool.name} data-state={state}>
              <StatusIcon state={state} />
              <div className="min-w-36 flex-1">
                <div className="flex items-center gap-2 text-sm font-medium whitespace-nowrap" title={tool.name}>
                  {t.toolNames[tool.name] ?? tool.name}
                </div>
                <div className={cn('truncate text-xs', r?.status === 'fail' ? 'text-destructive' : 'text-muted-foreground')} title={detail}>
                  {detail}
                </div>
              </div>
              <div className="ml-auto flex shrink-0 items-center gap-1">
              <Button size="icon-sm" variant="ghost" title={t.wizard.tools.tryIt} aria-label={t.wizard.tools.tryIt + ' · ' + (t.toolNames[tool.name] ?? tool.name)}
                disabled={!tool.supported || trying !== null} onClick={() => void tryOne(tool.name)} className="text-muted-foreground">
                <FlaskConical className={cn(trying === tool.name && 'spin-arc')} />
              </Button>
              <Segmented
                layoutId={`pol-${tool.name}`}
                value={tool.policy}
                disabled={!tool.supported}
                onChange={(p) => void setPolicy(tool.name, p)}
                options={[
                  { value: 'allow', label: t.settings.tools.policy.allow },
                  { value: 'ask', label: t.settings.tools.policy.ask },
                  { value: 'off', label: t.settings.tools.policy.off, tone: 'danger' },
                ]}
              />
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
