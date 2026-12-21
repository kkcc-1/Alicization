import { tr, authored, getLanguage } from '@/i18n';
// Download step: list, total size vs free space, licenses that must be accepted, source (HF / hf-mirror / custom),
// optional HF token, then one progress row per file (speed, time left, pause / resume / cancel, retry).
import { useEffect, useMemo, useState } from 'react';
import { CircleCheck, Download, Pause, Play, RotateCcw, X } from 'lucide-react';
import { motion } from 'motion/react';
import type { DownloadItemStatus, DownloadPlan } from '@shared/api';
import { formatBytes, type Catalog } from '@shared/catalog';
import { SECRET_KEYS, type AppConfig, type DeepPartial, type DownloadSource } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Progress } from '@/components/ui/progress';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { StatusIcon } from '@/components/status-icon';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { cn } from '@/lib/utils';

function secs(s: number | null): string {
  if (s === null || !Number.isFinite(s)) return '—';
  if (s < 60) return tr("{0} 秒", s);
  if (s < 3600) return tr("{0} 分 {1} 秒", Math.floor(s / 60), s % 60);
  return tr("{0} 小时 {1} 分", Math.floor(s / 3600), Math.floor((s % 3600) / 60));
}

export function selectedIds(cfg: AppConfig): string[] {
  if (cfg.mode === 'local') return [cfg.models.selected.asr, cfg.models.selected.llm, cfg.models.selected.tts].filter(Boolean);
  return [];
}

export function DownloadPanel({ cfg, update, catalog, onAllDone }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig>; catalog: Catalog; onAllDone?: (done: boolean) => void }) {
  const [plan, setPlan] = useState<DownloadPlan | null>(null);
  const [items, setItems] = useState<DownloadItemStatus[]>([]);
  const [token, setToken] = useState('');
  const [error, setError] = useState<string | null>(null);
  const ids = useMemo(() => selectedIds(cfg), [cfg]);

  useEffect(() => {
    void alice().models.plan(ids).then(setPlan);
  }, [ids, cfg.models.dir]);
  useEffect(() => {
    void alice().models.status().then(setItems);
    return alice().models.onProgress(setItems);
  }, []);

  const relevant = items.filter((i) => plan?.modelIds.includes(i.modelId));
  const allDone = !!plan && plan.files.length > 0 && (plan.alreadyBytes >= plan.totalBytes || (relevant.length === plan.files.length && relevant.every((i) => i.state === 'done')));
  useEffect(() => onAllDone?.(allDone), [allDone, onAllDone]);

  const needAccept = (plan?.licenses ?? []).filter((l) => l.requiresAcceptance);
  const accepted = needAccept.every((l) => cfg.models.acceptedLicenses.includes(l.id));
  const running = relevant.some((i) => i.state === 'downloading' || i.state === 'queued' || i.state === 'verifying');
  const received = relevant.reduce((n, i) => n + (i.state === 'done' ? i.size : i.received), 0);
  const totalSize = plan?.totalBytes ?? 0;
  const needsToken = plan?.modelIds.some((id) => catalog.models.find((m) => m.id === id)?.access !== 'public');

  const start = async () => {
    setError(null);
    if (token) {
      await alice().secrets.set(SECRET_KEYS.hfToken, token);
      setToken('');
    }
    const r = await alice().models.start(ids);
    if (!r.ok) setError(r.error === 'no_space' ? t.wizard.download.notEnough : (r.error ?? t.errors.generic));
  };

  const toggleLicense = (id: string, on: boolean) => {
    const set = new Set(cfg.models.acceptedLicenses);
    if (on) set.add(id);
    else set.delete(id);
    void update({ models: { acceptedLicenses: [...set] } });
  };

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border px-3 py-2.5">
          <div className="text-xs text-muted-foreground">{t.wizard.download.total}</div>
          <div className="text-base font-semibold tabular-nums" data-testid="dl-total">{formatBytes(totalSize)}</div>
        </div>
        <div className="rounded-xl border px-3 py-2.5">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            {t.wizard.download.free}
            {plan ? <span className={plan.enoughSpace ? 'text-success' : 'text-destructive'}>{plan.enoughSpace ? t.wizard.download.enough : t.wizard.download.notEnough}</span> : null}
          </div>
          <div className={cn('text-base font-semibold tabular-nums', plan && !plan.enoughSpace && 'text-destructive')}>{formatBytes(plan?.freeBytes)}</div>
        </div>
        <div className="rounded-xl border px-3 py-2.5">
          <div className="text-xs text-muted-foreground">{t.wizard.download.files}</div>
          <div className="text-base font-semibold tabular-nums">{plan ? plan.files.length : '—'}</div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div>
          <Label className="mb-1.5 text-xs">{t.wizard.download.source}</Label>
          <Select value={cfg.models.source} onValueChange={(v) => void update({ models: { source: v as DownloadSource } })}>
            <SelectTrigger className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {(['hf', 'hf-mirror', 'custom'] as const).map((s) => (
                <SelectItem key={s} value={s}>
                  {t.wizard.download.sources[s]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {cfg.models.source === 'custom' ? (
            <Input className="mt-2" value={cfg.models.customBase} onChange={(e) => void update({ models: { customBase: e.target.value } })} placeholder="https://hf.example.com" spellCheck={false} />
          ) : null}
        </div>
        <div>
          <Label className="mb-1.5 text-xs">
            {t.wizard.download.hfToken}
            {needsToken ? <span className="ml-1 text-warning">· {t.wizard.download.needsToken}</span> : null}
          </Label>
          <Input type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder={cfg.models.hasHfToken ? t.wizard.api.keySaved : 'hf_…'} autoComplete="off" />
          <p className="mt-1 text-[11px] leading-snug text-muted-foreground">{t.wizard.download.hfTokenHint}</p>
        </div>
      </div>

      {needAccept.length ? (
        <div className="space-y-2 rounded-xl border border-warning/40 bg-warning/5 p-3" data-testid="licenses">
          <div className="text-xs font-medium">{t.wizard.download.licenses}</div>
          {needAccept.map((l) => {
            const L = catalog.licenses[l.id];
            return (
              <label key={l.id} className="flex cursor-pointer items-start gap-2.5 text-sm">
                <Checkbox checked={cfg.models.acceptedLicenses.includes(l.id)} onCheckedChange={(v) => toggleLicense(l.id, v === true)} className="mt-0.5" data-testid={`license-${l.id}`} />
                <span>
                  {t.wizard.download.accept(l.name)}
                  <span className="block text-xs text-muted-foreground">{authored(L?.summary_zh ?? '')} ({l.models.map(authored).join(getLanguage() === 'en' ? ', ' : '、')})</span>
                  <button type="button" className="text-xs text-primary-foreground underline decoration-primary underline-offset-2" onClick={() => void alice().app.openExternal(l.url)}>
                    {l.url}
                  </button>
                </span>
              </label>
            );
          })}
        </div>
      ) : null}

      <div className="flex items-center gap-3">
        <Button onClick={() => void start()} disabled={!plan || !accepted || running || allDone || plan.enoughSpace === false} data-testid="dl-start">
          <Download />
          {t.wizard.download.startBtn}
        </Button>
        {running ? (
          <>
            <Button variant="outline" size="sm" onClick={() => void alice().models.pause()}>
              <Pause />
              {t.common.pause}
            </Button>
            <Button variant="ghost" size="sm" onClick={() => void alice().models.cancel()}>
              <X />
              {t.common.cancel}
            </Button>
          </>
        ) : relevant.some((i) => i.state === 'paused' || i.state === 'error') ? (
          <Button variant="outline" size="sm" onClick={() => void alice().models.resume()}>
            <Play />
            {t.common.resume}
          </Button>
        ) : null}
        {totalSize ? <span className="ml-auto text-xs text-muted-foreground tabular-nums">{formatBytes(received)} / {formatBytes(totalSize)}</span> : null}
      </div>
      {error ? <p className="shake text-sm text-destructive">{error}</p> : null}
      {allDone ? (
        <motion.div initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.25, ease: 'easeOut' }} className="flex items-center gap-2 text-sm text-success" data-testid="dl-all-done">
          <CircleCheck className="size-4" />
          {t.wizard.download.allDone}
        </motion.div>
      ) : null}

      <ul className="space-y-1.5" data-testid="dl-list">
        {(relevant.length ? relevant : (plan?.files ?? []).map((f) => ({ id: `${f.modelId}/${f.path}`, modelId: f.modelId, path: f.path, label: f.path, size: f.size, received: 0, speed: 0, etaS: null, state: 'queued' as const, attempts: 0, pending: true }))).map((i) => {
          const m = catalog.models.find((x) => x.id === i.modelId);
          const pct = i.size ? Math.min(100, ((i.state === 'done' ? i.size : i.received) / i.size) * 100) : 0;
          const pending = 'pending' in i;
          return (
            <li key={i.id} data-state={pending ? 'planned' : i.state} className="rounded-lg border px-3 py-2">
              <div className="flex items-center gap-2.5">
                <StatusIcon state={pending ? 'pending' : i.state === 'done' ? 'ok' : i.state === 'error' ? 'fail' : i.state === 'downloading' || i.state === 'verifying' ? 'running' : i.state === 'cancelled' ? 'skip' : 'pending'} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="truncate font-medium" title={i.path}>
                      {authored(m?.label ?? i.modelId)} <span className="font-normal text-muted-foreground">· {i.path}</span>
                    </span>
                    <span className="shrink-0 text-muted-foreground tabular-nums">
                      {pending
                        ? formatBytes(i.size)
                        : i.state === 'downloading'
                          ? `${t.wizard.download.speed(formatBytes(i.speed))} · ${t.wizard.download.eta(secs(i.etaS))}`
                          : i.state === 'error'
                            ? (i.error ?? '')
                            : t.wizard.download.state[i.state]}
                    </span>
                  </div>
                  {!pending && i.state !== 'done' ? <Progress value={pct} className={cn('mt-1.5 h-1.5', i.state === 'error' && '[&>div]:bg-destructive')} /> : null}
                </div>
                {!pending && (i.state === 'downloading' || i.state === 'queued') ? (
                  <Button variant="ghost" size="icon-sm" aria-label={t.common.pause} title={t.common.pause} onClick={() => void alice().models.pause(i.id)}>
                    <Pause />
                  </Button>
                ) : null}
                {!pending && i.state !== 'done' && i.state !== 'cancelled' ? (
                  <Button variant="ghost" size="icon-sm" aria-label={t.common.cancel} title={t.common.cancel} onClick={() => void alice().models.cancel(i.id)}>
                    <X />
                  </Button>
                ) : null}
                {!pending && (i.state === 'paused' || i.state === 'error') ? (
                  <Button variant="ghost" size="icon-sm" aria-label={t.common.retry} onClick={() => void alice().models.resume(i.id)} className={cn(i.state === 'error' && 'shake')}>
                    {i.state === 'error' ? <RotateCcw /> : <Play />}
                  </Button>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
