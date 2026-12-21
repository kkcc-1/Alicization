import { tr, authored, getLanguage } from '@/i18n';
import { useEffect, useMemo, useState } from 'react';
import { Cpu, HardDrive, Layers3, MemoryStick, RefreshCw } from 'lucide-react';
import type { HardwareReport } from '@shared/api';
import { entryBytes, expandSelection, formatBytes, type Catalog } from '@shared/catalog';
import { estimateModelMemory } from '@shared/model-memory';
import type { AppConfig, DeepPartial } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Card, Details, Row } from '@/components/brand';
import { alice } from '@/bridge';
import { t } from '@/i18n';

export const TIER_PICKS: Record<HardwareReport['recommendedTier'], { asr: string; llm: string; tts: string }> = {
  none: { asr: 'asr-qwen3-0.6b', llm: 'llm-qwen3-4b-q4km', tts: '' },
  small: { asr: 'asr-qwen3-0.6b', llm: 'llm-qwen3-4b-q4km', tts: '' },
  medium: { asr: 'asr-qwen3-0.6b', llm: 'llm-qwen3-8b-q4km', tts: '' },
  large: { asr: 'asr-qwen3-1.7b', llm: 'llm-qwen3-14b-q4km', tts: '' },
};
const COMPONENTS = ['asr', 'llm', 'tts'] as const;

function range(low: number | null, high: number | null) {
  if (low === null || high === null) return tr("待确认");
  return (low === high ? String(low) : low + '–' + high) + ' GiB';
}

export function ModelPicker({
  cfg,
  update,
  catalog,
  initialize = false,
}: {
  cfg: AppConfig;
  update: (p: DeepPartial<AppConfig>) => Promise<AppConfig>;
  catalog: Catalog;
  initialize?: boolean;
}) {
  const [hw, setHw] = useState<HardwareReport | null>(null);
  const [request, setRequest] = useState(0);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    setBusy(true);
    setHw(null);
    setError('');
    async function read() {
      try {
        const next = await alice().hardware.detect(cfg.models.dir || undefined);
        if (!active) return;
        setHw(next);
        if (initialize) {
          const current = await alice().config.get();
          if (!active || current.mode !== 'local' || current.models.autoDownload) return;
          const missing = COMPONENTS.filter((key) => key === 'llm' && !current.models.selected[key]);
          if (missing.length)
            await update({
              models: { selected: Object.fromEntries(missing.map((key) => [key, TIER_PICKS[next.recommendedTier][key]])) },
            });
        }
      } catch (e) {
        if (active) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (active) setBusy(false);
      }
    }
    void read();
    return () => {
      active = false;
    };
  }, [cfg.models.dir, initialize, request, update]);
  const estimate = useMemo(() => estimateModelMemory(cfg, catalog), [cfg, catalog]);
  const unified = hw?.platform === 'darwin' && (hw.note === 'apple-unified' || hw.gpus.some((g) => /apple m\d/i.test(g.name)));
  const capacity = unified ? hw.totalRamMB : Math.max(0, ...(hw?.gpus.map((g) => g.vramMB ?? 0) ?? []));
  const total = expandSelection(catalog, Object.values(cfg.models.selected), 'local').reduce((sum, x) => sum + entryBytes(x), 0);
  return (
    <div className="space-y-5">
      <section data-testid="hardware">
        <div className="module-heading">
          <h2>
            <Cpu size={17} />
            {tr("本机硬件")}</h2>
          <Button variant="ghost" size="sm" onClick={() => setRequest((x) => x + 1)} disabled={busy}>
            <RefreshCw className={busy ? 'spin-arc' : ''} />
            {busy ? tr("检测中…") : tr("重新检测")}
          </Button>
        </div>
        {error ? (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        ) : (
          <div className="hardware-grid">
            <div>
              <Cpu />
              <span>{unified ? tr("统一内存总量") : tr("单卡显存上限")}</span>
              <strong>{hw && capacity ? range(Math.round(capacity / 1024), Math.round(capacity / 1024)) : '—'}</strong>
              <small>{hw?.gpus.length ? hw.gpus.map((g) => g.name).join(getLanguage() === 'en' ? ', ' : '、') : hw ? tr("未报告 GPU") : tr("读取中…")}</small>
            </div>
            <div>
              <MemoryStick />
              <span>{tr("系统内存")}</span>
              <strong>{hw ? Math.round(hw.totalRamMB / 1024) + ' GiB' : '—'}</strong>
              <small>{hw ? tr("当前可用 ") + Math.round(hw.freeRamMB / 1024) + ' GiB' : tr("读取中…")}</small>
            </div>
            <div>
              <HardDrive />
              <span>{tr("模型磁盘可用")}</span>
              <strong>{formatBytes(hw?.disk.freeMB == null ? null : hw.disk.freeMB * 2 ** 20)}</strong>
              <small title={hw?.disk.path}>{hw?.disk.path || tr("等待目录信息")}</small>
            </div>
          </div>
        )}
      </section>
      {cfg.mode === 'local' && (
        <section>
          <div className="module-heading">
            <h2>
              <Layers3 size={17} />
              {tr("本机模型组合")}</h2>
            <span>{tr("仅需选择文本大脑")}</span>
          </div>
          <Card className="divide-y py-1">
            {COMPONENTS.map((key) => {
              const opts = catalog.models.filter((m) => m.component === key && m.modes.includes('local') && !m.hidden);
              const sel = cfg.models.selected[key];
              const entry = opts.find((m) => m.id === sel);
              const optional = key !== 'llm';
              const unavailable = !opts.some((m) => m.verified);
              return (
                <Row key={key} label={t.wizard.local.components[key]} hint={unavailable ? tr("暂无可用的本机模型，可继续文本试跑。") : authored(entry?.description_zh ?? '') || (optional ? tr("选填，文本试跑无需下载。") : tr("请选择文本大脑。"))}>
                  <Select disabled={unavailable && !sel} value={sel || (optional ? 'none' : '')} onValueChange={(id) => void update({ models: { selected: { [key]: id === 'none' ? '' : id } } })}>
                    <SelectTrigger
                      aria-label={t.wizard.local.components[key]}
                      title={authored(entry?.label ?? '')}
                      className="max-w-60 min-w-0"
                      data-testid={`model-select-${key}`}
                    >
                      <SelectValue placeholder={tr("选择模型")}>
                        {entry ? <span className="truncate">{entry.label.split('（')[0]}</span> : undefined}
                      </SelectValue>
                    </SelectTrigger>
                    <SelectContent>
                      {optional && <SelectItem value="none">{unavailable ? tr("暂不可用") : tr("暂不下载")}</SelectItem>}
                      {sel && !entry && <SelectItem value={sel}>{sel}{tr("（目录外）")}</SelectItem>}
                      {opts.map((m) => (
                        <SelectItem key={m.id} value={m.id} disabled={!m.verified} data-testid={`model-${m.id}`}>
                          {authored(m.label)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Row>
              );
            })}
          </Card>
        </section>
      )}
      <section data-testid="memory-estimate">
        <div className="module-heading">
          <h2>
            <MemoryStick size={17} />
            {unified ? tr("统一内存预算") : tr("本机模型内存预算")}
          </h2>
        </div>
        <div className="memory-sheet">
          <div className="memory-total">
            <span>{estimate.complete ? tr("合计") : tr("已知部分")}</span>
            <b>{range(estimate.lowGiB, estimate.highGiB)}</b>
          </div>
          <Details icon={<Layers3 size={16} />} title={tr("按当前配置估算")}>
            <dl>
              {estimate.rows.map((row) => (
                <div key={row.id}>
                  <dt>{authored(row.label)}</dt>
                  <dd>{authored(row.note)}</dd>
                  <strong>{range(row.lowGiB, row.highGiB)}</strong>
                </div>
              ))}
            </dl>
          </Details>
          <p data-testid="tier-note">{authored(estimate.assumptions)}</p>
          {capacity > 0 && estimate.lowGiB > capacity / 1024 && (
            <p className="text-destructive">{tr("组合的估算下限已超过本机报告的")}{unified ? tr("统一内存总量") : tr("单卡显存上限")}。</p>
          )}
        </div>
        {cfg.mode === 'local' && (
          <p className="mt-2 text-xs text-muted-foreground">
            {tr("本机组合完整下载量（含依赖）")}<b data-testid="total-size">{formatBytes(total)}</b>
          </p>
        )}
      </section>
    </div>
  );
}
