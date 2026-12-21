import { tr, authored } from '@/i18n';
import { useEffect, useState } from 'react';
import { Download, FolderOpen, Pause, Play, Trash2 } from 'lucide-react';
import type { DownloadItemStatus, InstalledModel } from '@shared/api';
import { entryBytes, formatBytes, type Catalog, type CatalogEntry } from '@shared/catalog';
import { SECRET_KEYS, type AppConfig, type DeepPartial, type DownloadSource } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Switch } from '@/components/ui/switch';
import { Checkbox } from '@/components/ui/checkbox';
import { Input } from '@/components/ui/input';
import { Progress } from '@/components/ui/progress';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { ModelPicker } from '@/components/model-picker';
import { Card, Row, SectionTitle } from '@/components/brand';
import { alice } from '@/bridge';
import { t } from '@/i18n';

const COMP_LABEL = (): Record<CatalogEntry['component'], string> => ({
  vad: tr("语音活动检测"),
  turn: tr("句末判断"),
  asr: t.wizard.local.components.asr,
  llm: t.wizard.local.components.llm,
  tts: t.wizard.local.components.tts,
});

export function ModelsPage({ cfg, update }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig> }) {
  const [tab, setTab] = useState<'plan' | 'files'>('plan');
  const [testing, setTesting] = useState('');
  const [result, setResult] = useState<{ok:boolean;message:string} | null>(null);
  async function testBrain(id: string) {
    setTesting(id);
    setResult(null);
    try { setResult(await alice().models.testBrain(id)); }
    catch (e) { setResult({ok:false, message:e instanceof Error ? e.message : String(e)}); }
    finally { setTesting(''); }
  }
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [installed, setInstalled] = useState<InstalledModel[]>([]);
  const [items, setItems] = useState<DownloadItemStatus[]>([]);
  const [dir, setDir] = useState(cfg.models.dir);
  const [token, setToken] = useState('');
  const [msg, setMsg] = useState<string | null>(null);

  const refresh = () => void alice().models.installed().then(setInstalled);
  useEffect(() => {
    void alice().models.catalog().then(setCatalog);
    refresh();
    if (!cfg.models.dir) void alice().models.defaultDir().then(setDir);
    void alice().models.status().then(setItems);
    return alice().models.onProgress((s) => {
      setItems(s);
      if (s.length && s.every((i) => i.state === 'done' || i.state === 'cancelled' || i.state === 'error')) refresh();
    });
  }, [cfg.models.dir]);

  if (!catalog) return <p className="text-sm text-muted-foreground">{tr("正在读取模型目录…")}</p>;
  const used = installed.reduce((n, m) => n + m.bytes, 0);

  const startOne = async (e: CatalogEntry) => {
    setMsg(null);
    const r = await alice().models.start([e.id]);
    if (!r.ok) setMsg(r.error?.startsWith('license_not_accepted') ? tr("先勾选同意它的许可证") : r.error === 'no_space' ? t.wizard.download.notEnough : (r.error ?? t.errors.generic));
  };

  return (
    <div className="space-y-5" data-testid="page-models">
      <SectionTitle sub={tr("查看当前组合的内存预算，管理模型文件与本机试运行。")}>{tr("模型与硬件")}</SectionTitle>
      <div className="model-tabs" aria-label={tr("模型管理视图")}>
        <button aria-pressed={tab === 'plan'} onClick={() => setTab('plan')}>{tr("配置与估算")}</button>
        <button aria-pressed={tab === 'files'} onClick={() => setTab('files')}>{tr("模型文件 ·")}{formatBytes(used)}</button>
      </div>
      {tab === 'plan' ? <ModelPicker cfg={cfg} update={update} catalog={catalog}/> : <>
      <Card className="divide-y py-2">
        <Row label={t.settings.models.dir} hint={<span className="font-mono" data-selectable>{cfg.models.dir || dir}</span>}>
          <Button
            variant="outline"
            size="sm"
            onClick={async () => {
              const d = await alice().models.chooseDir();
              if (d) setDir(d);
            }}
          >
            <FolderOpen />
            {t.wizard.local.changeDir}
          </Button>
        </Row>
        {cfg.mode === 'local' && (
          <Row label={tr("自动下载所选模型")} help={tr("组合变更后下载模型与依赖。受限模型需先接受许可，启动失败原因见「日志与诊断」。")}>
            <Switch aria-label={tr("自动下载所选模型")} checked={cfg.models.autoDownload} onCheckedChange={autoDownload => void update({ models: { autoDownload } })}/>
          </Row>
        )}
        <Row label={t.wizard.download.source}>
          <Select value={cfg.models.source} onValueChange={(v) => void update({ models: { source: v as DownloadSource } })}>
            <SelectTrigger className="w-52">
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
        </Row>
        {cfg.models.source === 'custom' ? (
          <Row label={t.wizard.download.customBase}>
            <Input className="w-72" value={cfg.models.customBase} onChange={(e) => void update({ models: { customBase: e.target.value } })} placeholder="https://hf.example.com" />
          </Row>
        ) : null}
        <Row label={t.wizard.download.hfToken} help={t.wizard.download.hfTokenHint}>
          <div className="flex gap-2">
            <Input className="w-56" type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder={cfg.models.hasHfToken ? t.wizard.api.keySaved : 'hf_…'} />
            <Button
              size="sm"
              variant="outline"
              disabled={!token}
              onClick={async () => {
                await alice().secrets.set(SECRET_KEYS.hfToken, token);
                setToken('');
              }}
            >
              {t.common.save}
            </Button>
          </div>
        </Row>
      </Card>
      {msg ? <p className="shake text-sm text-destructive">{msg}</p> : null}
      <p className="text-xs leading-relaxed text-muted-foreground">{tr("安装目录中的 GGUF 大脑支持单句文本试运行。先安装 llama.cpp，并将 llama-completion 加入 PATH。")}</p>
      {result && <p data-selectable role="status" className={result.ok ? 'text-sm text-success' : 'text-sm text-destructive'}>{result.message}</p>}
      <Card className="p-0">
        <ul className="divide-y">
          {catalog.models.map((m) => {
            const inst = installed.find((i) => i.id === m.id);
            const mine = items.filter((i) => i.modelId === m.id);
            const active = mine.some((i) => i.state === 'downloading' || i.state === 'queued' || i.state === 'verifying');
            const paused = mine.some((i) => i.state === 'paused' || i.state === 'error');
            const got = mine.reduce((n, i) => n + (i.state === 'done' ? i.size : i.received), 0);
            const L = catalog.licenses[m.license];
            const needAccept = L?.requiresAcceptance && !cfg.models.acceptedLicenses.includes(L.id);
            return (
              <li key={m.id} className="px-4 py-3" data-model={m.id}>
                <div className="flex items-center gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2 text-sm font-medium">
                      {authored(m.label)}
                      <Badge variant="outline" className="h-5 rounded-full px-2 text-[10px] font-normal">{COMP_LABEL()[m.component]}</Badge>
                      {m.access !== 'public' ? <Badge variant="outline" className="h-5 rounded-full px-2 text-[10px] font-normal text-warning">{t.wizard.download.needsToken}</Badge> : null}
                    </div>
                    <div className="truncate text-xs text-muted-foreground">
                      {formatBytes(entryBytes(m))} · {L?.name} · {inst ? `${t.settings.models.installed} ${new Date(inst.completedAt).toLocaleDateString(document.documentElement.lang)}` : t.settings.models.notInstalled}
                    </div>
                  </div>
                  {inst && m.component === 'llm' && m.files.some(f => f.path.endsWith('.gguf')) && (
                    <Button size="sm" variant="outline" disabled={!!testing} onClick={() => void testBrain(m.id)}><Play/>{testing === m.id ? tr("试运行中…") : tr("试运行大脑")}</Button>
                  )}
                  {inst ? (
                    <Button
                      size="sm"
                      variant="ghost"
                      className="text-destructive"
                      onClick={async () => {
                        await alice().models.remove(m.id);
                        refresh();
                      }}
                    >
                      <Trash2 />
                      {t.settings.models.remove}
                    </Button>
                  ) : active ? (
                    <Button size="sm" variant="outline" onClick={() => mine.forEach((i) => void alice().models.pause(i.id))}>
                      <Pause />
                      {t.common.pause}
                    </Button>
                  ) : paused ? (
                    <Button size="sm" variant="outline" onClick={() => mine.forEach((i) => void alice().models.resume(i.id))}>
                      <Play />
                      {t.common.resume}
                    </Button>
                  ) : (
                    <Button size="sm" variant="outline" onClick={() => void startOne(m)} disabled={!!needAccept}>
                      <Download />
                      {t.settings.models.download}
                    </Button>
                  )}
                </div>
                {needAccept && !inst ? (
                  <label className="mt-2 flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
                    <Checkbox checked={false} onCheckedChange={(v) => v === true && void update({ models: { acceptedLicenses: [...cfg.models.acceptedLicenses, L.id] } })} />
                    {t.wizard.download.accept(L.name)}
                  </label>
                ) : null}
                {mine.some(i => i.state === 'error') && <p role="alert" className="mt-2 break-all text-xs text-destructive">{mine.find(i => i.state === 'error')?.error || tr("下载失败，请检查来源与模型目录后重试。")}</p>}
                {mine.length > 0 && !inst ? <Progress value={(got / Math.max(1, entryBytes(m))) * 100} className="mt-2 h-1.5" /> : null}
              </li>
            );
          })}
        </ul>
      </Card></>}
    </div>
  );
}
