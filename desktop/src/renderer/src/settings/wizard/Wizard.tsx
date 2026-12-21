import { tr, authored, getLanguage } from '@/i18n';
// First-run wizard. Left: the character on a soft striped stage with a speech bubble (typewriter) saying what this
// step is for. Right: the step card. Top: diamond progress. Server mode skips the download step.
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Check, Cloud, Cpu, FolderOpen, Info, Server, ShieldCheck } from 'lucide-react';
import type { AppInfo, EngineStartResult, ServerTestReport } from '@shared/api';
import { formatBytes, type Catalog } from '@shared/catalog';
import { supportsLocalLive, type AppConfig, type DeepPartial, type Mode } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Character } from '@/components/character';
import { Logo, SectionTitle } from '@/components/brand';
import { UpdatePrompt } from '@/components/updates';
import { NextButton } from '@/components/next-button';
import { StepProgress } from '@/components/step-progress';
import { TitleBar } from '@/components/title-bar';
import { PreviewButton } from '@/pet/AssistantPreview';
import { Typewriter } from '@/components/typewriter';
import { ConnectionTest } from '@/components/connection-test';
import { ModelPicker } from '@/components/model-picker';
import { localBrainSelected } from '@shared/module-check';
import { LivePanel } from '@/components/live-panel';
import { ApiConfig } from '@/components/api-config';
import { DownloadPanel, selectedIds } from '@/components/download-panel';
import { ToolsPanel } from '@/components/tools-panel';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { cn } from '@/lib/utils';
import { LanguageButton } from '../LanguageScreen';
import { AboutPage } from '../pages/AboutPage';
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from '@/components/ui/dialog';

type StepId = 'welcome' | 'mode' | 'configure' | 'download' | 'tools' | 'done';
const stepLabels = (): Record<StepId, string> => ({
  welcome: t.wizard.progress[0],
  mode: t.wizard.progress[1],
  configure: t.wizard.progress[2],
  download: t.wizard.progress[3],
  tools: t.wizard.progress[4],
  done: t.wizard.progress[5],
});

function stepsFor(mode: Mode | null): StepId[] {
  if (mode === 'api') return ['welcome', 'mode', 'configure', 'done'];
  return mode === 'local' ? ['welcome', 'mode', 'configure', 'download', 'tools', 'done'] : ['welcome', 'mode', 'configure', 'tools', 'done'];
}

function ModeCard({ mode, active, icon, onPick }: { mode: Mode; active: boolean; icon: ReactNode; onPick: () => void }) {
  const m = t.wizard.mode[mode];
  return (
    <motion.button
      type="button"
      data-testid={`mode-${mode}`}
      aria-pressed={active}
      onClick={onPick}
      whileHover={{ y: -2 }}
      transition={{ duration: 0.15, ease: 'easeOut' }}
      className={cn(
        'relative flex h-full flex-col items-start gap-3 rounded-2xl border bg-card p-5 text-left shadow-soft transition-colors duration-200',
        active ? 'border-primary ring-2 ring-primary/30' : 'hover:border-foreground/20',
      )}
    >
      <AnimatePresence>
        {active ? (
          <motion.span
            key="check"
            className="absolute top-3 right-3 flex size-6 items-center justify-center rounded-full bg-primary text-primary-foreground"
            initial={{ scale: 0, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            exit={{ scale: 0, opacity: 0 }}
            transition={{ type: 'spring', stiffness: 520, damping: 24, duration: 0.25 }}
          >
            <Check className="size-3.5" strokeWidth={3} />
          </motion.span>
        ) : null}
      </AnimatePresence>
      <span className={cn('flex size-11 items-center justify-center rounded-xl transition-colors duration-200', active ? 'bg-primary text-primary-foreground' : 'bg-muted text-foreground')}>{icon}</span>
      <span>
        <span className="block text-base font-semibold">{m.title}</span>
        <span className="mt-1 block text-sm leading-snug text-muted-foreground">{mode === 'local' ? tr("下载本机模型，单独试运行文本大脑") : mode === 'api' ? tr("用一个对话密钥开始聊天") : m.desc}</span>
      </span>
      <span className="mt-auto flex flex-wrap gap-1.5">
        {(mode === 'local' ? [tr("内存估算"), tr("文本试跑")] : mode === 'api' ? [tr("流式对话"), ...(alice().platform === 'win32' ? [tr("Windows 语音")] : [])] : m.needs).map((n) => (
          <Badge key={n} variant="outline" className="rounded-full font-normal">
            {n}
          </Badge>
        ))}
      </span>
    </motion.button>
  );
}

export function Wizard({ cfg, update, onFinishing, onFinished, onChooseLanguage }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig>; onFinishing: (value: boolean) => void; onFinished: (r: EngineStartResult | null) => void; onChooseLanguage: () => void }) {
  const LABEL = stepLabels();
  const stepBody = useRef<HTMLDivElement>(null);
  const [liveBusy, setLiveBusy] = useState(false);
  const supportsLive = supportsLocalLive(alice().platform);
  const steps = stepsFor(cfg.mode);
  const [idx, setIdx] = useState(() => Math.min(cfg.setupStep, cfg.mode === 'api' ? 2 : steps.length - 1));
  const [dir, setDir] = useState(1);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [serverReport, setServerReport] = useState<ServerTestReport | null>(null);
  const [apiReady, setApiReady] = useState(false);
  const [downloadsDone, setDownloadsDone] = useState(false);
  const [finishError, setFinishError] = useState('');
  const [finishing, setFinishing] = useState(false);
  const [notReady, setNotReady] = useState<EngineStartResult | null>(null);
  const [installed, setInstalled] = useState<string[]>([]);
  const step = steps[Math.min(idx, steps.length - 1)];

  useEffect(() => {
    void alice().models.catalog().then(setCatalog);
    void alice().app.info().then(setInfo);
  }, []);
  useEffect(() => {
    if (step === 'done') void alice().models.installed().then((l) => setInstalled(l.map((m) => m.id)));
  }, [step]);

  const go = (d: number) => {
    const next = Math.max(0, Math.min(steps.length - 1, idx + d));
    setDir(d);
    setIdx(next);
    if (next !== cfg.setupStep) void update({ setupStep: next });
  };

  const bubble = (() => {
    const b = t.wizard.bubble;
    switch (step) {
      case 'welcome':
        return supportsLive ? tr('输入密钥，开始和我聊天吧。') : b.welcome;
      case 'mode':
        return b.mode;
      case 'configure':
        return cfg.mode === 'local' ? b.local : cfg.mode === 'api' ? b.api : b.server;
      case 'download':
        return b.download;
      case 'tools':
        return b.tools;
      default:
        return cfg.mode === 'server' ? b.doneServer : cfg.mode === 'api' ? tr("可以开始了。工作台里可以聊天，也能随时停止回复。") : b.doneLocal;
    }
  })();

  const canNext = (() => {
    switch (step) {
      case 'mode':
        return !!cfg.mode;
      case 'configure':
        if (cfg.mode === 'server') return !!serverReport?.ok;
        if (cfg.mode === 'api') return apiReady && cfg.api.llm.hasKey;
        return localBrainSelected(cfg);
      case 'download':
        return downloadsDone;
      default:
        return true;
    }
  })();

  const finish = async () => {
    setFinishError('');
    onFinishing(true);
    setFinishing(true);
    try {
      const r = await alice().setup.finish();
      alice().logs.write('info', `wizard finished in ${cfg.mode} mode`);
      if (r.engine && !r.engine.ok) {
        setNotReady(r.engine);
        return;
      }
      onFinished(r.engine);
    } catch (e) {
      onFinishing(false);
      setFinishError(e instanceof Error ? e.message : String(e));
    } finally {
      setFinishing(false);
    }
  };

  useEffect(() => () => onFinishing(false), []); // eslint-disable-line react-hooks/exhaustive-deps

  const pickMode = (m: Mode) => {
    if (m !== cfg.mode) setServerReport(null);
    setApiReady(false);
    setDownloadsDone(false);
    void update({ mode: m, setupStep: 1, server: { live: false } });
  };

  let body: ReactNode;
  if (step === 'welcome') {
    body = (
      <div className="space-y-4" data-testid="step-welcome">
        <div className="flex items-center gap-4">
          <h1 className="text-2xl font-semibold tracking-tight">{t.wizard.welcome.title}</h1>
        </div>
        {supportsLive ? <LivePanel onBusy={setLiveBusy} /> : <p className="text-sm leading-relaxed">{t.wizard.welcome.intro}</p>}
        <div className="welcome-actions">
        {supportsLive && <Button variant="outline" disabled={liveBusy} data-testid="quick-api"
          onClick={async () => {
            await update({ mode: 'api', setupStep: 2, server: { live: false } });
            setApiReady(false);
            setDir(1);
            setIdx(2);
          }}>
          <Cloud size={16} />
          {tr("API 对话 · 免下载")}
        </Button>}
        <PreviewButton />
        </div>
        {!supportsLive && <div className="rounded-xl border bg-muted/30 p-4">
          <div className="mb-2 flex items-center gap-2 text-sm font-medium">
            <ShieldCheck className="size-4 text-success" />
            {t.wizard.welcome.privacyTitle}
          </div>
          <ul className="space-y-1.5 text-sm text-muted-foreground">
            {[...t.wizard.welcome.privacyItems.slice(0, 3), cfg.logging.uploadToServer ? tr("开发调试上传已开启。会话文字和诊断日志会发往配置的 ALICE 服务器，可在「日志」关闭。") : tr("开发调试上传已关闭。对话文字是否保存在本机取决于日志设置。")].map((p) => (
              <li key={p} className="flex gap-2">
                <span className="mt-2 size-1 shrink-0 rounded-full bg-muted-foreground/60" />
                {p}
              </li>
            ))}
          </ul>
          <div className="mt-3 flex items-center gap-2 text-xs text-muted-foreground">
            <FolderOpen className="size-3.5" />
            {t.wizard.welcome.logsAt}：<span className="truncate font-mono" data-selectable>{info?.logsDir ?? '…'}</span>
          </div>
        </div>}
      </div>
    );
  } else if (step === 'mode') {
    body = (
      <div data-testid="step-mode">
        <SectionTitle sub={t.wizard.mode.subtitle}>{t.wizard.mode.title}</SectionTitle>
        <div className="grid grid-cols-3 gap-3">
          <ModeCard mode="server" active={cfg.mode === 'server'} icon={<Server className="size-5" />} onPick={() => pickMode('server')} />
          <ModeCard mode="local" active={cfg.mode === 'local'} icon={<Cpu className="size-5" />} onPick={() => pickMode('local')} />
          <ModeCard mode="api" active={cfg.mode === 'api'} icon={<Cloud className="size-5" />} onPick={() => pickMode('api')} />
        </div>
      </div>
    );
  } else if (step === 'configure') {
    body =
      cfg.mode === 'server' ? (
        <div data-testid="step-server">
          <SectionTitle>{t.wizard.server.title}</SectionTitle>
          <ConnectionTest cfg={cfg} onResult={setServerReport} />
        </div>
      ) : cfg.mode === 'local' ? (
        <div data-testid="step-local">
          <SectionTitle>{t.wizard.local.title}</SectionTitle>
          {catalog ? <ModelPicker cfg={cfg} update={update} catalog={catalog} initialize /> : null}
        </div>
      ) : (
        <div data-testid="step-api">
          <SectionTitle sub={t.wizard.api.subtitle}>{t.wizard.api.title}</SectionTitle>
          <ApiConfig cfg={cfg} onReady={setApiReady} />
        </div>
      );
  } else if (step === 'download') {
    body = (
      <div data-testid="step-download">
        <SectionTitle>{t.wizard.download.title}</SectionTitle>
        {catalog ? <DownloadPanel cfg={cfg} update={update} catalog={catalog} onAllDone={setDownloadsDone} /> : null}
      </div>
    );
  } else if (step === 'tools') {
    body = (
      <div data-testid="step-tools">
        <SectionTitle>{t.wizard.tools.title}</SectionTitle>
        <ToolsPanel />
      </div>
    );
  } else {
    const ids = selectedIds(cfg);
    const picked = catalog ? catalog.models.filter((m) => ids.includes(m.id) || (m.required && cfg.mode && m.modes.includes(cfg.mode))) : [];
    body = (
      <div data-testid="step-done">
        {finishError && <p role="alert" className="mb-3 text-sm text-destructive">{finishError}</p>}
        <SectionTitle>{t.wizard.done.title}</SectionTitle>
        <dl className="grid grid-cols-[7rem_1fr] gap-x-4 gap-y-3 rounded-xl border p-4 text-sm">
          <dt className="text-muted-foreground">{t.wizard.done.mode}</dt>
          <dd className="font-medium">{cfg.mode ? t.settings.connection.modeNames[cfg.mode] : '—'}</dd>
          {cfg.mode === 'server' ? (
            <>
              <dt className="text-muted-foreground">{t.wizard.done.target}</dt>
              <dd className="truncate font-mono text-xs leading-5">{cfg.server.url}</dd>
            </>
          ) : cfg.mode === 'api' ? (
            <>
              <dt className="text-muted-foreground">{tr("对话大脑")}</dt>
              <dd className="break-all">{cfg.api.llm.model}</dd>
              <dt className="text-muted-foreground">{tr("服务地址")}</dt>
              <dd className="break-all">{cfg.api.llm.baseUrl}</dd>
            </>
          ) : (
            <>
              <dt className="text-muted-foreground">{t.wizard.done.models}</dt>
              <dd className="flex flex-wrap gap-1.5">
                {picked.map((m) => (
                  <Badge key={m.id} variant={installed.includes(m.id) ? 'secondary' : 'outline'} className="font-normal">
                    {authored(m.label)} · {formatBytes(m.files.reduce((n, f) => n + f.size, 0))} ·{' '}
                    <span className={installed.includes(m.id) ? 'text-success' : 'text-muted-foreground'}>
                      {installed.includes(m.id) ? t.wizard.done.modelInstalled : t.wizard.done.modelMissing}
                    </span>
                  </Badge>
                ))}
              </dd>
            </>
          )}
          <dt className="text-muted-foreground">{t.wizard.done.tools}</dt>
          <dd className="text-sm">
            {cfg.mode === 'api' ? tr("仅对话，不执行桌面操作") : Object.entries(cfg.tools.policies)
              .filter(([, p]) => p !== 'off')
              .map(([n]) => t.toolNames[n] ?? n)
              .join(getLanguage() === 'en' ? ', ' : '、')}
          </dd>
        </dl>
        <AnimatePresence>
          {notReady ? (
            <motion.div
              key="nr"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25, ease: 'easeOut' }}
              className="mt-4 flex gap-3 rounded-xl border border-warning/50 bg-warning/10 p-4"
              data-testid="not-ready"
            >
              <Info className="mt-0.5 size-5 shrink-0 text-warning" />
              <div>
                <div className="text-sm font-semibold">{t.wizard.done.notReadyTitle}</div>
                <p className="mt-1 text-sm text-muted-foreground">{t.wizard.done.notReady}</p>
                <Button size="sm" variant="outline" className="mt-3" onClick={() => onFinished(notReady)}>
                  {t.common.close}
                </Button>
              </div>
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>
    );
  }

  return (
    <div className="setup-shell flex h-full flex-col bg-background">
      <TitleBar
        left={
          <>
            <Logo size={20} />
            <span className="text-sm font-semibold">{t.app.name}</span>
          </>
        }
        center={supportsLive && step === 'welcome' ? null : <StepProgress labels={steps.map((s) => LABEL[s])} index={idx} />}
      />
      <div className="flex min-h-0 flex-1">
        <aside className="character-stage relative hidden w-[40%] min-w-[300px] flex-col overflow-hidden border-r md:flex">
          <div className="relative z-10 mx-6 mt-6">
            <div className="relative rounded-2xl border bg-card/95 px-4 py-3 text-[15px] leading-relaxed shadow-soft backdrop-blur" data-testid="bubble">
              <Typewriter key={bubble} text={bubble} />
              <span className="absolute -bottom-[7px] left-12 size-3 rotate-45 border-r border-b bg-card/95" />
            </div>
          </div>
          <Character className="min-h-0 flex-1" focus="bust" />
          <div className="character-credit">{t.app.characterName}</div>
        </aside>
        <main className="flex min-w-0 flex-1 flex-col">
          {!(supportsLive && step === 'welcome') && <div className="shrink-0 px-8 pt-5 text-xs font-medium tracking-wide text-muted-foreground">
            {tr("第 {0} / {1} 步 · {2}", idx + 1, steps.length, LABEL[step])}
          </div>}
          <div ref={stepBody} className="flex min-h-0 flex-1 flex-col overflow-y-auto px-8 py-5">
            <AnimatePresence mode="wait" initial={false} custom={dir} onExitComplete={() => stepBody.current?.scrollTo(0, 0)}>
              <motion.div
                className={step === 'welcome' ? 'my-auto shrink-0' : 'shrink-0'}
                key={`${step}-${cfg.mode}`}
                custom={dir}
                initial={{ opacity: 0, x: dir * 18 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: dir * -18 }}
                transition={{ duration: 0.22, ease: 'easeOut' }}
              >
                {body}
              </motion.div>
            </AnimatePresence>
          </div>
          <footer className="flex items-center justify-between gap-3 border-t px-8 py-4">
            <div className="flex items-center">
              <UpdatePrompt />
              <LanguageButton onClick={onChooseLanguage} />
              <Dialog>
                <DialogTrigger asChild>
                  <button type="button" className="language-switch" title={tr('版权说明')} aria-label={tr('版权说明')} data-testid="wizard-credits"><Info size={18} /></button>
                </DialogTrigger>
                <DialogContent className="max-h-[86vh] overflow-y-auto" aria-describedby={undefined}>
                  <DialogTitle>{t.settings.about.title}</DialogTitle>
                  <AboutPage creditsOnly />
                </DialogContent>
              </Dialog>
            </div>
            {idx > 0 && <Button variant="ghost" onClick={() => go(-1)} disabled={finishing}>
              {t.common.back}
            </Button>}
            <div className="flex items-center gap-3">
              {step === 'download' && !downloadsDone ? (
                <button type="button" className="text-xs text-muted-foreground underline-offset-2 hover:underline" onClick={() => go(1)} data-testid="dl-skip">
                  {t.wizard.download.skip}
                </button>
              ) : null}
              {step === 'mode' && !cfg.mode ? <span className="text-xs text-muted-foreground">{t.wizard.mode.pickHint}</span> : null}
              {supportsLive && step === 'welcome' ? (
                <Button variant="outline" data-testid="next" disabled={liveBusy} onClick={() => go(1)}>{tr('其他配置方式')}</Button>
              ) : step === 'done' ? (
                <NextButton enabled={!finishing && !notReady} onClick={() => void finish()} icon={false}>
                  {t.wizard.done.start}
                </NextButton>
              ) : (
                <NextButton enabled={canNext} onClick={() => go(1)}>
                  {t.common.next}
                </NextButton>
              )}
            </div>
          </footer>
        </main>
      </div>
    </div>
  );
}
