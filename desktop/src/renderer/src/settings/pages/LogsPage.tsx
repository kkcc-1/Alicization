import { useEffect, useState } from 'react';
import { ChevronRight, FileArchive, FolderOpen } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { DevlogStatusInfo, ErrorRecord } from '@shared/api';
import type { AppConfig, DeepPartial } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Card, Row, SectionTitle } from '@/components/brand';
import { alice } from '@/bridge';
import { t, tr } from '@/i18n';
import { cn } from '@/lib/utils';

function ErrorItem({ e }: { e: ErrorRecord }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="px-4 py-2.5">
      <button type="button" className="flex w-full items-start gap-2 text-left" onClick={() => setOpen((o) => !o)}>
        <ChevronRight className={cn('mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform duration-150', open && 'rotate-90')} />
        <span className={cn('mt-1.5 size-2 shrink-0 rounded-full', e.level === 'warn' ? 'bg-warning' : 'bg-destructive')} />
        <span className="min-w-0 flex-1">
          <span className="flex items-baseline gap-2 text-xs">
            <span className="font-mono text-muted-foreground tabular-nums">{new Date(e.ts).toLocaleString(document.documentElement.lang, { hour12: false })}</span>
            <span className="rounded bg-muted px-1.5 font-mono">{e.source}</span>
            {e.code ? <span className="font-mono text-muted-foreground">{e.code}</span> : null}
          </span>
          <span className="mt-0.5 block truncate text-sm">{e.message}</span>
        </span>
      </button>
      <AnimatePresence initial={false}>
        {open ? (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.2, ease: 'easeOut' }} className="overflow-hidden">
            <pre data-selectable className="mt-2 ml-8 max-h-64 overflow-auto rounded-lg bg-muted p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap">
              {e.message}
              {e.stack ? `\n\n${t.settings.logs.stack}:\n${e.stack}` : ''}
              {e.context ? `\n\n${t.settings.logs.context}:\n${JSON.stringify(e.context, null, 2)}` : ''}
              {`\n\napp ${e.app_version} · ${e.os}${e.session_id ? ` · session ${e.session_id}` : ''}`}
            </pre>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </li>
  );
}

export function LogsPage({ cfg, update }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig> }) {
  const [errors, setErrors] = useState<ErrorRecord[]>([]);
  const [exporting, setExporting] = useState(false);
  const [exported, setExported] = useState<string | null>(null);
  const [upload, setUpload] = useState<DevlogStatusInfo | null>(null);
  useEffect(() => {
    void alice().logs.recentErrors().then(setErrors);
  }, []);
  useEffect(() => {
    if (!cfg.logging.uploadToServer) {
      setUpload(null);
      return;
    }
    let alive = true;
    const tick = () => void alice().logs.devlogStatus().then((s) => alive && setUpload(s)).catch(() => undefined);
    tick();
    const id = setInterval(tick, 3000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [cfg.logging.uploadToServer]);
  return (
    <div className="space-y-5" data-testid="page-logs">
      <SectionTitle>{t.settings.logs.title}</SectionTitle>
      <Card className="divide-y py-2">
        <Row label={tr("上传调试日志")} help={t.settings.logs.uploadToServerHint} hint={tr("对话、设备和诊断信息会发给当前服务器，并在本机保存。")}>
          <Switch
            aria-label={tr("上传调试日志")}
            checked={cfg.logging.uploadToServer}
            onCheckedChange={(v) => void update({ logging: { uploadToServer: v } })}
            data-testid="upload-to-server"
          />
        </Row>
        {cfg.logging.uploadToServer && upload ? (
          <p className="px-4 pb-2 text-xs text-muted-foreground" data-testid="upload-status">
            {t.settings.logs.uploadStatus(upload)}
          </p>
        ) : null}
        <Row label={t.settings.logs.logTranscript} help={t.settings.logs.logTranscriptHint}>
          <Switch aria-label={t.settings.logs.logTranscript} checked={cfg.logging.logTranscript || cfg.logging.uploadToServer} disabled={cfg.logging.uploadToServer} onCheckedChange={(v) => void update({ logging: { logTranscript: v } })} />
        </Row>
        <Row label={t.settings.logs.export} help={t.settings.logs.exportHint} hint={exported && t.settings.logs.exported(exported)}>
          <div className="flex gap-2">
            <Button variant="outline" size="sm" onClick={() => void alice().logs.openFolder()}>
              <FolderOpen />
              {t.settings.logs.openFolder}
            </Button>
            <Button
              size="sm"
              disabled={exporting}
              data-testid="export-diag"
              onClick={async () => {
                setExporting(true);
                try {
                  const r = await alice().logs.exportDiagnostics();
                  if (r.ok && r.path) setExported(r.path);
                } finally {
                  setExporting(false);
                }
              }}
            >
              <FileArchive />
              {t.settings.logs.export}
            </Button>
          </div>
        </Row>
      </Card>
      <div>
        <div className="mb-2 flex items-center justify-between">
          <h3 className="text-sm font-semibold">
            {t.settings.logs.recentErrors} <span className="font-normal text-muted-foreground">({errors.length})</span>
          </h3>
          {errors.length ? (
            <Button
              variant="ghost"
              size="xs"
              onClick={async () => {
                await alice().logs.clearErrors();
                setErrors([]);
              }}
            >
              {t.settings.logs.clear}
            </Button>
          ) : null}
        </div>
        <Card className="p-0">
          {errors.length === 0 ? (
            <p className="px-4 py-6 text-center text-sm text-muted-foreground">{t.settings.logs.noErrors}</p>
          ) : (
            <ul className="divide-y" data-testid="error-list">
              {errors.slice(0, 200).map((e, i) => (
                <ErrorItem key={`${e.ts}-${i}`} e={e} />
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}
