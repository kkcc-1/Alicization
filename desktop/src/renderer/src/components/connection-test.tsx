import { tr } from '@/i18n';
// Server address + password + "测试连接": health -> login -> info -> ws, one row per step.
import { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, PlugZap } from 'lucide-react';
import type { ConnectionStep, ServerTestReport } from '@shared/api';
import { connectionDetail } from '@shared/i18n/connection';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Badge } from '@/components/ui/badge';
import { StatusIcon } from '@/components/status-icon';
import { FieldError } from '@/components/field-error';
import { SecretNotice } from '@/components/secret-notice';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { cn } from '@/lib/utils';
import type { AppConfig } from '@shared/config';

const STEP_LABEL = (): Record<ConnectionStep['id'], string> => ({
  health: t.server.step.health,
  login: t.server.step.login,
  info: t.server.step.info,
  ws: t.server.step.ws,
});

export function ConnectionTest({ cfg, onResult, compact = false }: { cfg: AppConfig; onResult?: (r: ServerTestReport | null) => void; compact?: boolean }) {
  const [url, setUrl] = useState(cfg.server.url);
  const [password, setPassword] = useState('');
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [steps, setSteps] = useState<ConnectionStep[] | null>(null);
  const [report, setReport] = useState<ServerTestReport | null>(null);
  const [urlError, setUrlError] = useState<'empty' | 'invalid' | { message: string } | null>(null);
  const [shakeKey, setShakeKey] = useState(0);
  const lastUrl = useRef(cfg.server.url);
  useEffect(() => {
    if (lastUrl.current === cfg.server.url) return;
    lastUrl.current = cfg.server.url;
    setUrl(cfg.server.url);
    setPassword('');
    setUrlError(null);
    setReport(null);
    setSteps(null);
    onResult?.(null);
  }, [cfg.server.url, onResult]);

  useEffect(() => alice().server.onTestStep((s) => setSteps((prev) => (prev ? prev.map((p) => (p.id === s.id ? s : p)) : prev))), []);

  const run = async () => {
    const u = url.trim();
    if (!u) {
      setUrlError('empty');
      setShakeKey((k) => k + 1);
      return;
    }
    setUrlError(null);
    setBusy(true);
    setReport(null);
    onResult?.(null);
    setSteps((['health', 'login', 'info', 'ws'] as const).map((id) => ({ id, state: 'pending' })));
    try {
      // an empty password with one already saved means "use the saved one"
      const pw = password ? password : cfg.server.hasPassword && u === lastUrl.current ? null : '';
      const r = await alice().server.test(u, pw);
      setSteps(r.steps);
      setReport(r);
      onResult?.(r);
      if (r.ok) {
        lastUrl.current = r.url;
        setUrl(r.url);
        setPassword('');
      } else if (r.steps[0]?.code === 'bad_url') {
        setUrlError('invalid');
        setShakeKey((k) => k + 1);
      }
    } catch (e) {
      setUrlError({ message: e instanceof Error ? e.message : String(e) });
      setSteps(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className={cn('grid gap-4', compact ? 'grid-cols-1' : 'grid-cols-1')}>
        <div>
          <Label htmlFor="srv-url" className="mb-1.5">{t.wizard.server.url}</Label>
          <Input
            key={`u${shakeKey}`}
            id="srv-url"
            data-testid="server-url"
            disabled={busy}
            value={url}
            onChange={(e) => { setUrl(e.target.value); setUrlError(null); setReport(null); setSteps(null); onResult?.(null); }}
            placeholder={t.wizard.server.urlPlaceholder}
            aria-invalid={!!urlError}
            className={cn(urlError && 'shake')}
            spellCheck={false}
            onKeyDown={(e) => e.key === 'Enter' && void run()}
          />
          <FieldError message={urlError === 'empty' ? tr("先填服务器地址") : urlError === 'invalid' ? t.server.err.badUrl : urlError?.message ?? null} />
        </div>
        <div>
          <Label htmlFor="srv-pw" className="mb-1.5">{t.wizard.server.password}</Label>
          <div className="relative">
            <Input
              id="srv-pw"
              data-testid="server-password"
              type={show ? 'text' : 'password'}
              disabled={busy}
              value={password}
              onChange={(e) => { setPassword(e.target.value); setReport(null); setSteps(null); onResult?.(null); }}
              placeholder={cfg.server.hasPassword ? t.wizard.server.passwordSaved : t.wizard.server.passwordPlaceholder}
              className="pr-10"
              autoComplete="off"
              onKeyDown={(e) => e.key === 'Enter' && void run()}
            />
            <button type="button" aria-label={show ? tr("隐藏密码") : tr("显示密码")} onClick={() => setShow((s) => !s)} className="absolute top-1/2 right-2.5 -translate-y-1/2 text-muted-foreground hover:text-foreground">
              {show ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
            </button>
          </div>
        </div>
      </div>
      <SecretNotice />
      <div className="flex items-center gap-3">
        <Button onClick={() => void run()} disabled={busy} data-testid="server-test" variant={report?.ok ? 'outline' : 'default'}>
          <PlugZap />
          {busy ? t.common.testing : t.wizard.server.test}
        </Button>
        {!steps && !compact ? <span className="text-xs text-muted-foreground">{t.wizard.server.needTest}</span> : null}
      </div>

      {steps ? (
        <ol className="space-y-0.5 rounded-xl border bg-muted/30 p-2" data-testid="server-steps">
          {steps.map((s) => (
            <li key={s.id} data-step={s.id} data-state={s.state} className="flex items-start gap-3 rounded-lg px-2 py-1.5">
              <StatusIcon state={s.state} className="mt-0.5" />
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className={cn('text-sm', s.state === 'pending' || s.state === 'skip' ? 'text-muted-foreground' : 'font-medium')}>{STEP_LABEL()[s.id]}</span>
                  {s.ms !== undefined && s.state !== 'pending' ? <span className="font-mono text-xs text-muted-foreground tabular-nums">{t.common.ms(s.ms)}</span> : null}
                </div>
                {s.result || s.detail ? <div className={cn('text-xs', s.state === 'fail' ? 'text-destructive' : 'text-muted-foreground')}>{connectionDetail(s, t.server)}</div> : null}
              </div>
            </li>
          ))}
        </ol>
      ) : null}

      {report?.ok ? (
        <div className="rounded-xl border bg-card p-4" data-testid="server-summary">
          <div className="mb-3 text-xs font-medium tracking-wide text-muted-foreground">{t.wizard.server.supports}</div>
          <dl className="grid grid-cols-[6rem_1fr] gap-x-3 gap-y-2 text-sm">
            <dt className="text-muted-foreground">{t.wizard.server.brains}</dt>
            <dd className="flex flex-wrap gap-1.5">
              {report.brains.length ? report.brains.map((b) => (
                <Badge key={b.id} variant={b.available === false ? 'outline' : 'secondary'} className={cn(b.available === false && 'opacity-60')}>
                  {b.label || b.id}
                </Badge>
              )) : <span className="text-muted-foreground">{t.common.serverDefault}</span>}
            </dd>
            <dt className="text-muted-foreground">{t.wizard.server.personas}</dt>
            <dd className="flex flex-wrap gap-1.5">
              {report.personas.length ? report.personas.map((p) => <Badge key={p.id} variant="secondary">{p.label || p.id}</Badge>) : <span className="text-muted-foreground">{t.common.serverDefault}</span>}
            </dd>
            <dt className="text-muted-foreground">{t.wizard.server.clientTools}</dt>
            <dd data-testid="server-client-tools" className={report.clientTools ? 'text-success' : 'text-muted-foreground'}>
              {report.clientTools ? t.wizard.server.clientToolsYes : t.wizard.server.clientToolsNo}
            </dd>
          </dl>
        </div>
      ) : null}
    </div>
  );
}
