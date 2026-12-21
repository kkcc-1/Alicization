import { tr } from '@/i18n';
// Confirmation cards next to the pet: "她想打开『微信』" 允许 / 拒绝 / 总是允许, with a 15 s ring that runs down
// (no answer = 拒绝 by timeout, decided in the main process).
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import type { ConfirmDecision, ConfirmRequest } from '@shared/api';
import { Button } from '@/components/ui/button';
import { alice } from '@/bridge';
import { t } from '@/i18n';

function CountdownRing({ createdAt, timeoutMs }: { createdAt: number; timeoutMs: number }) {
  const [left, setLeft] = useState(() => Math.max(0, timeoutMs - (Date.now() - createdAt)));
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      setLeft(Math.max(0, timeoutMs - (Date.now() - createdAt)));
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [createdAt, timeoutMs]);
  const r = 15;
  const c = 2 * Math.PI * r;
  const frac = left / timeoutMs;
  const secs = Math.ceil(left / 1000);
  return (
    <div className="relative size-10 shrink-0" title={t.confirm.timeoutHint(secs)} data-testid="countdown">
      <svg viewBox="0 0 36 36" className="size-10 -rotate-90">
        <circle cx="18" cy="18" r={r} fill="none" strokeWidth="3" className="stroke-muted" />
        <circle cx="18" cy="18" r={r} fill="none" strokeWidth="3" strokeLinecap="round" className={frac < 0.34 ? 'stroke-destructive' : 'stroke-primary'} strokeDasharray={c} strokeDashoffset={c * (1 - frac)} />
      </svg>
      <span className="absolute inset-0 flex items-center justify-center font-mono text-xs font-semibold tabular-nums">{secs}</span>
    </div>
  );
}

export function Confirm() {
  const [reqs, setReqs] = useState<ConfirmRequest[]>([]);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    void alice().confirm.ready().then(setReqs);
    return alice().confirm.onRequests(setReqs);
  }, []);
  useLayoutEffect(() => {
    if (box.current) alice().confirm.setHeight(box.current.getBoundingClientRect().height + 16);
  }, [reqs]);

  const answer = (id: string, d: ConfirmDecision) => {
    setReqs((r) => r.filter((x) => x.id !== id));
    void alice().confirm.respond(id, d);
  };

  return (
    <div className="flex h-full items-end justify-end p-2">
      <div ref={box} className="flex w-full flex-col gap-2" data-testid="confirm-stack">
        <AnimatePresence initial>
          {reqs.slice(-3).map((r) => (
            <motion.div
              key={r.id}
              layout
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, x: 12 }}
              transition={{ duration: 0.2, ease: 'easeOut' }}
              className="rounded-2xl border bg-card p-3.5 shadow-[0_8px_30px_oklch(0_0_0/0.12)]"
              data-testid="confirm-card"
              data-id={r.id}
            >
              <div className="flex items-start gap-3">
                <CountdownRing createdAt={r.createdAt} timeoutMs={r.timeoutMs} />
                <div className="min-w-0 flex-1">
                  <div className="text-[11px] text-muted-foreground">{r.tool === 'agent_codex_app' ? tr("应用访问授权仅限本次任务") : r.tool === 'agent_codex_desktop' ? tr("允许 Codex 查看屏幕并操作电脑？") : t.toolNames[r.tool] ?? r.tool}</div>
                  <div className="max-h-28 overflow-auto text-sm leading-snug font-medium wrap-anywhere">
                    {!r.id.startsWith('acp:') && t.confirm.wants}
                    {r.summary}
                  </div>
                  {r.detail ? <div className="mt-0.5 truncate text-xs text-muted-foreground" title={r.detail}>{r.detail}</div> : null}
                </div>
              </div>
              <div className="mt-3 flex items-center gap-1.5">
                <Button size="sm" className="flex-1" onClick={() => answer(r.id, 'allow')} data-testid="confirm-allow">
                  {r.tool === 'agent_codex_app' ? tr("允许一次") : r.id.startsWith('acp:') ? tr("仅允许这一次") : t.common.allow}
                </Button>
                {r.tool === 'agent_codex_app' && <Button size="sm" variant="outline" onClick={() => answer(r.id, 'task')} data-testid="confirm-task">
                  {tr("本任务内允许")}
                </Button>}
                <Button size="sm" variant="outline" className="flex-1" onClick={() => answer(r.id, 'deny')} data-testid="confirm-deny">
                  {t.common.deny}
                </Button>
                {!r.id.startsWith('acp:') && <Button size="sm" variant="ghost" onClick={() => answer(r.id, 'always')} data-testid="confirm-always" className="text-muted-foreground">
                  {t.common.alwaysAllow}
                </Button>}
              </div>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </div>
  );
}
