import type { ReactNode } from 'react';
import { ChevronDown, CircleHelp, X } from 'lucide-react';
import { Popover } from 'radix-ui';
import { tr } from '@/i18n';
import { cn } from '@/lib/utils';

export function Help({ label, children }: { label: string; children: ReactNode }) {
  const name = tr('查看{0}说明', label);
  return (
    <Popover.Root>
      <Popover.Trigger type="button" aria-label={name} className="help-trigger">
        <CircleHelp size={16} />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content side="right" sideOffset={10} collisionPadding={12} aria-label={name} className="help-content" data-selectable>
          <div className="mb-1 flex items-center justify-between gap-2 font-semibold text-foreground">
            {label}
            <Popover.Close aria-label={tr("关闭")} className="help-trigger"><X size={15} /></Popover.Close>
          </div>
          {children}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

export function Details({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <details className="settings-details">
      <summary>{icon}{title}<ChevronDown size={16} className="ml-auto" /></summary>
      {children}
    </details>
  );
}

/** The small diamond used before titles and in the step progress. */
export function Diamond({ className, glow = false }: { className?: string; glow?: boolean }) {
  return (
    <span
      aria-hidden
      className={cn(
        'inline-block size-2 rotate-45 rounded-[2px] bg-primary',
        glow && 'shadow-[0_0_0_3px_color-mix(in_oklch,var(--primary)_30%,transparent)]',
        className,
      )}
    />
  );
}

export function SectionTitle({ children, sub, right }: { children: string; sub?: ReactNode; right?: ReactNode }) {
  return (
    <div className="section-heading mb-5 flex items-end justify-between gap-4">
      <div className="flex items-center gap-1.5">
        <h2 className="flex items-center gap-2.5 text-lg font-semibold tracking-tight">
          <Diamond />
          {children}
        </h2>
        {sub && <Help label={children}>{sub}</Help>}
      </div>
      {right}
    </div>
  );
}

export function Logo({ size = 28, className }: { size?: number; className?: string }) {
  return (
    <img
      src="./brand/app-64.png"
      srcSet="./brand/app-32.png 32w, ./brand/app-64.png 64w, ./brand/app-128.png 128w, ./brand/app-256.png 256w"
      sizes={`${size}px`}
      alt=""
      width={size}
      height={size}
      draggable={false}
      className={cn('shrink-0 rounded-[23%] shadow-soft', className)}
    />
  );
}

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cn('rounded-2xl border bg-card p-5 shadow-soft', className)}>{children}</div>;
}

export function Row({ label, hint, help, children, className }: { label: string; hint?: ReactNode; help?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <div className={cn('flex items-center justify-between gap-6 py-3', className)}>
      <div className="min-w-0">
        <div className="flex items-center gap-1 text-sm font-medium">{label}{help && <Help label={label}>{help}</Help>}</div>
        {hint ? <div className="mt-0.5 text-xs text-muted-foreground">{hint}</div> : null}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}
