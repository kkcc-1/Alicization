import { tr } from '@/i18n';
// Frameless window chrome: a draggable bar. Windows: the native caption buttons are drawn by Electron's
// titleBarOverlay on the right (we keep that area free). macOS: traffic lights on the left. Linux: our own buttons.
import type { ReactNode } from 'react';
import { Minus, Square, X } from 'lucide-react';
import { alice } from '@/bridge';
import { cn } from '@/lib/utils';

function Caption({ live }: { live: boolean }) {
  const b = 'flex h-10 w-[46px] items-center justify-center text-muted-foreground transition-colors duration-150';
  return (
    <div className={cn('no-drag absolute top-0 right-0 flex', !live && 'pointer-events-none')} aria-hidden={!live}>
      <button type="button" aria-label={tr("最小化")} className={cn(b, 'hover:bg-muted')} onClick={() => void alice().windows.minimize()}>
        <Minus className="size-4" />
      </button>
      <button type="button" aria-label={tr("最大化")} className={cn(b, 'hover:bg-muted')} onClick={() => void alice().windows.toggleMaximize()}>
        <Square className="size-3.5" />
      </button>
      <button type="button" aria-label={tr("关闭")} className={cn(b, 'hover:bg-destructive hover:text-white')} onClick={() => void alice().windows.close()}>
        <X className="size-4" />
      </button>
    </div>
  );
}

export function TitleBar({ left, center, right, className }: { left?: ReactNode; center?: ReactNode; right?: ReactNode; className?: string }) {
  const api = alice();
  const mac = api.platform === 'darwin';
  // Linux draws its own buttons; the browser mock draws them too (inert) so screenshots show the real layout
  const ownButtons = api.platform === 'linux' || api.isMock;
  return (
    <header className={cn('drag relative flex h-10 shrink-0 items-center gap-3 select-none', mac ? 'pl-20' : 'pl-4', mac ? 'pr-4' : 'pr-[148px]', className)}>
      <div className="no-drag flex min-w-0 items-center gap-2">{left}</div>
      <div className="pointer-events-none absolute inset-x-0 top-0 flex h-10 items-center justify-center">
        <div className="no-drag pointer-events-auto">{center}</div>
      </div>
      <div className="no-drag ml-auto flex items-center gap-2">{right}</div>
      {ownButtons && !mac ? <Caption live={!api.isMock} /> : null}
    </header>
  );
}
