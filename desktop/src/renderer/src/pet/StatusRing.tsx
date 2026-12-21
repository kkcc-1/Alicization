// The pet's status ring. Motion only ever means something:
//   idle grey and still · listening sky blue, breathing with the mic level · user speaking brighter, following the
//   level · thinking an arc going round · speaking bars following her output level · tool: tool icon + name ·
//   error: shakes once and stays red · offline: desaturated with the reconnect countdown · muted: mic-off.
import { AlertTriangle, Mic, MicOff, WifiOff, Wrench } from 'lucide-react';
import type { PetStatus } from '@shared/api';
import { cn } from '@/lib/utils';

const RING: Record<PetStatus, string> = {
  idle: 'stroke-muted-foreground/40',
  listening: 'stroke-listen',
  user: 'stroke-listen',
  thinking: 'stroke-think',
  speaking: 'stroke-primary',
  tool: 'stroke-success',
  error: 'stroke-destructive',
  offline: 'stroke-muted-foreground/40',
  muted: 'stroke-muted-foreground/50',
};

export function StatusRing({
  status,
  micLevel,
  outLevel,
  countdown,
  size = 52,
}: {
  status: PetStatus;
  /** 0..1 */
  micLevel: number;
  /** 0..1 */
  outLevel: number;
  /** seconds to the next reconnect (offline) */
  countdown?: number | null;
  size?: number;
}) {
  const breathing = status === 'listening' || status === 'user';
  const scale = breathing ? 1 + Math.min(1, micLevel) * (status === 'user' ? 0.22 : 0.1) : 1;
  return (
    <div
      key={status === 'error' ? 'err' : 'ok'}
      data-testid="status-ring"
      data-status={status}
      className={cn('relative flex items-center justify-center rounded-full bg-card/90 shadow-soft backdrop-blur', status === 'error' && 'shake', status === 'offline' && 'grayscale')}
      style={{ width: size, height: size }}
    >
      <svg viewBox="0 0 52 52" className="absolute inset-0 size-full overflow-visible">
        <circle
          cx="26"
          cy="26"
          r="23"
          fill="none"
          strokeWidth={status === 'user' ? 3.5 : 2.5}
          strokeDasharray={status === 'offline' ? '4 5' : undefined}
          className={cn(RING[status], 'transition-[stroke,stroke-width] duration-200')}
          style={{ transform: `scale(${scale})`, transformOrigin: '26px 26px', transition: 'transform 90ms ease-out', opacity: status === 'user' ? 1 : status === 'listening' ? 0.75 + micLevel * 0.25 : 1 }}
        />
        {status === 'thinking' ? (
          <g className="spin-arc" style={{ transformOrigin: '26px 26px' }}>
            <path d="M26 3 a23 23 0 0 1 23 23" fill="none" strokeWidth="3" strokeLinecap="round" className="stroke-think" />
          </g>
        ) : null}
      </svg>
      <div className="relative flex items-center justify-center text-foreground">
        {status === 'speaking' ? (
          <div className="flex h-5 items-center gap-[3px]" aria-hidden>
            {[0.55, 0.95, 0.75, 1, 0.6].map((k, i) => (
              <span key={i} className="w-[3px] rounded-full bg-primary" style={{ height: `${Math.max(4, Math.min(20, 4 + outLevel * 18 * k))}px`, transition: 'height 70ms ease-out' }} />
            ))}
          </div>
        ) : status === 'thinking' ? (
          <div className="flex gap-[3px]" aria-hidden>
            {[0, 1, 2].map((i) => (
              <span key={i} className="size-[5px] rounded-full bg-think" />
            ))}
          </div>
        ) : status === 'tool' ? (
          <Wrench className="size-5 text-success" />
        ) : status === 'error' ? (
          <AlertTriangle className="size-5 text-destructive" />
        ) : status === 'offline' ? (
          countdown != null && countdown > 0 ? (
            <span className="font-mono text-sm font-semibold text-muted-foreground tabular-nums">{countdown}</span>
          ) : (
            <WifiOff className="size-5 text-muted-foreground" />
          )
        ) : status === 'muted' ? (
          <MicOff className="size-5 text-muted-foreground" />
        ) : (
          <Mic className={cn('size-5 transition-colors duration-200', status === 'idle' ? 'text-muted-foreground' : 'text-listen')} />
        )}
      </div>
    </div>
  );
}
