// One status glyph for every "row that checks something": spinner -> check pops / cross shakes.
import { Check, Minus, X, AlertTriangle } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { cn } from '@/lib/utils';

export type RowState = 'pending' | 'running' | 'ok' | 'fail' | 'skip' | 'warn' | 'unavailable';

export function StatusIcon({ state, className }: { state: RowState; className?: string }) {
  return (
    <span className={cn('relative inline-flex size-5 shrink-0 items-center justify-center', className)} data-state={state}>
      <AnimatePresence mode="wait" initial={false}>
        {state === 'running' ? (
          <motion.svg key="run" viewBox="0 0 20 20" className="size-5 text-muted-foreground" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
            <circle cx="10" cy="10" r="7.5" fill="none" stroke="currentColor" strokeOpacity="0.2" strokeWidth="2" />
            <path className="spin-arc" d="M10 2.5 a7.5 7.5 0 0 1 7.5 7.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          </motion.svg>
        ) : state === 'ok' ? (
          <motion.span key="ok" className="inline-flex size-5 items-center justify-center rounded-full bg-success text-white" initial={{ scale: 0.4, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ type: 'spring', stiffness: 520, damping: 22, duration: 0.25 }}>
            <Check className="size-3.5" strokeWidth={3} />
          </motion.span>
        ) : state === 'fail' ? (
          <motion.span key="fail" className="shake inline-flex size-5 items-center justify-center rounded-full bg-destructive text-white" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.15 }}>
            <X className="size-3.5" strokeWidth={3} />
          </motion.span>
        ) : state === 'warn' ? (
          <motion.span key="warn" className="inline-flex size-5 items-center justify-center rounded-full bg-warning text-white" initial={{ scale: 0.4, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ duration: 0.2 }}>
            <AlertTriangle className="size-3" strokeWidth={3} />
          </motion.span>
        ) : state === 'skip' || state === 'unavailable' ? (
          <motion.span key="skip" className="inline-flex size-5 items-center justify-center rounded-full bg-muted text-muted-foreground" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
            <Minus className="size-3.5" strokeWidth={3} />
          </motion.span>
        ) : (
          <motion.span key="pend" className="size-2 rounded-full bg-border" initial={{ opacity: 0 }} animate={{ opacity: 1 }} />
        )}
      </AnimatePresence>
    </span>
  );
}
