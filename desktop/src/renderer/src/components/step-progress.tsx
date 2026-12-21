import { tr } from '@/i18n';
// Quest-style progress: diamonds on a line; done = filled, current = glowing, later = outlined.
import { motion } from 'motion/react';
import { cn } from '@/lib/utils';

export function StepProgress({ labels, index }: { labels: string[]; index: number }) {
  return (
    <ol className="flex items-center" aria-label={tr("进度")} data-testid="step-progress">
      {labels.map((l, i) => (
        <li key={l} className="flex items-center" title={l} aria-current={i === index ? 'step' : undefined}>
          {i > 0 ? <span className={cn('h-px w-7 transition-colors duration-300', i <= index ? 'bg-primary' : 'bg-border')} /> : null}
          <span className="relative mx-1 flex size-4 items-center justify-center">
            {i === index ? (
              <motion.span
                layoutId="step-glow"
                className="absolute inset-[-3px] rotate-45 rounded-[4px] bg-primary/25"
                transition={{ type: 'spring', stiffness: 420, damping: 32, duration: 0.25 }}
              />
            ) : null}
            <span
              className={cn(
                'relative size-2.5 rotate-45 rounded-[2px] border transition-all duration-300 ease-out',
                i < index ? 'border-primary bg-primary' : i === index ? 'size-3 border-primary bg-primary' : 'border-muted-foreground/40 bg-background',
              )}
            />
          </span>
        </li>
      ))}
    </ol>
  );
}
