import { motion } from 'motion/react';
import { cn } from '@/lib/utils';

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  size = 'sm',
  disabled,
  layoutId,
}: {
  value: T;
  options: { value: T; label: string; tone?: 'default' | 'danger' }[];
  onChange: (v: T) => void;
  size?: 'sm' | 'md';
  disabled?: boolean;
  layoutId: string;
}) {
  return (
    <div role="radiogroup" className={cn('inline-flex rounded-full border bg-muted/60 p-0.5', disabled && 'pointer-events-none opacity-50')}>
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button
            key={o.value}
            role="radio"
            aria-checked={active}
            type="button"
            onClick={() => onChange(o.value)}
            className={cn(
              'relative rounded-full font-medium transition-colors duration-150',
              size === 'sm' ? 'h-7 px-3 text-xs' : 'h-8 px-4 text-sm',
              active ? (o.tone === 'danger' ? 'text-destructive' : 'text-foreground') : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {active ? (
              <motion.span layoutId={layoutId} className="absolute inset-0 rounded-full border bg-card shadow-sm" transition={{ type: 'spring', stiffness: 500, damping: 38, duration: 0.2 }} />
            ) : null}
            <span className="relative">{o.label}</span>
          </button>
        );
      })}
    </div>
  );
}
