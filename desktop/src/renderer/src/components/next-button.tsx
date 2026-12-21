import { useEffect, useRef, useState, type ReactNode } from 'react';
import { ArrowRight } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

/** "下一步": grey until it can be used; nudges once when it becomes available (that is the hint). */
export function NextButton({ enabled, onClick, children, icon = true, className }: { enabled: boolean; onClick: () => void; children: ReactNode; icon?: boolean; className?: string }) {
  const prev = useRef(enabled);
  const [nudge, setNudge] = useState(0);
  useEffect(() => {
    if (enabled && !prev.current) setNudge((n) => n + 1);
    prev.current = enabled;
  }, [enabled]);
  return (
    <Button key={nudge} size="lg" disabled={!enabled} onClick={onClick} data-testid="next" className={cn(nudge > 0 && 'nudge', className)}>
      {children}
      {icon ? <ArrowRight /> : null}
    </Button>
  );
}
