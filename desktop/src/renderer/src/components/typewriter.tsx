import { useEffect, useState } from 'react';
import { useReducedMotion } from '@/lib/use-config';

/** Types `text` out (≈ 32 chars/s); shows it at once when reduced motion is on. */
export function Typewriter({ text, className }: { text: string; className?: string }) {
  const reduced = useReducedMotion();
  const [n, setN] = useState(reduced ? text.length : 0);
  useEffect(() => {
    if (reduced) {
      setN(text.length);
      return;
    }
    setN(0);
    let i = 0;
    const id = setInterval(() => {
      i += 1;
      setN(i);
      if (i >= text.length) clearInterval(id);
    }, 32);
    return () => clearInterval(id);
  }, [text, reduced]);
  return (
    <span className={className} aria-label={text}>
      {text.slice(0, n)}
      <span aria-hidden className="invisible">{text.slice(n)}</span>
    </span>
  );
}
