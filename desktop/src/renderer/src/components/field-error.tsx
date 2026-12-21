import { AnimatePresence, motion } from 'motion/react';

/** A form error under a field; the field itself gets .shake from the caller. */
export function FieldError({ message }: { message?: string | null }) {
  return (
    <AnimatePresence initial={false}>
      {message ? (
        <motion.p key={message} role="alert" className="mt-1.5 text-xs text-destructive" initial={{ opacity: 0, y: -3 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.18, ease: 'easeOut' }}>
          {message}
        </motion.p>
      ) : null}
    </AnimatePresence>
  );
}
