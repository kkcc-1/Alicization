import { tr, authored } from '@/i18n';
import { useLayoutEffect, useRef, useState } from 'react';
import { Bell, Bot, CircleAlert, Lightbulb, Pin, PinOff, Sparkles, X } from 'lucide-react';
import { highlight, moods, type Cue, type Mood } from '@shared/assistant-cues';
import './assistant.css';

const faces = () => ({
  reply: [Sparkles, 'ALICE'], info: [Sparkles, 'ALICE'], reminder: [Bell, tr("提醒")],
  task: [Bot, tr("任务")], suggestion: [Lightbulb, tr("小提示")], error: [CircleAlert, tr("连接提示")],
} as const);

export function AssistantBubble({ cue, mood, pinned, onPin, onClose, onReading }: {
  cue: Cue; mood: Mood | null; pinned: boolean; onPin: () => void; onClose: () => void; onReading?: (reading: boolean) => void;
}) {
  const [Icon, label] = faces()[cue.kind];
  const [expanded, setExpanded] = useState(false);
  const text = cue.sub || cue.text;
  const { before, key, after } = highlight(text);
  const body = useRef<HTMLDivElement>(null);
  const [overflow, setOverflow] = useState(false);
  useLayoutEffect(() => {
    const el = body.current;
    if (!el || expanded) return;
    const measure = () => setOverflow(el.scrollHeight > el.clientHeight + 1);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [text, expanded]);
  const long = expanded || overflow || !!cue.sub;
  const pinLabel = pinned ? tr("取消固定") : tr("固定气泡");
  return (
    <section className="alice-cue" data-kind={cue.kind} data-testid="bubble" aria-label={label}>
      <header>
        <Icon size={15} strokeWidth={2.2} />
        <b>{cue.label || label}</b>
        {mood && cue.kind === 'reply' && <span className="cue-mood">{authored(moods[mood])}</span>}
        <div className="flex-1" />
        <button type="button" aria-pressed={pinned} aria-label={pinLabel} title={pinLabel} onClick={onPin}>
          {pinned ? <PinOff size={14} /> : <Pin size={14} />}
        </button>
        <button type="button" aria-label={tr("收起气泡")} title={tr("收起气泡")} onClick={onClose}><X size={16} /></button>
      </header>
      <div ref={body} className={expanded ? 'cue-full' : 'cue-body'} role="status">
        {before}{key && <mark>{key}</mark>}{after}
        {expanded && cue.sub && <p className="cue-original">{cue.text}</p>}
      </div>
      {long && <button type="button" className="cue-more" aria-expanded={expanded} onClick={() => {
        setExpanded(!expanded);
        onReading?.(!expanded);
      }}>{expanded ? tr("折叠") : cue.sub ? tr("查看原文") : tr("展开全文")}</button>}
    </section>
  );
}
