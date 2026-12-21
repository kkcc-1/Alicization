import { tr, authored } from '@/i18n';
import { useState } from 'react';
import { Dialog, DialogContent, DialogTitle, DialogDescription } from '@/components/ui/dialog';
import { Sparkles, RotateCcw } from 'lucide-react';
import { moods, type Mood, type Cue } from '@shared/assistant-cues';
import { Character } from '@/components/character';
import { AssistantBubble } from './AssistantBubble';

const scenes = (): { name: string; mood: Mood | null; cue: Cue }[] => ([
  { name: moods.joy, mood: 'joy', cue: { kind: 'reply', text: tr("今天的 3 项待办都完成啦！") } },
  { name: moods.surprise, mood: 'surprise', cue: { kind: 'reply', text: tr("咦？明天 10:30 的会议提前了。") } },
  { name: moods.sadness, mood: 'sadness', cue: { kind: 'reply', text: tr("辛苦啦，要不要先休息 5 分钟？") } },
  { name: moods.anger, mood: 'anger', cue: { kind: 'reply', text: tr("这也太不公平了！我陪你想想办法。") } },
  { name: tr("提醒"), mood: null, cue: { kind: 'reminder', text: tr("下午 15:30 和设计组开会。") } },
  { name: tr("任务"), mood: null, cue: { kind: 'task', label: tr("Codex · 已完成"), text: tr("检查完毕，**12 项测试通过**。详细结果已整理好，可以继续检查 Windows 上的麦克风和扬声器。请先在声音设置中确认输入设备，再播放一段测试音，确认左右声道是否清晰。") } },
]);

export function AssistantPreview() {
  const [selected, select] = useState(0);
  const [pinned, pin] = useState(false);
  const [closed, close] = useState(false);
  const scene = scenes()[selected];
  return <div className="space-y-3" data-testid="assistant-preview">
    <div className="character-stage relative mx-auto h-[410px] max-w-[360px] overflow-hidden rounded-3xl border">
      <Character className="size-full" mood={scene.mood} />
      <div className="absolute inset-x-3 bottom-3">
        {!closed && <AssistantBubble key={selected} cue={scene.cue} mood={scene.mood} pinned={pinned}
          onPin={() => pin(!pinned)} onClose={() => { close(true); pin(false); }} />}
      </div>
    </div>
    <div className="flex flex-wrap justify-center gap-2">
      {scenes().map(({name}, i) => <button key={name} type="button" disabled={pinned}
        aria-pressed={selected === i && !closed} className="cursor-pointer rounded-full border bg-card px-3 py-1.5 text-sm aria-pressed:bg-primary aria-pressed:text-primary-foreground disabled:opacity-60"
        onClick={() => { close(false); select(i); }}>{authored(name)}</button>)}
      {closed && <button type="button" onClick={() => close(false)} aria-label={tr("恢复气泡")}><RotateCcw size={16} /></button>}
    </div>
    <p className="text-center text-xs text-muted-foreground">{pinned ? tr("取消固定后可切换示例。") : tr("示例内容仅供预览，不会开启麦克风或执行任务。")}</p>
  </div>;
}

export function PreviewButton() {
  const [open, setOpen] = useState(false);
  return <>
    <button type="button" onClick={() => setOpen(true)} className="flex cursor-pointer items-center gap-2 rounded-xl border bg-card px-4 py-2.5 text-sm font-medium shadow-soft hover:bg-accent" data-testid="preview-open">
      <Sparkles size={16} /> {tr("离线预览")}</button>
    {open && <PreviewDialog close={() => setOpen(false)} />}
  </>;
}

function PreviewDialog({ close }: { close: () => void }) {
  return <Dialog open onOpenChange={(open) => { if (!open) close(); }}>
    <DialogContent className="max-h-[94vh] max-w-[450px] overflow-y-auto">
      <DialogTitle>{tr("ALICE · 离线预览")}</DialogTitle>
      <DialogDescription>{tr("选择表情或任务，体验桌面气泡。")}</DialogDescription>
      <AssistantPreview />
    </DialogContent>
  </Dialog>;
}
