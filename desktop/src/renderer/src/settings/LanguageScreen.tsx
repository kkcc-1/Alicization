import { useLayoutEffect, useRef, useState } from 'react';
import { ArrowRight, Check, Languages } from 'lucide-react';
import type { AppConfig, DeepPartial, UiLanguage } from '@shared/config';
import { Logo } from '@/components/brand';
import { TitleBar } from '@/components/title-bar';
import { setLanguage, t } from '@/i18n';

const choices = [
  { id: 'zh', name: '中文', detail: '简体中文', action: '用中文开始', hint: '之后可在设置中更改。' },
  { id: 'ja', name: '日本語', detail: 'Japanese', action: '日本語で始める', hint: 'あとで設定から変更できます。' },
  { id: 'en', name: 'English', detail: '英语 · 英語', action: 'Start in English', hint: 'You can change this in Settings.' },
] as const;

export function LanguageScreen({ current, update, onDone, onCancel }: {
  current: UiLanguage | null;
  update: (patch: DeepPartial<AppConfig>) => Promise<AppConfig>;
  onDone: () => void;
  onCancel?: () => void;
}) {
  const saving = useRef(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => {
    const element = dialog.current;
    if (!element) return;
    element.showModal();
    return () => element.close();
  }, []);
  const [pending, setPending] = useState<UiLanguage | null>(null);
  const [error, setError] = useState(false);
  async function choose(language: UiLanguage) {
    if (saving.current) return;
    saving.current = true;
    setPending(language);
    setError(false);
    try {
      const saved = await update({ general: { language } });
      if (saved.general.language !== language) throw new Error('Language was not saved');
      setLanguage(language);
      onDone();
    } catch {
      setError(true);
    } finally {
      saving.current = false;
      setPending(null);
    }
  }
  const content = (
    <div className="language-shell" data-testid="language-screen">
      <TitleBar left={<><Logo size={22} /><b>ALICE</b></>} />
      <main className="language-main" aria-labelledby="language-title" aria-busy={!!pending}>
        <Logo size={56} />
        <h1 id="language-title"><span lang="zh-CN">选择语言</span><span lang="ja">言語を選択</span><span lang="en">Choose your language</span></h1>
        <div className="language-choices">
          {choices.map(choice => (
            <button key={choice.id} type="button" lang={choice.id === 'zh' ? 'zh-CN' : choice.id}
              className="language-choice" data-testid={`language-${choice.id}`}
              disabled={!!pending} aria-pressed={current === choice.id}
              onClick={() => void choose(choice.id)}>
              <span className="language-name">{choice.name}</span>
              <span className="language-detail">{choice.detail}</span>
              <span className="language-action">{choice.action}{current === choice.id ? <Check size={20} /> : <ArrowRight size={20} />}</span>
              <span className="language-hint">{choice.hint}</span>
            </button>
          ))}
        </div>
        {error && <p role="alert" className="language-error"><span lang="zh-CN">保存失败，请重试。</span> <span lang="ja">保存できませんでした。再試行してください。</span> <span lang="en">Could not save. Please try again.</span></p>}
        {pending && <p role="status">保存中… / 保存中… / Saving…</p>}
        {onCancel && <button type="button" className="language-back" disabled={!!pending} onClick={onCancel}>{t.common.cancel}</button>}
      </main>
    </div>
  );
  if (!onCancel) return content;
  // Leave the wizard or active chat mounted, with focus confined to the chooser.
  return (
    <dialog ref={dialog} className="language-dialog" aria-labelledby="language-title"
      onCancel={event => {
        event.preventDefault();
        if (!saving.current) onCancel();
      }}>
      {content}
    </dialog>
  );
}

export function LanguageButton({ onClick }: { onClick: () => void }) {
  return <button type="button" className="language-switch" onClick={onClick} data-testid="change-language" aria-label="语言 / 言語 / Language" title="语言 / 言語 / Language"><Languages size={17} /></button>;
}
