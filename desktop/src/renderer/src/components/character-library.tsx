import { useEffect, useRef, useState } from 'react';
import { Check, CloudDownload, FolderOpen, LoaderCircle, UsersRound } from 'lucide-react';
import { Character } from './character';
import { Button } from './ui/button';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from './ui/dialog';
import { alice } from '@/bridge';
import { tr } from '@/i18n';
import {
  avatar, cachedNames, catalog, CHARACTER_ROOT, chooseCharacter, DEFAULT_CHARACTER,
  downloadCharacter, importCharacter, readCharacter, saveCharacter, useCharacterId, type Selection,
} from '@/lib/characters';

function displayName(id: string, name: string) {
  return id === DEFAULT_CHARACTER ? tr('大飞鱼') : name;
}

function Avatar({ id, name }: { id: string; name: string }) {
  const [src, setSrc] = useState(id === DEFAULT_CHARACTER ? './web/assets/kujira/avatar.webp' : '');
  useEffect(() => {
    if (id === DEFAULT_CHARACTER || !Object.hasOwn(catalog, id)) return;
    const controller = new AbortController();
    let url: string | undefined;
    void avatar(id, controller.signal).then(blob => {
      if (!blob || controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      setSrc(url);
    }).catch(() => { /* keep the initials when offline */ });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [id]);
  return <span className="library-avatar" aria-hidden="true">
    {src ? <img alt="" src={src} onError={() => setSrc('')} /> : name.slice(0, 1)}
  </span>;
}

export function CharacterLibrary({ banner = false }: { banner?: boolean }) {
  const [open, setOpen] = useState(false);
  return <Dialog open={open} onOpenChange={setOpen}>
    <button type="button" className={banner ? 'session-action library-action' : 'library-open'}
      data-testid="library-open" aria-haspopup="dialog" onClick={() => setOpen(true)}>
      <UsersRound size={16} />{tr('角色库')}
    </button>
    {open && <LibraryPanel close={() => setOpen(false)} />}
  </Dialog>;
}

function LibraryPanel({ close }: { close: () => void }) {
  const active = useCharacterId();
  const [cached, setCached] = useState(new Map<string, string>());
  const [selected, setSelected] = useState(active);
  const [preview, setPreview] = useState<Selection>();
  const [ready, setReady] = useState(false);
  const [percent, setPercent] = useState<number>();
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const pending = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const entries = new Map<string, string>(Object.entries(catalog));
  for (const [id, name] of cached) if (id.startsWith('local-')) entries.set(id, name);
  if (preview) entries.set(preview.id, preview.name);
  const local = selected.startsWith('local-');
  const whale = selected === 'p01' || selected === 'p02';
  const name = displayName(selected, entries.get(selected) ?? 'LivLiv');
  const available = (id: string) => id === DEFAULT_CHARACTER || cached.has(id);

  async function pick(id: string, file?: File) {
    pending.current?.abort();
    const ctrl = new AbortController();
    pending.current = ctrl;
    setSelected(id);
    setPreview(undefined);
    setReady(false);
    setPercent(undefined);
    setError('');
    try {
      let item = file ? await importCharacter(file, ctrl.signal) : await readCharacter(id);
      if (ctrl.signal.aborted) return;
      if (!item) {
        setPercent(0);
        item = await downloadCharacter(id, ctrl.signal, n => {
          if (!ctrl.signal.aborted) setPercent(n);
        });
      }
      if (ctrl.signal.aborted) return;
      setPercent(undefined);
      setSelected(item.id);
      setPreview(item);
    } catch {
      if (!ctrl.signal.aborted) {
        setError(file ? tr('请使用有效的 .livliv 文件，大小不超过 64 MB。') : tr('加载失败，请检查网络后重试。当前角色未更改。'));
        ctrl.abort();
      }
    }
  }

  useEffect(() => {
    let open = true;
    void cachedNames().then(names => { if (open) setCached(names); }).catch(() => {});
    void pick(active);
    return () => { open = false; pending.current?.abort(); };
  }, [active]);

  async function apply() {
    if (!preview || !ready || saving) return;
    setSaving(true);
    try {
      if (!available(preview.id)) await saveCharacter(preview);
      if (pending.current?.signal.aborted) return;
      chooseCharacter(preview.id);
      close();
    } catch {
      setError(tr('无法保存角色，请检查可用空间。'));
    } finally {
      setSaving(false);
    }
  }

  return <DialogContent className="character-library" data-testid="character-library">
    <div className="library-heading">
      <DialogTitle>{tr('角色库')}</DialogTitle>
      <DialogDescription>{tr('选择头像预览，应用后可离线使用。首次加载从 GitHub 获取资源。')}</DialogDescription>
    </div>
    <div className="library-layout">
      <div className="library-preview character-stage" data-testid="library-preview">
        {preview && !error && <Character preview={preview} className="absolute inset-0"
          onReady={ch => { if (ch) setReady(true); else setError(tr('无法显示此模型，请选择其他角色。')); }} />}
        {!ready && !error && <div className="library-loading" role="status">
          <LoaderCircle size={24} className="motion-safe:animate-spin" />
          {percent === undefined ? tr('准备预览…') : tr('正在下载 {0}%', percent)}
        </div>}
        {error && <div role="alert" className="library-loading">
          {error}
          {!local && <Button size="sm" variant="secondary" onClick={() => void pick(selected)}>{tr('重新加载')}</Button>}
        </div>}
        <div className="library-name">
          <b dir="auto">{name}</b>
          <span>{local ? tr('本地模型') : whale ? 'CC BY-NC-SA 4.0' : 'LivLiv · 1.1'}</span>
        </div>
      </div>
      <div className="library-selection">
        <div className="library-grid" aria-label={tr('选择角色')} role="group">
          {Array.from(entries, ([id, label]) => <button key={id} type="button" className="library-tile"
            disabled={saving} data-testid={'character-' + id} aria-pressed={id === selected}
            aria-current={id === active ? 'true' : undefined}
            title={id === active ? tr('正在使用') : available(id) ? tr('可离线使用') : tr('下载并预览')}
            onClick={() => { if (selected !== id || error) void pick(id); }}>
            <Avatar id={id} name={label} />
            {id === active ? <Check size={14} className="library-check" /> :
              !available(id) && <CloudDownload size={13} className="library-cloud" />}
            <span dir="auto">{displayName(id, label)}</span>
          </button>)}
        </div>
        <div className="library-credits">
          {local ? tr('仅在本机读取。请使用自己拥有或获准使用的模型。') : <>
            {whale ? 'Kujira · 上善无形 / ZipZipPipe · LivLiv' : 'Characters: LivLiv (livliv.ai)'}
            {' · '}{tr('AI 辅助制作')}
            {' · '}<button type="button" onClick={() => void alice().app.openExternal(
              CHARACTER_ROOT + (whale ? 'CREDITS.md' : 'LICENSE.md'))}>{tr('查看授权')}</button>
          </>}
        </div>
      </div>
    </div>
    <div className="library-footer">
      <input ref={input} type="file" hidden accept=".livliv" data-testid="character-import"
        onChange={event => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (file) void pick('local-import', file);
        }} />
      <Button variant="outline" size="sm" disabled={saving} onClick={() => input.current?.click()}>
        <FolderOpen />{tr('导入 .livliv')}
      </Button>
      <Button disabled={!ready || saving || !!error || selected === active} data-testid="character-apply" onClick={() => void apply()}>
        {selected === active ? tr('正在使用') : tr('使用此角色')}
      </Button>
    </div>
  </DialogContent>;
}
