import { useEffect, useState } from 'react';
import { Download, RefreshCw, LoaderCircle } from 'lucide-react';
import type { UpdateStatus } from '@shared/api';
import { tr } from '@/i18n';
import { alice } from '@/bridge';
import { Help } from './brand';
import { Button } from './ui/button';
import { Dialog, DialogContent, DialogTitle, DialogDescription, DialogFooter } from './ui/dialog';

function useUpdate() {
  const [state, set] = useState<UpdateStatus>();
  useEffect(() => {
    let old = false;
    const off = alice().updates.onChange(s => { old = true; set(s); });
    void alice().updates.status().then(s => { if (!old) set(s); });
    return () => { old = true; off(); };
  }, []);
  return state;
}

function Auto({ state }: { state: UpdateStatus }) {
  return <div className="flex items-center gap-1 text-sm">
    <label className="flex items-center gap-2">
      <input type="checkbox" data-testid="automatic-updates" checked={state.auto}
        onChange={e => void alice().updates.automatic(e.target.checked)} />
      {tr('自动下载，退出时更新')}
    </label>
    <Help label={tr('软件更新')}>{tr('开启后在正常退出应用时切换版本。点「以后再说」会暂停这次更新，下载图标会保留。')}</Help>
  </div>;
}

function Progress({ state }: { state: UpdateStatus }) {
  if (state.phase === 'error') return <p role="alert" className="text-sm text-destructive">
    {state.error === 'network' ? tr('无法连接更新服务，请稍后重试。') :
      state.error === 'verify' ? tr('更新包验证失败，已保留当前版本。') : tr('更新失败，请检查磁盘空间后重试。')}
  </p>;
  return <div role="status" className="text-xs text-muted-foreground">
    {state.phase === 'downloading' && <><span>{tr('正在下载并校验')} · {state.percent}%</span>
      <progress className="mt-1 h-1.5 w-full" max={100} value={state.percent} /></>}
    {state.phase === 'ready' && tr('已下载，等待更新')}
    {state.phase === 'checking' && tr('正在检查更新')}
  </div>;
}

export function UpdateSettings() {
  const state = useUpdate();
  const [checked, setChecked] = useState(false);
  if (alice().platform !== 'win32' || !state || state.disabled) return null;
  return <div className="space-y-2 rounded-2xl border bg-card p-5 shadow-soft">
    <div className="flex items-center justify-between gap-2">
      <strong className="text-sm">{tr('软件更新')}</strong>
      <Button variant="outline" size="sm" data-testid="check-update" disabled={['checking','downloading'].includes(state.phase)}
        onClick={() => { setChecked(true); void alice().updates.check(); }}>
        <RefreshCw />{tr('检查更新')}
      </Button>
    </div>
    <Auto state={state} />
    {state.version && <p className="flex items-center gap-2 text-sm"><Download size={15} />{tr('发现新版本')} · {state.version}</p>}
    {state.phase === 'idle' && checked && <p className="text-xs text-muted-foreground">{tr('已是最新版本')}</p>}
    <Progress state={state} />
  </div>;
}

export function UpdatePrompt() {
  const state = useUpdate();
  const [opened, setOpened] = useState(false);
  const [requested, setRequested] = useState(false);
  if (!state?.version) return null;
  const later = () => { setRequested(false); setOpened(false); void alice().updates.later(); };
  const working = requested && state.phase === 'downloading';
  const title = tr('发现新版本') + ' · ' + state.version;
  return <>
    <button type="button" className="update-indicator" title={title} aria-label={title} data-testid="update-indicator"
      onClick={() => setOpened(true)}><Download size={18} /><i /></button>
    <Dialog open={!!state.prompt || opened} onOpenChange={open => {
      if (open) return;
      if (state.prompt || requested) later();
      else setOpened(false);
    }}>
      <DialogContent data-testid="update-dialog" className="max-h-[90vh] overflow-y-auto sm:max-w-md">
        <DialogTitle className="flex items-center gap-2"><Download size={20} />{tr('发现新版本')}</DialogTitle>
        <DialogDescription>{state.current} → {state.version} · {tr('更新后将重启 ALICE，当前会话会结束。')}</DialogDescription>
        {state.notes && <p className="whitespace-pre-wrap text-sm [overflow-wrap:anywhere]" data-selectable>{state.notes}</p>}
        <Progress state={state} />
        <Auto state={state} />
        <DialogFooter>
          <Button variant="outline" data-testid="update-later" onClick={later}>{tr('以后再说')}</Button>
          <Button disabled={working} data-testid="update-now" onClick={() => { setRequested(true); void alice().updates.now(); }}>
            {working ? <LoaderCircle className="animate-spin" /> : <Download />}{tr('立即更新')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  </>;
}
