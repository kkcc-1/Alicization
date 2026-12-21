import { useEffect, useState } from 'react';
import type { ApiProfile } from '@shared/api';
import type { ApiComponent, ApiEndpointConfig } from '@shared/config';
import { presetFor, trimBase } from '@shared/providers';
import { alice } from '@/bridge';
import { Button } from './ui/button';
import { tr, authored } from '@/i18n';

export function ApiProfilePicker({ component, endpoint, disabled = false, manage = false }: {
  component: ApiComponent; endpoint: ApiEndpointConfig; disabled?: boolean; manage?: boolean;
}) {
  const [profiles, setProfiles] = useState<ApiProfile[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const revision = JSON.stringify(endpoint);
  useEffect(() => {
    let active = true;
    void alice().api.profiles(component).then(items => { if (active) setProfiles(items); })
      .catch(() => { if (active) setError(tr('无法读取已保存的 API 配置。')); });
    return () => { active = false; };
  }, [component, revision, disabled]);
  const current = profiles.find(p => p.endpoint.provider === endpoint.provider &&
    trimBase(p.endpoint.baseUrl) === trimBase(endpoint.baseUrl) && p.endpoint.model === endpoint.model)?.id ?? '';
  const change = async (id: string, remove = false) => {
    setBusy(true);
    setError('');
    try {
      if (remove) await alice().api.removeProfile(id);
      else await alice().api.activateProfile(id);
      setProfiles(await alice().api.profiles(component));
    } catch { setError(remove ? tr('删除失败，请重试。') : tr('切换失败，请到连接设置重新测试该配置。')); }
    finally { setBusy(false); }
  };
  if (!profiles.length && !error) return null;
  return <div className={manage ? 'mb-3 space-y-1' : 'space-y-1'}>
    <div className="flex min-w-0 items-center gap-2">
      <select aria-label={tr('已保存的 API 配置')} data-testid={`api-${component}-profiles`} value={current}
        disabled={disabled || busy || !profiles.length} onChange={e => { if (e.target.value) void change(e.target.value); }}
        className="h-9 min-w-0 flex-1 rounded-md border bg-background px-2 text-sm">
        <option value="" disabled>{profiles.length ? tr('选择已保存的 API') : tr('测试成功后自动保存配置')}</option>
        {profiles.map(p => <option key={p.id} value={p.id}>
          {authored(presetFor(component, p.endpoint.provider)?.label ?? p.endpoint.provider)} · {p.endpoint.model} · {p.endpoint.baseUrl}
        </option>)}
      </select>
      {manage && current && <Button size="sm" variant="ghost" disabled={disabled || busy} data-testid={`api-${component}-remove`}
        title={tr('仅从列表移除，当前连接和密钥仍可使用。')}
        onClick={() => void change(current, true)}>{tr('从列表移除')}</Button>}
    </div>
    {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
  </div>;
}
