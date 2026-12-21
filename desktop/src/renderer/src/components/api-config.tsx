import { tr, authored } from '@/i18n';
// API mode: LLM / ASR / TTS, each with provider preset + Base URL + Key + model and a "测试" button with latency.
import { useEffect, useRef, useState } from 'react';
import { ApiChat } from './api-chat';
import { Help } from './brand';
import { ChevronDown } from 'lucide-react';
import { ApiProfilePicker } from './api-profile-picker';
import { Play, Zap } from 'lucide-react';
import type { ApiTestResult } from '@shared/api';
import type { ApiComponent, ApiEndpointConfig, AppConfig } from '@shared/config';
import { normalizeEndpoint, PROVIDERS, presetFor, trimBase, ttsFormat } from '@shared/providers';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { StatusIcon } from '@/components/status-icon';
import { SecretNotice } from '@/components/secret-notice';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { cn } from '@/lib/utils';

const TITLES = (): Record<ApiComponent, string> => ({ llm: t.wizard.api.llm, asr: t.wizard.api.asr, tts: t.wizard.api.tts });

function Endpoint({ component, cfg, onReady }: { component: ApiComponent; cfg: AppConfig; onReady?: (value: boolean) => void }) {
  const ep = cfg.api[component];
  const [draft, setDraft] = useState<ApiEndpointConfig>(ep);
  const [key, setKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<ApiTestResult | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const saved = JSON.stringify(ep);
  const previous = useRef(saved);
  const submitted = useRef('');
  useEffect(() => {
    if (previous.current === saved) return;
    previous.current = saved;
    setDraft(ep);
    if (submitted.current !== saved) {
      setKey('');
      setRes(null);
    }
    submitted.current = '';
  }, [saved, ep]);
  const dirty = !!key || JSON.stringify(draft) !== saved;
  const sameDestination = ep.provider === draft.provider && trimBase(ep.baseUrl) === trimBase(draft.baseUrl);
  const [verified, setVerified] = useState('');
  useEffect(() => {
    let active = true;
    if (component === 'llm' && ep.hasKey) {
      void alice().api.ready().then(ok => { if (active) setVerified(ok ? saved : ''); });
    }
    return () => { active = false; };
  }, [component, ep.hasKey, saved]);
  const ready = !busy && !dirty && ep.hasKey && (res?.ok ?? verified === saved);
  useEffect(() => { onReady?.(ready); }, [ready, onReady]);
  const preset = presetFor(component, draft.provider);
  const suggestions = component === 'llm' ? preset?.models ?? (preset?.model ? [preset.model] : []) : [];
  const fish = component === 'tts' && ttsFormat(draft.provider) === 'fish';

  const set = (p: Partial<ApiEndpointConfig>) => {
    submitted.current = '';
    if (p.provider !== undefined || p.baseUrl !== undefined) setKey('');
    setDraft((d) => ({ ...d, ...p }));
    setRes(null);
  };

  const pickProvider = (id: string) => {
    const p = presetFor(component, id);
    set({ provider: id, baseUrl: p?.baseUrl ?? '', model: p?.model ?? '', voice: p?.voice ?? draft.voice });
  };

  const test = async () => {
    const endpoint = normalizeEndpoint({ ...draft, hasKey: true });
    const revision = JSON.stringify(endpoint);
    submitted.current = revision;
    setBusy(true);
    setRes(null);
    try {
      const r = await alice().api.test(component, endpoint, key || null);
      setRes(r);
      if (r.ok) {
        setDraft(endpoint);
        setKey('');
        setVerified(revision);
      } else if (revision === saved && !key) {
        setVerified('');
      }
    } catch (e) {
      setRes({ok:false, status:null, ms:0, message:e instanceof Error ? e.message : String(e)});
    } finally {
      if (revision === saved) submitted.current = '';
      setBusy(false);
    }
  };

  const play = () => {
    if (!res?.audioBase64) return;
    audio.current?.pause();
    audio.current = new Audio(`data:${res.audioMime ?? 'audio/mpeg'};base64,${res.audioBase64}`);
    void audio.current.play().catch(() => undefined);
  };

  return (
    <div className="rounded-xl border bg-card p-4" data-testid={`api-${component}`}>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="text-sm font-semibold">{TITLES()[component]}{component !== 'llm' && <span className="ml-1 text-xs font-normal text-muted-foreground">{tr("选填 · 仅测试")}</span>}</div>
        <div className="flex min-w-0 items-center gap-2 text-xs" role="status" data-testid={`api-${component}-result`}>
          {busy ? <StatusIcon state="running" /> : res ? <StatusIcon state={res.ok ? 'ok' : 'fail'} /> : dirty ? <span>{tr("已修改，待验证")}</span> : ep.hasKey ? <span>{tr("密钥已保存")}</span> : null}
          {res ? (
            <span className={cn('break-all leading-relaxed', res.ok ? 'text-success' : 'text-destructive')} title={authored(res.message)}>
              {res.ok ? t.wizard.api.latency(res.ms) : authored(res.message)}
            </span>
          ) : null}
        </div>
      </div>
      <ApiProfilePicker component={component} endpoint={ep} disabled={busy} manage />
      <fieldset disabled={busy} className="grid min-w-0 grid-cols-2 gap-3">
        <div>
          <Label className="mb-1.5 h-5 text-xs">{t.wizard.api.provider}</Label>
          <Select disabled={busy} value={draft.provider} onValueChange={pickProvider}>
            <SelectTrigger className="w-full" data-testid={`api-${component}-provider`}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {PROVIDERS[component].map((p) => (
                <SelectItem key={p.id} value={p.id}>
                  {authored(p.label)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div>
          <div className="mb-1.5 flex h-5 items-center gap-1">
            <Label htmlFor={`api-${component}-model`} className="text-xs">{t.wizard.api.model}</Label>
            {component === 'llm' && <Help label={t.wizard.api.model}>
              {tr('默认优先选响应较快的模型，也可选择候选或手动填写任意模型 ID。已有配置不会自动更换模型。')}
              {draft.provider === 'openrouter' && <p>{tr('OpenRouter 请保留厂商前缀，例如 openai/gpt-6-luna；也可使用平台支持的其他模型 ID。')}</p>}
              {draft.provider.startsWith('custom') && <p>{tr('按代理文档选择接口类型，填写代理的基础地址、密钥和模型别名。')}</p>}
            </Help>}
          </div>
          <div className="relative">
            <Input id={`api-${component}-model`} className={suggestions.length ? 'pr-9' : ''} value={draft.model} onChange={(e) => set({ model: e.target.value })} placeholder={authored(preset?.hint ?? '')} spellCheck={false} data-testid={`api-${component}-model`} />
            {suggestions.length > 0 && <div className="absolute inset-y-0 right-0 grid w-9 place-items-center rounded-md hover:bg-muted focus-within:ring-2 focus-within:ring-ring">
              <ChevronDown size={16} />
              <select className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
                aria-label={tr('模型候选')} data-testid={`api-${component}-model-choice`}
                value={suggestions.includes(draft.model) ? draft.model : ''}
                onChange={e => set({ model: e.target.value })}>
                <option value="">{tr('手动填写模型 ID')}</option>
                {suggestions.map(model => <option key={model} value={model}>{model}{model === preset?.model ? ` · ${tr('快速默认')}` : ''}</option>)}
              </select>
            </div>}
          </div>
        </div>
        <div className="col-span-2">
          <Label className="mb-1.5 text-xs">{t.wizard.api.baseUrl}</Label>
          <Input value={draft.baseUrl} onChange={(e) => set({ baseUrl: e.target.value })} placeholder="https://…/v1" spellCheck={false} data-testid={`api-${component}-base`} />
        </div>
        <div className={cn(component === 'tts' ? 'col-span-1' : 'col-span-2')}>
          <Label className="mb-1.5 text-xs">{t.wizard.api.key}</Label>
          <Input
            type="password"
            value={key}
            onChange={(e) => {
              setKey(e.target.value);
              setRes(null);
            }}
            placeholder={ep.hasKey && sameDestination ? t.wizard.api.keySaved : 'sk-…'}
            autoComplete="off"
            data-testid={`api-${component}-key`}
          />
        </div>
        {component === 'tts' ? (
          fish ? (
            <div>
              <Label className="mb-1.5 text-xs">{t.wizard.api.referenceId}</Label>
              <Input value={draft.referenceId} onChange={(e) => set({ referenceId: e.target.value })} spellCheck={false} />
            </div>
          ) : (
            <div>
              <Label className="mb-1.5 text-xs">{t.wizard.api.voice}</Label>
              <Input value={draft.voice} onChange={(e) => set({ voice: e.target.value })} placeholder="alloy" spellCheck={false} />
            </div>
          )
        ) : null}
      </fieldset>
      <div className="mt-3 flex items-center gap-2">
        <Button size="sm" variant="outline" onClick={() => void test()} disabled={busy} data-testid={`api-${component}-test`}>
          <Zap />
          {busy ? t.common.testing : t.wizard.api.test}
        </Button>
        {dirty && <Button size="sm" variant="ghost" disabled={busy} data-testid={`api-${component}-reset`}
          onClick={() => { set(ep); setKey(''); }}>{tr('放弃修改')}</Button>}
        {!ep.hasKey && <span className="text-xs text-muted-foreground">{tr('测试成功后自动保存配置')}</span>}
        {res?.audioBase64 ? (
          <Button size="sm" variant="ghost" onClick={play}>
            <Play />
            {t.wizard.api.ttsPlay}
          </Button>
        ) : null}
      </div>
      {component === 'llm' && <div hidden={!ready}><ApiChat cfg={cfg} enabled={ready} showProfiles={false} /></div>}
    </div>
  );
}

export function ApiConfig({ cfg, onReady }: { cfg: AppConfig; onReady?: (value: boolean) => void }) {
  return (
    <div className="space-y-3">
      <SecretNotice />
      <Endpoint component="llm" cfg={cfg} onReady={onReady} />
      <details className="space-y-3">
        <summary className="cursor-pointer py-2 text-sm text-muted-foreground">{tr('外部语音接口测试')}</summary>
        <Endpoint component="asr" cfg={cfg} />
        <Endpoint component="tts" cfg={cfg} />
        <p className="px-1 text-xs text-muted-foreground">{t.wizard.api.smallModels}</p>
      </details>
    </div>
  );
}
