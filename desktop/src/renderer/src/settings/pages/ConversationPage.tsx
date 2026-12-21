import { tr } from '@/i18n';
import { useEffect, useState } from 'react';
import type { BrainItem, PersonaItem } from '@shared/api';
import type { AppConfig, DeepPartial, InputLanguage, ReplyLanguage } from '@shared/config';
import { Switch } from '@/components/ui/switch';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Card, Row, SectionTitle } from '@/components/brand';
import { alice } from '@/bridge';
import { t } from '@/i18n';

const DEFAULT = '__default__';

export function ConversationPage({ cfg, update }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig> }) {
  const [brains, setBrains] = useState<BrainItem[]>([]);
  const [personas, setPersonas] = useState<PersonaItem[]>([]);
  const [online, setOnline] = useState<boolean | null>(null);
  const L = t.settings.conversation.languages;

  useEffect(() => {
    if (cfg.mode !== 'server' || !cfg.server.url) {
      setOnline(false);
      return;
    }
    void Promise.all([alice().server.brains().catch(() => null), alice().server.personas().catch(() => null)]).then(([b, p]) => {
      setBrains(b?.items ?? []);
      setPersonas(p?.items ?? []);
      setOnline(!!b || !!p);
    });
  }, [cfg.mode, cfg.server.url]);

  return (
    <div className="space-y-5" data-testid="page-conversation">
      <SectionTitle>{t.settings.conversation.title}</SectionTitle>
      <Card className="divide-y py-2">
        <Row label={t.settings.conversation.replyLanguage}>
          <Select value={cfg.conversation.replyLanguage || DEFAULT} onValueChange={(v) => void update({ conversation: { replyLanguage: (v === DEFAULT ? '' : v) as ReplyLanguage } })}>
            <SelectTrigger className="w-44">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={DEFAULT}>{L['']}</SelectItem>
              <SelectItem value="ja">{L.ja}</SelectItem>
              <SelectItem value="zh">{L.zh}</SelectItem>
              <SelectItem value="en">{L.en}</SelectItem>
            </SelectContent>
          </Select>
        </Row>
        <Row label={t.settings.conversation.inputLanguage}>
          <Select value={cfg.conversation.inputLanguage || DEFAULT} onValueChange={(v) => void update({ conversation: { inputLanguage: (v === DEFAULT ? '' : v) as InputLanguage } })}>
            <SelectTrigger className="w-44">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={DEFAULT}>{L['']}</SelectItem>
              <SelectItem value="auto">{L.auto}</SelectItem>
              <SelectItem value="ja">{L.ja}</SelectItem>
              <SelectItem value="zh">{L.zh}</SelectItem>
              <SelectItem value="en">{L.en}</SelectItem>
            </SelectContent>
          </Select>
        </Row>
        <Row label={t.settings.conversation.persona} hint={online === false ? t.settings.conversation.notConnected : undefined}>
          <Select value={cfg.conversation.personaId || DEFAULT} onValueChange={(v) => void update({ conversation: { personaId: v === DEFAULT ? '' : v } })} disabled={!personas.length}>
            <SelectTrigger className="w-44" data-testid="persona-select">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={DEFAULT}>{t.common.serverDefault}</SelectItem>
              {personas.map((p) => (
                <SelectItem key={p.id} value={p.id}>
                  {p.label || p.id}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Row>
        <Row label={t.settings.conversation.brain}>
          <Select value={cfg.conversation.brain || DEFAULT} onValueChange={(v) => void update({ conversation: { brain: v === DEFAULT ? '' : v } })} disabled={!brains.length}>
            <SelectTrigger className="w-44">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={DEFAULT}>{t.common.serverDefault}</SelectItem>
              {brains.map((b) => (
                <SelectItem key={b.id} value={b.id} disabled={b.available === false}>
                  {b.label || b.id}
                  {b.available === false ? tr("（停止中）") : ''}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Row>
        <Row label={tr("情绪语音与表情")} help={tr("由服务器为语音添加情绪，角色跟随每句话的情绪变化。")}>
          <Switch data-testid="tts-emotion" aria-label={tr("情绪语音与表情")} checked={cfg.conversation.ttsEmotion} onCheckedChange={(v) => void update({ conversation: { ttsEmotion: v } })} />
        </Row>
        <Row label={t.settings.conversation.translate} help={t.settings.conversation.translateHint}>
          <Switch checked={cfg.conversation.translate} onCheckedChange={(v) => void update({ conversation: { translate: v } })} />
        </Row>
      </Card>
    </div>
  );
}
