import { tr } from '@/i18n';
import { useState } from 'react';
import { AudioLines, Headphones, Mic } from 'lucide-react';
import type { AppConfig, DeepPartial } from '@shared/config';
import { MAX_BUFFER_MS } from '@shared/audio';
import { Card, Details, Row, SectionTitle } from '@/components/brand';
import { Input } from '@/components/ui/input';
import { Switch } from '@/components/ui/switch';

function BufferField({ name, value, save }: { name: string; value: number; save: (ms: number) => Promise<unknown> }) {
  const [draft, setDraft] = useState(String(value));
  const [error, setError] = useState('');
  async function commit() {
    if (!/^\d+$/.test(draft) || Number(draft) > MAX_BUFFER_MS) {
      setError(tr("请输入 0 到 ") + MAX_BUFFER_MS + tr(" 之间的整数。"));
      return;
    }
    const ms = Number(draft);
    try {
      if (ms !== value) await save(ms);
      setDraft(String(ms));
      setError('');
    } catch {
      setError(tr("保存失败，请检查配置文件后重试。"));
    }
  }
  return (
    <div className="text-right">
      <div className="flex items-center gap-2">
        <Input
          className="w-24 text-right tabular-nums"
          aria-label={name}
          aria-invalid={!!error}
          inputMode="numeric"
          value={draft}
          onChange={(e) => {
            setDraft(e.target.value);
            setError('');
          }}
          onBlur={() => void commit()}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur();
          }}
        />{' '}
        <span className="text-xs text-muted-foreground">ms</span>
      </div>
      {error && (
        <p className="mt-1 max-w-40 text-xs text-destructive" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

export function AudioPage({ cfg, update }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig> }) {
  const audio = cfg.audio;
  const mic = [
    ['echoCancellation', tr("回声消除"), tr("减少扬声器播放的声音被麦克风再次采集。")],
    ['noiseSuppression', tr("噪声抑制"), tr("降低麦克风中的持续背景噪声。")],
    ['autoGainControl', tr("自动增益"), tr("随说话音量调整输入增益。")],
  ] as const;
  return (
    <div className="space-y-5" data-testid="page-audio">
      <SectionTitle sub={tr("管理麦克风采集、播放缓冲与会话音频格式。")}>{tr("声音设置")}</SectionTitle>
      <section>
        <div className="module-heading">
          <h2>
            <Mic size={17} />
            {tr("麦克风处理")}</h2>
          <span>{tr("下次采集生效")}</span>
        </div>
        <Card className="divide-y py-1">
          {mic.map(([key, title, hint]) => (
            <Row key={key} label={title} help={hint}>
              <Switch aria-label={title} checked={audio[key]} onCheckedChange={(v) => void update({ audio: { [key]: v } })} />
            </Row>
          ))}
        </Card>
      </section>
      <section>
        <div className="module-heading">
          <h2>
            <Headphones size={17} />
            {tr("播放缓冲")}</h2>
          <span>{tr("保存后生效")}</span>
        </div>
        <Card className="divide-y py-1">
          {(
            [
              ['prebufferMs', tr("起播缓冲"), tr("开始播放前积累的音频时长。")],
              ['rebufferMs', tr("恢复缓冲"), tr("音频断流后，恢复播放前重新积累的时长。")],
            ] as const
          ).map(([key, title, hint]) => (
            <Row key={key} label={title} help={hint}>
              <BufferField
                key={audio[key]}
                value={audio[key]}
                name={title}
                save={(value) => update({ audio: { [key]: value } })}
              />
            </Row>
          ))}
        </Card>
      </section>
      <Details title={tr("音频协议") + ' · alicization.v0'} icon={<AudioLines size={17} />}>
        <dl className="field-guide">
          <div>
            <dt>{tr("上行 · 麦克风")}</dt>
            <dd>
              {audio.inputSampleRate} {tr("Hz · PCM16 单声道 · 每")}{audio.inputFrameMs} {tr("ms 发送")}{audio.inputChunkSamples} {tr("个样本")}</dd>
          </div>
          <div>
            <dt>{tr("下行 · 播放")}</dt>
            <dd>{audio.outputSampleRate} {tr("Hz · PCM16 单声道")}</dd>
          </div>
        </dl>
      </Details>
    </div>
  );
}
