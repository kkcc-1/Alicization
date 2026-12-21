import { tr } from '@/i18n';
import { useState } from 'react';
import {
  AudioLines,
  BrainCircuit,
  Layers3,
  Mic,
  SlidersHorizontal,
  Volume2,
} from 'lucide-react';
import { LivePanel } from '@/components/live-panel';
import { Details, Help } from '@/components/brand';
import { alice } from '@/bridge';
import { ApiChat } from '@/components/api-chat';
import { Character } from '@/components/character';
import { CharacterLibrary } from '@/components/character-library';
import { supportsLocalLive, type AppConfig } from '@shared/config';
import { t } from '@/i18n';

type Target = 'audio' | 'connection' | 'conversation' | 'config' | 'models';

export function OverviewPage({ cfg, navigate, status }: { cfg: AppConfig; navigate: (p: Target) => void; status: string }) {
  const [gpuReady, setGpuReady] = useState(false);
  const mode = cfg.mode;
  const gpu = mode === 'api' && gpuReady;
  const live = mode === 'server' && cfg.server.live;
  const modeName = live ? 'ALICE Live' : mode ? t.settings.connection.modeNames[mode] : tr("尚未选择");
  const local = mode === 'local';
  const server = mode === 'server';
  const model = (part: 'asr' | 'llm' | 'tts') =>
    live ? { asr: 'Qwen3-ASR 1.7B', llm: 'DeepSeek Flash', tts: 'Alice-TTS · Fish S2 Pro' }[part] : server
      ? (part === 'llm' && cfg.conversation.brain) || tr("服务器管理")
      : local
        ? cfg.models.selected[part] || tr("待选择")
        : part === 'llm' ? cfg.api.llm.model || tr("待填写") : !gpu ? tr("Windows 中文语音")
          : part === 'asr' ? 'Qwen3-ASR 1.7B · GPU' : tr("Kokoro 中文 · GPU");
  const modules = [
    { title: tr("声音采集"), icon: Mic, detail: `${cfg.audio.inputSampleRate / 1000} kHz · PCM16`, page: 'audio' },
    { title: tr("语音识别"), icon: AudioLines, detail: model('asr'), page: server ? 'connection' : local ? 'models' : 'connection' },
    {
      title: tr("对话大脑"),
      icon: BrainCircuit,
      detail: model('llm'),
      page: server ? 'conversation' : local ? 'models' : 'connection',
    },
    { title: tr("语音合成"), icon: Volume2, detail: model('tts'), page: local ? 'models' : 'connection' },
  ] as const;
  return (
    <div className="space-y-4" data-testid="page-overview">
      <section className="session-banner">
        <div className="orbit-dial" aria-hidden="true" />
        <i className="star star-a" aria-hidden="true" />
        <i className="star star-b" aria-hidden="true" />
        <Character className="session-portrait" />
        <div className="session-copy">
          <div className="flex items-center gap-2">
            <h1>{gpu ? tr("本机语音 + 云端对话") : modeName}</h1>
            <Help label={modeName}>
              {live ? tr('全双工对话、情感语音和长期记忆') : server
                ? tr("通过自己的 ALICE 服务器进行实时对话。")
                : local
                  ? tr("管理本机模型，单独试运行已安装的文本大脑。")
                  : gpu ? tr("在本机识别和朗读，只有对话文字发往云端。")
                    : tr("发送文字或确认听写内容后发送。需要全双工时可切换到服务器。")}
            </Help>
          </div>
          <button className="session-action" onClick={() => navigate('connection')} title={tr("连接设置")}>
            <SlidersHorizontal size={15} />{tr("连接设置")}
          </button>
          <CharacterLibrary banner />
        </div>
        <div className="session-indicator">
          <i />
          {server ? status : local ? tr("本机文本试跑") : tr("API 对话")}
        </div>
      </section>
      {live && <LivePanel />}
      {mode === 'api' && <ApiChat cfg={cfg} onGpu={setGpuReady} />}
      {mode === 'api' && supportsLocalLive(alice().platform) && <LivePanel optional />}
      <Details title={tr("语音链路")} icon={<Layers3 size={17} />}>
        <div className="signal-chain">
          {modules.map(({ title, icon: Icon, detail, page }) => (
            <button key={title} onClick={() => navigate(page)} title={detail} className="signal-module">
              <Icon size={19} />
              <strong>{title}</strong>
              <span>{detail}</span>
            </button>
          ))}
        </div>
      </Details>
    </div>
  );
}
