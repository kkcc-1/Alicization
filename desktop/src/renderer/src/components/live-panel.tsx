import { useEffect, useState } from 'react';
import { AudioLines, CheckCircle2, ChevronDown, Cpu, KeyRound, LoaderCircle, Mic, Square } from 'lucide-react';
import { Help } from './brand';
import { supportsLocalLive } from '@shared/config';
import type { LiveCheck, LiveStatus } from '@shared/api';
import { alice } from '@/bridge';
import { getLanguage, tr } from '@/i18n';
import { Button } from './ui/button';
import { Input } from './ui/input';

const copy = {
  zh: {
    noGpu: '未检测到符合要求的 NVIDIA 显卡。可使用 API 对话。', found: '已找到本地模型，启动时校验', download: '还需下载',
    title: '全双工语音', desc: '你说话时，爱丽丝可以边听边回应。随时插话，她会停下来听。',
    key: '粘贴 DeepSeek API Key', saved: '已验证 · 留空沿用，输入可更换', start: '使用预设音色开启语音',
    stop: '结束语音', cancel: '取消', retry: '使用预设音色重试', notice: '启动后使用麦克风。音频留在本机，转写、对话和相关记忆发送至 DeepSeek，按量计费。',
    size: '首次自动下载约 18.4 GB 模型，另需安装运行环境。建议预留 45 GB 空间，需 NVIDIA 24 GB 级显卡。',
    failure: '未启动，请检查以下项目后重试', active: '语音服务已就绪',
    stages: { key: 'DeepSeek 密钥与网络', packages: '安装 Python 与 CUDA 运行环境', models: '下载并校验语音模型', runtime: '启动本机服务', gpu: '检查 NVIDIA 驱动与显卡', memory: '可用显存不足', disk: '磁盘空间不足', fish: '预热 Fish S2 Pro 与三语音色', asr: '预热 Qwen3-ASR 1.7B', flash: '连接 DeepSeek Flash', companion: '加载情绪模型与记忆', login: '连接本机语音服务' },
  },
  en: {
    noGpu: 'No compatible NVIDIA GPU detected. You can use API chat.', found: 'Local models found. Files are verified on start.', download: 'Remaining download',
    title: 'Full-duplex voice', desc: 'Talk naturally. Alice listens while speaking and pauses when you interrupt.',
    key: 'Paste your DeepSeek API key', saved: 'Verified · Leave blank to keep, type to replace', start: 'Start with preset voices',
    stop: 'End voice session', cancel: 'Cancel', retry: 'Retry with preset voices', notice: 'Starting enables the mic. Audio stays local. DeepSeek receives transcripts, chat and relevant memories. API charges apply.',
    size: 'First launch downloads 18.4 GB of models plus the runtime. Allow 45 GB of disk space and a 24 GB class NVIDIA GPU.',
    failure: 'Could not start. Check this step and retry', active: 'Voice service ready',
    stages: { key: 'DeepSeek key and network', packages: 'Installing Python and CUDA runtime', models: 'Downloading and verifying models', runtime: 'Starting local service', gpu: 'Checking NVIDIA GPU and driver', memory: 'Insufficient free VRAM', disk: 'Insufficient disk space', fish: 'Warming Fish S2 Pro and three voice adapters', asr: 'Warming Qwen3-ASR 1.7B', flash: 'Connecting to DeepSeek Flash', companion: 'Loading emotion model and memory', login: 'Connecting to local voice service' },
  },
  ja: {
    noGpu: '対応する NVIDIA GPU が見つかりません。API チャットを利用できます。', found: 'ローカルモデルは起動時に検証します。', download: '残りのダウンロード',
    title: '全二重の音声対話', desc: 'アリスは話しながらあなたの声を聞きます。途中で話しかけると、発話を止めて耳を傾けます。',
    key: 'DeepSeek API キーを貼り付け', saved: '確認済み · 変更する場合のみ入力', start: 'プリセット音声で開始',
    stop: '音声対話を終了', cancel: 'キャンセル', retry: 'プリセット音声で再試行', notice: '開始時にマイクがオンになります。音声は端末内で処理し、文字起こし、会話と関連する記憶を DeepSeek に送信します（従量課金）。',
    size: '初回に約 18.4 GB のモデルに加え、実行環境を取得します。空き容量 45 GB を推奨。24 GB クラスの NVIDIA GPU が必要です。',
    failure: '起動できません。次の項目を確認して再試行してください', active: '音声サービスの準備ができました',
    stages: { key: 'DeepSeek キーとネットワーク', packages: 'Python と CUDA 環境をインストール中', models: 'モデルを取得・検証中', runtime: 'ローカルサービスを起動中', gpu: 'NVIDIA GPU とドライバーを確認中', memory: '空き VRAM が不足しています', disk: 'ディスク容量不足', fish: 'Fish S2 Pro と 3 言語の音声を準備中', asr: 'Qwen3-ASR 1.7B を準備中', flash: 'DeepSeek Flash に接続中', companion: '感情モデルと記憶を読み込み中', login: '音声サービスに接続中' },
  },
};

const macCopy = {
  zh: {
    size: '首次下载约 2 GB 语音模型，另需安装运行环境。建议预留 8 GB。',
    stages: { packages: '安装本机语音环境', voice: '加载 Qwen3-TTS 三语音色', asr: '加载 SenseVoice', companion: '启动对话服务',
      macVersion: '本机语音需要 Apple 芯片和 macOS 15 或更高版本', microphone: '请在系统设置的「隐私与安全性 → 麦克风」中允许 ALICE，然后重试' },
  },
  ja: {
    size: '初回に約 2 GB の音声モデルと実行環境を取得します。空き容量は 8 GB 推奨。',
    stages: { packages: '音声環境をインストール中', voice: 'Qwen3-TTS の 3 言語の音声を読み込み中', asr: 'SenseVoice を読み込み中', companion: '対話サービスを起動中',
      macVersion: '音声対話には Apple シリコンと macOS 15 以降が必要です', microphone: 'システム設定の「プライバシーとセキュリティ → マイク」で ALICE を許可し、再試行してください' },
  },
  en: {
    size: 'The first launch downloads 2 GB of speech models plus the runtime. Allow 8 GB of free space.',
    stages: { packages: 'Installing the local speech runtime', voice: 'Loading Qwen3-TTS voice presets', asr: 'Loading SenseVoice', companion: 'Starting the conversation service',
      macVersion: 'Local speech requires Apple silicon and macOS 15 or newer', microphone: 'Allow ALICE in System Settings → Privacy & Security → Microphone, then retry' },
  },
};

export function LivePanel({ onBusy, optional = false }: { onBusy?: (busy: boolean) => void; optional?: boolean }) {
  const mac = alice().platform === 'darwin';
  const t = copy[getLanguage()];
  const local = macCopy[getLanguage()];
  const stages: Record<string, string> = mac ? { ...t.stages, ...local.stages } : t.stages;
  const [state, setState] = useState<LiveStatus>({ stage: 'idle' });
  const [check, setCheck] = useState<LiveCheck>();
  const [key, setKey] = useState('');
  const [expanded, setExpanded] = useState(!optional);
  const [changingKey, setChangingKey] = useState(false);
  const active = state.stage === 'ready';
  const failed = state.stage === 'failed';
  const busy = !active && !failed && state.stage !== 'idle';
  const canFold = optional && state.stage === 'idle' && !key && !changingKey;
  const open = expanded || !canFold;
  const phase = state.component || state.stage;
  useEffect(() => {
    if (!open || busy || active || !supportsLocalLive(alice().platform)) return;
    let disposed = false;
    void alice().live.check().then(r => { if (!disposed) setCheck(r); }).catch(() => {});
    return () => { disposed = true; };
  }, [busy, active, open]);
  useEffect(() => {
    let disposed = false;
    const refresh = async () => {
      try {
        const status = await alice().live.status();
        if (!disposed) setState(prev => prev.stage === 'failed' && status.stage === 'idle' ? prev : status);
      } catch {
        if (!disposed) setState({ stage: 'failed', component: 'runtime' });
      }
    };
    void refresh();
    const timer = setInterval(refresh, busy ? 500 : 2000);
    return () => { disposed = true; clearInterval(timer); };
  }, [busy]);
  useEffect(() => { onBusy?.(busy); }, [busy, onBusy]);
  async function start() {
    if (busy || active || (!key.trim() && !state.saved)) return;
    setState({ stage: 'key' });
    const pending = alice().live.start(key.trim() || null);
    setKey('');
    setChangingKey(false);
    try {
      await pending;
      setState(await alice().live.status());
    } catch { setState({ stage: 'failed', component: 'runtime' }); }
  }
  const heading = <><AudioLines size={18} className="text-[var(--studio-metal)]" />{optional ? 'ALICE Live' : t.title}</>;
  return <section className="rounded-2xl border bg-card px-5 py-3 shadow-soft" data-testid="live-panel">
    <div className="flex items-center gap-1">
      {canFold ? (
        <button type="button" className="flex min-h-7 flex-1 items-center gap-2 text-sm font-semibold"
          aria-expanded={open} data-testid="live-toggle" onClick={() => setExpanded(!open)}>
          {heading}<ChevronDown size={16} className={open ? 'ml-auto rotate-180' : 'ml-auto'} />
        </button>
      ) : <h2 className="flex items-center gap-2 text-base font-semibold">{heading}</h2>}
      {open && <Help label={t.title}>
        <p>{t.desc}</p>
        <p className="mt-2 border-t pt-2 font-medium" data-testid="live-chain">
          {mac ? 'SenseVoice → DeepSeek Flash → Qwen3-TTS · MLX' : 'Qwen3-ASR 1.7B → DeepSeek Flash → Alice-TTS · Fish S2 Pro'}
        </p>
        <p className="mt-2">{mac ? local.size : t.size}</p>
      </Help>}
    </div>
    {open && <div className="mt-3 space-y-3">
      <div data-testid="live-presets" className="flex flex-wrap items-center gap-2 text-xs">
        <Mic size={14} />
        {{ zh: '预设音色', en: 'Voice presets', ja: 'プリセット音声' }[getLanguage()]}
        {['中文', 'English', '日本語'].map(label =>
          <span key={label} className="rounded-full bg-success/10 px-2 py-0.5 font-medium text-success">{label}</span>)}
      </div>
      {active ? <div className="flex flex-wrap items-center justify-between gap-3">
        <span className="flex items-center gap-2 text-sm text-success" role="status"><CheckCircle2 size={16} />{t.active}</span>
        <Button variant="outline" data-testid="companion-stop" onClick={() => void alice().live.stop()}><Square />{t.stop}</Button>
      </div> : <>
        {busy ? <div role="status" className="space-y-2">
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <LoaderCircle className="motion-safe:animate-spin" size={16} />{stages[phase]}
            {state.percent != null && <span>{state.percent}%</span>}
            <Button className="ml-auto" variant="outline" size="sm" data-testid="companion-cancel" onClick={() => void alice().live.stop()}>{t.cancel}</Button>
          </div>
          {state.percent != null && <progress className="h-1.5 w-full" max={100} value={state.percent} />}
        </div> : <div className="space-y-2">
          {state.saved && <div className="flex flex-wrap items-center justify-between gap-1 text-xs text-muted-foreground">
            <span className="flex items-center gap-2"><CheckCircle2 size={14} className="text-success" />{tr('已验证 DeepSeek 密钥')}</span>
            <Button variant="ghost" size="xs" aria-expanded={changingKey} data-testid="change-live-key"
              onClick={() => { setChangingKey(!changingKey); setKey(''); }}>
              {changingKey ? t.cancel : tr('更换密钥')}
            </Button>
          </div>}
          <div className="relative" hidden={state.saved && !changingKey}>
            <KeyRound className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-muted-foreground" size={15} />
            <Input className="pl-9" aria-label="DeepSeek API Key" id="live-key" type="password" value={key} placeholder={state.saved ? t.saved : t.key}
              autoComplete="off" spellCheck={false} data-testid="live-key" onChange={e => setKey(e.target.value)} />
          </div>
          {failed && <div role="alert" className="text-sm text-destructive">{t.failure} · {stages[phase] || phase} {state.free != null && '(' + state.free + ' MiB)'}</div>}
          <p id="live-preset-terms" className="text-xs text-muted-foreground">
            {{ zh: '仅限非商业测试。首次启用将从 GitHub 下载三组参考音频和文本。',
              en: 'Non-commercial tests only. First use downloads three voice samples and transcripts from GitHub.',
              ja: '非商用テスト限定。初回は GitHub から3言語の参照音声とテキストを取得します。' }[getLanguage()]}
          </p>
          <Button className="w-full" data-testid="companion-start" aria-describedby="live-preset-terms" disabled={!state.saved && !key.trim()} onClick={() => void start()}>
            <AudioLines />{failed ? t.retry : t.start}
          </Button>
        </div>}
        <div className="space-y-1.5 text-xs leading-relaxed text-muted-foreground">
          {check && !busy && <p data-testid="live-requirements" className={'flex items-start gap-2 ' + ((!mac && !check.gpu) || !check.diskOK ? 'text-destructive' : 'text-foreground')}>
            <Cpu size={14} className="mt-0.5 shrink-0" />
            {!mac && !check.gpu ? t.noGpu : !check.diskOK ? t.stages.disk :
              (mac ? 'SenseVoice' : check.gpu) + ' · ' + (check.remainingBytes ? t.download + ' ' + (mac
                ? Math.ceil(check.remainingBytes / 1e6) + ' MB' : (check.remainingBytes / 1e9).toFixed(1) + ' GB') : t.found)}
          </p>}
          {(!check || check.remainingBytes > 0 || (!mac && !check.gpu) || !check.diskOK) && <p>{mac ? local.size : t.size}</p>}
          <p className="flex items-start gap-2"><Mic size={14} className="mt-0.5 shrink-0" />{t.notice}</p>
        </div>
      </>}
    </div>}
  </section>;
}
