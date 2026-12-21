import type { uiMessages } from '@shared/i18n/ui';
import { tr, authored } from '@/i18n';
import { useEffect, useRef, useState } from 'react';
import { converse } from './duplex';
import { openVoiceTurn } from './voice-turn';
import { Mic, Send, Square, SquarePen, Volume2 } from 'lucide-react';
import { Help } from './brand';
import type { ChatMessage, ChatTiming } from '@shared/api';
import type { AppConfig } from '@shared/config';
import { completedHistory, type DisplayMessage } from '@shared/chat-history';
import { alice } from '@/bridge';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { ApiProfilePicker } from './api-profile-picker';

async function pcm(blob: Blob) {
  const ctx = new OfflineAudioContext(1, 1, 16000);
  const audio = await ctx.decodeAudioData(await blob.arrayBuffer());
  const samples = audio.getChannelData(0);
  return new Uint8Array(Int16Array.from(samples, n => Math.max(-32768, Math.min(32767, n * 32768))).buffer);
}

function chatError(message: string) {
  const http = /^对话请求失败，HTTP (\d{3})。请检查模型、密钥和额度。$/.exec(message);
  return http ? tr('对话请求失败，HTTP {0}。请检查模型、密钥和额度。', http[1]) : authored(message);
}

export function ApiChat({ cfg, onGpu, enabled = true, showProfiles = true }: {
  cfg: AppConfig; onGpu?: (active: boolean) => void; enabled?: boolean; showProfiles?: boolean;
}) {
  const [verified, setVerified] = useState('');
  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [draft, setDraft] = useState('');
  const [transcript, setTranscript] = useState('');
  const [pending, setPending] = useState('');
  const [timing, setTiming] = useState<ChatTiming | null>(null);
  const [recognition, setRecognition] = useState<number | null>(null);
  const [speech, setSpeech] = useState<number | null>(null);
  const [gpu, setGpu] = useState<string | null>(null);
  const [warming, setWarming] = useState(false);
  const [reportedModel, setReportedModel] = useState('');
  const [latency, setLatency] = useState<number | null>(null);
  const voice = useRef<AbortController | null>(null);
  const [auto, setAuto] = useState(false);
  const [live, setLive] = useState(false);
  const [turns, setTurns] = useState(0);
  const [liveFirst, setLiveFirst] = useState<number | null>(null);
  const [stage, setStage] = useState<keyof typeof uiMessages | ''>('');
  const [error, setError] = useState('');
  const current = useRef('');
  const recorder = useRef<MediaRecorder | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const api = alice().api;
  const windows = alice().platform === 'win32';
  const endpoint = cfg.api.llm;
  const endpointRevision = JSON.stringify(endpoint);
  const ready = enabled && verified === endpointRevision;
  const last = messages.at(-1);
  const busy = !!stage;
  const stop = () => {
    const id = current.current;
    current.current = '';
    setLive(false);
    setLiveFirst(null);
    if (id) void api.cancel(id);
    voice.current?.abort();
    voice.current = null;
    if (recorder.current?.state === 'recording') recorder.current.stop();
    recorder.current?.stream.getTracks().forEach(track => track.stop());
    recorder.current = null;
    audio.current?.pause();
    audio.current = null;
    setTranscript('');
    setPending('');
    setStage('');
  };
  useEffect(() => {
    let active = true;
    setVerified('');
    setGpu(null);
    setWarming(false);
    setTiming(null);
    setReportedModel('');
    setLatency(null);
    setSpeech(null);
    setRecognition(null);
    setError('');
    onGpu?.(false);
    if (!enabled) return;
    void api.ready().then(async ok => {
      if (!active) return;
      setVerified(ok ? endpointRevision : '');
      if (!ok || !windows) return;
      setWarming(true);
      try {
        const info = await api.gpu();
        if (active && info) {
          setGpu(info.gpu);
          onGpu?.(true);
        }
      } catch {
        if (active) setError("GPU 语音加载失败，请检查项目中的模型及显存后重新打开本页。");
      } finally {
        if (active) setWarming(false);
      }
    });
    const off = api.onDelta(part => {
      if (part.id === current.current) setPending(prev => prev + part.text);
    });
    return () => {
      active = false;
      off();
      stop();
    };
  }, [api, onGpu, endpointRevision, enabled]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (list.current) list.current.scrollTop = list.current.scrollHeight;
  }, [messages, pending, transcript]);
  const run = async (task: (id: string) => Promise<void>) => {
    if (current.current) return;
    const id = crypto.randomUUID();
    current.current = id;
    setError('');
    setLatency(null);
    setReportedModel('');
    try {
      await task(id);
    } catch (err) {
      if (current.current === id) {
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg.replace(/^Error invoking remote method '[^']+': (?:Error: )?/, ''));
      }
    } finally {
      if (current.current === id) {
        current.current = '';
        setPending('');
        setStage('');
      }
    }
  };
  const read = async (id: string, text: string) => {
    setStage("准备朗读");
    setSpeech(null);
    const start = performance.now();
    const bytes = await api.synthesize(id, text);
    if (id !== current.current) return;
    const url = URL.createObjectURL(new Blob([new Uint8Array(bytes)], { type: 'audio/wav' }));
    const player = new Audio(url);
    audio.current = player;
    try {
      await new Promise<void>((resolve, reject) => {
        player.onplaying = () => {
          if (current.current !== id) return;
          setSpeech(Math.round(performance.now() - start));
          setStage("朗读中");
        };
        player.onended = player.onpause = () => resolve();
        player.onerror = () => reject(Error(tr("播放失败，请检查音频输出。")));
        void player.play().catch(reject);
      });
    } finally {
      if (audio.current === player) audio.current = null;
      URL.revokeObjectURL(url);
    }
  };
  const dictate = async (id: string) => {
    setStage("启动麦克风");
    setRecognition(null);
    const { echoCancellation, autoGainControl, noiseSuppression } = cfg.audio;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation, autoGainControl, noiseSuppression } });
    const release = () => stream.getTracks().forEach(track => track.stop());
    try {
      if (current.current !== id) return;
      const rec = new MediaRecorder(stream);
      recorder.current = rec;
      const chunks: Blob[] = [];
      rec.ondataavailable = ev => chunks.push(ev.data);
      const ended = new Promise<void>((resolve, reject) => {
        rec.onstop = () => resolve();
        rec.onerror = () => reject(Error(tr("录音失败。")));
      });
      rec.start();
      setStage("录音中");
      const timer = setTimeout(() => { if (rec.state === 'recording') rec.stop(); }, 30000);
      try { await ended; } finally { clearTimeout(timer); }
      release();
      if (current.current !== id) return;
      setStage("本机识别");
      const start = performance.now();
      const data = await pcm(new Blob(chunks, { type: rec.mimeType }));
      if (current.current !== id) return;
      const result = await api.recognize(id, data);
      if (current.current !== id) return;
      if (!result) throw Error(tr("没听清，请再说一次。"));
      setDraft(prev => (prev + result).slice(0, 2000));
      setRecognition(Math.round(performance.now() - start));
    } finally {
      release();
      if (current.current === id) recorder.current = null;
    }
  };
  const beginLive = async (id: string) => {
    const controller = new AbortController();
    voice.current = controller;
    setStage("开启连续对话");
    setLive(true);
    const history = completedHistory(messages);
    setRecognition(null);
    setTiming(null);
    setSpeech(null);
    setTurns(0);
    setDraft('');
    let prompt = '', reply = '', audible = false;
    try {
      await converse(api, id, cfg, controller.signal, event => {
        if (current.current !== id) return;
        switch (event.kind) {
          case 'error': setError("这一轮没能正常播完，你可以继续说。"); break;
          case 'open': setStage("正在听"); break;
          case 'input_audio_buffer.speech_started':
          case 'input.revision': setError(''); setStage("听你说"); break;
          case 'input_audio_buffer.speech_stopped': setStage("判断句尾"); break;
          case 'turn.end': setStage("识别中"); break;
          case 'response.created':
            setRecognition(null); setSpeech(null); setLiveFirst(null); setLatency(null);
            prompt = ''; reply = ''; audible = false; setPending(''); setTranscript(''); break;
          case 'transcript':
            prompt = event.text || ''; setTranscript(prompt); setRecognition(event.ms ?? null);
            setStage("等待回复"); break;
          case 'response.text.delta': reply += event.text || ''; setPending(reply); break;
          case 'timing': setReportedModel(event.model || ''); setLiveFirst(event.ms ?? null); break;
          case 'synth': setSpeech(prev => prev ?? event.ms ?? null); break;
          case 'audible':
            audible = true;
            setStage("正在说话 · 可随时插话"); setLatency(event.latency ?? null); setTurns(n => n + 1);
            break;
          case 'quiet': setStage("正在听"); break;
          case 'ended':
          case 'cancelled': {
            const parts: DisplayMessage[] = [];
            if (prompt) parts.push({ role: 'user', content: prompt });
            if (audible && reply) parts.push(event.kind === 'ended' ? { role: 'assistant', content: reply }
              : { role: 'assistant', content: tr("（已打断）"), interrupted: true });
            setMessages(prev => [...prev, ...parts]);
            prompt = ''; reply = ''; setPending(''); setTranscript('');
            setStage(event.kind === 'ended' ? "正在听" : "已打断 · 继续听");
            break;
          }
        }
      }, history);
    } finally {
      if (current.current === id) {
        setTranscript(''); setLive(false); setLiveFirst(null);
        voice.current = null;
      }
    }
  };
  const talk = async (id: string) => {
    const controller = new AbortController();
    voice.current = controller;
    const { signal } = controller;
    const { echoCancellation, autoGainControl, noiseSuppression } = cfg.audio;
    const history = completedHistory(messages);
    setTiming(null);
    setRecognition(null);
    setSpeech(null);
    setStage("正在听 · 停顿约 1 秒后发送");
    let off: (() => void) | undefined;
    try {
      const turn = await openVoiceTurn({ channelCount: 1, echoCancellation, autoGainControl, noiseSuppression }, signal,
        ms => { if (!signal.aborted) { setLatency(ms); setStage("正在说话"); } },
        samples => api.recognize(id, samples));
      signal.throwIfAborted();
      setStage("本机识别");
      const result = await turn.recognition;
      signal.throwIfAborted();
      if ('error' in result) throw result.error;
      setRecognition(result.ms);
      setTranscript(result.prompt);
      setStage("等待回复");
      let first = true;
      off = api.onVoice(part => {
        if (part.id !== id || signal.aborted) return;
        if (first) setSpeech(part.ms);
        first = false;
        turn.enqueue(part.wav);
      });
      const reply = await api.voice(id, endpoint, history, result.prompt);
      signal.throwIfAborted();
      setTranscript('');
      setMessages(prev => [...prev, { role: 'user', content: reply.prompt }, { role: 'assistant', content: reply.text }]);
      setPending('');
      setTiming(reply);
      setReportedModel(reply.model);
      await turn.drain();
    } catch (e) {
      if (current.current === id) setTranscript('');
      throw e;
    } finally {
      off?.();
      if (voice.current === controller) voice.current = null;
      controller.abort();
    }
  };
  const send = async (id: string) => {
    const prompt = draft.trim();
    if (!prompt) return;
    const turns: ChatMessage[] = [...completedHistory(messages), { role: 'user', content: prompt }];
    setStage("回复中");
    setTiming(null);
    setSpeech(null);
    const reply = await api.chat(id, endpoint, turns);
    if (current.current !== id) return;
    setMessages(prev => [...prev, { role: 'user', content: prompt }, { role: 'assistant', content: reply.text }]);
    setPending('');
    setDraft('');
    setTiming(reply);
    if (auto) await read(id, reply.text);
  };

  return <section data-testid="chat" className="mt-3 space-y-3 rounded-xl border bg-card p-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <strong className="text-sm break-all">{endpoint.model}</strong>
      <Button size="icon-sm" title={tr("新对话")} aria-label={tr("新对话")} variant="ghost" data-testid="chat-clear" onClick={() => {
        stop(); setLatency(null); setMessages([]); setDraft(''); setTiming(null); setError(''); setSpeech(null); setRecognition(null);
      }}><SquarePen /></Button>
    </div>
    {showProfiles && <ApiProfilePicker component="llm" endpoint={endpoint} />}
    {ready && <div className="flex items-center gap-1 text-xs [overflow-wrap:anywhere] text-muted-foreground">
      {tr("最近 10 轮对话发送至 {0}", endpoint.baseUrl)}
      <Help label={tr("API 对话")}>{tr("文字和最近 10 轮对话发往 {0}。切换 API 保留记录并停止当前回复，下一条消息携带上下文发往所选服务。离开本页清空对话。", endpoint.baseUrl)}</Help>
    </div>}
    {!ready && <p className="text-sm text-muted-foreground">{tr("请在连接设置中先测试对话大脑。")}</p>}
    {warming && <p className="text-xs text-muted-foreground">{tr("正在预热本机语音模型…")}</p>}
    {gpu && <div className="flex flex-wrap items-center gap-3 rounded-lg bg-muted/60 p-3">
      {live ? <Button data-testid="live-end" size="sm" onClick={stop}><Square />{tr("结束对话")}</Button> :
        <Button data-testid="live-start" size="sm" disabled={busy || !ready} onClick={() => void run(beginLive)}><Mic />{tr("连续对话")}</Button>}
      {!live && <Button data-testid="voice-turn" size="sm" variant="outline" disabled={busy || !ready} onClick={() => void run(talk)}>{tr("说一轮")}</Button>}
      <div className="flex items-center gap-1 text-xs text-muted-foreground">
        {live ? tr("V28 全双工 · 麦克风开启 · 第 ") + turns + tr(" 轮 · 直接说话即可打断") : tr("麦克风开启后自动发送识别文字")}
        <Help label={tr("连续对话")}>
          <p>{tr("连续对话沿用最近的聊天，自动发送识别文字。切换 API 后需重新开启麦克风。")}</p>
          <p className="mt-2">{gpu} {tr("· Qwen3-ASR 1.7B + Kokoro 中文")}</p>
        </Help>
      </div>
    </div>}
    <div ref={list} className="max-h-56 space-y-2 overflow-y-auto text-sm leading-relaxed empty:hidden" data-selectable>
      {messages.map((m, i) => <p key={i} data-role={m.role} className="whitespace-pre-wrap break-words"><b>{m.role === 'user' ? tr("我") : 'ALICE'} </b>{m.content}</p>)}
      {transcript && <p className="whitespace-pre-wrap break-words"><b>{tr("我")}</b>{transcript}</p>}
      {pending && <p className="whitespace-pre-wrap break-words"><b>ALICE </b>{pending}</p>}
    </div>
    {!live && <div className="flex flex-wrap gap-2">
      <Input data-testid="chat-input" aria-label={tr("发给 ALICE")} className="min-w-32 flex-1" placeholder={tr("想聊点什么？")} value={draft} disabled={busy || !ready}
        onKeyDown={e => {
          if (e.key === 'Enter' && !e.nativeEvent.isComposing && !e.repeat && !busy && ready && draft.trim()) void run(send);
        }}
        maxLength={2000} onChange={e => setDraft(e.target.value)} />
      {windows && !busy && <Button type="button" variant="outline" size="icon" title={tr("听写只填入文字，最长 30 秒。请核对后发送。")} aria-label={tr("听写")} disabled={!ready} data-testid="dictate" onClick={() => void run(dictate)}><Mic /></Button>}
      {stage === "录音中" && <Button type="button" data-testid="dictate-end" onClick={() => recorder.current?.stop()}>{tr("结束听写")}</Button>}
      {busy ? <Button type="button" variant="outline" data-testid="chat-stop" onClick={stop}><Square />{tr("停止")}</Button> :
        <Button type="button" size="icon" title={tr("发送")} aria-label={tr("发送")} onClick={() => void run(send)} disabled={!ready || !draft.trim()} data-testid="chat-send"><Send /></Button>}
    </div>}
    {windows && !live && <div className="flex flex-wrap items-center gap-3 text-xs">
      <label className="flex items-center gap-1"><input type="checkbox" checked={auto} disabled={busy} onChange={e => setAuto(e.target.checked)} />{tr("自动朗读")}</label>
      {last && !busy && <Button size="sm" variant="ghost" data-testid="speak" onClick={() => void run(id => read(id, last.content))}><Volume2 />{tr("朗读")}</Button>}
      <span className="ml-auto flex items-center gap-1 text-muted-foreground">{tr("听写")}<Help label={tr("听写")}>{tr("听写只填入文字，最长 30 秒。请核对后发送。")}</Help></span>
    </div>}
    <div role="status" className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">{stage && tr(stage)}
      {latency !== null && <strong className="rounded-md bg-foreground px-2 py-1 text-background" data-testid="voice-latency" data-model={reportedModel}> {tr("停声到出声")}{latency} ms</strong>}
      {live && liveFirst !== null && <span> {tr("首字")}{liveFirst} ms</span>}
      {recognition !== null && <span> {tr("听写")}{recognition} ms</span>}
      {timing && <span data-testid="chat-timing"> {tr("首字")}{timing.first} {tr("ms · 首句")}{timing.sentence} {tr("ms · 完成")}{timing.done} ms</span>}
      {speech !== null && <span data-testid="speech-timing"> {live || stage === "等待回复" || latency !== null ? tr("首段合成") : tr("朗读启动")} {speech} ms</span>}
    </div>
    {error && <p role="alert" className="text-sm [overflow-wrap:anywhere] text-destructive">{chatError(error)}</p>}
  </section>;
}
