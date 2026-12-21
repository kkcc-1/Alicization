import { tr } from '@/i18n';
// The desk pet: LivLiv 2.5D character + status ring + assistant bubble (translation when there is one) + a hover
// toolbar. Server mode runs the shared web engine (wss://host/ws, AEC on) and answers client tool calls; local / API
// modes say honestly that their engine comes in the next version.
import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Mic, MicOff, Settings2, Square, EyeOff, MoveDiagonal2 } from 'lucide-react';
import type { BrainItem, PersonaItem, PetCommand, PetStatus } from '@shared/api';
import {
  buildClientAgentEvent,
  buildClientAgentHello,
  buildClientAgentReceipt,
  detectClientAgents,
  parseClientAgentCommand,
  parseClientAgentHelloAck,
  type ClientAgentEventPayload,
} from '@shared/client-agents';
import { buildClientToolsUpdate, ClientToolBroker, declarationsFor, detectClientTools, featuresOf, validateDeclarations } from '@shared/client-tools';
import { audioEngineOptions } from '@shared/audio';
import { PET_DEFAULT, petSize, type AppConfig } from '@shared/config';
import { toolsToDeclare } from '@shared/tools-spec';
import { Character } from '@/components/character';
import { alice } from '@/bridge';
import { t } from '@/i18n';
import { reportError } from '@/lib/report';
import { cn } from '@/lib/utils';
import type { CharacterLike } from '@/types/web-modules';
import { createDesktopEngine, type DesktopEngine } from './desktop-engine';
import { DevTimeline } from './devlog';
import { agentCue, moodFrom, type Cue, type Mood } from '@shared/assistant-cues';
import { AssistantBubble } from './AssistantBubble';
import { StatusRing } from './StatusRing';

const params = new URLSearchParams(location.search);
const DEMO = params.get('demo') as PetStatus | null;

type Bubble = Cue & { at: number };
const bubbleKey = (cue: Bubble) => cue.responseId || cue.kind + '-' + cue.at;

function declaredTools(cfg: AppConfig) {
  return declarationsFor(toolsToDeclare(cfg.tools.policies));
}

export function Pet() {
  const [status, setStatus] = useState<PetStatus>(DEMO ?? 'idle');
  const [micLevel, setMicLevel] = useState(0);
  const [outLevel, setOutLevel] = useState(0);
  const [countdown, setCountdown] = useState<number | null>(DEMO === 'offline' ? 5 : null);
  const [bubble, setBubble] = useState<Bubble | null>(null);
  const [tool, setTool] = useState<string | null>(DEMO === 'tool' ? 'desktop_open_app' : null);
  const [reading, setReading] = useState<string | null>(null);
  const [pinned, setPinned] = useState<Bubble | null>(null);
  const [mood, setMood] = useState<Mood | null>(null);
  const moodTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const currentReply = useRef('');
  const showMood = useCallback((value: Mood | null, delay = 0) => {
    if (moodTimer.current) clearTimeout(moodTimer.current);
    if (delay) moodTimer.current = setTimeout(() => setMood(value), delay);
    else setMood(value);
  }, []);
  const [hover, setHover] = useState(params.get('hover') === '1');
  const [muted, setMuted] = useState(false);
  const [cfg, setCfg] = useState<AppConfig | null>(null);

  const engine = useRef<DesktopEngine | null>(null);
  const broker = useRef<ClientToolBroker | null>(null);
  const character = useRef<CharacterLike | null>(null);
  const analyser = useRef<AnalyserNode | null>(null);
  const stickyError = useRef<string | null>(null);
  const cfgRef = useRef<AppConfig | null>(null);
  const toolRef = useRef<string | null>(null);
  const lists = useRef<{ brains: BrainItem[]; personas: PersonaItem[] }>({ brains: [], personas: [] });
  const retryTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // developer log (logging.uploadToServer): the client timeline that goes to the local session log and the server
  const timeline = useRef(new DevTimeline((ev) => alice().logs.devlog(ev), () => !!cfgRef.current?.logging.uploadToServer));
  // the conversation text also goes to the local session log when the developer log is on
  const logText = () => !!(cfgRef.current?.logging.logTranscript || cfgRef.current?.logging.uploadToServer);

  const say = useCallback((b: Cue) => {
    if (b.kind === 'task' || b.kind === 'reminder' || b.kind === 'error') setPinned(null);
    setBubble((prev) => {
      // A passive prompt must not interrupt speech, a task update, or a reminder.
      if (b.kind === 'suggestion' && prev) return prev;
      return { ...b, at: Date.now() };
    });
  }, []);

  // ------------------------------------------------------------ status derivation
  const recompute = useCallback(() => {
    if (DEMO) return;
    const e = engine.current;
    let s: PetStatus;
    if (stickyError.current) s = 'error';
    else if (!e || !e.running) s = cfgRef.current?.mode === 'server' ? 'offline' : 'idle';
    else if (e.state.ws !== 'open' || !e.sessionId) s = 'offline';
    else if (toolRef.current) s = 'tool';
    else if (e.state.play === 'body' || e.state.play === 'draining') s = 'speaking';
    else if (e.state.gen === 'streaming_text' || (e.currentResponse && e.canCancel)) s = 'thinking';
    else if (e.state.input === 'speaking') s = 'user';
    else if (e.micMuted) s = 'muted';
    else s = 'listening';
    setStatus((prev) => {
      if (prev !== s) {
        const detail = s === 'tool' && toolRef.current ? (t.toolNames[toolRef.current] ?? toolRef.current) : s === 'error' ? (stickyError.current ?? undefined) : undefined;
        void alice().pet.setStatus(s, detail);
      }
      return s;
    });
  }, []);

  const setError = useCallback(
    (msg: string | null) => {
      stickyError.current = msg;
      if (msg) say({ text: msg, kind: 'error' });
      recompute();
    },
    [recompute, say],
  );

  // the stop button (toolbar), the tray item and the global shortcut: record the press, then stop her
  const stopPressed = useCallback((source: 'toolbar' | 'command') => {
    const e = engine.current;
    timeline.current.rec('user.stop', { source, response_id: e?.currentResponse?.id ?? null, can_cancel: !!e?.canCancel, play: e?.state.play ?? null });
    e?.cancelResponse();
    showMood(null);
  }, [showMood]);

  // ------------------------------------------------------------ client tools & client agents
  const lastAgentSeqSent = useRef(0);
  const agentSyncingRef = useRef(false);
  const agentSyncGenRef = useRef(0);
  const agentHelloTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const agentLiveQueueRef = useRef<ClientAgentEventPayload[]>([]);
  const syncIdentity = useRef<{ device_id: string; boot_id: string } | null>(null);
  const agentSyncedInstanceRef = useRef<string | null>(null);

  const cancelAgentSync = useCallback((holdLive: boolean) => {
    agentSyncGenRef.current++;
    if (agentHelloTimerRef.current) {
      clearTimeout(agentHelloTimerRef.current);
      agentHelloTimerRef.current = null;
    }
    agentSyncingRef.current = holdLive;
    if (holdLive) agentLiveQueueRef.current = [];
  }, []);

  const flushQueuedAgentEvents = useCallback((cur: DesktopEngine, iid: string) => {
    const queued = agentLiveQueueRef.current.splice(0);
    for (const qev of queued) {
      if (qev.seq <= lastAgentSeqSent.current) continue;
      if (cur.sendJson(buildClientAgentEvent(iid, qev) as unknown as Record<string, unknown>)) {
        lastAgentSeqSent.current = Math.max(lastAgentSeqSent.current, qev.seq);
      }
    }
  }, []);

  const declareTools = useCallback(() => {
    const e = engine.current;
    const c = cfgRef.current;
    if (!e || !c || !e.instanceId) return;
    const ctParams = detectClientTools(e.createdEvent);
    if (ctParams) {
      broker.current?.setParams(ctParams);
      let decls = declaredTools(c);
      if (decls.length > ctParams.max_tools) decls = decls.slice(0, ctParams.max_tools);
      const problems = validateDeclarations(decls, ctParams);
      if (problems.length) {
        reportError('pet', 'bad_client_tools_local', new Error(problems.join('; ')));
      } else {
        e.sendJson(buildClientToolsUpdate(e.instanceId, decls));
        alice().logs.session('client_tools.declared', { count: decls.length, names: decls.map((d) => d.name) });
      }
    }
  }, []);

  const declareAgents = useCallback(() => {
    const e = engine.current;
    const c = cfgRef.current;
    if (!e || !c || !e.instanceId) return;
    const caParams = detectClientAgents(e.createdEvent);
    if (caParams && !c.agents.enabled && agentSyncedInstanceRef.current) {
      // Explicitly withdraw registered backends before any reconnect.
      e.sendJson({ type: 'client_agent.hello', instance_id: e.instanceId, device_id: c.userId, backends: [], active_sessions: [], last_event_seq: 0 });
      agentSyncedInstanceRef.current = null;
      syncIdentity.current = null;
    }
    if (caParams && c.agents.enabled) {
      const iid = e.instanceId;
      const gen = ++agentSyncGenRef.current;
      if (agentHelloTimerRef.current) clearTimeout(agentHelloTimerRef.current);
      // Hold live events until the server confirms `acked_seq` via `client_agent.hello_ack`,
      // so reconnect replay strictly precedes live streaming with zero gaps or reordering.
      agentSyncingRef.current = true;
      agentLiveQueueRef.current = [];
      agentSyncedInstanceRef.current = iid;
      // N6: Fallback timeout so live events never wedge if a server fails to send hello_ack.
      agentHelloTimerRef.current = setTimeout(() => {
        agentHelloTimerRef.current = null;
        if (agentSyncGenRef.current !== gen || !agentSyncingRef.current) return;
        const cur = engine.current;
        if (cur && cur.instanceId === iid && cur.state.ws === 'open') {
          flushQueuedAgentEvents(cur, iid);
        }
        agentSyncingRef.current = false;
      }, 5_000);
      void alice()
        .agents.hello()
        .then((snap) => {
          if (engine.current?.instanceId !== iid || agentSyncGenRef.current !== gen) return;
          if (syncIdentity.current?.boot_id !== snap.boot_id) lastAgentSeqSent.current = 0;
          syncIdentity.current = { device_id: snap.device_id, boot_id: snap.boot_id };
          const backends = snap.backends.filter(b => b.available).slice(0, caParams.max_backends);
          e.sendJson(
            buildClientAgentHello(
              iid,
              snap.device_id,
              backends,
              snap.active_sessions,
              lastAgentSeqSent.current,
              snap.boot_id,
            ) as unknown as Record<string, unknown>,
          );
          alice().logs.session('client_agents.hello', {
            boot_id: snap.boot_id,
            backends: backends.filter((b) => b.available).map((b) => b.name),
          });
        })
        .catch((err: unknown) => {
          if (agentSyncGenRef.current === gen) {
            if (agentHelloTimerRef.current) {
              clearTimeout(agentHelloTimerRef.current);
              agentHelloTimerRef.current = null;
            }
            agentSyncingRef.current = false;
          }
          reportError('pet', 'client_agents_hello', err);
        });
    } else {
      agentSyncGenRef.current++;
      if (agentHelloTimerRef.current) {
        clearTimeout(agentHelloTimerRef.current);
        agentHelloTimerRef.current = null;
      }
      agentSyncingRef.current = false;
    }
  }, [flushQueuedAgentEvents]);

  const declare = useCallback(() => {
    declareTools();
    declareAgents();
  }, [declareAgents, declareTools]);

  // ------------------------------------------------------------ engine lifecycle
  const startEngine = useCallback(async () => {
    const c = cfgRef.current;
    if (!c) return;
    if (retryTimer.current) clearTimeout(retryTimer.current);
    if (c.mode !== 'server') {
      setError(t.pet.notReady);
      return;
    }
    const r = await alice().engine.start();
    if (!r.ok) {
      if (r.code === 'not_implemented') setError(t.pet.notReady);
      else if (r.code === 'unreachable') {
        // the server is not reachable yet: keep trying (the same back-off cap as the socket)
        say({ text: r.message, kind: 'info' });
        setStatus('offline');
        void alice().pet.setStatus('offline', r.message);
        retryTimer.current = setTimeout(() => void startEngine(), 10_000);
      } else setError(`${t.pet.startFailed}：${r.message}`);
      return;
    }
    const e = await createDesktopEngine(
      {
        wsPath: r.wsUrl,
        ...audioEngineOptions(c.audio),
        userId: c.userId,
        brain: c.conversation.brain,
        personaId: c.conversation.personaId,
        replyLanguage: c.conversation.replyLanguage,
        inputLanguage: c.conversation.inputLanguage,
        translate: c.conversation.translate,
        ttsEmotion: c.conversation.ttsEmotion,
        micMuted: c.general.muted,
      },
      {
        onServerEvent: (ev) => timeline.current.server(ev),
        onToolCall: (ev) => void broker.current?.handle(ev),
        onToolCancel: (ev) => void broker.current?.handleCancel(ev),
        onReconnectScheduled: (ms, attempt) => {
          alice().logs.session('reconnect.scheduled', { in_ms: ms, attempt });
          timeline.current.rec('ws.reconnect_scheduled', { in_ms: ms, attempt });
        },
        onAgentCommand: (ev) => {
          if (!cfgRef.current?.agents.enabled || !detectClientAgents(engine.current?.createdEvent)
            || ev.instance_id !== engine.current?.instanceId || !agentSyncedInstanceRef.current) return;
          const gen = agentSyncGenRef.current;
          const parsed = parseClientAgentCommand(ev);
          const iid = engine.current?.instanceId;
          if (!parsed.ok) {
            if (parsed.commandId && parsed.backend && iid) {
              engine.current?.sendJson(
                buildClientAgentReceipt(iid, {
                  command_id: parsed.commandId,
                  backend: parsed.backend,
                  status: 'error',
                  error: parsed.error,
                }) as unknown as Record<string, unknown>,
              );
            }
            return;
          }
          void alice()
            .agents.command(parsed.command)
            .then((receipt) => {
              const cur = engine.current;
              if (cur && cur.instanceId === iid && iid && gen === agentSyncGenRef.current) {
                cur.sendJson(buildClientAgentReceipt(iid, receipt) as unknown as Record<string, unknown>);
              }
            })
            .catch((err: unknown) => reportError('pet', 'client_agent_command', err));
        },
        onAgentHelloAck: (ev) => {
          const ack = parseClientAgentHelloAck(ev);
          const cur = engine.current;
          if (!ack || !syncIdentity.current || syncIdentity.current.device_id !== ack.device_id ||
            syncIdentity.current.boot_id !== ack.boot_id || !cur || !cur.instanceId || cur.instanceId !== agentSyncedInstanceRef.current) return;
          // Ignore a late hello_ack arriving after the 5s fallback already released live streaming,
          // so lastAgentSeqSent never rewinds and replayed events never interleave with live events.
          if (!agentSyncingRef.current) return;
          const iid = cur.instanceId;
          const gen = agentSyncGenRef.current;
          if (agentHelloTimerRef.current) {
            clearTimeout(agentHelloTimerRef.current);
            agentHelloTimerRef.current = null;
          }
          lastAgentSeqSent.current = ack.acked_seq;
          void alice()
            .agents.replaySince(ack.acked_seq)
            .then((missed) => {
              if (engine.current?.instanceId !== iid || agentSyncGenRef.current !== gen) return;
              for (const mev of missed) {
                if (mev.seq <= lastAgentSeqSent.current) continue;
                if (cur.sendJson(buildClientAgentEvent(iid, mev) as unknown as Record<string, unknown>)) {
                  lastAgentSeqSent.current = Math.max(lastAgentSeqSent.current, mev.seq);
                }
              }
              flushQueuedAgentEvents(cur, iid);
              agentSyncingRef.current = false;
            })
            .catch((err: unknown) => {
              if (agentSyncGenRef.current === gen) agentSyncingRef.current = false;
              reportError('pet', 'client_agents_replay', err);
            });
        },
      },
    );
    engine.current = e;
    timeline.current.attach(e);
    timeline.current.rec('engine.start', { server: r.origin, ws_url: r.wsUrl, requested: { aec: c.audio.echoCancellation, ns: c.audio.noiseSuppression, agc: c.audio.autoGainControl } });
    setMuted(c.general.muted);
    if (params.get('test') === '1') {
      // test hook (ALICE_TEST_HOOKS=1 in the main process adds ?test=1): read-only views for the integration checks
      (window as unknown as { __alicePet: unknown }).__alicePet = {
        stats: () => (e as unknown as { stats: unknown }).stats,
        records: () =>
          (e as unknown as { records: Record<string, unknown>[] }).records.map((r) => ({
            id: r.id, text: r.text, finalText: r.finalText, status: r.status, rendered: r.rendered, finalSent: r.finalSent,
            finalReason: r.finalReason, cancelled: r.cancelled, silentCancel: r.silentCancel, brain: r.brain,
          })),
        users: () => (e as unknown as { userItems: unknown[] }).userItems,
        sessionId: () => e.sessionId,
        createdEvent: () => e.createdEvent,
        state: () => e.state,
      };
    }

    broker.current = new ClientToolBroker({
      execute: async (call) => {
        toolRef.current = call.name;
        setTool(call.name);
        recompute();
        try {
          return await alice().tools.invoke(call);
        } finally {
          toolRef.current = null;
          setTool(null);
          recompute();
        }
      },
      cancelPending: (id, reason) => alice().tools.cancel(id, reason),
      send: (msg) => e.sendJson(msg as unknown as Record<string, unknown>),
      instanceId: () => e.instanceId,
      log: (kind, d) => alice().logs.write(kind === 'late' || kind === 'dropped' ? 'warn' : 'info', `client_tool ${kind}`, d),
    });

    let lastCloseCode = 0;
    e.addEventListener('state', () => {
      if (e.state.input === 'speaking') setBubble((b) => b?.kind === 'suggestion' ? null : b);
      recompute();
    });
    e.addEventListener('ws', (ev) => {
      const d = (ev as CustomEvent<{ state: string; detail: string }>).detail;
      if (d.state === 'open') {
        alice().logs.session('ws.open', {});
        setBubble((b) => b?.kind === 'error' || b?.kind === 'info' ? null : b);
      }
      if (d.state === 'closed') {
        currentReply.current = '';
        showMood(null);
        setBubble((b) => b?.kind === 'reply' || b?.kind === 'suggestion' ? null : b);
        agentSyncGenRef.current++;
        if (agentHelloTimerRef.current) {
          clearTimeout(agentHelloTimerRef.current);
          agentHelloTimerRef.current = null;
        }
        agentSyncingRef.current = true;
        agentLiveQueueRef.current = [];
        const n = broker.current?.disconnect() ?? [];
        if (n.length) void alice().tools.cancelAll('disconnected');
        // the session ended: send its client timeline now rather than at the next timer tick
        if (timeline.current.on) void alice().logs.devlogFlush('session_end');
      }
      recompute();
    });
    e.addEventListener('log', (ev) => {
      const d = (ev as CustomEvent<{ dir: string; type: string; detail: string }>).detail;
      if (d.type === 'ws.close') {
        const m = /code=(\d+)(?: reason=(.*))?/.exec(d.detail);
        const code = m ? Number(m[1]) : 0;
        lastCloseCode = code;
        alice().logs.session('ws.close', { code, reason: m?.[2] ?? '' });
        timeline.current.rec('ws.close', { code, reason: m?.[2] ?? '' });
        if (code !== 1000 && code !== 1001 && e.running) {
          alice().logs.report({ source: 'ws', code: `close_${code}`, message: `WebSocket closed (code ${code}${m?.[2] ? ` ${m[2]}` : ''})`, context: { url: r.wsUrl } });
        }
        if (code === 4401) {
          // the cookie expired / the password changed: log in again before the next retry
          void alice()
            .server.relogin()
            .then((ok) => {
              if (!ok) setError(t.server.err.wsUnauthorized);
              else if (stickyError.current === t.server.err.wsUnauthorized) setError(null);
            });
        }
      }
    });
    e.addEventListener('session.info', (ev) => {
      const d = (ev as CustomEvent<{ brains: { items?: BrainItem[]; current?: string; default?: string } | null; personas: { items?: PersonaItem[]; current?: string; default?: string } | null }>).detail;
      lists.current = { brains: d.brains?.items ?? [], personas: d.personas?.items ?? [] };
      const cc = cfgRef.current!;
      // a remembered brain that is gone / stopped on this server falls back to the server default
      if (cc.conversation.brain && !lists.current.brains.some((b) => b.id === cc.conversation.brain && b.available !== false)) e.setSessionFields({ brain: '' });
      if (cc.conversation.personaId && !lists.current.personas.some((p) => p.id === cc.conversation.personaId)) e.setSessionFields({ personaId: '' });
      void alice().pet.setServerLists({
        brains: lists.current.brains,
        personas: lists.current.personas,
        brain: cc.conversation.brain || d.brains?.current || d.brains?.default || '',
        persona: cc.conversation.personaId || d.personas?.current || d.personas?.default || '',
      });
    });
    e.addEventListener('session', (ev) => {
      const d = (ev as CustomEvent<{ sessionId: string; instanceId: string; resumedFrom: string | null }>).detail;
      if (stickyError.current === t.server.err.wsUnauthorized) setError(null);
      alice().logs.session('session.created', {
        session_id: d.sessionId,
        instance_id: d.instanceId,
        resumed_from: d.resumedFrom,
        protocol: e.createdEvent?.protocol,
        features: featuresOf(e.createdEvent),
        after_close_code: lastCloseCode || undefined,
      });
      timeline.current.rec('session.created', {
        session_id: d.sessionId,
        instance_id: d.instanceId,
        resumed_from: d.resumedFrom,
        protocol: e.createdEvent?.protocol ?? null,
        features: featuresOf(e.createdEvent),
        server: r.origin,
        after_close_code: lastCloseCode || null,
      });
      declare();
      recompute();
    });
    e.addEventListener('level', (ev) => {
      const d = (ev as CustomEvent<{ rms: number }>).detail;
      setMicLevel(Math.min(1, d.rms * 8));
    });
    e.addEventListener('audio', (ev) => {
      const d = (ev as CustomEvent<{ context: AudioContext | null; playbackNode: AudioNode | null }>).detail;
      if (d.context && d.playbackNode) {
        const a = d.context.createAnalyser();
        a.fftSize = 512;
        d.playbackNode.connect(a);
        analyser.current = a;
        character.current?.attachAudio(d.context, d.playbackNode);
      } else {
        analyser.current = null;
        character.current?.detachAudio();
      }
    });
    e.addEventListener('style', (ev) => {
      const d = (ev as CustomEvent<{ responseId: string; emotion: unknown }>).detail;
      if (cfgRef.current?.conversation.ttsEmotion && d.responseId === currentReply.current) showMood(moodFrom(d.emotion), 250);
    });
    e.addEventListener('playback.end', (ev) => {
      const d = (ev as CustomEvent<{ responseId: string; reason: string }>).detail;
      if (d.responseId === currentReply.current) showMood(null, d.reason === 'ended' ? 1500 : 0);
    });
    e.addEventListener('cancel', (ev) => {
      const { responseId } = (ev as CustomEvent<{ responseId: string }>).detail;
      if (responseId !== currentReply.current) return;
      currentReply.current = '';
      showMood(null);
      setBubble((b) => b?.responseId === responseId ? null : b);
      setPinned((b) => b?.responseId === responseId ? null : b);
    });
    e.addEventListener('assistant', (ev) => {
      const d = (ev as CustomEvent<{ id: string; text: string; finalText?: string; phase: string; change: string }>).detail;
      if (d.change === 'created') {
        setBubble((b) => b?.kind === 'suggestion' ? null : b);
        currentReply.current = d.id;
        showMood(null);
      }
      if (d.id !== currentReply.current || d.phase === 'interrupted' || d.phase === 'dropped') return;
      const text = d.finalText || d.text;
      if (text && (d.change === 'text' || d.change === 'created')) {
        const update = (b: Bubble | null): Bubble => ({ text: text.slice(0, 8192), kind: 'reply',
          responseId: d.id, at: Date.now(), sub: b?.responseId === d.id ? b.sub : undefined });
        setBubble(update);
        setPinned((b) => b?.responseId === d.id ? update(b) : b);
      }
      if (d.phase === 'done' && logText()) alice().logs.session('assistant.text', { response_id: d.id, text: d.text });
    });
    e.addEventListener('translation', (ev) => {
      const d = (ev as CustomEvent<{ responseId: string; text: string; status: string }>).detail;
      if (cfgRef.current?.conversation.translate && d.status === 'ok' && d.text) {
        const translate = (b: Bubble | null) => b?.kind === 'reply' && b.responseId === d.responseId
          ? { ...b, sub: d.text.slice(0, 8192), at: Date.now() } : b;
        setBubble(translate);
        setPinned(translate);
      }
    });
    e.addEventListener('proactive.suggestion', (ev) => {
      const { text, suggestionId } = (ev as CustomEvent<{ text: string; suggestionId: string }>).detail;
      if (text && e.state.input !== 'speaking' && !e.canCancel) say({ kind: 'suggestion', text: text.slice(0, 600), suggestionId });
    });
    const seenTasks = new Map<string, string>();
    e.addEventListener('harness', (ev) => {
      const { kind, data } = (ev as CustomEvent<{ kind: string; data: { tasks?: Record<string, unknown>[] } }>).detail;
      if (kind !== 'tasks' || !Array.isArray(data.tasks)) return;
      for (const row of data.tasks.slice(0, 12).reverse()) {
        if (!row || typeof row.task_id !== 'string' || typeof row.status !== 'string') continue;
        if (seenTasks.get(row.task_id) === row.status) continue;
        if (seenTasks.size >= 128) seenTasks.delete(seenTasks.keys().next().value!);
        seenTasks.set(row.task_id, row.status);
        const label = row.status === 'completed' ? tr("任务完成") : row.status === 'failed' ? tr("任务失败") : row.status === 'cancelled' ? tr("任务取消") : '';
        const text = row.summary || row.title;
        if (label && typeof text === 'string' && text) say({ kind: 'task', label, text: text.slice(0, 600) });
      }
    });
    e.addEventListener('user', (ev) => {
      const d = (ev as CustomEvent<{ turnId: string; text: string; status: string }>).detail;
      if (logText() && d.status === 'done') alice().logs.session('user.transcript', { turn_id: d.turnId, text: d.text });
    });
    // the engine re-emits a response's latency row on every timing update: log each response once, when the
    // end-of-speech -> first-audio figure is known
    const latencyLogged = new Set<string>();
    e.addEventListener('latency', (ev) => {
      const d = (ev as CustomEvent<{ responseId: string; speechStoppedToRenderMs: number | null; brain: string | null }>).detail;
      if (d.speechStoppedToRenderMs == null || latencyLogged.has(d.responseId)) return;
      latencyLogged.add(d.responseId);
      if (latencyLogged.size > 500) latencyLogged.clear();
      alice().logs.session('latency', { response_id: d.responseId, speech_stopped_to_render_ms: Math.round(d.speechStoppedToRenderMs), brain: d.brain });
    });
    e.addEventListener('error', (ev) => {
      const d = (ev as CustomEvent<{ source: string; message: string; code?: string | null }>).detail;
      if (d.source === 'server') {
        alice().logs.report({ source: 'ws', code: d.code ?? 'server_error', message: d.message || d.code || 'server error' });
        if (d.code === 'bad_client_tools') say({ text: tr("电脑操作的工具声明被服务器拒绝：{0}", d.message), kind: 'error' });
        else if (d.code === 'client_tools_disabled') say({ text: t.wizard.server.clientToolsNo, kind: 'info' });
        else if (d.code === 'unknown_brain' || d.code === 'unknown_persona') say({ text: d.message || d.code, kind: 'info' });
      } else if (d.source === 'audio_contract') {
        alice().logs.report({ source: 'ws', code: 'audio_contract', message: d.message });
        setError(d.message);
      } else if (d.source === 'start' || d.source === 'mic') {
        const denied = /denied|permission|NotAllowed/i.test(d.message);
        reportError('pet', denied ? 'mic_denied' : `engine_${d.source}`, new Error(d.message));
        setError(denied ? t.pet.micDenied : `${t.pet.startFailed}：${d.message}`);
      }
    });
    await e.start();
    void timeline.current.micSettings(e);
    recompute();
  }, [declare, flushQueuedAgentEvents, recompute, say, setError, showMood]);

  // ------------------------------------------------------------ boot
  useEffect(() => {
    let alive = true;
    void alice()
      .config.get()
      .then((c) => {
        if (!alive) return;
        cfgRef.current = c;
        setCfg(c);
        setMuted(c.general.muted);
        if (DEMO) return;
        void startEngine().catch((err: unknown) => {
          reportError('engine', 'start_failed', err);
          setError(`${t.pet.startFailed}：${err instanceof Error ? err.message : String(err)}`);
        });
      });
    const offCfg = alice().config.onChange((c) => {
      const prev = cfgRef.current;
      cfgRef.current = c;
      setCfg(c);
      const e = engine.current;
      if (!e || !prev) return;
      if (c.audio.prebufferMs !== prev.audio.prebufferMs || c.audio.rebufferMs !== prev.audio.rebufferMs) {
        e.updateSettings({ prebufferMs: c.audio.prebufferMs, rebufferMs: c.audio.rebufferMs });
      }
      const cv = c.conversation;
      const pv = prev.conversation;
      if (cv.brain !== pv.brain || cv.personaId !== pv.personaId || cv.replyLanguage !== pv.replyLanguage || cv.inputLanguage !== pv.inputLanguage) {
        e.updateSettings({ brain: cv.brain, personaId: cv.personaId, replyLanguage: cv.replyLanguage, inputLanguage: cv.inputLanguage });
        timeline.current.rec('user.settings', { brain: cv.brain, persona_id: cv.personaId, reply_language: cv.replyLanguage, input_language: cv.inputLanguage });
      }
      if (cv.ttsEmotion !== pv.ttsEmotion) {
        e.updateSettings({ ttsEmotion: cv.ttsEmotion });
        if (!cv.ttsEmotion) showMood(null);
      }
      if (cv.translate !== pv.translate) timeline.current.rec('user.settings', { translate: cv.translate });
      if (cv.translate !== pv.translate) e.setTranslate(cv.translate);
      if (!cv.translate && pv.translate) {
        const clearTranslation = (b: Bubble | null) => b ? { ...b, sub: undefined } : null;
        setBubble(clearTranslation);
        setPinned(clearTranslation);
      }
      if (c.general.muted !== e.micMuted) {
        e.setMicMuted(c.general.muted);
        setMuted(c.general.muted);
        timeline.current.rec('user.mute', { muted: c.general.muted, source: 'settings' });
      }
      if (JSON.stringify(c.tools.policies) !== JSON.stringify(prev.tools.policies)) declareTools();
      if (JSON.stringify(c.agents) !== JSON.stringify(prev.agents)) declareAgents();
      recompute();
    });
    const offCmd = alice().pet.onCommand((cmd: PetCommand) => {
      const e = engine.current;
      if (cmd.type === 'interrupt') stopPressed('command');
      else if (cmd.type === 'mute') {
        e?.setMicMuted(cmd.muted);
        setMuted(cmd.muted);
        timeline.current.rec('user.mute', { muted: cmd.muted, source: 'command' });
      } else if (cmd.type === 'toggle-mute') void alice().config.update({ general: { muted: !(e?.micMuted ?? false) } });
      else if (cmd.type === 'reconnect') e?.reconnectNow();
      recompute();
    });
    const offRem = alice().pet.onReminder((r) => say({ label: r.missed ? tr("错过的提醒") : tr("提醒"), text: r.text, kind: 'reminder' }));
    const offAgentEv = alice().agents.onEvent((ev) => {
      if (!cfgRef.current?.agents.enabled || !detectClientAgents(engine.current?.createdEvent)) return;
      const cue = agentCue(ev, tr);
      if (cue) say(cue);
      if (agentSyncingRef.current) {
        agentLiveQueueRef.current.push(ev);
        if (agentLiveQueueRef.current.length > 256) {
          agentLiveQueueRef.current.splice(0, agentLiveQueueRef.current.length - 256);
        }
        return;
      }
      const cur = engine.current;
      if (cur && cur.instanceId && cur.state.ws === 'open') {
        if (cur.sendJson(buildClientAgentEvent(cur.instanceId, ev) as unknown as Record<string, unknown>)) {
          lastAgentSeqSent.current = Math.max(lastAgentSeqSent.current, ev.seq);
        }
      }
    });
    return () => {
      alive = false;
      offCfg();
      offCmd();
      offRem();
      offAgentEv();
      if (moodTimer.current) clearTimeout(moodTimer.current);
      cancelAgentSync(false);
      if (retryTimer.current) clearTimeout(retryTimer.current);
      void engine.current?.stop();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ------------------------------------------------------------ meters / countdown (only while something moves)
  useEffect(() => {
    if (DEMO) {
      let raf = 0;
      const t0 = performance.now();
      const loop = () => {
        const k = (performance.now() - t0) / 1000;
        setMicLevel(0.35 + 0.3 * Math.sin(k * 3.1) * Math.sin(k * 1.3));
        setOutLevel(0.45 + 0.4 * Math.abs(Math.sin(k * 7.3)) * Math.abs(Math.cos(k * 2.1)));
        raf = requestAnimationFrame(loop);
      };
      if (params.get('still') !== '1') raf = requestAnimationFrame(loop);
      else {
        setMicLevel(0.5);
        setOutLevel(0.7);
      }
      return () => cancelAnimationFrame(raf);
    }
    if (status !== 'speaking' && status !== 'offline') {
      setOutLevel(0);
      return;
    }
    let raf = 0;
    const buf = new Float32Array(512);
    const loop = () => {
      const a = analyser.current;
      if (status === 'speaking' && a) {
        a.getFloatTimeDomainData(buf);
        let s = 0;
        for (const v of buf) s += v * v;
        setOutLevel(Math.min(1, Math.sqrt(s / buf.length) * 6));
      }
      if (status === 'offline') {
        const at = engine.current?.nextRetryAt ?? 0;
        setCountdown(at ? Math.max(0, Math.ceil((at - Date.now()) / 1000)) : null);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [status]);

  // demo bubble for screenshots
  useEffect(() => {
    if (!DEMO) return;
    const texts: Partial<Record<PetStatus, Bubble>> = {
      speaking: { text: tr("今日は少し肌寒いですね。温かいお茶でもいかがですか？"), sub: tr("今天有点凉呢。要不要来杯热茶？"), kind: 'reply', at: 0 },
      thinking: { text: tr("えっと、ちょっと調べてみますね。"), sub: tr("嗯，我查一下。"), kind: 'reply', at: 0 },
      tool: { text: tr("メモ帳を開きますね。"), sub: tr("我来打开记事本。"), kind: 'reply', at: 0 },
      error: { text: t.server.err.wsUnauthorized, kind: 'error', at: 0 },
      offline: { text: t.status.reconnecting, kind: 'info', at: 0 },
    };
    setBubble(texts[DEMO] ?? null);
  }, []);

  // bubble fades 12 s after its last update (errors stay)
  useEffect(() => {
    if (pinned || !bubble || reading === bubbleKey(bubble) || bubble.kind === 'error' || DEMO) return;
    const id = setTimeout(() => setBubble((b) => (b && Date.now() - b.at >= 11_500 ? null : b)), 12_000);
    return () => clearTimeout(id);
  }, [bubble, pinned, reading]);

  // ------------------------------------------------------------ window interaction
  const grip = useRef<{ x: number; y: number; width: number } | null>(null);
  const [resizing, setResizing] = useState(false);
  const requestedWidth = useRef<number | null>(null);
  useEffect(() => {
    if (cfg?.pet.width === requestedWidth.current) requestedWidth.current = null;
  }, [cfg?.pet.width]);
  const scaleTo = (width: number) => {
    const pet = petSize(width * 100 / PET_DEFAULT.width);
    if (pet.width === (requestedWidth.current ?? cfgRef.current?.pet.width)) return;
    requestedWidth.current = pet.width;
    void alice().config.update({ pet }).finally(() => {
      if (requestedWidth.current === pet.width) requestedWidth.current = null;
    });
  };
  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    timeline.current.rec('user.click_character', {});
    void alice().pet.dragStart();
    const up = () => {
      void alice().pet.dragEnd();
      window.removeEventListener('pointerup', up);
      window.removeEventListener('blur', up);
    };
    window.addEventListener('pointerup', up);
    window.addEventListener('blur', up);
  };

  const toggleMute = () => {
    timeline.current.rec('user.mute_button', { muted: !muted });
    void alice().config.update({ general: { muted: !muted } });
  };

  const shown = pinned || bubble;
  useEffect(() => {
    if (!shown && cfg?.pet.clickThrough) void alice().pet.setHoverCapture(false);
  }, [shown, cfg?.pet.clickThrough]);
  const closeBubble = () => {
    if (shown?.kind === 'suggestion' && shown.suggestionId) engine.current?.sendProactiveDismiss(shown.suggestionId);
    setPinned(null);
    setBubble((b) => b === shown || (shown?.responseId && b?.responseId === shown.responseId) ? null : b);
  };
  const toolName = tool ? (t.toolNames[tool] ?? tool) : null;

  return (
    <div
      className="relative h-full w-full overflow-hidden select-none"
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(params.get('hover') === '1')}
      data-testid="pet"
      data-status={status}
    >
      <div className="absolute inset-0 cursor-grab active:cursor-grabbing" onPointerDown={onPointerDown}
        onWheel={e => {
          if (e.ctrlKey && e.deltaY && cfg) scaleTo((requestedWidth.current ?? cfgRef.current?.pet.width ?? cfg.pet.width) - Math.sign(e.deltaY) * 16);
        }}>
        <Character
          className="absolute inset-0"
          focus="bust"
          mood={mood}
          onReady={(c) => {
            character.current = c;
            const e = engine.current;
            if (c && e?.audioContext && e.playbackNode) c.attachAudio(e.audioContext, e.playbackNode);
          }}
        />
      </div>

      {/* hover toolbar */}
      {(hover || resizing) && <button className="absolute top-2 left-2 grid size-8 touch-none place-items-center rounded-full border bg-card/90 text-foreground shadow-soft"
        style={{ cursor: 'nwse-resize' }} type="button" title={t.settings.pet.size} aria-label={t.settings.pet.size}
        data-testid="pet-grip" onDoubleClick={() => scaleTo(PET_DEFAULT.width)}
        onKeyDown={e => {
          if (cfg && ['ArrowUp','ArrowRight','ArrowDown','ArrowLeft'].includes(e.key)) {
            scaleTo((requestedWidth.current ?? cfgRef.current?.pet.width ?? cfg.pet.width) + (['ArrowUp','ArrowRight'].includes(e.key) ? 16 : -16));
          }
        }}
        onPointerDown={e => {
          if (!cfg || e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          grip.current = { x: e.screenX, y: e.screenY, width: cfg.pet.width };
          setResizing(true);
        }}
        onPointerMove={e => {
          const start = grip.current;
          if (!start || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
          const dx = start.x - e.screenX;
          const dy = (start.y - e.screenY) * PET_DEFAULT.width / PET_DEFAULT.height;
          scaleTo(start.width + (Math.abs(dx) > Math.abs(dy) ? dx : dy));
        }}
        onLostPointerCapture={() => { grip.current = null; setResizing(false); }}>
        <MoveDiagonal2 size={16} />
      </button>}
      <AnimatePresence>
        {hover ? (
          <motion.div
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.15, ease: 'easeOut' }}
            className="absolute top-2 right-2 flex items-center gap-0.5 rounded-full border bg-card/90 p-1 shadow-soft backdrop-blur"
            onMouseEnter={() => cfg?.pet.clickThrough && void alice().pet.setHoverCapture(true)}
            onMouseLeave={() => cfg?.pet.clickThrough && void alice().pet.setHoverCapture(false)}
            data-testid="pet-toolbar"
          >
            {[
              { icon: muted ? MicOff : Mic, label: muted ? t.pet.toolbar.unmute : t.pet.toolbar.mute, onClick: toggleMute, active: muted },
              { icon: Square, label: t.pet.toolbar.interrupt, onClick: () => stopPressed('toolbar') },
              { icon: Settings2, label: t.pet.toolbar.settings, onClick: () => void alice().pet.openSettings() },
              { icon: EyeOff, label: t.pet.toolbar.hide, onClick: () => void alice().pet.hide() },
            ].map(({ icon: Icon, label, onClick, active }) => (
              <button
                key={label}
                type="button"
                title={label}
                aria-label={label}
                onClick={onClick}
                className={cn('flex size-7 items-center justify-center rounded-full text-muted-foreground transition-colors duration-150 hover:bg-muted hover:text-foreground', active && 'bg-muted text-foreground')}
              >
                <Icon className="size-3.5" />
              </button>
            ))}
          </motion.div>
        ) : null}
      </AnimatePresence>

      <div className="pointer-events-none absolute inset-x-3 bottom-2 flex flex-col gap-1">
        <AnimatePresence>
          {shown && (
            <motion.div key={bubbleKey(shown)} initial={{ opacity: 0, y: 7 }}
              animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.16 }}
              onMouseEnter={() => cfg?.pet.clickThrough && void alice().pet.setHoverCapture(true)}
              onMouseLeave={() => cfg?.pet.clickThrough && void alice().pet.setHoverCapture(false)}>
              <AssistantBubble cue={shown} mood={shown.responseId === currentReply.current ? mood : null}
                onReading={active => setReading(active ? bubbleKey(shown) : null)}
                pinned={!!pinned} onPin={() => setPinned(pinned ? null : shown)} onClose={closeBubble} />
            </motion.div>
          )}
        </AnimatePresence>
        <div className="flex w-fit max-w-full items-center gap-2 rounded-full border bg-card/95 py-1 pr-3 pl-1 shadow-soft">
          <StatusRing size={34} status={status} micLevel={micLevel} outLevel={outLevel} countdown={countdown} />
          <div className="truncate text-xs font-medium" data-testid={toolName ? 'tool-chip' : 'state-label'}>
            {toolName ? t.pet.usingTool(toolName) : t.status[status]}
          </div>
        </div>
      </div>
    </div>
  );
}
