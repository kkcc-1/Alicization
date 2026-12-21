// The desktop's wrapper around the shared web engine (web/js/engine.js, unmodified): a subclass that
//   * takes `client_tool.call` / `client_tool.cancel` events out of the stream before the engine counts them as unknown (the engine has no
//     hook for events it does not know; overriding onServerEvent is the outside layer the task asks for),
//   * reconnects with the desktop back-off 1 s -> 2 s -> 5 s -> 10 s -> 20 s -> 30 s (cap) and exposes the next retry
//     time for the countdown on the status ring,
//   * hands every server event to `onServerEvent` as it arrives (the developer log records the arrival times) and
//     exposes the mic / output settings that actually took effect (`micInfo`).
import { audioHandshakeError } from '@shared/audio';
import { loadEngineModule, type DuplexEngineLike } from '@/types/web-modules';

export const RECONNECT_DELAYS_MS = [1000, 2000, 5000, 10000, 20000, 30000];

export interface DesktopEngine extends DuplexEngineLike {
  /** epoch ms of the next reconnect attempt (0 = none scheduled) */
  readonly nextRetryAt: number;
  readonly reconnectAttempt: number;
  /** the last session.created event (feature detection) */
  readonly createdEvent: Record<string, unknown> | null;
  /** reconnect now (cancels a pending back-off) */
  reconnectNow(): void;
  /** what the mic and the output actually run with (null before start / after stop) */
  micInfo(): Promise<MicInfo | null>;
}

export interface MicInfo {
  requested: { aec: boolean; ns: boolean; agc: boolean } | null;
  /** MediaTrackSettings of the capture track (echoCancellation / noiseSuppression / autoGainControl / sampleRate ...) */
  applied: Record<string, unknown>;
  device: string | null;
  muted: boolean;
  context_rate: number | null;
  base_latency: number | null;
  output_latency: number | null;
  sink_id: string | null;
  output_device: string | null;
}

export interface DesktopEngineHooks {
  /** every event from the server, on arrival (before the engine handles it) */
  onServerEvent?: (ev: Record<string, unknown>) => void;
  onToolCall: (ev: Record<string, unknown>) => void;
  onToolCancel: (ev: Record<string, unknown>) => void;
  onAgentCommand?: (ev: Record<string, unknown>) => void;
  onAgentHelloAck?: (ev: Record<string, unknown>) => void;
  onReconnectScheduled?: (delayMs: number, attempt: number) => void;
}

interface EngineInternals {
  s: {
    running: boolean;
    reconnectTimer: ReturnType<typeof setTimeout> | null;
    ws: WebSocket | null;
    requested: { aec: boolean; ns: boolean; agc: boolean } | null;
    trackSettings: Record<string, unknown> | null;
    stream: MediaStream | null;
    ctx: AudioContext | null;
  };
  setWsState(st: string, detail?: string): void;
  connect(): void;
  onServerEvent(ev: unknown): void;
  logEntry(dir: string, type: string, detail?: unknown): void;
}

export async function createDesktopEngine(options: Record<string, unknown>, hooks: DesktopEngineHooks): Promise<DesktopEngine> {
  const { DuplexEngine } = await loadEngineModule();
  const Base = DuplexEngine as unknown as new (o: Record<string, unknown>) => DuplexEngineLike & EngineInternals;

  class Desktop extends Base {
    nextRetryAt = 0;
    reconnectAttempt = 0;
    createdEvent: Record<string, unknown> | null = null;

    override onServerEvent(ev: unknown): void {
      const e = ev as Record<string, unknown> | null;
      if (e && typeof e === 'object' && typeof e.type === 'string' && hooks.onServerEvent) {
        try {
          hooks.onServerEvent(e);
        } catch {
          /* a log hook must never break the conversation */
        }
      }
      if (
        e &&
        typeof e === 'object' &&
        (e.type === 'client_tool.call' ||
          e.type === 'client_tool.cancel' ||
          e.type === 'client_agent.command' ||
          e.type === 'client_agent.hello_ack')
      ) {
        if (typeof e.instance_id === 'string' && e.instance_id !== this.instanceId) {
          this.logEntry('err', `${String(e.type)} (dropped: instance ${String(e.instance_id)} != ${String(this.instanceId)})`, '');
          return;
        }
        if (e.type === 'client_tool.call') {
          this.logEntry('in', 'client_tool.call', `${String(e.name)} ${String(e.call_id)}`);
          hooks.onToolCall(e);
        } else if (e.type === 'client_tool.cancel') {
          this.logEntry('in', 'client_tool.cancel', `${String(e.call_id)} ${String(e.reason)}`);
          hooks.onToolCancel(e);
        } else if (e.type === 'client_agent.command') {
          this.logEntry('in', 'client_agent.command', `${String(e.op)} ${String(e.backend)} ${String(e.command_id)}`);
          hooks.onAgentCommand?.(e);
        } else {
          this.logEntry('in', 'client_agent.hello_ack', `acked_seq=${String(e.acked_seq)}`);
          hooks.onAgentHelloAck?.(e);
        }
        return;
      }
      if (e && typeof e === 'object' && e.type === 'session.created') {
        const message = audioHandshakeError(e);
        if (message) {
          this.createdEvent = null;
          this.logEntry('err', 'audio.contract', message);
          this.dispatchEvent(new CustomEvent('error', { detail: { source: 'audio_contract', message } }));
          void this.stop();
          return;
        }
        this.createdEvent = e;
        this.reconnectAttempt = 0;
        this.nextRetryAt = 0;
      }
      super.onServerEvent(ev);
    }

    scheduleReconnect(): void {
      const S = this.s;
      if (!S.running || S.reconnectTimer) return;
      const delay = RECONNECT_DELAYS_MS[Math.min(this.reconnectAttempt, RECONNECT_DELAYS_MS.length - 1)];
      this.reconnectAttempt++;
      this.nextRetryAt = Date.now() + delay;
      this.setWsState('closed', `retry in ${delay / 1000}s`);
      hooks.onReconnectScheduled?.(delay, this.reconnectAttempt);
      S.reconnectTimer = setTimeout(() => {
        S.reconnectTimer = null;
        this.nextRetryAt = 0;
        this.connect();
      }, delay);
    }

    async micInfo(): Promise<MicInfo | null> {
      const S = this.s;
      if (!S.running || !S.ctx) return null;
      const track = S.stream?.getAudioTracks()[0] ?? null;
      const ctx = S.ctx as AudioContext & { sinkId?: string | { type: string } };
      const sink = typeof ctx.sinkId === 'string' ? ctx.sinkId : ctx.sinkId ? 'none' : null;
      let output: string | null;
      try {
        const devs = await navigator.mediaDevices.enumerateDevices();
        const want = sink && sink !== 'none' ? sink : 'default';
        output = devs.find((d) => d.kind === 'audiooutput' && d.deviceId === want)?.label || devs.find((d) => d.kind === 'audiooutput')?.label || null;
      } catch {
        output = null;
      }
      return {
        requested: S.requested,
        applied: { ...(S.trackSettings ?? {}) },
        device: track?.label || null,
        muted: !!this.micMuted,
        context_rate: S.ctx.sampleRate ?? null,
        base_latency: typeof S.ctx.baseLatency === 'number' ? S.ctx.baseLatency : null,
        output_latency: typeof S.ctx.outputLatency === 'number' ? S.ctx.outputLatency : null,
        sink_id: sink,
        output_device: output,
      };
    }

    reconnectNow(): void {
      const S = this.s;
      if (!S.running) return;
      if (S.reconnectTimer) {
        clearTimeout(S.reconnectTimer);
        S.reconnectTimer = null;
      }
      this.nextRetryAt = 0;
      if (!S.ws) this.connect();
    }
  }

  return new Desktop(options) as unknown as DesktopEngine;
}
