// The pet's client timeline for the developer log (logging.uploadToServer): every event gets the local epoch ms and
// the server session id current at that moment, and goes to the main process (window.alice.logs.devlog), which writes
// it to session-YYYYMMDD.jsonl and uploads it (src/main/devlog.ts). Nothing is recorded while the switch is off.
//
//   server.event        arrival of a key server event (shared/devlog-events.ts: ids, text, decision, t_server)
//   audio.first_frame   the first audio frame of a response accepted here
//   playback.start      the playback worklet started rendering a response (her voice is audible from now)
//   playback.end        rendering finished (reason ended) or was cut (reason cancel), with the samples rendered
//   latency             the engine's own per-response figures (speech stopped -> rendered, etc.), once per response
//                       (when its playback ends; the engine re-computes the row on every timing update)
//   mic.settings        the constraints asked for and the settings the browser actually applied, devices
//   ws.state / ws.close / ws.reconnect_scheduled / session.created
//   user.stop / user.click_character / user.mute / user.settings
//   client.error        an error the engine reported (server error events, mic, start)
import type { DevlogEventInput } from '@shared/api';
import { pickServerEvent, pickTrackSettings } from '@shared/devlog-events';
import type { DesktopEngine } from './desktop-engine';

export class DevTimeline {
  private engine: DesktopEngine | null = null;
  private lastSession: string | null = null;

  constructor(
    private readonly send: (ev: DevlogEventInput) => void,
    private readonly enabled: () => boolean,
  ) {}

  get on(): boolean {
    return this.enabled();
  }

  private sid(): string | null {
    const s = this.engine?.sessionId ?? null;
    if (s) this.lastSession = s;
    return s ?? this.lastSession;
  }

  rec(kind: string, data: Record<string, unknown> = {}): void {
    if (!this.enabled()) return;
    try {
      this.send({ ts: Date.now(), kind, session_id: this.sid(), ...data });
    } catch {
      /* logging must never break the pet */
    }
  }

  /** server event hook (createDesktopEngine's onServerEvent) */
  server(ev: Record<string, unknown>): void {
    if (!this.enabled()) return;
    const p = pickServerEvent(ev);
    if (p) this.rec('server.event', p);
  }

  /** Listen to the engine's own events (playback, socket, errors). */
  attach(e: DesktopEngine): void {
    this.engine = e;
    const on = (name: string, fn: (d: Record<string, unknown>) => void) =>
      e.addEventListener(name, (ev) => {
        if (this.enabled()) fn(((ev as CustomEvent).detail ?? {}) as Record<string, unknown>);
      });
    on('response.audio', (d) => this.rec('audio.first_frame', { response_id: d.responseId }));
    on('playback.start', (d) => this.rec('playback.start', { response_id: d.responseId }));
    const rows = new Map<string, Record<string, unknown>>();
    on('latency', (d) => {
      if (typeof d.responseId !== 'string') return;
      rows.set(d.responseId, d);
      if (rows.size > 64) rows.delete(rows.keys().next().value as string);
    });
    on('playback.end', (d) => {
      this.rec('playback.end', { response_id: d.responseId, reason: d.reason, rendered: d.rendered });
      const row = typeof d.responseId === 'string' ? rows.get(d.responseId) : undefined;
      if (row) {
        rows.delete(d.responseId as string);
        this.rec('latency', {
          response_id: row.responseId,
          turn_id: row.turnId,
          status: row.status,
          speech_stopped_to_render_ms: num(row.speechStoppedToRenderMs),
          created_to_first_frame_ms: num(row.createdToFirstFrameMs),
          first_frame_to_render_ms: num(row.firstFrameToRenderMs),
          cancel_to_final_ack_ms: num(row.cancelToFinalAckMs),
          since_onset_ms: num(row.sinceOnsetMs),
        });
      }
    });
    on('ws', (d) => this.rec('ws.state', { state: d.state, detail: d.detail }));
    on('error', (d) => this.rec('client.error', { source: d.source, code: d.code ?? null, message: d.message, response_id: d.responseId ?? null }));
  }

  async micSettings(e: DesktopEngine): Promise<void> {
    if (!this.enabled()) return;
    const m = await e.micInfo().catch(() => null);
    if (!m) return;
    this.rec('mic.settings', { ...m, applied: pickTrackSettings(m.applied) });
  }
}

function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? Math.round(v) : null;
}
