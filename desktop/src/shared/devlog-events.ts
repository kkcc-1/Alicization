// What the developer log (logging.uploadToServer) keeps of the server events the pet receives: their arrival time on
// this machine plus the fields that identify them (response / turn ids) and say what happened (text, decision,
// reason). Pure: shared by the pet window and the unit tests. The server keeps its own full log; this is the client's
// view of the same moments, so scripts/session_timeline.py can line the two up.

/** server event type -> fields copied into the `server.event` record (absent fields are skipped) */
export const SERVER_EVENT_FIELDS: Record<string, readonly string[]> = {
  'input_audio_buffer.speech_started': ['at_sample', 'input_state', 'play_state'],
  'input_audio_buffer.speech_stopped': ['at_sample'],
  'turn.end': ['turn_id', 'at_sample', 'audio_s', 'reason'],
  'conversation.item.transcript': ['turn_id', 'text', 'status', 'source'],
  'response.created': ['response_id', 'turn_id', 'injected', 'notification_kind', 'brain', 'reply_language'],
  'response.first_token': ['response_id', 'ms_since_turn_end'],
  'response.first_audio': ['response_id', 'ms_since_turn_end'],
  'response.text_done': ['response_id', 'text', 'n_clauses'],
  'response.done': ['response_id', 'status', 'n_clauses'],
  'response.withdrawn': ['response_id', 'reason'],
  'response.translation': ['response_id', 'status', 'text', 'ms'],
  'overlap.decision': ['decision', 'text', 'p_interrupt', 'onset_sample', 'sustained', 'audio_file', 'audio_s'],
  'turn.backchannel': ['text', 'audio_s', 'audio_file', 'absorbed'],
  'turn.echo': ['turn_id', 'text', 'audio_file'],
  'turn.hold': ['turn_id', 'ms'],
  'playback.cancel': ['response_id', 'cancel_id', 'reason', 'since_onset_ms', 'onset_sample'],
  'response.cancelled_before_audio': ['response_id', 'reason'],
  'interrupt.settled': ['response_id', 'reason', 'rendered_samples', 'playback_unknown'],
  'playback.settled': ['response_id', 'status', 'rendered_samples'],
  'harness.tool_calls': ['response_id', 'calls'],
  'harness.tool_result': ['response_id', 'name', 'status', 'task_id'],
  'session.updated': ['aec', 'ns', 'agc', 'reply_language', 'input_language', 'brain', 'persona_id'],
  error: ['code', 'message', 'response_id'],
};

const MAX_TEXT = 2000;

function clip(v: unknown): unknown {
  if (typeof v === 'string') return v.length > MAX_TEXT ? `${v.slice(0, MAX_TEXT)}…` : v;
  if (Array.isArray(v)) return v.slice(0, 20).map(clip);
  if (v && typeof v === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v as Record<string, unknown>).slice(0, 20)) out[k] = clip(x);
    return out;
  }
  return v;
}

/** The `server.event` record of one server event, or null when it is not one we keep. */
export function pickServerEvent(ev: unknown): Record<string, unknown> | null {
  if (!ev || typeof ev !== 'object') return null;
  const e = ev as Record<string, unknown>;
  const type = typeof e.type === 'string' ? e.type : null;
  if (!type) return null;
  const fields = SERVER_EVENT_FIELDS[type];
  if (!fields) return null;
  const extra = e.extra && typeof e.extra === 'object' ? (e.extra as Record<string, unknown>) : {};
  const out: Record<string, unknown> = { type };
  for (const f of fields) {
    const v = f in e ? e[f] : extra[f];
    if (v !== undefined && v !== null) out[f] = clip(v);
  }
  // the server's monotonic clock of the event (lines the record up with the server's session log)
  const ts = e.t_server ?? extra.t_server;
  if (typeof ts === 'number') out.t_server = ts;
  return out;
}

/** The mic settings worth recording out of a MediaTrackSettings object. */
export function pickTrackSettings(ts: Record<string, unknown> | null | undefined): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const k of ['echoCancellation', 'noiseSuppression', 'autoGainControl', 'sampleRate', 'sampleSize', 'channelCount', 'latency']) {
    if (ts && ts[k] !== undefined) out[k] = ts[k];
  }
  return out;
}
