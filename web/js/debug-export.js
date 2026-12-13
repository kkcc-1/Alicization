// debug-export.js - the 「复制调试信息」 button of the conversation panel: a structured copy of this page's sessions
// (settings, memory, every user turn and reply in the original text, turn-taking and tool events) for an AI to debug.
// No DOM access: main.js feeds the recorder and supplies the page state; buildExport / renderDebugText are pure, so
// browser checks drives them under node.
//
//   const rec = createRecorder();                  // one per page load (a reload starts empty)
//   rec.startSession({...}); rec.server(ev); rec.client(msg, sent); rec.engine(kind, detail); rec.endSession();
//   const out = renderDebugText(buildExport(rec, {exportedAt, client, server, settings, memory}));
//
// Never recorded: response.translation (the page's Chinese translation), audio, the access password / cookies.

export const SCHEMA = 'alicization-debug/1';
export const TITLE = '# Alicization 会话调试信息';
export const INTRO = '网页端导出的会话记录，给 AI 排查问题用。时间是带时区的 ISO 8601；text 都是原文，不含界面上的中文译文。';
export const MAX_BYTES = 300 * 1024;
export const TOOL_TEXT_MAX = 2000;          // any string inside a tool / turn-taking event
export const MEMORY_ITEMS_MAX = 100;        // per category
export const MEMORY_TEXT_MAX = 500;         // per item text
const DOWNLINK_RATE = 44100;

// Short explanations for whoever reads the export (kept in the JSON so they travel with it).
const FIELD_NOTES = {
  't_s': '距这一场「开始对话」的秒数',
  'user.text': '服务器最终的听写原文（status=unclear 时为空：没听清）；revisions 是之前显示过的版本',
  'user.earfix': '找回层（专有名词纠正）的结果，history_text 是交给模型的改写文字；服务器没带就没有这一项',
  'assistant.text': '整条回复的原文（不是译文）；spoken_text 是按播放进度算出的已播出部分',
  'assistant.outcome': 'done 播完 / interrupted 被打断 / cancelled_before_audio 没出声就取消 / withdrawn 刚开口被撤回 / '
    + 'dropped_unheard 页面丢掉的没出声回复 / failed 出错 / generating、waiting_playback、speaking 导出时还没播完',
  'assistant.latency_ms': 'speech_end_to_audio = 页面上「X 秒后回复」（说完到开始播放，浏览器时钟）；first_token_server / '
    + 'first_audio_server 是服务器报的毫秒数',
  'harness.tasks': '只记录有变化的任务行；harness.tool_calls / tool_result 只有服务器发给网页的字段（没有参数和结果正文）',
};

// ------------------------------------------------------------------ small helpers
const round3 = (x) => Math.round(x * 1000) / 1000;
const intOrNull = (x) => (typeof x === 'number' && Number.isFinite(x) ? Math.round(x) : null);
const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);

/** ISO 8601 in the local time zone with its offset: 2026-11-17T10:03:04.512+09:00. */
export function isoLocal(ms) {
  if (typeof ms !== 'number' || !Number.isFinite(ms)) return null;
  const d = new Date(ms);
  const p = (n, w = 2) => String(Math.abs(n)).padStart(w, '0');
  const off = -d.getTimezoneOffset();
  const sign = off >= 0 ? '+' : '-';
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
    + `.${p(d.getMilliseconds(), 3)}${sign}${p(Math.trunc(Math.abs(off) / 60))}:${p(Math.abs(off) % 60)}`;
}

/** A string cut to `max` characters, with a note of the original length. */
export function clip(s, max) {
  if (typeof s !== 'string' || s.length <= max) return s;
  return `${s.slice(0, max)}…[已截断，原长 ${s.length} 字]`;
}

// Deep copy of a JSON-able value with every string clipped; `drop` keys are left out at the top level.
function copyClipped(v, max, drop) {
  if (typeof v === 'string') return clip(v, max);
  if (Array.isArray(v)) return v.map((x) => copyClipped(x, max));
  if (isObj(v)) {
    const out = {};
    for (const [k, x] of Object.entries(v)) {
      if (drop && drop.has(k)) continue;
      if (x === undefined || typeof x === 'function') continue;
      out[k] = copyClipped(x, max);
    }
    return out;
  }
  return v;
}

// Fields every server event carries that say nothing about this event (state lights, routing).
const EVENT_NOISE = new Set(['type', 'instance_id', 'session_id', 'input_state', 'gen_state', 'play_state', 'state', 't_server']);

function pick(obj, keys) {
  const out = {};
  for (const k of keys) if (obj && obj[k] !== undefined) out[k] = obj[k];
  return out;
}

/** meta.version of a persona card's YAML (GET /api/personas/{id}.yaml), or null. */
export function personaVersionFromYaml(yaml) {
  if (typeof yaml !== 'string') return null;
  const m = yaml.match(/^meta:[ \t]*\r?\n((?:[ \t]+.*(?:\r?\n|$)|[ \t]*\r?\n)*)/m);
  if (!m) return null;
  const v = m[1].match(/^[ \t]+version:[ \t]*["']?([^"'#\r\n]+?)["']?[ \t]*(?:#.*)?$/m);
  return v ? v[1].trim() : null;
}

// ------------------------------------------------------------------ recorder
// What the page saw, normalised as it arrives (no raw event log is kept: one record per user turn and per reply,
// plus a timeline of the small events). Every entry has `at_ms` (Date.now()).
export function createRecorder({ now = () => Date.now() } = {}) {
  const sessions = [];
  let cur = null;

  function push(ev) {
    if (!cur) return null;
    ev.at_ms = ev.at_ms ?? now();
    cur.events.push(ev);
    return ev;
  }
  function turn(id) {
    if (!cur || !id) return null;
    let t = cur.turns.get(id);
    if (!t) {
      t = push({ type: 'user', turn_id: String(id), text: '', status: 'pending', versions: [] });
      cur.turns.set(id, t);
    }
    return t;
  }
  function reply(id) {
    if (!cur || !id) return null;
    let r = cur.replies.get(id);
    if (!r) {
      r = push({ type: 'assistant', response_id: String(id), clauses: [] });
      cur.replies.set(id, r);
    }
    return r;
  }
  function clause(r, i) {
    const ci = Number.isInteger(i) && i >= 0 ? i : 0;
    let c = r.clauses.find((x) => x.index === ci);
    if (!c) { c = { index: ci }; r.clauses.push(c); r.clauses.sort((a, b) => a.index - b.index); }
    return c;
  }
  // panel snapshots -> only the rows that changed since the previous snapshot
  function diffRows(map, rows, idKey, keys) {
    const changed = [];
    for (const row of Array.isArray(rows) ? rows : []) {
      if (!isObj(row) || row[idKey] == null) continue;
      const slim = copyClipped(pick(row, keys), TOOL_TEXT_MAX);
      const sig = JSON.stringify(slim);
      if (map.get(row[idKey]) !== sig) { map.set(row[idKey], sig); changed.push(slim); }
    }
    return changed;
  }
  function generic(ev) {
    const out = copyClipped(ev, TOOL_TEXT_MAX, EVENT_NOISE);
    return push({ type: ev.type, ...out });
  }

  const rec = {
    get sessions() { return sessions; },
    get current() { return cur; },

    /** 「开始对话」: a new element of `sessions`. */
    startSession(info = {}) {
      if (cur && cur.ended_ms == null) cur.ended_ms = now();
      cur = { started_ms: now(), ended_ms: null, session_id: null, instance_id: null, protocol: null, features: null,
              created: null, reconnects: [], applied: null, audio_device: null, last_response: null,
              settings_at_start: info.settings ?? null,
              events: [], turns: new Map(), replies: new Map(), tasks: new Map(), notes: new Map(), perms: null, lastWs: null };
      sessions.push(cur);
      return cur;
    },
    /** 「结束对话」: the element stays (the panel keeps the conversation until the page is reloaded). */
    endSession() {
      if (cur && cur.ended_ms == null) cur.ended_ms = now();
    },

    /** Facts about the audio device of this session (engine.stats after the session opened). */
    setAudioDevice(d) { if (cur && isObj(d)) cur.audio_device = copyClipped(d, 200); },

    /** A server event the engine accepted (same instance), before the engine handles it. */
    server(ev) {
      if (!cur || !isObj(ev) || typeof ev.type !== 'string') return;
      switch (ev.type) {
        case 'session.created': {
          const info = { session_id: ev.session_id ?? null, instance_id: ev.instance_id ?? null, protocol: ev.protocol ?? null };
          if (!cur.session_id) {
            Object.assign(cur, info);
            cur.features = Array.isArray(ev.features) ? ev.features.slice() : null;
            cur.created = {
              brains: isObj(ev.brains) ? pick(ev.brains, ['default', 'current']) : null,
              personas: isObj(ev.personas) ? pick(ev.personas, ['default', 'current']) : null,
              translate: isObj(ev.translate) ? pick(ev.translate, ['available', 'target', 'enabled']) : null,
            };
          } else {
            cur.reconnects.push({ at_ms: now(), ...info });
          }
          push({ type: 'session.created', ...info, ...(Array.isArray(ev.features) ? { features: ev.features.slice() } : {}) });
          break;
        }
        case 'session.updated': {
          const keys = ['brain', 'persona', 'reply_language', 'input_language', 'translate', 'user', 'aec', 'ns', 'agc'];
          const got = copyClipped(pick(ev, keys), 400);
          cur.applied = { ...(cur.applied || {}), ...got };
          push({ type: 'session.updated', ...got });
          break;
        }
        case 'input_audio_buffer.speech_started':
        case 'input_audio_buffer.speech_stopped':
          push({ type: ev.type.replace('input_audio_buffer.', ''), ...pick(ev, ['input_revision', 'at_sample']) });
          break;
        case 'turn.end': {
          const t = turn(ev.turn_id);
          if (t) t.turn_end = pick(ev, ['at_sample', 'complete_prob', 'reason', 'audio_s']);
          break;
        }
        case 'conversation.item.transcript': {
          const t = turn(ev.turn_id);
          if (!t) break;
          const v = { revision: typeof ev.revision === 'number' ? ev.revision : null, text: typeof ev.text === 'string' ? ev.text : '',
                      status: ev.status || 'done', at_ms: now() };
          const last = t.versions[t.versions.length - 1];
          if (typeof v.revision === 'number' && last && typeof last.revision === 'number' && v.revision < last.revision) break;  // stale
          t.versions.push(v);
          t.text = v.text;
          t.status = v.status;
          for (const k of ['source', 'asr', 'earfix', 'error']) if (ev[k] !== undefined) t[k] = copyClipped(ev[k], TOOL_TEXT_MAX);
          break;
        }
        case 'response.created': {
          const r = reply(ev.response_id);
          if (!r) break;
          Object.assign(r, pick(ev, ['turn_id', 'brain', 'reply_language', 'input_language', 'n_history', 'notification_id', 'notification_kind']));
          if (ev.injected) r.injected = true;
          cur.last_response = r.response_id;
          if (ev.turn_id && !ev.injected) turn(ev.turn_id);
          break;
        }
        case 'response.text.delta': {
          const r = reply(ev.response_id);
          if (r) clause(r, ev.clause_index | 0).text = typeof ev.text === 'string' ? ev.text : '';
          break;
        }
        case 'style.render': {
          const r = cur.replies.get(ev.response_id);
          if (!r) break;
          const c = clause(r, ev.clause_index | 0);
          c.emotion = typeof ev.emotion === 'string' ? ev.emotion : null;
          if (Array.isArray(ev.events) && ev.events.length) c.events = ev.events.slice();
          if (ev.reason) c.style_reason = ev.reason;
          if (typeof ev.text === 'string') c.tts_text = ev.text;
          break;
        }
        case 'tts.clause_done': {
          const r = cur.replies.get(ev.response_id);
          if (!r) break;
          const c = clause(r, ev.clause_index | 0);
          if (typeof ev.audio_s === 'number') c.audio_s = ev.audio_s;
          if (ev.error) c.tts_error = clip(String(ev.error), 500);
          break;
        }
        case 'response.first_token':
        case 'response.first_audio': {
          const r = cur.replies.get(ev.response_id);
          if (r && typeof ev.ms_since_turn_end === 'number') r[ev.type === 'response.first_token' ? 'first_token_ms' : 'first_audio_ms'] = Math.round(ev.ms_since_turn_end);
          break;
        }
        case 'response.text_done': {
          const r = cur.replies.get(ev.response_id);
          if (!r) break;
          if (typeof ev.text === 'string') r.final_text = ev.text;
          if (isObj(ev.timing)) r.server_timing = copyClipped(ev.timing, 200);
          break;
        }
        case 'response.done': {
          const r = reply(ev.response_id);
          if (!r) break;
          r.done_status = ev.status || 'completed';
          if (typeof ev.text === 'string' && ev.text && r.final_text == null) r.final_text = ev.text;
          break;
        }
        case 'response.audio_complete': {
          const r = cur.replies.get(ev.response_id);
          if (r && typeof ev.samples === 'number') r.audio_samples = ev.samples;
          break;
        }
        case 'playback.cancel': {
          const r = cur.replies.get(ev.response_id);
          const fields = { response_id: ev.response_id ?? null, reason: ev.reason ?? null,
                           ...(typeof ev.since_onset_ms === 'number' ? { since_onset_ms: Math.round(ev.since_onset_ms) } : {}) };
          if (r && !r.cancel) r.cancel = { reason: fields.reason, since_onset_ms: fields.since_onset_ms ?? null };
          push({ type: 'playback.cancel', ...fields });
          break;
        }
        case 'response.cancelled_before_audio': {
          const rid = ev.response_id || cur.last_response;
          const r = rid ? cur.replies.get(rid) : null;
          if (r && !r.cancel) r.cancelled_before_audio = { reason: ev.reason ?? null };
          push({ type: 'response.cancelled_before_audio', response_id: rid ?? null, reason: ev.reason ?? null });
          break;
        }
        case 'response.withdrawn': {
          const r = cur.replies.get(ev.response_id);
          if (r) r.withdrawn = { reason: ev.reason ?? null };
          push({ type: 'response.withdrawn', response_id: ev.response_id ?? null, reason: ev.reason ?? null });
          break;
        }
        case 'playback.settled': {
          const r = cur.replies.get(ev.response_id);
          if (r && typeof ev.rendered_samples === 'number') r.server_rendered_samples = ev.rendered_samples;
          break;
        }
        case 'harness.tasks': {
          const changed = diffRows(cur.tasks, ev.tasks, 'task_id',
            ['task_id', 'kind', 'title', 'status', 'summary', 'reason', 'backend', 'lookup']);
          if (changed.length) push({ type: 'harness.tasks', changed });
          break;
        }
        case 'harness.notifications': {
          const changed = diffRows(cur.notes, ev.notifications, 'notification_id',
            ['notification_id', 'kind', 'task_id', 'status', 'state', 'reason', 'offer']);
          if (changed.length) push({ type: 'harness.notifications', changed });
          break;
        }
        case 'harness.permissions': {
          const pending = copyClipped(Array.isArray(ev.pending) ? ev.pending : [], TOOL_TEXT_MAX);
          const sig = JSON.stringify(pending);
          if (sig !== cur.perms) { cur.perms = sig; push({ type: 'harness.permissions', pending }); }
          break;
        }
        case 'error':
          push({ type: 'server.error', code: ev.code ?? null, message: clip(String(ev.message ?? ''), TOOL_TEXT_MAX),
                 ...(ev.response_id ? { response_id: ev.response_id } : {}) });
          break;
        case 'response.translation':     // display-only Chinese translation: never exported
        case 'response.audio.delta':
          break;
        default:
          // turn-taking (overlap.decision, turn.backchannel, turn.hold, turn.probe, ...), the agent harness
          // (tool_calls, tool_result, action, ...), client tools and other diagnostics: the fields as sent
          if (/^(turn|overlap|harness|interrupt|client_tool)\./.test(ev.type) || ev.type === 'input.revision') generic(ev);
          break;
      }
    },

    /** A frame the page sent (only the ones that say what the user did or asked for). */
    client(msg, sent = true) {
      if (!cur || !isObj(msg)) return;
      const ok = sent ? {} : { sent: false };
      if (msg.type === 'session.update') {
        const f = pick(msg, ['brain', 'persona_id', 'reply_language', 'input_language', 'user_id', 'translate', 'aec', 'ns', 'agc', 'resume']);
        // a custom persona's text is in settings.persona.card; here only that one was sent (and how long it was)
        if (typeof msg.persona === 'string') f.persona = msg.persona ? { custom_text_chars: msg.persona.length } : '';
        push({ type: 'client.session_update', ...copyClipped(f, 400), ...ok });
      } else if (msg.type === 'response.cancel') {
        push({ type: 'client.cancel', response_id: msg.response_id ?? null, ...ok });       // 「停止回复」
      } else if (msg.type === 'task.stop') {
        push({ type: 'client.task_stop', task_id: msg.task_id ?? null, ...ok });
      } else if (msg.type === 'permission.respond') {
        push({ type: 'client.permission', request_id: msg.request_id ?? null, decision: msg.decision ?? null, ...ok });
      } else if (typeof msg.type === 'string' && msg.type.startsWith('client_tool.')) {
        push({ type: msg.type, ...copyClipped(msg, TOOL_TEXT_MAX, EVENT_NOISE), ...ok });
      }
    },

    /** Engine events: ws / error (client side) / assistant snapshots / playback.end / latency rows. */
    engine(kind, d) {
      if (!cur || !isObj(d)) return;
      if (kind === 'ws') {
        const sig = `${d.state}|${d.detail || ''}`;
        if (sig === cur.lastWs) return;
        cur.lastWs = sig;
        push({ type: 'ws', state: d.state ?? null, ...(d.detail ? { detail: clip(String(d.detail), 300) } : {}) });
      } else if (kind === 'error') {
        if (d.source === 'server') return;          // recorded from the raw event (server.error)
        push({ type: 'client.error', source: d.source ?? null, message: clip(String(d.message ?? ''), TOOL_TEXT_MAX) });
      } else if (kind === 'assistant') {
        const r = cur.replies.get(d.id);
        if (!r) return;
        if (d.phase) r.phase = d.phase;
        if (typeof d.rendered === 'number') r.rendered = d.rendered;
        if (d.cancelled) r.engine_cancelled = true;
        if (d.cancelReason && !r.engine_cancel_reason) r.engine_cancel_reason = d.cancelReason;
      } else if (kind === 'playback.end') {
        const r = cur.replies.get(d.responseId);
        if (!r) return;
        if (typeof d.rendered === 'number') r.rendered = d.rendered;
        r.playback_end = d.reason ?? null;
      } else if (kind === 'latency') {
        const r = cur.replies.get(d.responseId);
        if (!r) return;
        const lat = r.latency || (r.latency = {});
        const set = (k, v) => { const x = intOrNull(v); if (x != null) lat[k] = x; };
        set('speech_end_to_audio', d.speechStoppedToRenderMs);
        set('created_to_first_frame', d.createdToFirstFrameMs);
        set('first_frame_to_audio', d.firstFrameToRenderMs);
      }
    },

    /** A page-level action (mic mute, ...). */
    note(type, fields = {}) {
      if (!cur) return;
      push({ type, ...copyClipped(fields, 400) });
    },

    /** Number of user turns over all sessions (the 「N 轮」 of the panel counts the same turns). */
    get turnCount() { return sessions.reduce((n, s) => n + s.turns.size, 0); },
  };
  return rec;
}

// ------------------------------------------------------------------ export
function outcomeOf(r) {
  if (r.withdrawn) return 'withdrawn';
  if (r.cancelled_before_audio) return 'cancelled_before_audio';
  if (r.cancel) return 'interrupted';
  if (r.engine_cancelled) return 'dropped_unheard';    // the page dropped a reply that never got audio (no server cancel)
  if (r.done_status === 'failed') return 'failed';
  if (r.phase === 'done') return 'done';
  if (r.phase === 'speaking') return 'speaking';
  if (r.phase === 'generating' || !r.phase) return r.done_status ? 'waiting_playback' : 'generating';
  return r.phase;
}

// What was actually heard: whole clauses up to the rendered sample count (clause audio lengths from tts.clause_done).
function spokenOf(r, text, outcome) {
  if (outcome === 'done') return { spoken_text: text };
  const rendered = typeof r.rendered === 'number' ? r.rendered : null;
  if (rendered == null) return outcome === 'generating' ? {} : { spoken_text: null };
  const played = rendered / DOWNLINK_RATE;
  const out = { played_s: round3(played) };
  if (rendered === 0) return { spoken_text: '', ...out };
  let acc = 0;
  let said = '';
  for (const c of r.clauses) {
    if (typeof c.audio_s !== 'number') { out.spoken_text = null; out.spoken_note = '不知道每句的音频长度，只知道播了 played_s 秒'; return out; }
    if (acc + c.audio_s <= played + 0.05) { said += c.text || ''; acc += c.audio_s; continue; }
    if (played > acc) out.partial_clause = { index: c.index, text: c.text || '', played_fraction: round3((played - acc) / c.audio_s) };
    break;
  }
  return { spoken_text: said, ...out };
}

function exportUser(t) {
  const out = { type: 'user', turn_id: t.turn_id, text: t.text };
  out.status = t.status === 'unclear' ? 'unclear' : t.status === 'failed' ? 'failed' : t.versions.length ? 'ok' : 'pending';
  const seen = new Set();
  const revs = [];
  for (const v of t.versions.slice(0, -1)) {
    if (v.text === t.text || seen.has(v.text)) continue;
    seen.add(v.text);
    revs.push({ revision: v.revision, text: v.text, status: v.status, at: isoLocal(v.at_ms) });
  }
  if (revs.length) out.revisions = revs;
  for (const k of ['source', 'asr', 'earfix', 'error', 'turn_end']) if (t[k] !== undefined) out[k] = t[k];
  return out;
}

function exportAssistant(r) {
  const text = r.final_text != null ? r.final_text : r.clauses.map((c) => c.text || '').join('');
  const outcome = outcomeOf(r);
  const out = { type: 'assistant', response_id: r.response_id, turn_id: r.turn_id ?? null, brain: r.brain ?? null };
  if (r.reply_language) out.reply_language = r.reply_language;
  if (r.injected) Object.assign(out, { injected: true, notification_kind: r.notification_kind ?? null });
  out.text = text;
  Object.assign(out, spokenOf(r, text, outcome));
  out.outcome = outcome;
  if (r.done_status) out.done_status = r.done_status;
  const reason = r.cancel?.reason ?? r.cancelled_before_audio?.reason ?? r.withdrawn?.reason ?? r.engine_cancel_reason ?? null;
  if (reason) out.cancel_reason = reason;
  if (r.cancel?.since_onset_ms != null) out.since_onset_ms = r.cancel.since_onset_ms;
  const lat = { ...(r.latency || {}) };
  if (r.first_token_ms != null) lat.first_token_server = r.first_token_ms;
  if (r.first_audio_ms != null) lat.first_audio_server = r.first_audio_ms;
  out.latency_ms = lat;
  if (r.server_timing) out.server_timing = r.server_timing;
  out.clauses = r.clauses.map((c) => {
    const x = { index: c.index, text: c.text ?? '' };
    for (const k of ['emotion', 'events', 'style_reason', 'audio_s', 'tts_error']) if (c[k] !== undefined) x[k] = c[k];
    if (c.tts_text !== undefined && c.tts_text !== c.text) x.tts_text = c.tts_text;   // what the TTS read (style tags)
    return x;
  });
  return out;
}

function exportSession(s) {
  const t0 = s.started_ms;
  const events = s.events.map((e) => {
    let body;
    if (e.type === 'user') body = exportUser(e);
    else if (e.type === 'assistant') body = exportAssistant(e);
    else { const { at_ms, ...rest } = e; body = rest; }   // eslint-disable-line no-unused-vars
    return { at: isoLocal(e.at_ms), t_s: round3((e.at_ms - t0) / 1000), ...body };
  });
  const out = {
    session_id: s.session_id, instance_id: s.instance_id,
    started_at: isoLocal(s.started_ms), ended_at: s.ended_ms != null ? isoLocal(s.ended_ms) : null,
    protocol: s.protocol, features: s.features,
    created: s.created,
    applied: s.applied,
    settings_at_start: s.settings_at_start,
  };
  if (s.audio_device) out.audio_device = s.audio_device;
  if (s.reconnects.length) out.reconnects = s.reconnects.map(({ at_ms, ...x }) => ({ at: isoLocal(at_ms), ...x }));
  out.counts = { user_turns: s.turns.size, replies: s.replies.size, events: events.length };
  out.events = events;
  return out;
}

/** GET /api/memory?user_id= result (desk-admin-api §3.3) -> the export's `memory` block, or an error block. */
export function normalizeMemory(res, userId) {
  if (!res || !res.ok || !isObj(res.data)) {
    const code = res?.code || (res?.status ? `http_${res.status}` : 'unavailable');
    return { user_id: userId ?? null, error: code, message: res?.message || null };
  }
  const d = res.data;
  const cat = (rows) => {
    const list = Array.isArray(rows) ? rows : [];
    const items = list.slice(0, MEMORY_ITEMS_MAX).map((row) => {
      if (!isObj(row)) return row;
      const item = {};
      for (const [k, v] of Object.entries(row)) {
        if (typeof v === 'string' && v.length > MEMORY_TEXT_MAX) {
          item[k] = v.slice(0, MEMORY_TEXT_MAX);
          item.truncated = true;
          item[`${k}_chars`] = v.length;
        } else if (v === null || ['string', 'number', 'boolean'].includes(typeof v)) item[k] = v;
        else item[k] = copyClipped(v, MEMORY_TEXT_MAX);
      }
      return item;
    });
    const out = { count: list.length, items };
    if (list.length > MEMORY_ITEMS_MAX) out.truncated = true;
    return out;
  };
  return { user_id: d.user_id ?? userId ?? null, facts: cat(d.facts), near_items: cat(d.near_items), episodes: cat(d.episodes) };
}

/**
 * The whole export object. ctx: {exportedAt (ms), client, server, settings, memory}; anything missing is null.
 */
export function buildExport(rec, ctx = {}) {
  return {
    schema: SCHEMA,
    exported_at: isoLocal(ctx.exportedAt ?? Date.now()),
    client: ctx.client ?? null,
    server: ctx.server ?? null,
    settings: ctx.settings ?? null,
    memory: ctx.memory ?? null,
    sessions: rec.sessions.map(exportSession),
    field_notes: FIELD_NOTES,
  };
}

// ------------------------------------------------------------------ text (Markdown + JSON) and the size limit
const utf8 = (s) => new TextEncoder().encode(s).length;

function fenceFor(json) {
  const runs = json.match(/`+/g) || [];
  const longest = runs.reduce((n, r) => Math.max(n, r.length), 0);
  return '`'.repeat(Math.max(3, longest + 1));
}

function wrap(obj) {
  const json = JSON.stringify(obj, null, 2);
  const fence = fenceFor(json);
  return `${TITLE}\n${INTRO}\n\n${fence}json\n${json}\n${fence}\n`;
}

// Events dropped first when the text is too long: the oldest tool / background-task events, then the oldest
// turn-taking and connection events; user turns and replies go last. Memory items are cut only after every event.
const TOOL_EVENT = (e) => /^(harness|client_tool)\./.test(e.type) || e.type === 'client.task_stop' || e.type === 'client.permission';
const tierOf = (e) => (TOOL_EVENT(e) ? 0 : e.type !== 'user' && e.type !== 'assistant' ? 1 : 2);
const EVENT_INDENT = 8;   // events sit four levels deep in the pretty-printed JSON (sessions[].events[])

function placeholder(e, note) {
  return { at: e.at, t_s: e.t_s, type: e.type, truncated: true, note };
}

/**
 * The text that goes to the clipboard. Over `maxBytes` (UTF-8), events are replaced by a one-line placeholder
 * (`truncated: true`) from the oldest tool result on, until it fits; `truncation` at the top says so.
 * Returns {text, bytes, turns, truncated}.
 */
export function renderDebugText(obj, { maxBytes = MAX_BYTES } = {}) {
  const turns = (obj.sessions || []).reduce((n, s) => n + (s.counts?.user_turns || 0), 0);
  let text = wrap(obj);
  let bytes = utf8(text);
  if (bytes <= maxBytes) return { text, bytes, turns, truncated: false };
  const work = JSON.parse(JSON.stringify(obj));
  const info = { limit_bytes: maxBytes, original_bytes: bytes, dropped_events: 0, dropped_memory_items: 0,
                 note: '总长度超过上限：从最早的工具结果开始，用一行占位（truncated: true）替换了一部分事件' };
  work.truncation = info;
  bytes = utf8(wrap(work));
  // 1) estimated sizes: tier by tier, oldest first
  const order = [];
  work.sessions.forEach((s, si) => s.events.forEach((e, ei) => order.push({ si, ei, e, tier: tierOf(e) })));
  order.sort((a, b) => a.tier - b.tier || (a.e.at < b.e.at ? -1 : a.e.at > b.e.at ? 1 : 0) || a.si - b.si || a.ei - b.ei);
  const size = (x) => { const j = JSON.stringify(x, null, 2); return utf8(j) + EVENT_INDENT * j.split('\n').length; };
  let k = 0;
  for (; k < order.length && bytes > maxBytes; k++) {
    const { si, ei, e } = order[k];
    const ph = placeholder(e, `为控制总长度省略（原 ${utf8(JSON.stringify(e))} 字节）`);
    bytes -= size(e) - size(ph);
    work.sessions[si].events[ei] = ph;
    info.dropped_events++;
  }
  // 2) exact: one more at a time while the estimate was low; memory items last (oldest of the longest list first)
  for (;;) {
    text = wrap(work);
    bytes = utf8(text);
    if (bytes <= maxBytes) break;
    if (k < order.length) {
      const { si, ei, e } = order[k++];
      work.sessions[si].events[ei] = placeholder(e, '为控制总长度省略');
      info.dropped_events++;
      continue;
    }
    const mem = work.memory;
    const cats = mem && !mem.error ? ['episodes', 'near_items', 'facts'].filter((c) => mem[c]?.items?.length) : [];
    if (!cats.length) break;             // nothing left to cut
    const c = cats.sort((a, b) => mem[b].items.length - mem[a].items.length)[0];
    mem[c].items.pop();
    mem[c].truncated = true;
    info.dropped_memory_items++;
  }
  return { text, bytes, turns, truncated: true };
}

// ------------------------------------------------------------------ header subtitle (version + when it went live)
const ISO_ZONED = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/;
const pad2 = (n) => String(n).padStart(2, '0');

/** The browser's short name for the zone at time d ("JST", "UTC", "GMT+8"); '' if Intl cannot say. */
function zoneName(d, timeZone) {
  try {
    const parts = new Intl.DateTimeFormat('ja-JP', { timeZoneName: 'short', ...(timeZone ? { timeZone } : {}) }).formatToParts(d);
    return parts.find((p) => p.type === 'timeZoneName')?.value || '';
  } catch { return ''; }
}

/** Wall-clock fields of d in the browser's zone (or opts.timeZone, for tests). */
function wallClock(d, timeZone) {
  if (!timeZone) return { y: d.getFullYear(), mo: d.getMonth() + 1, day: d.getDate(), h: d.getHours(), mi: d.getMinutes() };
  const f = new Intl.DateTimeFormat('en-US', { timeZone, hourCycle: 'h23', year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric' });
  const p = Object.fromEntries(f.formatToParts(d).map((x) => [x.type, x.value]));
  return { y: +p.year, mo: +p.month, day: +p.day, h: +p.hour % 24, mi: +p.minute };
}

/**
 * Header subtitle from GET /info: base "日语全双工语音对话 · 演示", info {version, commit, updated_at}.
 * -> {text, title, parts} or null (nothing to add: the subtitle stays as index.html has it).
 *   text  "… · V20 · 11月19日 03:05 更新" (browser zone, 24 h); title "版本 V20 · 提交 56e600d · 2026-11-19 03:05 JST 更新".
 * A missing / malformed updated_at keeps the version-only form; no version but a valid updated_at shows only the time.
 */
export function headerVersion(info, base, opts = {}) {
  const v = typeof info?.version === 'string' ? info.version.trim() : '';
  const commit = typeof info?.commit === 'string' ? info.commit.trim() : '';
  const raw = typeof info?.updated_at === 'string' ? info.updated_at.trim() : '';
  const ms = ISO_ZONED.test(raw) ? Date.parse(raw) : NaN;
  const d = Number.isFinite(ms) ? new Date(ms) : null;
  if (!v && !d) return null;
  const textParts = [base];
  const titleParts = [];
  if (v) {
    textParts.push(v);
    titleParts.push(`版本 ${v}`);
    if (commit) titleParts.push(`提交 ${commit}`);
  }
  if (d) {
    const w = wallClock(d, opts.timeZone);
    const hm = `${pad2(w.h)}:${pad2(w.mi)}`;
    textParts.push(`${w.mo}月${w.day}日 ${hm} 更新`);
    const zone = zoneName(d, opts.timeZone);
    titleParts.push(`${w.y}-${pad2(w.mo)}-${pad2(w.day)} ${hm}${zone ? ' ' + zone : ''} 更新`);
  }
  // parts: [base, ...pieces kept on one line each] (text = parts joined with ' · '), so a narrow header wraps between
  // pieces, never inside 「11月19日 03:05 更新」
  const parts = textParts.filter(Boolean);
  return { text: parts.join(' · '), title: titleParts.join(' · '), parts };
}
