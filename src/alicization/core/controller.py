"""Duplex controller: input/generation/playback state machine driving the workers.

The controller is transport-agnostic: it receives 16 kHz uplink
audio through ``push_uplink()`` and client playback events through ``on_playback_ack()`` /
``on_playback_ended()`` / ``on_client_cancel()``, and emits everything to an ``OutputSink``
(WebSocket adapter or offline recorder). Model work happens in the workers over UDS; the
controller only orchestrates. Every emitted event carries ``session_id``, ``instance_id`` and the
server monotonic time ``t`` so harnesses can compute latencies.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import logging
import math
import os
import sys
import time
import re
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol
from zoneinfo import ZoneInfo

import numpy as np

from alicization.asr.retry import checked_transcribe, unclear_history
from alicization.asr.text import degenerate_transcript, norm_for_cer
from alicization.audio import Framer, RingBuffer, f32_to_pcm16, pcm16_to_f32
from alicization.brain.style_director import TAG_RE, RenderContext, StyleDirector, build_director
from alicization.tts.multi_emotion import sentence_tracker
from alicization.core.addressee_hooks import AddresseeHooks
from alicization.core.canvas_hooks import CanvasHooks
from alicization.core.companion_hooks import CompanionHooks
from alicization.core.repair_hooks import RepairHooks
from alicization.core.audio_brain import AbRedo, AudioBrainHooks, AudioBrainSettings
from alicization.core.harness_hooks import STOPPED_KIND, HarnessHooks
from alicization.core.repeat_cut import repeats_opening
from alicization.core.overlap2_hooks import Overlap2Hooks
from alicization.core.resume import ResumeHooks
from alicization.core.tool_gate import ToolGateHooks
from alicization.core.session import DOWNLINK_RATE, UPLINK_RATE, ClauseRecord, ResponseRecord, Session
from alicization.asr.prior import apply_short_prior, prior_request, text_language
from alicization.turn import echo as echo_text
from alicization.ipc.framing import PcmFrame
from alicization.tts.client import TtsClient, TtsResult
from alicization.tts.length import frame_cap, is_short
from alicization.tts.multilingual_style import MultilingualStyle
from alicization.tts.readings import Readings
from alicization.turn.incomplete import looks_incomplete
from alicization.turn.language import (FORCED_SAMPLING, INPUT_NOTES, LANGUAGE_RULES, REMINDERS, asr_language, detect_script,
                                        guard_script, kanji_zh_evidence, looks_incomplete_zh, wrong_language,
                                        zh_evidence)
# The overlap word lists live in turn/overlap.py (re-exported here for backwards compatibility).
from alicization.turn.overlap import (AIZUCHI_WORDS, INTERRUPT_WORDS, NEGATION_MARKERS, OVERLAP_STRIP_RE, OverlapJudge,  # noqa: F401
                                       legacy_lists, rule_decision)
from alicization.turn.endpoint import EndpointConfig, EndpointDetector, EndpointEvent, InputState
from alicization.turn.word_layer import build_turn_detector
from alicization.understand.client import Clause, RespondResult, UnderstandClient

if TYPE_CHECKING:
    from alicization.harness.notifications import Notification
    from alicization.harness.runtime import Continuation, HarnessRuntime

# Bounded process-level PCM cache strictly for deterministic static proactive outreach clauses (zero GPU TTS RPC on repeat).
_PROACTIVE_TTS_CACHE_MAX_ENTRIES = 32
_PROACTIVE_TTS_CACHE_MAX_ENTRY_BYTES = 2 * 1024 * 1024
_PROACTIVE_TTS_CACHE_MAX_TOTAL_BYTES = 16 * 1024 * 1024
_TTS_WORKER_MAX_FRAMES = 400                 # the voice worker's own limit a clause (tts/fast_loader.py)
_PROACTIVE_TTS_CACHE: OrderedDict[tuple[Any, ...], tuple[list[tuple[int, bytes]], float, int]] = OrderedDict()
_PROACTIVE_TTS_CACHE_BYTES = 0


def _proactive_tts_cache_get(key: tuple[Any, ...]) -> tuple[list[tuple[int, bytes]], float] | None:
    ent = _PROACTIVE_TTS_CACHE.get(key)
    if ent is None:
        return None
    _PROACTIVE_TTS_CACHE.move_to_end(key)
    return ent[0], ent[1]


def _proactive_tts_cache_put(key: tuple[Any, ...], chunks: list[tuple[int, bytes]], audio_s: float) -> None:
    global _PROACTIVE_TTS_CACHE_BYTES
    if not chunks:
        return
    nbytes = sum(len(pcm) for _, pcm in chunks)
    if nbytes <= 0 or nbytes > _PROACTIVE_TTS_CACHE_MAX_ENTRY_BYTES:
        return
    old = _PROACTIVE_TTS_CACHE.pop(key, None)
    if old is not None:
        _PROACTIVE_TTS_CACHE_BYTES = max(0, _PROACTIVE_TTS_CACHE_BYTES - old[2])
    while _PROACTIVE_TTS_CACHE and (
        len(_PROACTIVE_TTS_CACHE) >= _PROACTIVE_TTS_CACHE_MAX_ENTRIES
        or _PROACTIVE_TTS_CACHE_BYTES + nbytes > _PROACTIVE_TTS_CACHE_MAX_TOTAL_BYTES
):
        _, ev = _PROACTIVE_TTS_CACHE.popitem(last=False)
        _PROACTIVE_TTS_CACHE_BYTES = max(0, _PROACTIVE_TTS_CACHE_BYTES - ev[2])
    _PROACTIVE_TTS_CACHE[key] = (chunks, audio_s, nbytes)
    _PROACTIVE_TTS_CACHE_BYTES += nbytes


def clear_proactive_tts_cache() -> None:
    global _PROACTIVE_TTS_CACHE_BYTES
    _PROACTIVE_TTS_CACHE.clear()
    _PROACTIVE_TTS_CACHE_BYTES = 0

_CJK_ANY = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_LATIN_ANY = re.compile(r"[A-Za-z]")
log = logging.getLogger("controller")


# Reply-language switch (session.update.reply_language): LANGUAGE_RULES (turn/language.py) is appended to the
# persona so a user-supplied persona override still answers in the selected language.
WEEKDAYS = {"ja": "月火水木金土日", "zh": "一二三四五六日"}


def _number_issues(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """stale_results.number_check event payload: what was said and how it was judged."""
    return [{"raw": i.get("raw"), "value": i.get("value"), "status": i.get("status")} for i in issues[:8]]


# prefix_prime: completed replies after which the next user turn's prefix is primed. An announcement, a presence
# ping or a voice outreach moves the history window like a user turn's reply, and its own request (no tools) leaves
# no reusable checkpoint for the user-turn prefix.
PRIME_AFTER_KINDS = frozenset({"user", "notification", "presence_ping", "proactive"})

# incomplete_probe_reuse_vote: how long the probe waits for the bound turn vote's transcript before it asks the ear
# itself - this share of incomplete_probe_timeout_ms, at most PROBE_VOTE_WAIT_MAX_S. Its own call then has the whole
# incomplete_probe_timeout_ms (as when the option is off) while the vote may still win, so the verdict is at most
# that much later than today's: inside the 0.3 s its readers (_await_hold, the tool gate) wait beyond that timeout.
PROBE_VOTE_WAIT_SHARE = 0.5
PROBE_VOTE_WAIT_MAX_S = 0.25


def time_line(now: datetime, lang: str, spoken: bool = False) -> str:
    """One sentence telling the model the current date/time (it has no clock: asked 今何時 it guessed).

    ``spoken`` (Japanese only): also give the date/time as it should be said, in kanji numerals."""
    if lang == "zh":
        return (f"当前日期时间：{now.year}年{now.month}月{now.day}日 星期{WEEKDAYS['zh'][now.weekday()]} "
                f"{now:%H:%M}（{now.tzname()}）。被问到时间或日期时用它回答。")
    if lang == "en":
        return f"Current date and time: {now:%A, %B %-d, %Y, %H:%M} ({now.tzname()}). Use it if asked about the time or date."
    head = f"現在の日時：{now.year}年{now.month}月{now.day}日（{WEEKDAYS['ja'][now.weekday()]}）{now:%H:%M}（{now.tzname()}）。"
    if not spoken:
        return head + "時間や日付を聞かれたらこれを使ってください。"
    # The spoken form in kanji numerals: replies are spoken and Qwen3.8 mis-converts the digits itself
    # (「一一日の十二日」). Per brain (brains.items[].spoken_time), internal architecture.
    from alicization.core.spoken_time import spoken_line_ja
    return head + spoken_line_ja(now)



# D4 (overlap_rejudge_ms): when the speech stops, re-judge the episode if at least this much new voiced speech came
# after the last judgement.
REJUDGE_TAIL_MS = 160.0

_ECHO_STRIP = __import__("re").compile(r"[\s\W_]+")


def _echo_of(transcript: str, reply_text: str, share: float = 0.6, latin_words: bool = False,
             cjk_short_chars: int = 0) -> bool:
    """The user's "turn" is mostly the withdrawn reply's own words (its leaked audio transcribed): at least ``share``
    of the transcript's characters fall in blocks that also occur in the reply text (turn/echo.py: NFKC, kana and
    simplified / traditional folded, punctuation dropped)."""
    from alicization.turn.echo import echo_of, echo_of_words, is_latin
    if latin_words and is_latin(transcript):
        return echo_of_words(transcript, reply_text, share)
    return echo_of(transcript, reply_text, share, short_chars=cjk_short_chars)


# Appended to the reminder of a tool continuation when the reply already said something (see _respond_once).
# controller.unanswered_note (reply language): the user's earlier words that got no reply, to be answered with this turn.
# The words are not quoted: they are in the history right above (a piece of the user's speech appears once in a request)
UNANSWERED_NOTES = {
    "ja": "（すぐ上のユーザーの言葉にはまだ返事をしていない。それと今回の言葉を一つの話として受け取り、聞かれていることには全部答える。）",
    "zh": "（上面用户说的那句你还没有回答。把它和这次说的话当成一件事，问到的都要回答。）",
    "en": "(You have not answered the user's previous words just above yet. Take them together with what they say now "
          "and answer everything they asked.)",
}
CONTINUATION_NOTE = ("（この返事ではもう「{said}」と言った。その続きとして話す。前置きや同じ内容をくり返さず、"
                     "道具の結果だけを短く伝える。）")
CONTINUATION_NOTES = {
    "ja": CONTINUATION_NOTE,
    "zh": "（这段回复前面已经说过「{said}」。请自然接着说下去，不要重复开场白或相同内容，直接把工具结果清楚简短地说出来。）",
    "en": "(You already said \"{said}\" earlier in this reply. Continue naturally from there without repeating your preamble; deliver the tool results clearly.)",
}

class OutputSink(Protocol):
    async def send_event(self, event: dict[str, Any]) -> None: ...
    async def send_audio(self, epoch: int, audio_handle: int, seq: int, start_sample: int, pcm16: bytes) -> None: ...


@dataclass
class ControllerConfig:
    persona: str | None = None
    reference_audio: str | None = None
    reference_text: str | None = None
    style_director: dict | None = None     # see brain.style_director.build_director
    default_emotion: str | None = None
    reply_language: str = "ja"            # ja | zh | en; session.update.reply_language overrides per session
    input_language: str = "auto"          # auto | ja | zh | en: what the user speaks (session.update.input_language); see turn/language.py
    # A turn that only asks for replies in another language (「说中文」「Can you speak English?」, turn/lang_request.py)
    # while the reply language is a page setting: no reply from the brain; one fixed line in the language asked for
    # says where the setting is (persona card ``lang_switch_reply`` may replace it) and the page is offered a one-click
    # switch (event language.switch_suggested). Cascade brains only (the controller reads the worker's early
    # transcript frame). False = V22.
    language_switch_hint: bool = False
    # What a recognised request does (with language_switch_hint on): "suggest" = the line above + a one-click switch
    # on the page, the reply language stays; "auto" = the session's reply language changes at once (as a
    # session.update from the page would), a short confirmation in the new language is said and the page is told
    # (session.updated + language.switched; it offers an undo). auto without a voice for that language -> suggest.
    language_switch_mode: str = "suggest"
    # session.update that changes reply_language / input_language -> a session.language line in the session log
    # (old and new values; log only, nothing sent to the page). False = V22.
    language_change_log: bool = False
    language_reminder: bool = True        # repeat the reply-language rule right before the user turn
    language_rule: bool = True            # False omits LANGUAGE_RULES / INPUT_NOTES (for verbatim benchmark prompts)
    clock_line: bool = True               # False omits the current-time line from system_prompt()
    continuation_note: str = "default"    # default (legacy ja) | localized | none (tool continuation preamble note)
    ear_language: str | None = None       # None (default) | ja | zh | en: fix ear/ASR language across all probes
    reminders: dict[str, str] = field(default_factory=dict)   # reminder text per reply language (default: turn/language.py)
    input_notes: dict[str, str] = field(default_factory=dict) # "<reply><-<input>" -> extra system-prompt line (default: turn/language.py)
    # a reply cancelled because the user went on talking ends this wait at once
    # v2 Persona & Memory guards (internal architecture): off by default for backward compatibility
    persona_isolation: str = "off"        # off | fence | drop_assistant (ECP mid-session persona switch isolation)
    persona_guard: bool = False           # apply turn/boundaries + turn/identity guards to cascade & custom personas
    language_guard: bool = True           # check each clause's script before it is spoken; regenerate once if wrong
    # Reply language ja: a kana-free clause of Chinese grammar in Japanese glyphs (「寿喜焼的話，先用洋葱和豆腐舗底，」,
    # turn/language.kanji_zh_evidence) is Chinese for the guard (it was held back as "unknown" and judged only by the
    # 8+ kanji rule at the end of the reply). Off = as before. (V22 acceptance tF01)
    language_guard_kanji_zh: bool = False
    # ... and 「一点」 before a digit is a decimal point being read (「百三十一点六三ユーロ」, 「一点五兆円」), not the
    # Chinese word: such a Japanese clause was read as Chinese and the reply cut before it (V23-H). Off = as before.
    language_guard_decimal: bool = False
    # v1 = the rule above (every kana-free stretch inside a clause). v2 = only a whole piece between punctuation marks
    # with no kana at all, and the list entries that are also Japanese (還付, 該当, 加入, 出来高, 一個, 不要 ...) count
    # only in Chinese two-character words / in a piece of 6+ ideographs: 「所得税の還付申告は、」, 「あなたの加入期間や…」
    # read as Chinese with v1 (V23-L; turn/language.kanji_zh_evidence).
    language_guard_kanji_zh_mode: str = "v1"
    # Reply language ja: when the forced regeneration is in Chinese too, one more request rewrites that text in
    # Japanese (the text quoted in a note, no tools so the whole-reply regex applies, Chinese grammar characters banned:
    # sampling.ban_chars) instead of letting the Chinese through. Off = as before.
    language_rewrite: bool = False
    # Reference voice per reply language for the multilingual TTS (tts_multi), e.g.
    # {"zh": {"reference_audio": ..., "reference_text": ..., "emotions": {"joy": {...}}}}; a language without an entry
    # uses the default voice; "emotions" (optional) is used only where tts_multilingual_style.voice_languages allows.
    voices: dict[str, dict[str, Any]] = field(default_factory=dict)
    # written form -> text for the Japanese voice (tts/readings.py): proper nouns the TTS misreads. Display text,
    # history and memory keep the written form.
    tts_readings: dict[str, str] = field(default_factory=dict)
    # optional per-language pronunciation overrides for the multilingual voice (e.g. {"en": {...}}); {} = off
    tts_readings_by_lang: dict[str, dict[str, str]] = field(default_factory=dict)
    # Emotion for the multilingual voice, per language: [tag]s and / or per-emotion reference clips
    # (tts/multilingual_style.py, config tts.multilingual_style); {} = calm reference and plain text as before.
    tts_multilingual_style: dict[str, Any] = field(default_factory=dict)
    # V26 M-A1.1: skip style_director.render on multilingual clauses when both tag_languages and voice_languages are
    # off for that language (saves ~15-30 ms CPU per clause without changing Japanese sentence state). False = V25.
    tts_multilingual_skip_director: bool = False
    # Emotional TTS toggle (session.update.tts_emotion): True uses fine-tuned emotional LoRAs + style_director;
    # False disables emotion tags/intensity and routes to neutral base Fish S2-Pro whenever supported.
    tts_emotion: bool = True
    # V26 perf OPT-1: dedicated single-thread executor for style_director.render (avoids default pool contention).
    style_dedicated_executor: bool = False
    # V26 perf OPT-1: speculatively precompute stateless ModelStyleDirector.predict_clean on clause i+1 while
    # clause i is synthesizing; sequential prev_emotion & sentence context still apply strictly in order.
    style_prefetch: bool = False
    # V26 perf OPT-3: asynchronously pre-warm vLLM prefix cache after playback settles using the exact next-turn
    # [system + tools + history/items] prefix (max_tokens=1, cancelled immediately on new turn/interrupt/close).
    prefix_prime: bool = False
    # Opt-in extended prime triggers (clock_swap, prompt_rev re-prime, non-user reply kinds in PRIME_AFTER_KINDS).
    # Default False so base prefix_prime keeps settled user-turn priming with an unchanged system prompt only.
    prefix_prime_extended: bool = False
    # Prefix prime at speech onset too (input_audio_buffer.speech_started with the floor idle): one more 1-token
    # prefill per utterance, so off where the LLM shares its GPU with ASR / VoxTurn. Needs prefix_prime.
    prefix_prime_on_speech_start: bool = False
    # V26 perf P0: emit fine-grained style/gate/retrieval timing fields (off by default to preserve golden snapshots).
    perf_trace: bool = False
    # Opt-in non-blocking turn scoring off the FastAPI event loop (dedicated single-thread executor + stale discard).
    async_turn_score: bool = False
    # Opt-in single-GPU QoS: hold __local_gpu__ foreground token during active TTS or low client buffer (< 0.60 s)
    # so loopback background LLM calls yield to real-time speech (OFF on multi-GPU B300, ON in RTX 5090 profiles).
    local_gpu_qos: bool = False
    local_gpu_low_buffer_s: float = 0.60
    personas: dict[str, str] = field(default_factory=dict)   # per-language persona text (fallback: `persona`)
    timezone: str = "Asia/Tokyo"          # current-time line in the system prompt ("" = omit)
    merge_user_turns: bool = True         # join consecutive user turns in the model history (Session.history_for_model)
    # A cascade brain returns the turn's transcript in its ``done`` frame: use it for the history and, once a worker
    # has shown it does this, skip the separate low-priority ``transcribe`` call (ASR would otherwise run twice).
    # Workers without ``done.transcript`` (Step-Audio) are unaffected.
    use_reply_transcript: bool = True
    # The reply worker is known to return that transcript (a cascade brain, e.g. configs/pipeline/brains/b3_*):
    # skip the separate transcription from the FIRST turn on instead of learning it from the first reply.
    # A wrong hint only costs time: a reply that ends without a transcript is still transcribed separately.
    brain_transcribes: bool = False
    history_max_items: int = 12           # most recent history items given to the model (0 = token budget only)
    history_token_budget: int = 4096      # Session.history_token_budget (raise for long multi-turn tool sessions)
    # Appended to a reply of hers the user cut off (core/session.py HistoryItem.cut) in the history the model reads;
    # "" = as played (V20). an earlier session: the cut fragments 「十一月十八日ですね。」 / 「羊肉でしたら、」 read
    # as whole replies, and the model went on answering in bare one-liners and copied the fragment.
    history_interrupted_suffix: str = ""
    # Cascade brains (brain/openai_worker.py, request field ``bare_retry``): a whole reply that is only a bare
    # 「Xですね。」 or stops at a comma (brain/echo_guard.py) is generated once more with a note, before any of it is
    # sent. False = V20.
    bare_retry: bool = False
    # The previous user turn got no reply (it was dropped before it sounded: a question cut in two by a pause,
    # 「今天几号？」 / 「星期几？」) -> a note next to this turn says those words are unanswered and both are to be
    # answered (UNANSWERED_NOTES). Off = as before. (V22 acceptance dev dH02: only the weekday was answered.)
    unanswered_note: bool = False
    # The history ends with a reply of hers the user cut off and the user's words since (cascade brain only): the request
    # carries ``cut_switch`` and the worker adds a note "answer what they say now, do not finish or repeat the cut
    # reply" when those words carry more than a pause / "go on" (brain/cut_switch.py). Off = as before. (V22 acceptance
    # test tA01: 「等等，那三星呢？」 over a news announcement -> the old result read to the end, Samsung not looked up.)
    cut_switch_note: bool = False
    # A generation that starts over - a later clause says its first clause again (Qwen3.8 wrote whole replies twice,
    # core/repeat_cut.py) - is cancelled there; nothing from that clause on is spoken (event response.repeat_cut).
    repeat_cut: bool = False
    # first (as before): a later clause equal to the first clause; opening: a later run of clauses equal to the opening
    # (first clauses up to 12 characters) - 「Yes,」 is too short alone (v22 r3: English announcements said twice)
    repeat_cut_mode: str = "first"
    barge_in_ms: float = 700.0          # sustained user speech while speaking -> interrupt
    overlap_decision_ms: float = 1200.0  # controller-enforced deadline from user onset
    aizuchi_conf: float = 0.5
    first_fragment_tokens: int = 8
    max_new_tokens: int = 96
    sampling: dict[str, Any] = field(default_factory=lambda: {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.05, "no_repeat_ngram_size": 4})
    chunk_ramp: tuple[int, ...] = (5, 10, 20)
    # Optional shorter TTS chunk ramp used only when the client explicitly advertises playback prebuffer_ms >=
    # chunk_ramp_min_prebuffer_ms in session.update.audio.output (protects 0-prebuffer Desktop clients).
    chunk_ramp_buffered: tuple[int, ...] | None = None
    chunk_ramp_min_prebuffer_ms: int = 180
    # Move per-minute clock line from System Message #0 into the per-turn reminder (after conversation history)
    # so long companion sessions keep their vLLM KV/Mamba prefix cache intact across minute boundaries.
    clock_in_reminder: bool = False
    # Several emotions in one sentence (tts/multi_emotion.py, internal architecture): "clause" = an
    # independent TTS request per clause (default, unchanged); "continue" = each clause continues its sentence
    # (tts_sentence_style "turn" | "line"); "sticky" = the first clause's emotion for the whole sentence.
    tts_sentence_mode: str = "clause"
    tts_sentence_style: str = "turn"
    final_ack_timeout_s: float = 2.0
    resume_window_ms: float = 300.0      # user resumes right after turn_end -> merge turn
    # Pause take-over guard: smart-turn calls Japanese mid-sentence pauses complete, so the candidate turn is
    # transcribed by the overlap worker and a linguistically incomplete utterance (turn/incomplete.py) holds the
    # reply's audio for incomplete_hold_ms; if the user resumes meanwhile the reply is cancelled before audio.
    incomplete_probe: bool = True
    incomplete_hold_ms: int = 1800
    incomplete_probe_timeout_ms: int = 700
    # V26 M-A1.3: sleep min(0.05, remaining) instead of fixed 0.05 s steps in _await_hold (eliminates 0-49 ms wakeup
    # overshoot on held turns while rechecking until / epoch every <=50 ms). False = V25 fixed 50 ms polling.
    hold_precise_sleep: bool = False
    # ---- turn-taking on a dedicated ASR worker ("new ear", internal architecture). Every key below
    # defaults to the behaviour before it existed; configs/pipeline/ears_qwen3asr.yaml sets the recommended values.
    # Who transcribes full turns for the history / the page: "main" (the reply worker, as before), "overlap" (the
    # overlap socket, i.e. the ASR worker when it is wired there) or a worker socket path.
    transcriber: str = "main"
    # input_language=auto: send language="auto" to the ASR for overlap phrases, the incompleteness probe and a
    # non-main transcriber, and use the language the ASR reports to pick the ja / zh word lists and rules.
    asr_auto_language: bool = False
    # Judge overlap speech on all audio since the first onset of the overlap episode (VAD splits one short
    # utterance into fragments); fragments closer than overlap_merge_gap_ms belong to one episode, at most the last
    # overlap_accum_cap_s seconds are sent.
    overlap_accumulate: bool = False
    overlap_merge_gap_ms: float = 600.0
    overlap_accum_cap_s: float = 3.0
    # 100% zero-training runtime switch: disables all self-trained components (eou_textclf, overlap_textclf,
    # style_tagger, fine-tuned TTS LoRAs) so the entire duplex pipeline runs strictly on public off-the-shelf
    # open-source pretrained checkpoints + deterministic runtime rules.
    zero_train: bool = False
    # Backchannel / interrupt decision (turn/overlap.py OverlapJudge: lists, trained model, thresholds); {} = the
    # original word-list rule.
    overlap_judge: dict[str, Any] = field(default_factory=dict)
    # A turn_end while busy that arrives while an overlap classification is still running waits this long for it
    # (a short backchannel's own turn_end often comes before the phrase result); 0 = decide at once (as before).
    overlap_turn_end_wait_ms: float = 0.0
    # Also absorb the turn_end of a short episode whose latest decision was "ignore" (e.g. a lone 「えー」).
    overlap_absorb_ignore: bool = False
    overlap_absorb_max_s: float = 1.6
    # Incompleteness probe: trained classifier on the transcript (turn/textclf.py, task eou; the rule in
    # turn/incomplete.py is the fallback when it cannot be loaded), its threshold override, and the audio / token
    # budget of the probe transcription.
    incomplete_model: str | None = None
    incomplete_threshold: float | None = None
    # English transcripts at the probe (Latin only, >= 3 letters, ASR language en, no ja / zh session prior) use the
    # incomplete_model's half of this language (en) with its own threshold (incomplete_threshold does not apply) and
    # pause_policy.release_table_en (None = off: they use the Japanese half, as before)
    incomplete_latin_language: str | None = None
    # Text vote on ending a turn (None = off). When an endpoint candidate starts (speech_stopped) the turn's audio so
    # far is transcribed once; if its language is in ``langs`` (English only: incomplete_latin_language routing) and the
    # incomplete_model calls it finished (p(unfinished) < ``threshold``), the turn ends as soon as smart-turn has said
    # "wait" and the silence reaches ``floor_ms`` (turn_end reason text_vote). Bound to the turn start, input revision,
    # last voiced sample and session epoch of the transcribed audio. ``shadow_langs``: the same computed and logged only
    # (turn.vote with would_end_at), never acted on. Keys: langs [en], shadow_langs [], floor_ms 640, threshold .05,
    # shadow_threshold (= threshold), timeout_ms 600.
    turn_vote: dict[str, Any] | None = None
    incomplete_tail_s: float = 3.0
    incomplete_max_tokens: int = 24
    # The incompleteness probe takes the turn vote's transcript instead of asking the ear again when that vote is bound
    # to the ending turn (same turn start, input revision, last voiced sample and epoch: the same speech, without the
    # trailing silence / pre-roll the probe's own slice has). Falls back to its own call on a mismatch, a failed vote or
    # the probe's timeout; turn.probe gains source vote | fresh. False = the probe always transcribes (as before).
    incomplete_probe_reuse_vote: bool = False
    # Pause handling v2 (turn/pause_policy.py, internal architecture): release silence as a function of
    # the classifier's probability, silent cancel of a reply that has no audio out when the user resumes. {} = off
    # (the binary incomplete_hold_ms gate above).
    pause_policy: dict[str, Any] = field(default_factory=dict)
    # End-of-turn model per language (turn/voxturn.py, internal architecture): {voxturn: {socket, languages,
    # complete_threshold, recheck_interval_ms, timeout_ms[, cooldown_s]}}. Turns of a session in one of ``languages``
    # (input_language, or auto with that session prior) are judged by the VoxTurn worker at its own threshold and
    # re-check interval; every other turn, and a judgement the worker cannot answer, by smart-turn as before. turn.end
    # gains turn_model / threshold (turn.score: turn_model). None / {} = off (events exactly as before).
    turn_model: dict[str, Any] | None = None
    # ---- turn-taking latency & cancellation tuning
    # state-machine.md). Every key defaults to the behaviour before it existed; configs/pipeline/desk.yaml sets them.
    # D1: a "backchannel" utterance with more voiced speech than this is not absorbed at its turn_end: the reply is
    # cancelled and the utterance becomes a turn (None = no limit, as before).
    overlap_absorb_backchannel_max_s: float | None = None
    # D2: before a reply's first audio frame goes out, wait while the endpoint is in onset_candidate / speaking (the
    # user is starting to talk) for at most this long; speech_started then cancels the unsent reply (0 = off).
    first_audio_onset_wait_ms: float = 0.0
    # D3: the user starts talking (speech_started) less than this long after the first audio of the reply to their
    # latest turn went out: cancel it at once, without barge_in_ms and the classifier (0 = off) ...
    fresh_reply_yield_ms: float = 0.0
    # ... and such a reply that had played less than this many seconds stays out of the history, so the two user
    # utterances reach the model as one turn (as after a silent cancel).
    fresh_reply_drop_s: float = 0.6
    # ... and a guard against the echo loop (the reply's own leaked audio starts the "user" speech, the reply is
    # withdrawn, the next one too): a D3 yield is a miss when no turn follows within fresh_reply_verify_s (while the
    # user is still in that utterance the window waits for it to close), when the
    # turn has less than fresh_reply_min_speech_ms of voiced speech, or when its transcript is empty / unclear / the
    # withdrawn reply's own words; after fresh_reply_max_misses misses in a row D3 is off for the rest of the session
    # (0 = no guard). A missed reply's text goes back into the history and the page shows it as withdrawn.
    fresh_reply_max_misses: int = 0
    fresh_reply_verify_s: float = 3.0
    fresh_reply_min_speech_ms: float = 600.0
    # D4: after a backchannel / ignore decision, classify the episode's accumulated audio again every this many ms of
    # further voiced speech, and once more when the speech stops (0 = one decision per segment, as before) ...
    overlap_rejudge_ms: float = 0.0
    # ... and the overlap deadline counts voiced time in the episode (gaps up to overlap_merge_gap_ms belong to it)
    # instead of requiring one unbroken run of voiced frames since the onset; when the episode's latest decision is a
    # backchannel the deadline is overlap_deadline_backchannel_ms (None = overlap_decision_ms).
    overlap_deadline_accumulate: bool = False
    overlap_deadline_backchannel_ms: float | None = None
    # A turn_end while busy cancels the reply without waiting on the uplink path for the browser's final ack (the
    # ack arrives on the same WebSocket loop that feeds the uplink, so waiting there always ran into
    # final_ack_timeout_s); the new turn starts once the ack is in. False = wait inline (as before).
    interrupt_nowait: bool = False
    # The stop button (response.cancel while she is speaking) cancels the reply like a barge-in with wait=False: the
    # client is told and the workers stopped, the final ack is awaited in a task. Waiting inline (False, as before)
    # held the WebSocket loop that carries both the ack and the microphone, so every stop took final_ack_timeout_s
    # (2 s) during which the user's next words were not processed. With interrupt_nowait as well, a turn that ends while
    # that settlement is still running starts after it (the stopped reply's history entry goes first).
    client_cancel_nowait: bool = False
    # The page's stop button with client_cancel_nowait off: how long (s) the inline wait for the page's final ack
    # lasts. That ack comes in on the serial /ws loop the wait holds (serving/app.py), so it cannot arrive before the
    # wait ends: 0 settles at once with the same outcome as the timeout (playback unknown; the history keeps what the
    # last progress ack reported) and frees the loop ~2 s sooner. Only the page's response.cancel (the protocol event,
    # with its instance_id) uses it: the OpenAI Realtime adapter's final ack comes from a task of its own (truncate
    # grace / virtual playback clock) that the inline wait does see, so its stop keeps final_ack_timeout_s.
    # None = final_ack_timeout_s (as before).
    client_cancel_ack_wait_s: float | None = None
    # Turn-end trace (log only, no decision changes): a turn.score event per smart-turn judgement (turn start, sample
    # position, silence so far, probability, threshold, end / wait / too_short); turn.end gains the last judgement's
    # probability (also for max_wait), the end of the last voiced frame and the threshold; turn.probe gains the
    # language and probability on the old probe path too. False = the events exactly as before.
    turn_trace: bool = False
    # D7: ms of the audio before the VAD onset (from the uplink ring buffer) prepended to the turn audio given to the
    # brain / probe / transcriber, and to the overlap phrase sent to the ear (0 = off; the onset frame itself and
    # everything before it were dropped).
    turn_preroll_ms: float = 0.0
    overlap_preroll_ms: float = 0.0
    # ---- turn-taking e2e tuning
    # turn-taking-new-ear.md section 10). Defaults = the behaviour before; configs/pipeline/desk.yaml sets them.
    # Echo filter on the overlap path: an overlap phrase whose transcript is mostly the text the assistant has played
    # (the current reply up to the acknowledged position + overlap_echo_ahead_s, and a reply that ended less than
    # overlap_echo_prev_s ago; turn/echo.py) is decision "echo": no interrupt, no overlap deadline, re-judged by D4
    # like a backchannel, and its own turn_end forms no turn. Not echo: fewer than overlap_echo_min_chars
    # characters, a short question (？, at most overlap_echo_question_chars characters: the user repeating a word
    # back), a phrase that started before any reply was audible. A phrase that is mostly echo but ends in at least
    # overlap_echo_residual_chars characters after its last echo block is judged on those characters (the user
    # talking over the echo). An echo-judged utterance with more than overlap_echo_tail_ms of voiced speech after the last echo
    # judgement is a turn after all. A short turn (at most overlap_echo_turn_max_s voiced) that started while a reply
    # was audible but got no overlap decision (the reply's last syllables) is checked once more on the ear; echo ->
    # its reply is dropped before any audio and the turn leaves the history.
    overlap_echo_filter: bool = False
    # Latin-script transcripts are compared word by word (turn/echo.py echo_match_words), not letter by letter: with
    # letters an English 「Stop.」 matched any English reply (False = letters, as before)
    overlap_echo_latin_words: bool = False
    # V26 M-B3.4b: non-Latin phrases of at most this many normalised characters must match the reply as one contiguous
    # substring to count as echo (0 = off, matching V25). Prevents scattered 2-char hits from swallowing 「あのごめん」.
    overlap_echo_cjk_short_chars: int = 0
    overlap_echo_share: float = 0.5
    overlap_echo_min_chars: int = 3
    overlap_echo_residual_chars: int = 4
    overlap_echo_question_chars: int = 8
    overlap_echo_ahead_s: float = 1.0
    overlap_echo_prev_s: float = 3.0
    overlap_echo_tail_ms: float = 600.0
    overlap_echo_turn_max_s: float = 2.0
    # D3 echo guard, refined: a turn after a D3 yield with less than fresh_reply_min_speech_ms of voiced speech is
    # not a miss by its length alone: its transcript decides (empty / unclear / echo of the withdrawn reply, or fewer
    # than fresh_reply_short_min_chars characters = miss; a short real continuation such as 「故事。」 = a normal
    # yield). False = the length alone decides (as before).
    fresh_reply_short_by_transcript: bool = False
    fresh_reply_short_min_chars: int = 2
    # D3 off for the session at the first echo evidence: an overlap phrase judged echo (overlap_echo_filter), or a D3
    # miss whose transcript is the withdrawn reply's own words. Without echo cancellation D3 otherwise withdrew the
    # first replies of every session (the leaked first syllables start "user speech" within its window) until
    # fresh_reply_max_misses misses in a row. False = only the miss count switches it off (as before).
    fresh_reply_off_on_echo: bool = False
    # Short-utterance language prior (input_language auto): a whole-turn transcription of at most
    # asr_short_prior_max_s seconds that came out as at most asr_short_prior_max_chars characters in another
    # language than this session's recent longer user turns (at least asr_short_prior_long_s of audio or
    # asr_short_prior_long_chars characters; majority of the last asr_short_prior_turns, the latest on a tie) is
    # transcribed again in that language and the result in that language is used (asr/prior.py). Sent to a cascade
    # brain as the optional request field ``asr_prior`` (older workers ignore it). False = off.
    asr_short_prior: bool = False
    # V27-3: duration basis for asr_short_prior (<= max_s) and session_prior (>= long_s):
    #   "audio"  = V26 default (whole turn buffer including preroll + trailing silence)
    #   "speech" = voiced speech duration (ev.speech_ms / 1000, fallback voiced_span)
    asr_prior_measure: str = "audio"
    # V26 M-B3.1: short overlap audio (<= asr_short_prior_max_s) in auto mode sends the trusted session language prior
    # to the overlap ASR worker instead of "auto", avoiding cross-script mis-transcriptions ("uh-huh" -> "ああ").
    overlap_asr_prior: bool = False
    asr_short_prior_max_s: float = 1.2
    asr_short_prior_max_chars: int = 2
    asr_short_prior_long_s: float = 1.5
    asr_short_prior_long_chars: int = 5
    asr_short_prior_turns: int = 3
    pending_pcm_limit_s: float = 2.0     # back-pressure (bookkeeping only; TTS prefetch = 1 clause)
    max_turn_s: float = 60.0
    endpoint: EndpointConfig = field(default_factory=EndpointConfig)
    turn_audio_dir: str | None = None    # where to dump per-turn user audio for transcription/eval
    # Agent harness (tools, task ledger, notifications; harness/runtime.py HarnessConfig). Off unless
    # ``enabled: true``; when off the controller behaves exactly as without this field.
    harness: dict[str, Any] = field(default_factory=dict)
    # earfix (internal architecture, core/earfix_link.py): recover misheard proper nouns in what a cascade brain
    # reads, through the earfix worker. {} / enabled false = off (requests and history exactly as before).
    earfix: dict[str, Any] = field(default_factory=dict)
    # Resume after a false interruption (core/resume.py, internal architecture): an interrupted audible reply is held
    # and, once the user's turn has closed, either spoken on from the cut clause or dropped. {} / enabled false = off
    # (every interruption cancels the reply as before).
    resume: dict[str, Any] = field(default_factory=dict)
    # Addressee gate (internal architecture, core/addressee_hooks.py): is the user's turn said to her? Voice
    # (CAM++) + content judge on the local LLM, checked before a reply's first audio. {} / enabled false = off.
    addressee: dict[str, Any] = field(default_factory=dict)
    # Corrections of a misheard word (internal architecture, core/repair_hooks.py, repair/): 「杉树的杉」 -> the pending
    # request is corrected and re-issued. Needs harness + earfix. {} / enabled false = off (exactly as before).
    repair: dict[str, Any] = field(default_factory=dict)
    # Content over her reply (internal architecture, core/overlap2_hooks.py): absorbed utterances are looked at
    # again with the context (second look), pieces cut by a pause are joined, short utterances that are not
    # closed-class backchannels stop her until the turn decides. {} / enabled false = off.
    overlap2: dict[str, Any] = field(default_factory=dict)
    # Tool calls wait for the pause guard (internal architecture, core/tool_gate.py): read-only / write classes,
    # the gate in front of every tool round of a user reply. {} / wait_release off = off (exactly as before).
    tools: dict[str, Any] = field(default_factory=dict)
    # Use _held['prefix'] / played clauses when _addr_her_prev inspects a _resume_hold dict (fixes missing 'text' key).
    addressee_held_prev_fix: bool = True
    # Deterministic spoken output hygiene: strip Markdown formatting (**bold**, `code`, bullet prefixes) before TTS
    # without altering tool calls or non-TTS text. Default False preserves byte-identical existing behavior.
    strip_markdown_for_tts: bool = False
    # Grace window (s) after natural playback completion in which a backchannel judged during playback is still
    # absorbed instead of escaping into a standalone turn when playback.settled races ahead of speech_stopped.
    # Default 0.0 preserves byte-identical existing product behavior; enable explicitly in config (e.g. 0.35).
    tail_backchannel_grace_s: float = 0.0
    # M4 thinking-safe duplex guards (default off for byte-identical legacy behavior):
    # - thinking_safe_overlap: decouple active playback (rendered < sent) from silent thinking/tool waits so
    #   _ovl_episode never pre-accumulates during silent gen_state and post-receipt silence does not deadlock in "body".
    # - thinking_safe_min_speech_ms: when > 0, avoid instant-killing in-flight tool/unvoiced responses on speech_started
    #   and drop sub-threshold transient noises (< min_speech_ms) at turn_end without aborting in-flight read-only tools.
    # - empty_gen_retries: bounded safe retries (0 = off) when a non-cancelled user reply ends with zero text and tools.
    thinking_safe_overlap: bool = False
    thinking_safe_min_speech_ms: float = 0.0
    empty_gen_retries: int = 0
    # Opt-in Proactive Relational Companion & Conversational UX (strictly off by default so benchmarks stay untouched).
    benchmark_mode: bool = False
    conversational_ux: dict[str, Any] = field(default_factory=dict)
    proactive_companion: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.asr_prior_measure not in ("audio", "speech"):
            raise ValueError(f"controller.asr_prior_measure: audio | speech, not {self.asr_prior_measure!r}")
        if not isinstance(self.strip_markdown_for_tts, bool):
            raise ValueError(f"controller.strip_markdown_for_tts must be bool, got {self.strip_markdown_for_tts!r}")
        if self.tail_backchannel_grace_s < 0:
            raise ValueError(f"controller.tail_backchannel_grace_s must be >= 0, got {self.tail_backchannel_grace_s!r}")
        if not isinstance(self.thinking_safe_overlap, bool):
            raise ValueError(f"controller.thinking_safe_overlap must be bool, got {self.thinking_safe_overlap!r}")
        if self.thinking_safe_min_speech_ms < 0:
            raise ValueError(f"controller.thinking_safe_min_speech_ms must be >= 0, got {self.thinking_safe_min_speech_ms!r}")
        if isinstance(self.empty_gen_retries, bool) or self.empty_gen_retries < 0:
            raise ValueError(f"controller.empty_gen_retries must be int >= 0, got {self.empty_gen_retries!r}")


_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_BOLD_ITALIC_RE = re.compile(r"\*\*\*([^\n*]+?)\*\*\*")
_MD_BOLD_RE = re.compile(r"\*\*([^\n*]+?)\*\*|__([^\n_]+?)__")
_MD_ITALIC_RE = re.compile(r"(?<![\*\d])\*(?!\s)([^\n*]+?)(?<!\s)\*(?![\*\d])")
_MD_CODE_RE = re.compile(r"`+([^`]+)`+")
_MD_BIARROW_RE = re.compile(r"\s*(?:↔|<->)\s*")
_MD_ARROW_RE = re.compile(r"\s*(?:→|-{1,2}>)\s*")
_MD_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def clean_spoken_markdown(text: str) -> str:
    """Deterministically remove visual Markdown formatting for natural TTS delivery.

    Domain-agnostic and safe on negative numbers (``-5``), arithmetic (``2 * 3``), emails, and internal control tokens (``###STOP###``).
    """
    if not text:
        return text
    s = _MD_HEADING_RE.sub("", text)
    s = _MD_BULLET_RE.sub("", s)
    s = _MD_BOLD_ITALIC_RE.sub(r"\1", s)
    s = _MD_BOLD_RE.sub(lambda m: m.group(1) if m.group(1) is not None else (m.group(2) or ""), s)
    s = _MD_ITALIC_RE.sub(r"\1", s)
    s = _MD_CODE_RE.sub(r"\1", s)
    # Apply bidirectional arrows BEFORE unidirectional arrows so "<->" never becomes "< to ".
    s = _MD_BIARROW_RE.sub(" and ", s)
    s = _MD_ARROW_RE.sub(" to ", s)
    s = _MD_MULTI_SPACE_RE.sub(" ", s)
    return s.strip()


class DuplexController(HarnessHooks, AudioBrainHooks, ResumeHooks, AddresseeHooks, RepairHooks, Overlap2Hooks,
                       ToolGateHooks, CompanionHooks, CanvasHooks):
    # class defaults: instances built without __init__ (tests) have no brain registry and the config persona
    earfix_link: Any = None
    persona_id: str | None = None
    brain_id: str | None = None
    brain_tools: bool = True
    brain_reason_tool: bool = True
    brain_spoken_time: bool = False
    _tws_active: dict[str, Any] | None = None
    persona_provider: Any = None
    _turn_model: Any = None          # controller.turn_model (turn/voxturn.TurnModelConfig); None = off
    turn_model_router: Any = None

    def __init__(self, cfg: ControllerConfig, sink: OutputSink, understand: UnderstandClient,
                 overlap: UnderstandClient | None, tts: TtsClient, silero: Callable[[np.ndarray], float],
                 smart_turn: Callable[[np.ndarray], float] | None, instance_id: str, clock: Callable[[], float] = time.monotonic,
                 director: StyleDirector | None = None, tts_multi: TtsClient | None = None,
                 harness: HarnessRuntime | None = None, word_layer: Any = None,
                 turn_model_client: Any = None,
                 tts_lora_modes: Any = None,
                 tts_base_capable: tuple[bool, bool] | None = None):
        self.cfg = cfg
        self._base_reference_audio: str | None = cfg.reference_audio
        self._base_reference_text: str | None = cfg.reference_text
        self._base_voices: dict[str, dict[str, Any]] = copy.deepcopy(cfg.voices or {})
        self.cfg.voices = copy.deepcopy(self._base_voices)
        self.sink = sink
        self.understand = understand
        self.overlap = overlap
        self.tts = tts
        # Multilingual voice (unified multi-LoRA or Fish S2-Pro base) for clauses that are not Japanese;
        # None = everything goes to ``tts``.
        self.tts_multi = tts_multi
        self._tts_lora_modes: frozenset[str] = (
            frozenset(str(m).strip().lower() for m in tts_lora_modes if str(m).strip())
            if tts_lora_modes else frozenset({"ja"})
)
        self._tts_primary_has_base: bool = (
            bool(tts_base_capable[0]) if tts_base_capable is not None else (tts_multi is tts)
)
        self._tts_multi_has_base: bool = (
            bool(tts_base_capable[1]) if tts_base_capable is not None else (tts_multi is tts)
)
        self._tts_active: TtsClient = tts   # the client the in-flight synthesis request was sent to
        self._readings = Readings(self.cfg.tts_readings)
        self._readings_by_lang = {
            lang: Readings(tbl) for lang, tbl in (self.cfg.tts_readings_by_lang or {}).items() if tbl
        }
        self._multi_style = MultilingualStyle.from_config(self.cfg.tts_multilingual_style)
        self.silero = silero
        self.smart_turn = smart_turn
        self.clock = clock
        self.session = Session(instance_id=instance_id)
        if cfg.history_token_budget <= 0:
            raise ValueError(f"controller.history_token_budget must be > 0, got {cfg.history_token_budget!r}")
        self.session.history_token_budget = int(cfg.history_token_budget)
        if cfg.ear_language is not None and cfg.ear_language not in ("ja", "zh", "en"):
            raise ValueError(f"controller.ear_language must be None, ja, zh, or en, got {cfg.ear_language!r}")
        if cfg.continuation_note not in ("default", "localized", "none"):
            raise ValueError(f"controller.continuation_note must be default, localized, or none, "
                             f"got {cfg.continuation_note!r}")
        describe = getattr(silero, "describe", None)
        if callable(describe):
            self.session.log("vad.mode", **describe())     # which VAD this session runs (turn/silero.py build_vad)
        self.session.interrupted_suffix = str(cfg.history_interrupted_suffix or "")
        if cfg.persona_isolation not in ("off", "fence", "drop_assistant"):
            raise ValueError(f"controller.persona_isolation must be off, fence or drop_assistant, "
                             f"got {cfg.persona_isolation!r}")
        self.session.persona_isolation = cfg.persona_isolation
        self.director: StyleDirector = director or build_director(cfg.style_director, cfg.default_emotion)
        self._style_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="style-dir")
            if cfg.style_dedicated_executor else None
)
        self._turn_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn-score")
            if cfg.async_turn_score else None
)
        self._turn_score_task: asyncio.Task[None] | None = None
        self._endpoint_lock: asyncio.Lock = asyncio.Lock()
        self._gpu_qos_tok: int = 0
        self._tts_qos_busy: bool = False
        self._loop_lag_max_ms: float = 0.0
        self._uplink_tick_count: int = 0
        if cfg.local_gpu_qos:
            from alicization.harness.llm_gate import GATE
            GATE.enable_local_gpu_qos(True)
        self._prime_task: asyncio.Task[None] | None = None
        self._prime_rid: str | None = None
        self._prime_client: UnderstandClient | None = None
        self._prime_last_sig: tuple[Any, ...] | None = None
        self._last_persona_sent: tuple[str, str, str | None, str] | None = None
        self._last_persona_rev: int | None = None      # harness prompt_rev the cached persona was composed at
        # the last prime sent (its status: inflight / done / cancelled / skipped / error), until the next user turn's
        # request reads it
        self._prime_sent: dict[str, Any] | None = None
        self._prime_turn_starting = False                # _start_turn between its prime cancel and _generate
        self._prime_stats: dict[str, Any] = {"n_primes": 0, "skips": {}, "match": 0, "mismatch": 0,
                                             "items_match": 0, "items_mismatch": 0, "by_trigger": {},
                                             "unwarmed": {}, "respond_n": 0, "prompt_tokens": 0,
                                             "cached_tokens": 0, "prime_prompt_tokens": 0,
                                             "prime_cached_tokens": 0}
        self._vote_handoff: dict[str, Any] | None = None   # incomplete_probe_reuse_vote: the turn_end's bound vote
        # controller.turn_model: the detector asks the router (VoxTurn for the configured languages); None = smart-turn.
        # Configs that disable acoustic end-of-turn (complete_threshold > 1.0, e.g. BBA 1.01) keep turn_model off (I3.7).
        from alicization.turn.voxturn import TurnModelConfig, TurnModelRouter
        self._turn_model = None if cfg.endpoint.complete_threshold > 1.0 else TurnModelConfig.from_config(cfg.turn_model)
        self.turn_model_router: TurnModelRouter | None = None
        if self._turn_model is not None and self._turn_model.voxturn is not None and smart_turn is not None:
            self.turn_model_router = TurnModelRouter(
                self._turn_model.voxturn, smart_turn, turn_model_client, use_voxturn=self._turn_model_voxturn,
                candidate_key=lambda: (self.detector.turn_start, self.detector.input_revision),
                st_threshold=cfg.endpoint.complete_threshold, st_recheck_ms=cfg.endpoint.recheck_interval_ms,
                route_fn=self._turn_model_route)
        # vad.word_layer (turn/word_layer.py): None / off = the plain EndpointDetector; on = a wrapper with the same
        # interface around one (the detector's own judgement is unchanged). Its wrapped detector gets the router as
        # score_fn when controller.turn_model is on (the word layer only changes the probability it is pushed).
        self.detector = build_turn_detector(cfg.endpoint, self.turn_model_router or smart_turn, word_layer,
                                            lang_fn=self._word_layer_language, preroll_ms=cfg.turn_preroll_ms)
        if word_layer is not None and getattr(word_layer, "enabled", False):
            self.session.log("vad.word_layer", **word_layer.describe())
        self.detector.trace = bool(cfg.turn_trace)
        if cfg.async_turn_score:
            inner_det = getattr(self.detector, "inner", self.detector)
            if hasattr(inner_det, "async_scoring"):
                inner_det.async_scoring = True
        self.framer = Framer(512)
        self.ring = RingBuffer(UPLINK_RATE * 120)
        self.gen_state = "idle"
        self.play_state = "idle"
        self._gen_task: asyncio.Task[None] | None = None
        self._tts_task: asyncio.Task[None] | None = None
        self._clause_queue: asyncio.Queue[tuple[ClauseRecord, bool] | None] | None = None
        self._overlap_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._turns_started: int = 0
        self._last_overlap: tuple[str, str, float] | None = None
        self._last_play_settled_at: float = -1e9
        self._hold: dict | None = None   # incompleteness probe / audio hold for the current turn
        self._tts_rid: str | None = None   # synthesis request in flight (cancelled with the pump)
        self._overlap_classify_onset: int | None = None   # onset already sent for (early) classification   # (decision, text, clock) of the last classified overlap
        self._overlap_onset_sample: int | None = None
        self._overlap_segment: list[np.ndarray] = []
        self._last_turn_end_sample: int | None = None
        self._last_turn_id: str | None = None
        self._final_ack_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._loop = asyncio.get_event_loop()
        self.metrics: list[dict[str, Any]] = []
        self.closed = False
        # the reply worker returns a transcript in done (configured, or learned from its first reply)
        self._reply_transcripts = bool(cfg.brain_transcribes and cfg.use_reply_transcript)
        if cfg.language_guard_kanji_zh_mode not in ("v1", "v2"):
            raise ValueError(f"controller.language_guard_kanji_zh_mode must be v1 or v2, "
                             f"got {cfg.language_guard_kanji_zh_mode!r}")
        if cfg.language_switch_mode not in ("suggest", "auto"):
            raise ValueError(f"controller.language_switch_mode must be suggest or auto, got {cfg.language_switch_mode!r}")
        self._reply_transcribed: set[str] = set()   # turns whose transcript came from the reply worker
        # ---- new-ear turn-taking options (all inert at their defaults)
        self._transcriber: UnderstandClient | None = None     # lazily connected when cfg.transcriber is a socket path
        self._transcriber_connected = False
        oj_cfg = dict(cfg.overlap_judge) if cfg.overlap_judge else {}
        if cfg.zero_train:
            oj_cfg["model"] = None
            cfg.tts_emotion = False
        self._judge = OverlapJudge(oj_cfg) if (oj_cfg or cfg.asr_auto_language) else None
        if self._judge is not None and self._judge.model_error:
            log.warning("overlap model not loaded (%s); using the word lists", self._judge.model_error)
        self._eou = None
        if cfg.incomplete_model and not cfg.zero_train:
            try:
                from alicization.turn.textclf import TextClassifier
                self._eou = TextClassifier.load(cfg.incomplete_model)
            except Exception as e:  # noqa: BLE001
                log.warning("incompleteness model %s not loaded (%s); using the rule", cfg.incomplete_model, e)
        self._tv = dict(cfg.turn_vote) if (cfg.turn_vote and self._eou is not None and self.overlap is not None) else None
        self._vote: dict[str, Any] | None = None
        if self._tv is not None:
            self._tv.setdefault("langs", ["en"])
            self._tv.setdefault("shadow_langs", [])
            self._tv.setdefault("floor_ms", 640.0)
            self._tv.setdefault("threshold", 0.05)
            self._tv.setdefault("timeout_ms", 600.0)
            self.detector.vote_fn = self._vote_check
        from alicization.turn.pause_policy import PausePolicy
        pp_cfg = dict(cfg.pause_policy) if cfg.pause_policy else {}
        if cfg.zero_train and pp_cfg:
            pp_cfg["acoustic"] = None
            pp_cfg.setdefault("floor_without_model", True)
        self._pp = PausePolicy.from_config(pp_cfg)   # None = W8 behaviour
        self._pp_acoustic = None
        if self._pp is not None and self._pp.acoustic and not cfg.zero_train:
            try:
                from alicization.turn.acoustic import AcousticEOU
                self._pp_acoustic = AcousticEOU.load(self._pp.acoustic["model"], self._pp.acoustic.get("onnx"))
            except Exception as e:  # noqa: BLE001
                log.warning("acoustic end-of-utterance model not loaded (%s); text only", e)
        # pause_policy.finish_check (turn/finish_check.py): a second opinion on a turn the table would hold; None = off
        self._finish_judge = None
        if self._pp is not None and self._pp.finish_check is not None:
            from alicization.turn.finish_check import FinishJudge
            self._finish_judge = FinishJudge(self._pp.finish_check)
        self._ovl_episode: dict[str, Any] | None = None   # overlap_accumulate: audio since the first onset
        self._last_overlap_speech_s = 0.0                  # speech seconds behind the latest overlap decision
        self._ovl_seq = 0                                  # classification requests, newest wins
        self._ovl_decided_seq = 0
        # ---- turnfix options (inert at their defaults)
        self._d4 = bool(cfg.overlap_rejudge_ms > 0 or cfg.overlap_deadline_accumulate)
        self._overlap_preroll = 0                          # pre-roll samples at the head of _overlap_segment
        self._settle_tasks: set[asyncio.Task[None]] = set()   # detached interrupt settlements (wait=False)
        self._cancel_settle: asyncio.Task[None] | None = None    # the stop button's settlement (client_cancel_nowait)
        self._cancel_chain: asyncio.Task[None] | None = None     # the last continuation queued behind it
        self._turn_end_pos = 0                             # uplink position of the latest turn_end (pre-roll floor)
        self._d3_off = False                               # D3 switched off for this session by the echo guard
        self._d3_misses = 0                                # consecutive D3 misses
        self._d3_watch: dict[str, Any] | None = None       # the latest D3 yield, waiting for the turn that follows
        self._d3_by_turn: dict[str, dict[str, Any]] = {}   # D3 yields waiting for that turn's transcript
        # ---- turnfix e2e round 2 (inert at their defaults)
        self._played_end: dict[str, float] = {}            # response id -> clock of its final playback ack
        self._echo_last: dict[str, Any] | None = None      # latest overlap phrase judged echo
        self._echo_dropped: set[str] = set()               # turns dropped as echo (their transcripts are not shown)
        self._last_overlap_onset: int | None = None        # onset sample of the latest overlap decision
        self._onset_clock: dict[int, float] = {}           # overlap onset sample -> clock when it was detected
        self._turn_audio_s: dict[str, float] = {}          # turn id -> seconds of turn audio
        self._turn_speech_s: dict[str, float] = {}         # turn id -> seconds of voiced speech (V27-3)
        self._user_langs: list[tuple[str, int, float]] = []   # (language, chars, dur s) of transcribed user turns
        # Brain registry (serving/brains.py): None = the single configured reply worker, as before. set_brain()
        # switches the worker of the NEXT reply; a reply keeps the worker it started on (ResponseRecord.client).
        self.brain_id: str | None = None
        self.brain_tools = True            # offer the harness tools to the current brain
        self.brain_office = True           # offer the office tools / send their results to the current brain
        self.brain_spoken_time = False     # Japanese clock line also gives the spoken form (brains.items[].spoken_time)
        # Persona chosen per session (built-in card or custom text; harness/prompting.py); None = config persona
        self.persona_provider: Any = None
        # Agent harness: None unless passed in or enabled in the config (then every hook below is skipped).
        self.harness: HarnessRuntime | None = harness
        if self.harness is None and (cfg.harness or {}).get("enabled"):
            from alicization.harness.runtime import build_runtime
            self.harness = build_runtime(cfg.harness, clock=clock)
        if self.harness is not None:
            self._harness_init()
            if cfg.prefix_prime:
                self.harness.on_prompt_change = self._on_prompt_rev   # memory block / notes moved: re-prime when idle
        self.persona_id: str | None = None
        self._resume_init()
        self._tools_init()                    # controller.tools (after _resume_init: it cross-checks the resume keys)
        self._companion_init()                # opt-in proactive companion & conversational UX (core/companion_hooks.py)
        self.earfix_link = None
        if (cfg.earfix or {}).get("enabled"):
            from alicization.core.earfix_link import EarfixLink, EarfixLinkConfig
            self.earfix_link = EarfixLink(
                EarfixLinkConfig.from_mapping(cfg.earfix), idle=self._earfix_idle,
                history=lambda: self.session.history,
                ids=lambda: (self.persona_id, self._earfix_user(), self.session.session_id))
        self._addr_init()                     # controller.addressee (None when off)
        if (cfg.repair or {}).get("enabled"):
            self._repair_init()               # controller.repair (None when off)
        self._ovl2_init()                     # controller.overlap2 (None when off)

    # ------------------------------------------------------------------ helpers
    async def _emit(self, kind: str, **fields: Any) -> None:
        ev = {"type": kind, "session_id": self.session.session_id, "instance_id": self.session.instance_id,
              "t": self.clock(), **fields}
        self.session.log(kind, **{k: v for k, v in fields.items() if k != "text"})
        await self.sink.send_event(ev)
        if self.earfix_link is not None and kind in ("input_audio_buffer.speech_started", "response.created"):
            self.earfix_link.on_activity()       # no background learn while anyone speaks; cancel a running one
        if kind == "conversation.item.transcript" and getattr(self, "_d3_by_turn", None):
            await self._d3_on_transcript(fields)

    def _state_fields(self) -> dict[str, str]:
        return {"input_state": self.detector.state.value, "gen_state": self.gen_state, "play_state": self.play_state}

    def _current_clock_line(self, lang: str) -> str | None:
        if not (self.cfg.clock_line and self.cfg.timezone):
            return None
        return time_line(datetime.now(ZoneInfo(self.cfg.timezone)), lang, spoken=self.brain_spoken_time)

    def _system_prompt_parts(self) -> tuple[str, str, list[str], str | None]:
        """(reply language, configured persona, language rule lines, clock line) of ``system_prompt``."""
        lang = self.cfg.reply_language or "ja"
        base = (self.cfg.personas or {}).get(lang) or self.cfg.persona or ""
        rules = []
        if self.cfg.language_rule:
            if lang in LANGUAGE_RULES:
                rules.append(LANGUAGE_RULES[lang])
            key = f"{lang}<-{self.cfg.input_language}"
            note = (self.cfg.input_notes or {}).get(key, INPUT_NOTES.get(key))
            if note:
                rules.append(note)
        clock = None if self.cfg.clock_in_reminder else self._current_clock_line(lang)
        return lang, base, rules, clock

    def _peek_system_prompt(self) -> str | None:
        """``system_prompt()`` without side effects (prefix prime only): with the harness, its compose from cached
        state (HarnessRuntime.peek_system_prompt); None when there is no such compose (then nothing is primed)."""
        peek = getattr(self.harness, "peek_system_prompt", None) if self.harness is not None else None
        if not callable(peek):
            return None
        lang, base, rules, clock = self._system_prompt_parts()
        return peek(base.strip(), rules, clock, lang)

    def system_prompt(self) -> str:
        """Persona for the selected reply language + language rule + current time."""
        lang, base, rules, clock = self._system_prompt_parts()
        parts = [base.strip()] if base.strip() else []
        if self.harness is not None:
            # the harness owns the layout: persona card, rules, harness rules, memory, then the clock line last
            self.harness.reply_language = lang
            return self.harness.compose_system_prompt(base.strip(), rules, clock, lang)
        if self.persona_provider is not None:
            parts = [x for x in [self.persona_provider.system_prompt(base.strip(), lang).strip()] if x]
        return "\n".join(parts + rules + ([clock] if clock else []))

    def reminder(self, *, turn_id: str | None = None, user_text: str | None = None) -> str | None:
        """The reply-language rule again, as a system turn right before the user turn: the model follows the
        language of the user's turn much more than a rule at the top of the prompt (turn/language.py)."""
        lang = self.cfg.reply_language or "ja"
        out: str | None = None
        if self.harness is not None:
            # + the memories retrieved for the recent user turns; the persona spec's reminder with a provider
            default = ((self.cfg.reminders or {}).get(lang) or REMINDERS.get(lang)) if self.cfg.language_reminder else None
            fn = self.harness.reminder
            kw: dict[str, Any] = {}
            if turn_id is not None or user_text is not None:
                from alicization.harness.runtime import _accepts
                if turn_id is not None and _accepts(fn, "turn_id"):
                    kw["turn_id"] = turn_id
                if user_text is not None and _accepts(fn, "user_text"):
                    kw["user_text"] = user_text
            out = fn(lang, default, **kw) if kw else fn(lang, default)
        elif self.cfg.language_reminder:
            if self.persona_provider is not None and hasattr(self.persona_provider, "reminder"):
                out = self.persona_provider.reminder(lang, None) or (self.cfg.reminders or {}).get(lang) or REMINDERS.get(lang)
            else:
                out = (self.cfg.reminders or {}).get(lang) or REMINDERS.get(lang)
        if self.cfg.clock_in_reminder:
            clk = self._current_clock_line(lang)
            if clk:
                out = f"{out}\n{clk}" if out else clk
        return out

    def set_client_prebuffer_ms(self, prebuffer_ms: int | float | None) -> None:
        """Record the client's reported playback start prebuffer (ms) from session.update.audio.output."""
        if prebuffer_ms is None:
            self._client_prebuffer_ms: int | None = None
            return
        if isinstance(prebuffer_ms, bool) or not isinstance(prebuffer_ms, (int, float)):
            return
        if isinstance(prebuffer_ms, int):
            val = prebuffer_ms
        else:
            try:
                fval = float(prebuffer_ms)
            except (OverflowError, ValueError):
                return
            if not math.isfinite(fval):
                return
            val = int(fval)
        if 0 <= val <= 5000:
            self._client_prebuffer_ms = val

    def _effective_chunk_ramp(self) -> tuple[int, ...]:
        """Use shorter chunk_ramp_buffered only when client explicitly reported sufficient playback prebuffer."""
        buf_ramp = getattr(self.cfg, "chunk_ramp_buffered", None)
        pre_ms = getattr(self, "_client_prebuffer_ms", None)
        min_ms = int(getattr(self.cfg, "chunk_ramp_min_prebuffer_ms", 180))
        if buf_ramp and pre_ms is not None and pre_ms >= min_ms:
            return tuple(buf_ramp)
        return self.cfg.chunk_ramp

    def _persona_guard_payload(self, lang: str) -> dict[str, Any]:
        """Deterministic boundary & identity guard payload for ``controller.persona_guard``."""
        from alicization.brain.persona import guard_boundary_reminders
        prov = self.persona_provider or (self.harness.prompt_provider if self.harness is not None else None)
        char_name = None
        if prov is not None:
            cn = getattr(prov, "character_name", None)
            char_name = cn() if callable(cn) else cn
            if not char_name:
                char_name = getattr(prov, "label", None)
        if prov is not None and callable(getattr(prov, "guard_boundary_reminders", None)):
            bmap = prov.guard_boundary_reminders(lang)
        else:
            bmap = guard_boundary_reminders(None, lang, name=char_name if isinstance(char_name, str) else None)
        id_rem = None
        if prov is not None and callable(getattr(prov, "identity_reminder", None)):
            id_rem = prov.identity_reminder(lang)
        names: list[str] = []
        inner = getattr(prov, "provider", prov)
        spec = getattr(inner, "spec", None)
        if spec is not None and hasattr(spec, "names"):
            names = list(spec.names)
        elif isinstance(char_name, str) and char_name.strip():
            names = [char_name.strip()]
        return {"boundary_reminders": bmap, "identity_reminder": id_rem, "names": names}

    def _persona_guard_note(self, user_text: str, lang: str) -> str | None:
        if not user_text:
            return None
        from alicization.turn.boundaries import boundary_topics
        from alicization.turn.identity import is_identity_question
        pg = self._persona_guard_payload(lang)
        notes: list[str] = []
        bmap = pg.get("boundary_reminders") or {}
        for tp in boundary_topics(user_text):
            line = bmap.get(tp)
            if line:
                notes.append(str(line))
        if is_identity_question(user_text, pg.get("names") or ()) and pg.get("identity_reminder"):
            notes.append(str(pg["identity_reminder"]))
        return "\n".join(notes) if notes else None

    # ------------------------------------------------------------------ brain / persona selection (desk)
    def set_brain(self, brain_id: str, client: UnderstandClient, *, brain_transcribes: bool,
                  tools: bool = True, office: bool = True, spoken_time: bool = False,
                  reason_tool: bool = True,
                  audio: AudioBrainSettings | None = None, copilot: Any = None) -> None:
        """Send the next reply to ``client`` (another resident brain worker). The reply in progress keeps its
        worker; history, memory and persona are untouched. ``brain_transcribes`` replaces the config's value for
        this brain: a cascade brain returns the turn's transcript in ``done``, an audio brain does not (the turn is
        then transcribed by the configured transcriber, the ear). ``audio`` / ``copilot``: an audio brain's
        co-pilot, persona profile and guards (core/audio_brain.py; ``copilot`` = the co-pilot worker's client or an
        async function returning it); None = none, as before."""
        self.understand = client
        self._cancel_prefix_prime()
        self._last_persona_sent = None
        self.brain_id = brain_id
        self.brain_tools = bool(tools)
        self.brain_office = bool(office)
        self.brain_reason_tool = bool(reason_tool)
        self.brain_spoken_time = bool(spoken_time)
        self._reply_transcripts = bool(brain_transcribes and self.cfg.use_reply_transcript)
        self._ab_apply(audio, copilot)
        if self.harness is not None:
            # think (controller.harness.reason) only for a cascade brain with tools and reason_tool enabled
            self.harness.reason_offered = bool(tools) and bool(reason_tool) and self.brain_ab is None
        ab_log = {} if self.brain_ab is None else {"audio_brain": {
            "copilot": (self.brain_ab.copilot or {}).get("mode") if self._ab_copilot_connect else None,
            "persona_profile": self.brain_ab.persona_profile, "identity_guard": self.brain_ab.identity_guard,
            "echo_guard": bool(self.brain_ab.echo_guard)}}
        self.session.log("brain.selected", brain=brain_id, brain_transcribes=bool(brain_transcribes), tools=bool(tools),
                         office=bool(office), spoken_time=bool(spoken_time), **ab_log)

    def set_persona(self, provider: Any, persona_id: str | None = None) -> None:
        """Persona section of the system prompt + per-turn reminder from ``provider`` (``system_prompt(base, lang)``,
        ``reminder(lang, memory)``) from the next request on; None returns to the configured persona."""
        self.persona_provider = provider
        self._cancel_prefix_prime()
        self._last_persona_sent = None
        self.persona_id = persona_id
        self.session.current_persona_id = persona_id
        cn = getattr(provider, "character_name", None) if provider is not None else None
        cn = cn() if callable(cn) else cn
        self.session.current_persona_name = (cn or getattr(provider, "label", None) or persona_id) if provider is not None else persona_id
        if self.harness is not None:
            self.harness.persona_id = persona_id
            if provider is not None:
                self.harness.prompt_provider = provider
                if hasattr(self.harness, "on_persona_changed"):
                    self.harness.on_persona_changed()     # session notes: a pass in flight for the previous persona goes
        self._companion_on_persona_changed(persona_id, provider)
        self.session.log("persona.selected", persona=persona_id)

    def set_voice_overrides(self, overrides: dict[str, dict[str, Any]] | None) -> None:
        """Apply active self-hosted custom voice overrides (``{lang: {reference_audio, reference_text, ...}}``).

        Starts from this session's base config so clearing an override cleanly restores the server default.
        Takes effect from the next synthesized clause without interrupting audio already playing.
        """
        base_audio = getattr(self, "_base_reference_audio", self.cfg.reference_audio)
        base_text = getattr(self, "_base_reference_text", self.cfg.reference_text)
        base_voices = copy.deepcopy(getattr(self, "_base_voices", self.cfg.voices or {}))
        self.cfg.reference_audio = base_audio
        self.cfg.reference_text = base_text
        self.cfg.voices = base_voices
        applied: dict[str, str] = {}
        for lang, ov in (overrides or {}).items():
            if not isinstance(ov, dict):
                continue
            ref_audio = ov.get("reference_audio")
            ref_text = ov.get("reference_text")
            if not (isinstance(ref_audio, str) and ref_audio and isinstance(ref_text, str) and ref_text):
                continue
            if lang == "ja":
                self.cfg.reference_audio = ref_audio
                self.cfg.reference_text = ref_text
                applied[lang] = str(ov.get("id") or ov.get("name") or "custom")
            elif lang in ("zh", "en"):
                self.cfg.voices[lang] = {"reference_audio": ref_audio, "reference_text": ref_text}
                applied[lang] = str(ov.get("id") or ov.get("name") or "custom")
        if hasattr(self, "session") and self.session is not None:
            self.session.log("voice.overrides", active=applied)

    def _ear_fixed(self) -> str | None:
        return self.cfg.ear_language

    def _ear_phrase_language(self) -> str:
        fixed = self._ear_fixed()
        if fixed is not None:
            return fixed
        if self._ear_auto():
            return "auto"
        return self.cfg.input_language if self.cfg.input_language in ("ja", "zh", "en") else "ja"

    def _input_asr_language(self) -> str:
        fixed = self._ear_fixed()
        if fixed is not None:
            return fixed
        return asr_language(self.cfg.input_language, self.cfg.reply_language or "ja")

    def _turn_asr_language(self) -> str:
        """Language for transcribing a whole user turn on an ASR worker (a cascade brain's own transcription, the
        ear): ``auto`` when the input language is not fixed (``asr_auto_language``), else ``_input_asr_language``.
        Forcing the reply language on Qwen3-ASR does not translate (Step-Audio did): Chinese speech came out as
        mixed text, a different sentence or a 160-token loop (diag-asr-notify.md 1.1-1.3, 2026-11-12)."""
        return "auto" if self._ear_auto() else self._input_asr_language()

    def _prior_duration_s(self, turn_id: str | None, fallback_audio_s: float | None = None) -> float | None:
        """Duration (s) used for short-utterance and session language priors (V27-3)."""
        if self.cfg.asr_prior_measure == "speech" and turn_id is not None:
            sp = getattr(self, "_turn_speech_s", {}).get(turn_id)
            if sp is not None:
                return sp
        if turn_id is not None and turn_id in getattr(self, "_turn_audio_s", {}):
            return self._turn_audio_s[turn_id]
        return fallback_audio_s

    def _asr_prior(self, turn_id: str | None = None) -> dict[str, Any] | None:
        """asr_short_prior: the request block for asr/prior.py (input language auto only), None when off or when this
        session has no longer user turn yet."""
        cfg = self.cfg
        if not cfg.asr_short_prior or not self._ear_auto():
            return None
        from alicization.asr.prior import session_prior
        lang = session_prior(self._user_langs, long_s=cfg.asr_short_prior_long_s,
                             long_chars=cfg.asr_short_prior_long_chars, last=cfg.asr_short_prior_turns)
        req = prior_request(lang, cfg.asr_short_prior_max_s, cfg.asr_short_prior_max_chars)
        if req is not None and cfg.asr_prior_measure == "speech" and turn_id is not None:
            sp = getattr(self, "_turn_speech_s", {}).get(turn_id)
            if sp is not None:
                req["speech_s"] = sp
        return req

    # ------------------------------------------------------------------ turn_vote (text vote on ending a turn)
    def _vote_start(self, ev: EndpointEvent) -> None:
        d = self.detector
        tail = d.turn_audio()[-int(UPLINK_RATE * self.cfg.incomplete_tail_s):]
        v = {"turn_start": d.turn_start, "rev": ev.input_revision, "last_voiced": d._last_voiced,
             "epoch": self.session.epoch, "at": ev.at_sample, "ready": False, "lang": None, "p": None, "text": "",
             "act": False, "would_end_at": None}
        if self.cfg.incomplete_probe_reuse_vote:
            v["req"] = self._ear_phrase_language()   # (the probe takes its transcript only for the same request)
        self._vote = v
        if len(tail) < UPLINK_RATE // 4:
            return
        v["task"] = asyncio.create_task(self._vote_run(v, tail))

    async def _vote_run(self, v: dict[str, Any], tail: np.ndarray) -> None:
        tv = self._tv
        try:
            req = self._ear_phrase_language()
            text, asr_lang = await asyncio.wait_for(
                self._ear(self.overlap, "transcribe", tail, req, max_new_tokens=self.cfg.incomplete_max_tokens),
                timeout=tv["timeout_ms"] / 1000.0)
        except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001 - no vote
            v["error"] = type(e).__name__
            return
        if self.cfg.incomplete_probe_reuse_vote:
            v["asr"] = (text, asr_lang)          # the ear's answer, for the incompleteness probe of this turn
        lang = self._probe_latin(text, asr_lang)
        if lang is None:
            lang = self.cfg.input_language if self.cfg.input_language in ("ja", "zh") else (
                asr_lang if asr_lang in ("ja", "zh") else ("zh" if detect_script(text) == "zh" else "ja"))
        if not text or self._eou is None or lang not in self._eou.langs:
            return
        p = self._eou.prob(text, lang)
        v.update(text=text, lang=lang, p=round(p, 4), ready=True, asr_lang=asr_lang)
        if lang in tv["langs"]:
            v["act"] = p < float(tv["threshold"])
        elif lang in tv["shadow_langs"]:
            v["shadow"] = p < float(tv.get("shadow_threshold", tv["threshold"]))

    def _vote_check(self, turn_start: int | None, rev: int, last_voiced: int | None, silence_ms: float) -> bool:
        """EndpointDetector.vote_fn: the bound vote says finished and the silence reached the floor."""
        v = self._vote
        if (v is None or not v["ready"] or v["turn_start"] != turn_start or v["rev"] != rev
                or v["last_voiced"] != last_voiced or v["epoch"] != self.session.epoch):
            return False
        if silence_ms < float(self._tv["floor_ms"]):
            return False
        if v["act"]:
            return True
        if v.get("shadow") and v["would_end_at"] is None:
            v["would_end_at"] = self.detector.position
        return False

    def _drop_vote_handoff(self) -> None:
        """incomplete_probe_reuse_vote: a handed-over vote no probe took is stopped (as _vote_log stops it when off)."""
        v, self._vote_handoff = self._vote_handoff, None
        t = v.get("task") if v is not None else None
        if t is not None and not t.done():
            t.cancel()

    def _take_vote_handoff(self, ev: EndpointEvent, merged: bool) -> dict[str, Any] | None:
        """The vote _vote_log handed over for this turn_end (same turn start and input revision), unless the turn's
        audio was joined with an earlier piece (controller.overlap2): its ending is not the voted speech then."""
        v = self._vote_handoff
        if v is None or merged or v["turn_start"] != ev.turn_start_sample or v["rev"] != ev.input_revision:
            self._drop_vote_handoff()
            return None
        self._vote_handoff = None
        return v

    def _vote_handoff_unused(self, ev: EndpointEvent) -> None:
        """The turn_end ``ev`` has been handled: a vote handed over for it that no turn took (the turn_end was
        absorbed - backchannel, ignore, echo, background veto, noise - or the turn has no probe) is stopped now, as
        _vote_log stops it when the option is off, not left busying the ear until its own timeout. A turn that starts
        once an interruption settles (interrupt_nowait, ``deferred``) takes it then."""
        v = self._vote_handoff
        if (v is not None and not v.get("deferred") and v["turn_start"] == ev.turn_start_sample
                and v["rev"] == ev.input_revision):
            self._drop_vote_handoff()

    async def _vote_log(self, ev: EndpointEvent) -> None:
        v = self._vote
        if self.cfg.incomplete_probe_reuse_vote:
            self._drop_vote_handoff()
        if v is None or v["turn_start"] != ev.turn_start_sample:
            return
        self._vote = None
        t = v.get("task")
        if (self.cfg.incomplete_probe_reuse_vote and t is not None and v["rev"] == ev.input_revision
                and v["last_voiced"] == ev.last_voiced_sample and v["epoch"] == self.session.epoch):
            # incomplete_probe_reuse_vote: this vote transcribed the ending turn's speech; the probe takes its answer
            # instead of asking the ear again (left running, it ends at the vote's own timeout)
            self._vote_handoff = v
        elif t is not None and not t.done():
            t.cancel()
        tv = self._tv or {}
        if not tv.get("shadow_langs") and v.get("lang") not in (tv.get("langs") or []):
            return                               # (no shadow languages: only votes in a language it acts on are logged)
        await self._emit("turn.vote", turn_start_sample=v["turn_start"], input_revision=v["rev"], lang=v["lang"],
                         p=v["p"], text=v["text"], acted=ev.reason == "text_vote", shadow=bool(v.get("shadow")),
                         would_end_at=v["would_end_at"], end_at=ev.at_sample, end_reason=ev.reason,
                         same_revision=v["rev"] == ev.input_revision, error=v.get("error"))

    def _probe_latin(self, text: str, asr_lang: str | None) -> str | None:
        """incomplete_latin_language: the language the probe judges this Latin-script transcript in, else None."""
        lat = self.cfg.incomplete_latin_language
        if (not lat or self._eou is None or lat not in self._eou.langs or self.cfg.input_language in ("ja", "zh")
                or not text or _CJK_ANY.search(text) or len(_LATIN_ANY.findall(text)) < 3):
            return None
        if asr_lang != lat and self.cfg.input_language != lat and self._ear_fixed() != lat:
            return None
        if self.cfg.input_language != lat and self._session_language() in ("ja", "zh"):
            return None
        return lat

    def _turn_model_voxturn(self) -> bool:
        """controller.turn_model: does the end-of-turn candidate starting now go to VoxTurn (turn/voxturn.uses_voxturn)?"""
        use, _thr, _rec = self._turn_model_route()
        return use

    def _turn_model_route(self) -> tuple[bool, float, float]:
        """controller.turn_model: (use_voxturn, complete_threshold, recheck_interval_ms) for a new candidate."""
        from alicization.turn.voxturn import resolve_voxturn_route
        il = self.cfg.input_language
        return resolve_voxturn_route(self._turn_model.voxturn, il, self._session_language() if il == "auto" else None)

    def _session_language(self) -> str | None:
        """The language of the session's recent longer user turns (asr/prior.session_prior), None without one."""
        from alicization.asr.prior import session_prior
        cfg = self.cfg
        return session_prior(self._user_langs, long_s=cfg.asr_short_prior_long_s,
                             long_chars=cfg.asr_short_prior_long_chars, last=cfg.asr_short_prior_turns)

    def _latin_session_kw(self) -> dict[str, Any]:
        """overlap_judge.latin_language on: the session language for the judge's Latin-script routing (nothing when
        off, so the call is the one before)."""
        if self._judge is None or not self._judge.latin_language:
            return {}
        return {"session_language": self._session_language()}

    def _note_user_language(self, turn_id: str, text: str) -> None:
        """Remember the language and length of a transcribed user turn (asr_short_prior)."""
        lang = text_language(text)
        if lang is None:
            return
        dur = self._prior_duration_s(turn_id, 0.0)
        self._user_langs.append((lang, len(norm_for_cer(text)), 0.0 if dur is None else dur))
        del self._user_langs[:-20]

    def _unclear_reply_override(self, lang: str) -> str | None:
        """The persona card's own "please say it again" line for ``lang`` (card field ``unclear_reply``), if any."""
        return self._persona_line("unclear_reply", lang)

    def update_languages(self, reply: str | None = None, input_language: str | None = None, *, source: str = "client",
                         notify_harness: bool = True, **why: Any) -> bool:
        """Change this session's reply / input language (None = unchanged): a session.update from the page
        (serving/app.py, ``source="client"``) or a spoken request (language_switch_mode auto, ``source="voice_request"``).
        Every later request, the language guard, the TTS routing and the translation follow cfg.reply_language. The
        session log gets ``session.language`` for a change (client changes only with language_change_log). Returns
        whether anything changed."""
        before = (self.cfg.reply_language, self.cfg.input_language)
        if reply:
            self.cfg.reply_language = reply
        if input_language:
            self.cfg.input_language = input_language
        after = (self.cfg.reply_language, self.cfg.input_language)
        if after != before and (self.cfg.language_change_log or source != "client"):
            self.session.log("session.language", source=source,
                             reply_language={"old": before[0], "new": after[0]},
                             input_language={"old": before[1], "new": after[1]}, **why)
        if notify_harness and reply and self.harness is not None:
            self.harness.set_reply_language(reply)
        return after != before

    def set_tts_emotion(self, enabled: bool) -> bool:
        """Toggle emotional TTS (LoRA + style_director tags) vs plain neutral base TTS from the next clause on."""
        want = bool(enabled)
        before = bool(self.cfg.tts_emotion)
        self.cfg.tts_emotion = want
        if want != before:
            self.session.log("session.tts_emotion", old=before, new=want)
        return want != before

    def _persona_line(self, field: str, lang: str) -> str | None:
        """A fixed line of the persona card for ``lang`` (``unclear_reply``, ``stop_reply``), if the card has one."""
        providers = [self.persona_provider]
        if self.harness is not None:
            providers.append(getattr(self.harness, "prompt_provider", None))
        for p in providers:
            fn = getattr(p, field, None)
            if callable(fn):
                text = fn(lang)
                if text:
                    return text
        return None

    @staticmethod
    def _unchecked_asr_meta(text: str, audio_s: float | None, requested: str | None) -> dict[str, Any]:
        """Log metadata (no text) for a transcript from a worker that does not check it (no ``transcript_meta``):
        what a check would have said, nothing acted on."""
        return {"language_requested": requested, "language": None, "chars": len(norm_for_cer(text)),
                "audio_s": round(audio_s, 3) if audio_s else audio_s, "retried": False,
                "degenerate": degenerate_transcript(text, audio_s), "outcome": "unchecked"}

    async def _set_unclear(self, turn_id: str, **fields: Any) -> None:
        """A user turn the ASR could not transcribe (asr/retry.py): the history gets a placeholder in the reply
        language (the model sees that something was said and not understood), memory gets nothing
        (harness_hooks._harness_on_commit skips the turn and its reply), the page shows 「（没听清）」."""
        self.session.set_transcript(turn_id, unclear_history(self.cfg.reply_language or "ja"), status="unclear")
        await self._emit("conversation.item.transcript", turn_id=turn_id, text="", status="unclear",
                         revision=self.session.history_revision, **fields)

    # ------------------------------------------------------------------ new-ear helpers (inert at default config)
    def _ear_auto(self) -> bool:
        """Send language="auto" to the ASR (the session's input language is not fixed)."""
        if self._ear_fixed() is not None:
            return False
        return bool(self.cfg.asr_auto_language and self.cfg.input_language not in ("ja", "zh", "en"))

    def _overlap_asr_language(self, dur_s: float) -> str:
        """V26 M-B3.1: language hint for overlap ASR phrases. Uses the trusted session prior on short overlap audio
        in auto mode when overlap_asr_prior is enabled; otherwise preserves V25 behavior."""
        fixed = self._ear_fixed()
        if fixed is not None:
            return fixed
        if not self._ear_auto():
            return self.cfg.input_language if self.cfg.input_language in ("ja", "zh", "en") else "ja"
        if self.cfg.overlap_asr_prior and dur_s <= self.cfg.asr_short_prior_max_s:
            prior = self._session_language()
            if prior in ("ja", "zh", "en"):
                return prior
        return "auto"

    def _skip_en_bc_downgrade(self, text: str) -> bool:
        """True when M-B3.3 English closed-class backchannel downgrade must NOT fire (affirmative answer right after
        a yes/no question with overlap2.confirm_after_question enabled)."""
        return bool(self._ovl2 is not None and self._ovl2.confirm_after_question
                    and self._ovl2_confirms(text, "decision"))

    async def _ear(self, client: Any, op: str, audio: np.ndarray, language: str,
                   max_new_tokens: int | None = None) -> tuple[str, str | None]:
        """transcribe / phrase returning (text, language the worker reports). ``UnderstandClient`` carries the
        worker's ``language`` on its result (``RespondResult.language``); objects without it (test fakes, workers
        that do not report one) give None."""
        fn = getattr(client, op)
        r = await (fn(audio, max_new_tokens=max_new_tokens, language=language) if max_new_tokens else fn(audio, language=language))
        if getattr(r, "error", None):
            raise RuntimeError(str(r.error))
        return (r.text or "").strip(), getattr(r, "language", None)

    async def _transcriber_client(self) -> UnderstandClient:
        t = self.cfg.transcriber or "main"
        if t == "main":
            return self.understand
        if t == "overlap":
            return self.overlap if self.overlap is not None else self.understand
        if self._transcriber is None:
            self._transcriber = UnderstandClient(t)
        if not self._transcriber_connected:
            await self._transcriber.connect()
            self._transcriber_connected = True
        return self._transcriber

    def _ovl_episode_push(self, frame: np.ndarray, speech: bool) -> None:
        """overlap_accumulate (and the D4 options): keep all audio (speech and short gaps) since the first onset of
        the episode, its voiced time, and (D4) what was judged of it."""
        pos = self.detector.position
        ep = self._ovl_episode
        if ep is not None and not speech and (pos - ep["last_speech"]) * 1000 / UPLINK_RATE > self.cfg.overlap_merge_gap_ms:
            ep = self._ovl_episode = None
        if ep is None:
            if not speech:
                return
            onset = pos - len(frame)
            pre = self._preroll(onset, self.cfg.overlap_preroll_ms)
            ep = self._ovl_episode = {"onset": onset, "frames": [pre] if len(pre) else [], "preroll": len(pre),
                                      "last_speech": pos, "speech_samples": 0,
                                      "judged": None, "decision": None, "fired": False}
            self._note_onset(onset)
        ep["frames"].append(frame)
        if speech:
            ep["last_speech"] = pos
            ep["speech_samples"] += len(frame)
        cap = int(self.cfg.overlap_accum_cap_s * UPLINK_RATE / len(frame)) if len(frame) else 0
        if cap and len(ep["frames"]) > cap:
            del ep["frames"][: len(ep["frames"]) - cap]
            ep["preroll"] = 0           # the head (pre-roll included) was dropped

    def _ovl_audio(self, seg: np.ndarray, seg_preroll: int = 0) -> tuple[np.ndarray, int]:
        """(audio to classify, pre-roll samples at its head)."""
        if self.cfg.overlap_accumulate and self._ovl_episode is not None and self._ovl_episode["frames"]:
            return np.concatenate(self._ovl_episode["frames"]), self._ovl_episode["preroll"]
        return seg, seg_preroll

    def _preroll(self, onset: int, ms: float) -> np.ndarray:
        """D7: up to ``ms`` of uplink audio before ``onset`` (absolute 16 kHz position), never reaching back past the
        latest turn_end. Empty when off."""
        if ms <= 0:
            return np.zeros(0, np.float32)
        start = max(onset - int(ms * UPLINK_RATE / 1000), self._turn_end_pos, self.ring.start)
        return self.ring.read(start, onset) if onset > start else np.zeros(0, np.float32)

    def _word_layer_language(self) -> str:
        """vad.word_layer: the session language its model / parameters follow (ear_language when fixed, else
        input_language when fixed to ja / zh / en, else the reply language; English benchmarks run reply en + input auto)."""
        fixed = self._ear_fixed()
        if fixed is not None:
            return fixed
        il = self.cfg.input_language
        return il if il in ("ja", "zh", "en") else (self.cfg.reply_language or "ja")

    def _turn_audio_for(self, ev: EndpointEvent) -> np.ndarray:
        """The closed turn's audio; with turn_preroll_ms the audio before the detector's first kept frame is added
        (the detector keeps the turn from its second voiced frame on, turn/endpoint.py)."""
        word_end = getattr(ev, "audio_end_sample", None)
        if word_end is not None:
            # vad.word_layer sunion: a turn made of several segments carries its whole audio range
            start = max(getattr(ev, "audio_start_sample", None) or 0, self._turn_end_pos, self.ring.start)
            return self.ring.read(start, word_end) if word_end > start else np.zeros(0, np.float32)
        snap = getattr(ev, "audio_snapshot", None)
        audio = snap if snap is not None else self.detector.turn_audio()
        word_start = getattr(ev, "audio_start_sample", None)
        if word_start is not None and len(audio):
            # vad.word_layer moved the turn's start (its first word - pre): the audio from there to the kept frames,
            # never reaching back past the latest turn_end
            first_kept = ev.at_sample - len(audio)
            start = max(word_start, self._turn_end_pos, self.ring.start)
            pre = self.ring.read(start, first_kept) if first_kept > start else np.zeros(0, np.float32)
            return np.concatenate([pre, audio]) if len(pre) else audio
        if self.cfg.turn_preroll_ms <= 0 or ev.turn_start_sample is None or len(audio) == 0:
            return audio
        first_kept = ev.at_sample - len(audio)      # the turn audio runs contiguously up to the turn_end position
        pre = self._preroll(first_kept, self.cfg.turn_preroll_ms + (first_kept - ev.turn_start_sample) * 1000 / UPLINK_RATE)
        return np.concatenate([pre, audio]) if len(pre) else audio

    async def _dispatch_endpoint_events(self, events: list[EndpointEvent]) -> None:
        for ev in events:
            if ev.kind == "score":
                # turn_trace only: a log line, nothing else sees it
                await self._emit("turn.score", turn_start_sample=ev.turn_start_sample, at_sample=ev.at_sample,
                                 input_revision=ev.input_revision, silence_ms=round(ev.silence_ms or 0.0, 1),
                                 speech_ms=round(ev.speech_ms or 0.0, 1), complete_prob=ev.complete_prob,
                                 threshold=ev.threshold, decision=ev.reason,
                                 last_voiced_sample=ev.last_voiced_sample,
                                 **({"turn_model": ev.model} if self._turn_model is not None else {}))
                continue
            await self._on_endpoint_event(ev)
            if ev.kind == "turn_end" and self.cfg.incomplete_probe_reuse_vote:
                self._vote_handoff_unused(ev)

    async def _run_async_turn_score(self, pending: tuple[int | None, int, int, np.ndarray],
                                    route_snap: tuple[bool, float, float] | None) -> None:
        turn_start, rev, _at_sample, audio = pending
        loop = asyncio.get_running_loop()
        router = self.turn_model_router
        scorer = self.smart_turn

        def _compute():
            if router is not None:
                return router.score_for(audio, (turn_start, rev), route_override=route_snap)
            if scorer is None:
                return None
            return scorer(audio)

        try:
            res = await loop.run_in_executor(self._turn_executor, _compute)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("async turn score failed")
            if not self.closed and self.cfg.benchmark_mode:
                await self._emit("error", code="turn_score_error", message=str(exc), input_revision=rev)
            res = None
        if self.closed:
            return
        async with self._endpoint_lock:
            if self.closed:
                return
            events = self.detector.apply_score_result(turn_start, rev, res)
            if events:
                await self._dispatch_endpoint_events(events)

    def _note_loop_lag(self, scheduled_mono: float) -> None:
        lag_ms = max(0.0, (time.monotonic() - scheduled_mono) * 1000.0)
        if lag_ms > self._loop_lag_max_ms:
            self._loop_lag_max_ms = lag_ms

    def turn_telemetry(self) -> dict[str, Any]:
        """Turn-scoring & event-loop telemetry (VoxTurn call/fallback counts, fallback rate, max loop lag)."""
        r = self.turn_model_router
        return {
            "voxturn_calls": int(getattr(r, "n_voxturn_calls", 0)) if r is not None else 0,
            "voxturn_fallbacks": int(getattr(r, "n_fallback", 0)) if r is not None else 0,
            "voxturn_fallback_rate": round(float(getattr(r, "fallback_rate", 0.0)), 4) if r is not None else 0.0,
            "smart_turn_calls": int(getattr(r, "n_smart_turn_calls", 0)) if r is not None else 0,
            "event_loop_max_lag_ms": round(float(getattr(self, "_loop_lag_max_ms", 0.0)), 2),
        }

    def _refresh_local_gpu_qos(self, *, tts_busy: bool | None = None) -> None:
        """Single-GPU QoS: hold ``__local_gpu__`` foreground token while TTS synthesizes or client buffer is low."""
        if not self.cfg.local_gpu_qos:
            return
        from alicization.harness.llm_gate import GATE, LOCAL_GPU_HOST

        if tts_busy is not None:
            self._tts_qos_busy = bool(tts_busy)
        cur = self.session.current_response
        low_buf = (
            self.play_state == "body"
            and cur is not None
            and not cur.closed
            and max(0, cur.sent_samples - cur.rendered_samples) / DOWNLINK_RATE < self.cfg.local_gpu_low_buffer_s
)
        want = bool((self._tts_qos_busy or low_buf) and not self.closed)
        if want and not self._gpu_qos_tok:
            self._gpu_qos_tok = GATE.fg_enter(LOCAL_GPU_HOST)
        elif not want and self._gpu_qos_tok:
            tok, self._gpu_qos_tok = self._gpu_qos_tok, 0
            GATE.fg_exit(tok)

    # ------------------------------------------------------------------ uplink
    async def push_uplink(self, pcm16: bytes) -> None:
        """Feed uplink PCM16 16 kHz (any length; typically 80 ms packets)."""
        if self.closed:
            return
        self._uplink_tick_count += 1
        if (self._uplink_tick_count & 7) == 1:
            t_sched = time.monotonic()
            asyncio.get_running_loop().call_soon(self._note_loop_lag, t_sched)
        x = pcm16_to_f32(pcm16)
        async with self._endpoint_lock:
            if self.closed:
                return
            self.ring.write(x)
            self.session.uplink_samples += len(x)
            for frame in self.framer.push(x):
                prob = self.silero(frame)
                events = self.detector.push(frame, prob)
                # overlap handling runs on raw frames while we are speaking
                await self._overlap_frame(frame, prob)
                if events:
                    await self._dispatch_endpoint_events(events)
                if self.cfg.async_turn_score and hasattr(self.detector, "take_pending_score"):
                    pending = self.detector.take_pending_score()
                    if pending is not None:
                        route_snap = self._turn_model_route() if self.turn_model_router is not None else None
                        self._turn_score_task = asyncio.create_task(self._run_async_turn_score(pending, route_snap))

    async def _on_endpoint_event(self, ev: EndpointEvent) -> None:
        if self.harness is not None:
            self._last_input_at = self.clock()
        if ev.kind == "speech_started":
            self._tools_note_speech()            # controller.tools: speech_started count (writes after a turn end)
            self._onset_stop_v = getattr(self, "_stop_version", 0)   # (addressee.split: the stop generation of this speech)
            await self._emit("input_audio_buffer.speech_started", input_revision=ev.input_revision,
                             at_sample=ev.at_sample, **self._state_fields())
            if self.cfg.prefix_prime_on_speech_start:
                # nothing generated or played: prime the turn this speech may become (_start_turn cancels it)
                self._maybe_schedule_prefix_prime(None, trigger="speech_start")
            if self.harness is not None and await self._harness_speech_started():
                return
            if self._holding():
                # the utterance looked unfinished and the user is continuing it: drop the reply we were holding
                self._hold = None
                await self._cancel_generation(reason="user_resumed_after_pause")
                if self.play_state == "fading" and not self._final_ack_waiters:
                    # (a weak / pause hold withdrawn while the reply it cut was still marked fading, its settle
                    # already done: nothing is fading any more - only reachable when _holding() counts fading)
                    self.play_state = "idle"
                return
            if self._resume.enabled and await self._resume_rehold_unsent():
                return                   # controller.resume: a resumption not heard yet waits for this turn too
            if self._pp is not None and self._pp.cancel_unsent and self._unsent_reply_to_last_turn():
                cur_r = self.session.current_response
                defer_unvoiced = (
                    self.cfg.thinking_safe_min_speech_ms > 0.0
                    and cur_r is not None
                    and (
                        bool(cur_r.harness and int(cur_r.harness.get("round") or 0) > 0)
                        or cur_r.gen_done_at is not None
)
)
                if not defer_unvoiced:
                    # the user goes on before any of the reply was heard: drop it silently, the continuation joins the turn
                    self._hold = None
                    await self._cancel_generation(reason="user_resumed_before_audio")
                    return
            resp = self._fresh_reply_to_last_turn()
            if resp is not None:
                # D3: the reply to the user's last turn has only just started and the user goes on: yield at once
                # (no barge_in_ms, no classifier). Barely heard, it stays out of the history (fresh_reply_drop_s).
                self._hold = None
                resp.history_min_rendered_s = self.cfg.fresh_reply_drop_s
                await self._interrupt(reason="user_resumed_after_audio", onset_sample=ev.at_sample, wait=False)
                if self.cfg.fresh_reply_max_misses > 0:
                    self._d3_arm(resp)
                return
            # user resumes shortly after a turn_end while we are still generating -> merge (rule #18)
            if (self.gen_state in ("requested", "streaming_text") and self._last_turn_end_sample is not None
                    and (ev.at_sample - self._last_turn_end_sample) * 1000 / UPLINK_RATE <= self.cfg.resume_window_ms
                    and self.play_state == "idle"):
                await self._cancel_generation(reason="user_resumed")
        elif ev.kind == "speech_stopped":
            await self._emit("input_audio_buffer.speech_stopped", input_revision=ev.input_revision,
                             at_sample=ev.at_sample, **self._state_fields())
            if self._tv is not None:
                self._vote_start(ev)
        elif ev.kind == "revision":
            await self._emit("input.revision", input_revision=ev.input_revision, reason=ev.reason)
        elif ev.kind == "turn_end":
            if self.turn_model_router is not None and not getattr(ev, "fallback_seen", False):
                # NB1: snapshot candidate_fallback_seen immediately at turn_end before any deferred turn start
                ev.fallback_seen = bool(getattr(self.turn_model_router, "candidate_fallback_seen", False))
            if getattr(ev, "stop_v", None) is None:
                # (addressee.split) the stop generation of this turn's own speech, fixed now: a turn built later (after
                # a final ack) must not borrow the generation of speech that began after a stop meanwhile
                ev.stop_v = getattr(self, "_onset_stop_v", getattr(self, "_stop_version", 0))
            if self._tv is not None:
                await self._vote_log(ev)
            audio = self._turn_audio_for(ev)
            if self._addr is not None:
                self._addr_note_turn_end()       # was she speaking / what was she saying, before any interrupt
            # (vad.word_layer sunion: a turn delivered after its audio ended floors the next pre-roll at its end)
            self._turn_end_pos = ev.audio_end_sample if getattr(ev, "audio_end_sample", None) is not None else ev.at_sample
            if self.cfg.overlap_echo_filter:
                # the assistant's own voice (the overlap path judged it echo) forms no turn, playing or not
                t = self._overlap_task
                if t is not None and not t.done() and self.cfg.overlap_turn_end_wait_ms > 0:
                    await asyncio.wait({t}, timeout=self.cfg.overlap_turn_end_wait_ms / 1000.0)
                if await self._echo_absorb(ev, audio):
                    return
            if self._holding():
                self._hold = None
                await self._cancel_generation(reason="user_resumed_after_pause")
                if self.play_state == "fading" and not self._final_ack_waiters:
                    self.play_state = "idle"        # (as at speech_started above)
            if self.play_state != "idle" or self.gen_state in ("requested", "streaming_text", "cancelling"):
                if self.cfg.overlap_turn_end_wait_ms > 0:
                    # the phrase result of the utterance that just ended may still be on its way
                    t = self._overlap_task
                    if t is not None and not t.done():
                        await asyncio.wait({t}, timeout=self.cfg.overlap_turn_end_wait_ms / 1000.0)
                # A short utterance the overlap worker just classified as a backchannel ("うん", "へえ") ends
                # with its own turn_end: absorb it instead of cancelling the reply it was reacting to.
                last = self._last_overlap
                # (the turn buffer includes the up-to-2 s incomplete wait, so its length says little; with the
                # word-list rule a long utterance was classified as an interrupt at barge_in_ms instead. A trained
                # classifier can call a whole sentence a backchannel: overlap_absorb_backchannel_max_s caps it on the
                # utterance's voiced time.)
                speech_s = max(self._last_overlap_speech_s, (ev.speech_ms or 0.0) / 1000.0)
                cap = self.cfg.overlap_absorb_backchannel_max_s
                if (last is not None and last[0] == "backchannel" and self.clock() - last[2] <= 4.5
                        and (cap is None or speech_s <= cap)):
                    self._last_overlap = None
                    self._tools_mark_bc_speech()
                    await self._emit("turn.backchannel", at_sample=ev.at_sample, text=last[1], audio_s=len(audio) / UPLINK_RATE,
                                     **self._state_fields())
                    if self._ovl2 is not None:
                        self._ovl2_absorb(ev, audio, last)   # controller.overlap2: not dropped, looked at again
                    return
                if (self.cfg.overlap_absorb_ignore and last is not None and last[0] == "ignore" and self.clock() - last[2] <= 4.5
                        and self._last_overlap_speech_s <= self.cfg.overlap_absorb_max_s):
                    # a lone short sound (「えー」) that carried no decision: not worth cancelling the reply for
                    self._last_overlap = None
                    self._tools_mark_bc_speech()
                    await self._emit("turn.backchannel", at_sample=ev.at_sample, text=last[1], audio_s=len(audio) / UPLINK_RATE,
                                     absorbed="ignore", **self._state_fields())
                    if self._ovl2 is not None:
                        self._ovl2_absorb(ev, audio, last)   # controller.overlap2: not dropped, looked at again
                    return
                if self._bg_episode_vetoed(ev, last):
                    if self._bg_absorb_schedule(ev, audio, last, speech_s=speech_s):
                        return
                # Thinking-safe transient noise guard: drop ultra-short (< thinking_safe_min_speech_ms) bursts
                # during silent tool/generation work so a cough or click never aborts in-flight read-only work.
                cur_r = self.session.current_response
                if (
                    self.cfg.thinking_safe_min_speech_ms > 0.0
                    and cur_r is not None
                    and not self._actively_playing()
                    and (ev.speech_ms or 0.0) < self.cfg.thinking_safe_min_speech_ms
                    and (
                        bool(cur_r.harness and int(cur_r.harness.get("round") or 0) > 0)
                        or cur_r.rendered_samples == 0
)
):
                    self._last_overlap = None
                    await self._emit(
                        "turn.noise_dropped",
                        at_sample=ev.at_sample,
                        speech_ms=round(float(ev.speech_ms or 0.0), 1),
                        response_id=cur_r.response_id,
                        **self._state_fields(),
)
                    return
                # Otherwise the user spoke long enough to be a full utterance -> barge-in input after cancellation.
                extra = {"speech_s": round(speech_s, 3)} if (cap is not None and last is not None and last[0] == "backchannel") else {}
                if self.cfg.interrupt_nowait:
                    if self.cfg.incomplete_probe_reuse_vote and self._vote_handoff is not None:
                        self._vote_handoff["deferred"] = True   # (this turn starts once the interruption settles)
                    await self._interrupt(reason="turn_end_while_busy", onset_sample=ev.turn_start_sample, wait=False,
                                          then=lambda: self._start_turn(audio, ev), **extra)
                    return
                await self._interrupt(reason="turn_end_while_busy", onset_sample=ev.turn_start_sample, **extra)
                await self._start_turn(audio, ev)
                return
            if (self._addr is not None and self._addr.cfg.speaker.quieter_no_yield
                    and self._last_overlap is not None and self._last_overlap[0] == "background_level"):
                # B14: never carry a background_level mark across an idle turn_end into a future reply
                self._last_overlap = None
                self._bg_mark_epoch = None
                self._bg_mark_resp_id = None
            # Tail-backchannel race guard: when a short backchannel ("mm-hm") started during playback and was already
            # classified as "backchannel" strictly before natural playback completion, but playback.settled flipped
            # play_state to "idle" shortly before speech_stopped/turn_end arrived, still absorb it instead of firing a
            # ghost reply after max_wait (unless it confirms a yes/no question under overlap2.confirm_after_question).
            last = self._last_overlap
            grace = float(getattr(self.cfg, "tail_backchannel_grace_s", 0.0) or 0.0)
            settled_at = float(getattr(self, "_last_play_settled_at", -1e9))
            if (grace > 0.0 and last is not None and last[0] == "backchannel"
                    and (self.clock() - settled_at) <= grace
                    and last[2] <= settled_at
                    and (self.clock() - last[2]) <= 4.5):
                is_q_confirm = bool(
                    self._ovl2 is not None and self._ovl2.confirm_after_question
                    and self._ovl2_confirms(last[1], "tail")
)
                speech_s = max(self._last_overlap_speech_s, (ev.speech_ms or 0.0) / 1000.0)
                cap = self.cfg.overlap_absorb_backchannel_max_s
                if not is_q_confirm and (cap is None or speech_s <= cap):
                    self._last_overlap = None
                    await self._emit("turn.backchannel", at_sample=ev.at_sample, text=last[1],
                                     audio_s=len(audio) / UPLINK_RATE, tail_settled=True, **self._state_fields())
                    if self._ovl2 is not None:
                        self._ovl2_absorb(ev, audio, last)
                    return
            await self._start_turn(audio, ev)

    # ------------------------------------------------------------------ echo filter (overlap_echo_*)
    def _echo_responses(self, at: float | None = None) -> list[tuple[ResponseRecord, int]]:
        """Replies the user could be hearing back at clock ``at`` (default now), each with the downlink sample up to
        which its clauses count: the current one (acknowledged position + overlap_echo_ahead_s) and those whose
        playback ended less than overlap_echo_prev_s before ``at`` (their acknowledged position)."""
        now = self.clock() if at is None else at
        cur = self.session.current_response
        out: list[tuple[ResponseRecord, int]] = []
        for r in list(self.session.responses.values())[-4:]:
            if r is cur and r.first_audio_sent_at is not None and r.first_audio_sent_at <= now + 0.05:
                out.append((r, r.rendered_samples + int(self.cfg.overlap_echo_ahead_s * DOWNLINK_RATE)))
            elif r is not cur:
                t_end = self._played_end.get(r.response_id)
                if t_end is not None and r.first_audio_sent_at is not None and r.first_audio_sent_at <= now \
                        and now - t_end <= self.cfg.overlap_echo_prev_s:
                    out.append((r, r.rendered_samples + int(0.3 * DOWNLINK_RATE)))
        return out

    def _echo_reference(self, at: float | None = None) -> str:
        """The played text of ``_echo_responses`` (clauses that had started by the limit), each clause also in the
        writing given to the Japanese voice (tts.readings: what was actually heard)."""
        parts: list[str] = []
        for r, lim in self._echo_responses(at):
            for c in r.clauses:
                if c.start_sample is None or c.start_sample > lim:
                    break
                parts.append(c.text)
                if self._readings:
                    spoken, hit = self._readings.apply(c.text)
                    if hit:
                        parts.append(spoken)
        return "\n".join(parts)

    def _note_onset(self, onset: int) -> None:
        """Clock time of an overlap onset (the echo filter asks what was audible then; the uplink may arrive in
        bursts, so the sample position alone can misplace it)."""
        if not self.cfg.overlap_echo_filter:
            return
        self._onset_clock.setdefault(onset, self.clock())
        if len(self._onset_clock) > 64:
            for k in list(self._onset_clock)[:-32]:
                del self._onset_clock[k]

    def _echo_words(self, text: str) -> bool:
        return bool(self.cfg.overlap_echo_latin_words) and echo_text.is_latin(text)

    def _echo_match(self, text: str, ref: str) -> tuple[float, str, int]:
        if self._echo_words(text):
            return echo_text.echo_match_words(text, ref)
        return echo_text.echo_match(text, ref, short_chars=self.cfg.overlap_echo_cjk_short_chars)

    def _echo_verdict(self, text: str, onset_sample: int) -> dict[str, Any] | None:
        """None (not echo; also when the filter is off), {"echo": True, ...} or, for a phrase that is mostly echo but
        has words of its own, {"echo": False, "residual": <those words>, ...}."""
        cfg = self.cfg
        if not cfg.overlap_echo_filter:
            return None
        t = echo_text.norm(text)
        if len(t) < cfg.overlap_echo_min_chars:
            return None
        if text.strip().endswith(("？", "?")) and len(t) <= cfg.overlap_echo_question_chars:
            return None                      # 「東京？」: the user repeating a word back
        if self._ovl2 is not None and self._ovl2_answer_not_echo(text):
            return None                      # controller.overlap2: an option of the question she just asked, picked
        onset_at = self._onset_clock.get(onset_sample)
        if onset_at is None:
            onset_at = self.clock() - max(0, self.detector.position - onset_sample) / UPLINK_RATE
        if not self._echo_responses(onset_at):
            return None                      # nothing was audible when the phrase started
        ref = self._echo_reference()
        share, _rest, n_rest = self._echo_match(text, ref)
        if share < cfg.overlap_echo_share:
            return None
        # the user's own words come after the echo (the phrase started with the reply's voice): only the part after
        # the last matched block counts; characters scattered between matched blocks are the ASR writing a word of
        # the reply differently (嬉しい / うれしい), not the user
        tail, n_tail = (echo_text.echo_tail_words(text, ref) if self._echo_words(text)
                        else echo_text.echo_tail(text, ref, short_chars=cfg.overlap_echo_cjk_short_chars))
        info = {"echo_share": round(share, 3), "echo_rest_chars": n_rest, "echo_tail_chars": n_tail}
        if n_tail >= cfg.overlap_echo_residual_chars:
            return {"echo": False, "residual": tail, **info}
        return {"echo": True, **info}

    def _bg_episode_vetoed(self, ev: EndpointEvent, last: tuple[str, str, float] | None) -> bool:
        """(addressee.speaker.quieter_no_yield, review-C fix #2 / audit B4/B14) True when this busy turn_end belongs
        to an overlap episode currently vetoed as background_level (including while a slower rejudge is still in
        flight)."""
        if self._addr is None or not self._addr.cfg.speaker.quieter_no_yield:
            return False
        if last is not None and last[0] == "background_level" and self.clock() - last[2] <= 4.5:
            cur_rid = self.session.current_response.response_id if self.session.current_response is not None else None
            bm_ep = getattr(self, "_bg_mark_epoch", None)
            bm_rid = getattr(self, "_bg_mark_resp_id", None)
            if ((bm_ep is None or bm_ep == self.session.epoch)
                    and (bm_rid is None or cur_rid is None or bm_rid == cur_rid)):
                return True
        ep = getattr(self, "_ovl_episode", None)
        if ep is not None and ep.get("addr_vetoed"):
            return True
        veto_onset = getattr(self, "_addr_veto_onset", None)
        if veto_onset is not None and ev.turn_start_sample is not None and veto_onset == ev.turn_start_sample:
            return True
        return False

    def _bg_text_exempt(self, text: str) -> bool:
        """Fast synchronous exemption check matching ``_addr_quiet_overlap`` before deferring background recheck."""
        if not text:
            return False
        try:
            from alicization.addressee.repeat import norm
            from alicization.addressee.short_answer import is_short_answer
            from alicization.asr.prior import text_language
            from alicization.turn.repair_opener import repair_opener
            from alicization.turn.stop_intent import detect_stop, hold_intent
            if detect_stop(text) is not None or hold_intent(text) is not None:
                return True
            if is_short_answer(text) or repair_opener(text) is not None:
                return True
            t = norm(text)
            if t and any(n and n in t for n in (norm(x) for x in self._addr_names(text_language(text)))):
                return True
        except Exception:  # noqa: BLE001
            return True
        return False

    def _bg_absorb_schedule(self, ev: EndpointEvent, audio: np.ndarray,
                            last: tuple[str, str, float] | None, *, speech_s: float = 0.0) -> bool:
        """(addressee.speaker.quieter_no_yield, audit B3/B12/B13) Absorb a background-vetoed busy turn_end immediately
        without blocking the websocket receive loop, and verify on the full audio asynchronously in ``_bg_recheck``."""
        if self._addr is None or not self._addr.cfg.speaker.quieter_no_yield:
            return False
        orig_decision = last[0] if last is not None else None
        text_hint = last[1] if (last is not None and last[1]) else ""
        if text_hint and self._bg_text_exempt(text_hint):
            return False
        self._last_overlap = None
        epoch = self.session.epoch
        resp_id = self.session.current_response.response_id if self.session.current_response is not None else None
        sp_id = getattr(self, "_sp_n", 0)
        turns_at = getattr(self, "_turns_started", 0)
        if hasattr(self, "_tools_mark_bg_speech"):
            self._tools_mark_bg_speech(sp_id)
        task = asyncio.create_task(self._bg_recheck(
            ev, audio, text_hint, epoch, resp_id, sp_id, turns_at,
            orig_decision=orig_decision, speech_s=speech_s,
))
        tasks = self.__dict__.setdefault("_bg_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return True

    def _bg_defer_to_ovl2_merge(self, ev: EndpointEvent, audio: np.ndarray, text: str,
                                orig_decision: str | None, sp_id: int) -> bool:
        """NB-R3-1: if the user is already speaking again and overlap2 merge is enabled, hand the deferred piece to
        ``_ovl2_frags`` so ``_ovl2_merge`` prepends it to the ongoing turn instead of dropping it."""
        if self._ovl2 is None or self._ovl2.merge_gap_s <= 0:
            return False
        end = ev.at_sample - int((ev.silence_ms or 0.0) * UPLINK_RATE / 1000.0)
        frag = {"audio": audio, "start": ev.turn_start_sample, "end": end, "ev": ev, "text": text,
                "decision": orig_decision, "verdict": "yield", "consumed": False, "note": None,
                "speech_ms": ev.speech_ms, "t": self.clock(), "epoch": self.session.epoch, "sp_id": sp_id,
                "stop_v": getattr(ev, "stop_v", getattr(self, "_stop_version", 0))}
        self._ovl2_frags.append(frag)
        del self._ovl2_frags[:-6]
        return True

    async def _bg_start_turn_if_fresh(self, audio: np.ndarray, ev: EndpointEvent, turns_at: int, *,
                                      require_silence: bool = False) -> None:
        """Start a deferred background-rechecked turn only if no newer turn has started meanwhile (audit B13/NB-R3-1)."""
        if self.closed or getattr(self, "_turns_started", 0) != turns_at:
            await self._emit("turn.bg_recheck_dropped", reason="newer_turn", at_sample=ev.at_sample)
            return
        if require_silence and self.detector.state is not InputState.SILENCE:
            await self._emit("turn.bg_recheck_dropped", reason="user_talking", at_sample=ev.at_sample)
            return
        await self._start_turn(audio, ev)

    async def _bg_recheck(self, ev: EndpointEvent, audio: np.ndarray, text_hint: str,
                          epoch: int, resp_id: str | None, sp_id: int, turns_at: int, *,
                          orig_decision: str | None = None, speech_s: float = 0.0) -> None:
        """Off-loop whole-utterance verification for a background-vetoed busy turn_end (audit B3/B4/B5/B12/B13/B14)."""
        try:
            text = text_hint
            if self.overlap is not None and len(audio) > 0:
                req = (self._overlap_asr_language(len(audio) / UPLINK_RATE) if self._judge is not None
                       else self._ear_phrase_language())
                timeout_s = max(0.3, min(1.5, (self.cfg.overlap_decision_ms or 1200.0) / 1000.0))
                try:
                    t_full, _lang = await asyncio.wait_for(self._ear(self.overlap, "phrase", audio, req),
                                                           timeout=timeout_s)
                    if t_full:
                        text = t_full
                except Exception:  # noqa: BLE001 - fall back to overlap transcript
                    pass
            if self.closed:
                return
            cur_rid = self.session.current_response.response_id if self.session.current_response is not None else None
            same_reply = (self.session.epoch == epoch and getattr(self, "_turns_started", 0) == turns_at
                          and (cur_rid == resp_id or cur_rid is None))
            if same_reply:
                check_text = text
                if self.cfg.overlap_echo_filter and text:
                    onset = ev.turn_start_sample if ev.turn_start_sample is not None else ev.at_sample
                    echo = self._echo_verdict(text, onset)
                    if echo is not None and not echo["echo"]:
                        check_text = echo.get("residual") or text
                qbg = await self._addr_quiet_overlap(audio, check_text, None)
                if self.closed:
                    return
                cur_rid = self.session.current_response.response_id if self.session.current_response is not None else None
                same_reply = (self.session.epoch == epoch and getattr(self, "_turns_started", 0) == turns_at
                              and (cur_rid == resp_id or cur_rid is None))
                if same_reply and qbg is not None:
                    await self._emit("turn.background_level", at_sample=ev.at_sample,
                                     audio_s=round(len(audio) / UPLINK_RATE, 3), **qbg, **self._state_fields())
                    return
            # Not confirmed background (or state changed during await): unmark background speech id.
            if hasattr(self, "_tools_unmark_bg_speech"):
                self._tools_unmark_bg_speech(sp_id)
            # B13 #1: if any newer turn already started, drop cleanly — never interrupt a newer reply or reorder turns.
            if getattr(self, "_turns_started", 0) != turns_at:
                await self._emit("turn.bg_recheck_dropped", reason="newer_turn", at_sample=ev.at_sample)
                return
            cur_rid = self.session.current_response.response_id if self.session.current_response is not None else None
            talking = self.detector.state is not InputState.SILENCE
            if self.session.epoch == epoch:
                # B12 defense-in-depth: if the original classifier verdict was absorbable backchannel/ignore and we
                # are still on the same reply, absorb normally instead of interrupting.
                cap = self.cfg.overlap_absorb_backchannel_max_s
                if cur_rid == resp_id and orig_decision == "backchannel" and (cap is None or speech_s <= cap):
                    await self._emit("turn.backchannel", at_sample=ev.at_sample, text=text,
                                     audio_s=len(audio) / UPLINK_RATE, **self._state_fields())
                    if self._ovl2 is not None:
                        self._ovl2_absorb(ev, audio, ("backchannel", text, self.clock()))
                    return
                if (cur_rid == resp_id and self.cfg.overlap_absorb_ignore and orig_decision == "ignore"
                        and speech_s <= self.cfg.overlap_absorb_max_s):
                    await self._emit("turn.backchannel", at_sample=ev.at_sample, text=text,
                                     audio_s=len(audio) / UPLINK_RATE, absorbed="ignore", **self._state_fields())
                    if self._ovl2 is not None:
                        self._ovl2_absorb(ev, audio, ("ignore", text, self.clock()))
                    return
                if cur_rid == resp_id and (self.play_state != "idle"
                                           or self.gen_state in ("requested", "streaming_text", "cancelling")):
                    if talking and self._bg_defer_to_ovl2_merge(ev, audio, text, orig_decision, sp_id):
                        await self._emit("turn.bg_recheck_dropped", reason="merged_into_talking", at_sample=ev.at_sample)
                        await self._interrupt(reason="turn_end_while_busy", onset_sample=ev.turn_start_sample, wait=False)
                        return
                    if self.cfg.interrupt_nowait:
                        await self._interrupt(reason="turn_end_while_busy", onset_sample=ev.turn_start_sample,
                                              wait=False, then=lambda: self._bg_start_turn_if_fresh(audio, ev, turns_at))
                    else:
                        await self._interrupt(reason="turn_end_while_busy", onset_sample=ev.turn_start_sample)
                        await self._bg_start_turn_if_fresh(audio, ev, turns_at)
                elif self.play_state == "idle" and self.gen_state == "idle":
                    if talking and self._bg_defer_to_ovl2_merge(ev, audio, text, orig_decision, sp_id):
                        await self._emit("turn.bg_recheck_dropped", reason="merged_into_talking", at_sample=ev.at_sample)
                        return
                    await self._bg_start_turn_if_fresh(audio, ev, turns_at)
                else:
                    await self._emit("turn.bg_recheck_dropped", reason="newer_reply", at_sample=ev.at_sample)
                return
            # B13 #2: epoch changed while rechecking (e.g. concurrent rejudge interrupted her).
            # Never interrupt a newer active reply; if she is idle or still fading out, use _interrupt(wait=False, then=...)
            # so slow final acks (0.8 s / 1.5 s) never drop this turn.
            if self.play_state in ("body", "draining") or self.gen_state in ("requested", "streaming_text"):
                await self._emit("turn.bg_recheck_dropped", reason="newer_reply", at_sample=ev.at_sample)
                return
            if self.play_state in ("idle", "fading"):
                if talking:
                    if self._bg_defer_to_ovl2_merge(ev, audio, text, orig_decision, sp_id):
                        await self._emit("turn.bg_recheck_dropped", reason="merged_into_talking", at_sample=ev.at_sample)
                    else:
                        await self._emit("turn.bg_recheck_dropped", reason="user_talking", at_sample=ev.at_sample)
                    return
                await self._interrupt(reason="turn_end_while_busy", onset_sample=ev.turn_start_sample, wait=False,
                                      then=lambda: self._bg_start_turn_if_fresh(audio, ev, turns_at, require_silence=True))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("controller: background recheck failed")

    async def _echo_absorb(self, ev: EndpointEvent, audio: np.ndarray) -> bool:
        """turn_end of an utterance whose latest overlap decision was echo: no turn (True), unless it has more than
        overlap_echo_tail_ms of voiced speech after the last echo judgement (the user went on)."""
        e = self._echo_last
        last = self._last_overlap
        if (not self.cfg.overlap_echo_filter or e is None or last is None or last[0] != "echo"
                or self.clock() - last[2] > 4.5):
            return False
        extra_ms = (ev.speech_ms or 0.0) - e["voiced_ms"]
        if extra_ms > self.cfg.overlap_echo_tail_ms:
            return False
        self._last_overlap = None
        self._echo_last = None
        await self._emit("turn.echo", at_sample=ev.at_sample, text=last[1], audio_s=round(len(audio) / UPLINK_RATE, 3),
                         speech_ms=round(ev.speech_ms or 0.0), extra_ms=round(extra_ms), **self._state_fields())
        return True

    async def _echo_turn_check(self, turn_id: str, audio: np.ndarray, epoch: int) -> None:
        """A short turn that started while a reply was audible and got no overlap decision (typically the last
        syllables of the reply): ask the ear once; echo -> drop the reply to it before any audio and drop the turn."""
        try:
            text, lang = await asyncio.wait_for(self._ear(self.overlap, "phrase", audio, "auto" if self._ear_auto()
                                                          else self._input_asr_language()), timeout=1.5)
        except Exception:  # noqa: BLE001 - no verdict: the turn stays
            return
        ref = self._echo_reference()
        t = echo_text.norm(text)
        if len(t) < self.cfg.overlap_echo_min_chars or not ref:
            return
        if text.strip().endswith(("？", "?")) and len(t) <= self.cfg.overlap_echo_question_chars:
            return
        if self._ovl2 is not None and self._ovl2_answer_not_echo(text):
            return                               # controller.overlap2: she asked which one, this is the pick
        share, _rest, n_rest = self._echo_match(text, ref)
        if share < self.cfg.overlap_echo_share or n_rest >= self.cfg.overlap_echo_residual_chars:
            return
        resp = self.session.current_response
        if resp is None or resp.turn_id != turn_id or resp.first_audio_sent_at is not None or self.session.epoch != epoch:
            return                           # its reply is already audible (or gone): leave it
        self._echo_dropped.add(turn_id)
        await self._cancel_generation(reason="echo_turn")
        self.session.drop_user_turn(turn_id)
        await self._emit("turn.echo", turn_id=turn_id, text=text, echo_share=round(share, 3), source="turn_check",
                         **self._state_fields())
        w = self._d3_by_turn.pop(turn_id, None)
        if w is not None and not w["done"]:
            await self._d3_miss(w, "echo")

    # ------------------------------------------------------------------ overlap path (user speech while speaking)
    def _actively_playing(self) -> bool:
        """True when downlink audio is actively playing (decoupled from silent tool/thinking waits when
        ``thinking_safe_overlap`` is enabled)."""
        if self.play_state not in ("body", "draining"):
            return False
        if not self.cfg.thinking_safe_overlap:
            return True
        cur = self.session.current_response
        if cur is None:
            return False
        # Active if audio has been sent and not yet fully rendered, OR a TTS clause is actively pumping audio.
        if cur.sent_samples > 0 and cur.rendered_samples >= cur.sent_samples and not self._tts_rid:
            return False
        return cur.sent_samples > 0 or bool(self._tts_rid)

    async def _overlap_frame(self, frame: np.ndarray, prob: float) -> None:
        playing = self._actively_playing()
        speaking_now = (
            playing
            if self.cfg.thinking_safe_overlap
            else (self.play_state in ("body", "draining") or self.gen_state in ("requested", "streaming_text"))
)
        if not speaking_now:
            self._overlap_onset_sample = None
            self._overlap_segment = []
            self._overlap_preroll = 0
            self._ovl_episode = None
            return
        pos = self.detector.position
        if (self.cfg.overlap_accumulate or self._d4) and (not self.cfg.thinking_safe_overlap or playing):
            self._ovl_episode_push(frame, prob >= self.cfg.endpoint.speech_threshold)
        if prob >= self.cfg.endpoint.speech_threshold:
            if self._overlap_onset_sample is None:
                self._overlap_onset_sample = pos - 512
                self._note_onset(self._overlap_onset_sample)
                pre = self._preroll(self._overlap_onset_sample, self.cfg.overlap_preroll_ms)
                self._overlap_segment = [pre] if len(pre) else []
                self._overlap_preroll = len(pre)
                if not self.cfg.overlap_deadline_accumulate:
                    asyncio.create_task(self._overlap_deadline(self._overlap_onset_sample, self.session.epoch))
            self._overlap_segment.append(frame)
            if self._d4 and playing and await self._d4_frame():
                return
            dur_ms = (pos - self._overlap_onset_sample) * 1000 / UPLINK_RATE
            if (dur_ms >= self.cfg.barge_in_ms and playing
                    and self._overlap_classify_onset != self._overlap_onset_sample):
                # Sustained speech: a long backchannel ("うんうん、なるほどね") also lasts this long, so ask the
                # overlap worker about what has been said so far before cancelling; a clear interrupt (or
                # nothing recognisable) cancels, a backchannel keeps playing until overlap_decision_ms.
                self._overlap_classify_onset = self._overlap_onset_sample
                seg, pre = self._ovl_audio(np.concatenate(self._overlap_segment), self._overlap_preroll)
                self._overlap_task = asyncio.create_task(
                    self._classify_overlap(seg, self._overlap_onset_sample, self.session.epoch, sustained=True,
                                           preroll=pre, episode=self._mark_judged()))
        else:
            if self._overlap_onset_sample is not None and self._overlap_segment:
                # short segment ended -> classify via the overlap worker
                seg = np.concatenate(self._overlap_segment)
                pre = self._overlap_preroll
                onset = self._overlap_onset_sample
                self._overlap_onset_sample = None
                self._overlap_segment = []
                self._overlap_preroll = 0
                already = self._overlap_classify_onset == onset
                self._overlap_classify_onset = None
                if len(seg) - pre >= 512 * 2 and playing and not already:
                    seg, pre = self._ovl_audio(seg, pre)
                    self._overlap_task = asyncio.create_task(
                        self._classify_overlap(seg, onset, self.session.epoch, preroll=pre, episode=self._mark_judged()))
                elif already and playing and self.cfg.overlap_rejudge_ms > 0:
                    # D4: the speech stopped after the last judgement; judge what was said since, once
                    ep = self._ovl_episode
                    if (ep is not None and ep["judged"] is not None and ep["decision"] in ("backchannel", "ignore", "echo", None)
                            and (ep["speech_samples"] - ep["judged"]) * 1000 / UPLINK_RATE >= REJUDGE_TAIL_MS):
                        self._rejudge(ep, sustained=False)

    def _mark_judged(self) -> dict[str, Any] | None:
        """D4: remember how much of the current episode a classification request covers."""
        ep = self._ovl_episode
        if ep is not None and self._d4:
            ep["judged"] = ep["speech_samples"]
            return ep
        return None

    def _rejudge(self, ep: dict[str, Any], sustained: bool) -> None:
        ep["judged"] = ep["speech_samples"]
        seg = np.concatenate(ep["frames"])
        self._overlap_task = asyncio.create_task(
            self._classify_overlap(seg, ep["onset"], self.session.epoch, sustained=sustained, preroll=ep["preroll"],
                                   episode=ep, rejudge=True))

    async def _d4_frame(self) -> bool:
        """D4 on a voiced frame while playing: the deadline on the episode's accumulated voiced time, then the
        periodic re-judgement after a backchannel / ignore decision. True when the reply was cancelled."""
        ep = self._ovl_episode
        if ep is None:
            return False
        voiced_ms = (ep["speech_samples"] - ep.get("echo_base", 0)) * 1000 / UPLINK_RATE
        if self.cfg.overlap_deadline_accumulate and not ep["fired"] and ep["decision"] != "echo":
            limit = self.cfg.overlap_decision_ms
            if ep["decision"] == "backchannel" and self.cfg.overlap_deadline_backchannel_ms is not None:
                limit = self.cfg.overlap_deadline_backchannel_ms
            if voiced_ms >= limit and not ep.get("addr_vetoed"):   # (addressee.t0_speaker_veto: another voice)
                ep["fired"] = True
                await self._interrupt(reason="overlap_deadline", onset_sample=ep["onset"], wait=False,
                                      voiced_ms=round(voiced_ms))
                return True
        if (self.cfg.overlap_rejudge_ms > 0 and ep["judged"] is not None and ep["decision"] in ("backchannel", "ignore", "echo")
                and (ep["speech_samples"] - ep["judged"]) * 1000 / UPLINK_RATE >= self.cfg.overlap_rejudge_ms):
            self._rejudge(ep, sustained=True)
        return False

    async def _overlap_deadline(self, onset_sample: int, epoch: int) -> None:
        await asyncio.sleep(self.cfg.overlap_decision_ms / 1000.0)
        if self.session.epoch != epoch or self.play_state not in ("body", "draining"):
            return
        # still speaking (playing) and the overlap segment that started at onset is unresolved?
        last = self._last_overlap
        if last is not None and last[0] == "echo" and self.clock() - last[2] <= 2.0:
            return                           # the assistant's own voice (echo filter): no deadline
        if self._overlap_onset_sample == onset_sample and not (self._addr is not None and self._addr_vetoed(onset_sample)):
            await self._interrupt(reason="overlap_deadline", onset_sample=onset_sample)

    async def _classify_overlap(self, seg: np.ndarray, onset_sample: int, epoch: int, sustained: bool = False,
                                preroll: int = 0, episode: dict[str, Any] | None = None, rejudge: bool = False) -> None:
        """``preroll``: samples of pre-onset audio at the head of ``seg`` (D7; not counted as the phrase's duration).
        ``episode``: the D4 episode this request judges (its latest decision is recorded there). A re-judgement
        (``rejudge``) is judged as a whole phrase (the judge's sustained=False) whatever ``sustained`` says: the
        sustained flag belongs to the first 0.7 s, and on longer accumulated transcripts it pushed Japanese
        backchannels over the threshold (offline: ja v3 backchannels kept 96 % with True, 100 % with False; Chinese
        questions interrupt either way)."""
        t0 = self.clock()
        text = ""
        asr_lang: str | None = None
        new_ear = self._judge is not None
        self._ovl_seq += 1
        seq = self._ovl_seq
        resp_id = self.session.current_response.response_id if self.session.current_response is not None else None
        dur_s = max(0, len(seg) - preroll) / UPLINK_RATE
        veto_task = self._addr_t0_start(seg, preroll) if self._addr is not None else None
        audio_ovl_probs: dict[str, float] | None = None
        audio_ovl_info: dict[str, Any] = {}
        use_audio_ovl = self._addr_is_audio_mode()
        try:
            if use_audio_ovl:
                audio_ovl_probs, audio_ovl_info = await asyncio.wait_for(
                    self._addr_classify_overlap_audio(seg[preroll:]),
                    timeout=self.cfg.overlap_decision_ms / 1000.0,
                )
            elif self.overlap is not None:
                if new_ear:
                    req = self._overlap_asr_language(dur_s)
                    text, asr_lang = await asyncio.wait_for(self._ear(self.overlap, "phrase", seg, req),
                                                            timeout=self.cfg.overlap_decision_ms / 1000.0)
                else:
                    # input_language=zh/en: fixed prompt. auto / ja keep the Japanese prompt unless ear_language is fixed.
                    lang_req = self._ear_fixed() or (self.cfg.input_language if self.cfg.input_language in ("ja", "zh", "en") else "ja")
                    r = await asyncio.wait_for(self.overlap.phrase(seg, language=lang_req),
                                               timeout=self.cfg.overlap_decision_ms / 1000.0)
                    if getattr(r, "error", None):
                        raise RuntimeError(str(r.error))
                    text = (r.text or "").strip()
        except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
            log.warning("overlap classify failed: %s", e)
            if getattr(self.cfg, "benchmark_mode", False):
                await self._emit(
                    "error",
                    code="overlap_asr_error",
                    message=f"{type(e).__name__}: {e}",
                    onset_sample=onset_sample,
                )
                if not sustained:
                    return
            if sustained and self.session.epoch == epoch and self.play_state in ("body", "draining"):
                await self._interrupt(reason="sustained_speech:unclassified", onset_sample=onset_sample)   # never lose the barge-in fallback
                return
        if self.session.epoch != epoch or self.play_state not in ("body", "draining"):
            return
        extra: dict[str, Any] = {}
        if use_audio_ovl:
            if (self.cfg.overlap_accumulate or self._d4) and seq < self._ovl_decided_seq:
                return   # an older (shorter) episode prefix answered after a newer one: the newer decision stands
            self._ovl_decided_seq = seq
            if audio_ovl_probs is not None:
                pa = float(audio_ovl_probs.get("backchannel", 0.0))
                pb = float(audio_ovl_probs.get("not_addressed", 0.0))
                pc = float(audio_ovl_probs.get("interrupt", 0.0))
                bc_thr = self._addr.cfg.audio_backchannel_p
                na_thr = 1.0 - self._addr.cfg.audio_strict_p
                if pb >= na_thr and pb >= pc and pb >= pa:
                    decision = "ignore"
                    extra["audio_not_addressed"] = True
                elif pa > pc and pa >= bc_thr:
                    decision = "backchannel"
                elif pc >= 0.5 or (sustained and pc > pb):
                    decision = "interrupt"
                else:
                    decision = "ignore"
                extra.update({"audio_s": round(dur_s, 3), "audio_probs": audio_ovl_probs, "audio_ms": audio_ovl_info.get("ms")})
            else:
                decision = "interrupt" if sustained else "ignore"
                extra.update({"audio_s": round(dur_s, 3), "audio_error": audio_ovl_info.get("error")})
        elif self._judge is not None:
            if (self.cfg.overlap_accumulate or self._d4) and seq < self._ovl_decided_seq:
                return   # an older (shorter) episode prefix answered after a newer one: the newer decision stands
            self._ovl_decided_seq = seq
            echo = self._echo_verdict(text, onset_sample)
            if echo is not None and echo["echo"]:
                decision, info = "echo", {k: v for k, v in echo.items() if k != "echo"}
            elif echo is not None:
                # mostly the reply's own words, plus words of the user's: judge those (the user talking over the echo)
                skip_en = {"skip_en_bc_downgrade": True} if self._skip_en_bc_downgrade(echo["residual"]) else {}
                decision, info = self._judge.decide(echo["residual"], asr_lang, self.cfg.input_language,
                                                    sustained and not rejudge, dur_s,
                                                    **skip_en, **self._latin_session_kw())
                info = {**info, "echo_share": echo["echo_share"], "echo_rest": echo["residual"]}
            else:
                skip_en = {"skip_en_bc_downgrade": True} if self._skip_en_bc_downgrade(text) else {}
                decision, info = self._judge.decide(text, asr_lang, self.cfg.input_language, sustained and not rejudge, dur_s,
                                                    **skip_en, **self._latin_session_kw())
            extra = {"asr_language": asr_lang, "audio_s": round(dur_s, 3), **info}
            if preroll:
                extra["preroll_s"] = round(preroll / UPLINK_RATE, 3)
        else:
            norm = OVERLAP_STRIP_RE.sub("", text)
            decision = rule_decision(norm, legacy_lists(norm, self.cfg.input_language), sustained)
        if rejudge:
            extra["rejudge"] = True
        ep = self._ovl_episode
        if episode is not None and episode is ep:
            episode["decision"] = decision
            if decision == "echo":
                episode["echo_base"] = episode["speech_samples"]   # a later deadline counts from here
        self._last_overlap_speech_s = (ep["speech_samples"] / UPLINK_RATE if ((self.cfg.overlap_accumulate or self._d4) and ep is not None)
                                       else dur_s)
        if decision == "echo" and self.cfg.fresh_reply_off_on_echo and self.cfg.fresh_reply_yield_ms > 0 and not self._d3_off:
            self._d3_off = True                  # no echo cancellation on this device: D3 would withdraw replies
            await self._emit("turn.d3_disabled", misses=self._d3_misses, reason="echo_overlap")
        if decision == "echo":
            self._echo_last = {"t": self.clock(), "onset": onset_sample,
                               "voiced_ms": (ep["speech_samples"] if ep is not None else len(seg) - preroll) * 1000 / UPLINK_RATE}
        qny_check = (self._addr is not None and self._addr.cfg.speaker.quieter_no_yield
                     and decision in ("interrupt", "backchannel", "ignore"))
        if not qny_check:
            self._last_overlap = (decision, text, self.clock())
            self._last_overlap_onset = onset_sample
        await self._emit("overlap.decision", decision=decision, text=text, onset_sample=onset_sample,
                         ms=(self.clock() - t0) * 1000, sustained=sustained, **extra)
        if qny_check:
            # (addressee.speaker.quieter_no_yield, review-C fixes #1/#2/#3/#5, audit B4) speech the gate would call
            # background: defer overwriting _last_overlap until _addr_quiet_overlap finishes so a slower rejudge never
            # clobbers a prior background_level mark before turn_end; re-verify epoch/play_state/seq right after await,
            # and clear veto flags on non-background rejudge.
            q_text = extra.get("echo_rest") or text
            qbg = await self._addr_quiet_overlap(seg[preroll:], q_text, extra)
            cur_rid = self.session.current_response.response_id if self.session.current_response is not None else None
            if (self.session.epoch != epoch or cur_rid != resp_id or self.play_state not in ("body", "draining")
                    or ((self.cfg.overlap_accumulate or self._d4) and seq < self._ovl_decided_seq)):
                return
            ep = self._ovl_episode
            if qbg is not None:
                same_ep = ep is not None and (episode is None or episode is ep)
                # B14: scope "prior background_level" strictly to the current overlap episode so a stale mark left
                # over from an earlier reply never turns a later user backchannel into background_level.
                prev_bg = same_ep and bool(ep.get("bg_mark", False))
                if decision == "interrupt" or prev_bg:
                    self._last_overlap = ("background_level", q_text, self.clock())
                    self._bg_mark_epoch = epoch
                    self._bg_mark_resp_id = resp_id
                    if same_ep:
                        ep["bg_mark"] = True
                else:
                    # B12: preserve backchannel/ignore across D4 rejudges so quiet user backchannels still absorb
                    # normally at turn_end (any duration overflow still enters _bg_absorb_schedule via addr_vetoed).
                    self._last_overlap = (decision, text, self.clock())
                    self._bg_mark_epoch = None
                    self._bg_mark_resp_id = None
                self._last_overlap_onset = onset_sample
                await self._emit("overlap2.background_level", where="decision", decision=decision,
                                 onset_sample=onset_sample, **qbg)
                self._addr_veto_onset = onset_sample
                if same_ep:
                    ep["addr_vetoed"] = True
                    if episode is ep:
                        episode["decision"] = "ignore"
                return
            self._last_overlap = (decision, text, self.clock())
            self._last_overlap_onset = onset_sample
            self._bg_mark_epoch = None
            self._bg_mark_resp_id = None
            if ep is not None and (episode is None or episode is ep):
                ep.pop("addr_vetoed", None)
                ep.pop("bg_mark", None)
            veto_onset = getattr(self, "_addr_veto_onset", None)
            if (veto_onset is not None
                    and (veto_onset == onset_sample or (ep is not None and veto_onset == ep["onset"]))):
                self._addr_veto_onset = None
        if extra.get("audio_not_addressed"):
            self._addr_veto_onset = onset_sample
            if ep is not None and (episode is None or episode is ep):
                ep["addr_vetoed"] = True
        elif use_audio_ovl:
            if ep is not None and (episode is None or episode is ep):
                ep.pop("addr_vetoed", None)
            veto_onset = getattr(self, "_addr_veto_onset", None)
            if (veto_onset is not None
                    and (veto_onset == onset_sample or (ep is not None and veto_onset == ep["onset"]))):
                self._addr_veto_onset = None
        if self._ovl2 is not None and decision in ("backchannel", "ignore"):
            # controller.overlap2: a non-closed-class "backchannel" stops her until the turn decides; else a second look
            spoke_at = ep["onset"] if (ep is not None and ep["onset"] <= onset_sample) else onset_sample
            if await self._ovl2_on_decision(decision, text, extra, onset_sample, epoch, spoke_at, veto_task, dur_s):
                return
        # "ignore" while speech continues: leave it to the overlap deadline (continued speech still cancels)
        if decision == "interrupt" and veto_task is not None and await self._addr_t0_veto(veto_task, onset_sample, epoch):
            return                               # addressee.t0_speaker_veto (experimental): clearly another voice
        if decision == "interrupt":
            # the user started talking at the episode's first onset when fragments were merged (page: 开口后 X 秒停下)
            spoke_at = ep["onset"] if (ep is not None and ep["onset"] <= onset_sample) else onset_sample
            await self._interrupt(reason=(f"sustained_speech:{text}" if sustained else f"short_phrase:{text}"),
                                  onset_sample=spoke_at)

    # ------------------------------------------------------------------ turns
    async def _start_turn(self, audio: np.ndarray, ev: EndpointEvent) -> None:
        self._last_overlap = None
        if len(audio) == 0:
            return
        self._cancel_prefix_prime()
        if self.cfg.prefix_prime:
            # the floor still looks idle until _generate begins the response: no prime in between (a harness event
            # may land while this awaits); cleared in finally so cancellation/errors can never wedge future primes
            self._prime_turn_starting = True
        try:
            raw_audio_len = len(audio)
            if self._ovl2 is not None:
                audio = self._ovl2_merge(audio, ev)   # controller.overlap2: a piece cut off by a pause joins this turn
            if self._resume.enabled and await self._resume_rehold_unsent():
                pass                                 # controller.resume: an unheard resumption is held again for this turn
            elif self._unsent_reply() is not None:
                # A reply that has not made a sound yet is superseded by this turn. Its text can be all out while the TTS
                # works on its first clause (gen_state and play_state both idle), so the turn_end path did not see it as
                # busy. Close it before the new response.created: left open, the page's playback queue waits for it
                # forever and every later reply stays silent (2026-11-12, an announcement cut by the user's next turn).
                await self._cancel_generation(reason="superseded_before_audio")
            turn_id = self.session.new_turn_id()
            self._turns_started = getattr(self, "_turns_started", 0) + 1
            self._last_turn_id = turn_id
            self._last_turn_end_sample = ev.at_sample
            self._tools_note_turn(turn_id)           # controller.tools: the speech_started count at this turn's end
            # the stop generation this turn's speech began in (addressee.split): a turn begun before the stop button gives
            # no new permission to speak; an "answer this" replay is the user's request of now; a piece the overlap
            # path made a turn later keeps the generation it was spoken in
            gen = getattr(ev, "stop_v", None)
            if gen is None:
                gen = getattr(self, "_stop_version", 0) if ev.reason == "answer_request" else \
                    getattr(self, "_onset_stop_v", getattr(self, "_stop_version", 0))
            self.__dict__.setdefault("_turn_stop_v", {})[turn_id] = gen
            for k in list(self._turn_stop_v)[:-64]:
                del self._turn_stop_v[k]
            audio_s = len(audio) / UPLINK_RATE
            self._turn_audio_s[turn_id] = audio_s
            for k in list(self._turn_audio_s)[:-64]:
                del self._turn_audio_s[k]
            sp_ms = getattr(ev, "speech_ms", None)
            if (sp_ms is not None and not isinstance(sp_ms, bool)
                    and isinstance(sp_ms, (int, float)) and math.isfinite(float(sp_ms)) and float(sp_ms) >= 0.0):
                sp_s = float(sp_ms) / 1000.0
                if len(audio) > raw_audio_len:
                    from alicization.addressee.speaker import voiced_span
                    va, vb = voiced_span(audio[:len(audio) - raw_audio_len])
                    sp_s += max(0, vb - va) / UPLINK_RATE
                self._turn_speech_s[turn_id] = min(sp_s, audio_s)
            elif audio is not None and len(audio) > 0:
                from alicization.addressee.speaker import voiced_span
                va, vb = voiced_span(audio)
                self._turn_speech_s[turn_id] = min(max(0, vb - va) / UPLINK_RATE, audio_s)
            else:
                self._turn_speech_s[turn_id] = audio_s
            for k in list(self._turn_speech_s)[:-64]:
                del self._turn_speech_s[k]
            echo_check = self._echo_turn_suspect(ev)
            if self.cfg.fresh_reply_max_misses > 0:
                await self._d3_on_turn(turn_id, ev)
            audio_ref = None
            if self.cfg.turn_audio_dir:
                os.makedirs(self.cfg.turn_audio_dir, exist_ok=True)
                audio_ref = os.path.join(self.cfg.turn_audio_dir, f"{self.session.session_id}_{turn_id}.pcm")
                with open(audio_ref, "wb") as f:
                    f.write(f32_to_pcm16(audio))
            if self._ovl2 is not None:
                self._ovl2_flush_notes(turn_id)       # remarks made while she was speaking, before this turn
                self._ovl2_turn_started(turn_id, ev)
            self.session.add_user_turn(turn_id, audio_ref or "", len(audio) / UPLINK_RATE)
            trace = ({"turn_start_sample": ev.turn_start_sample, "last_prob": ev.last_prob, "threshold": ev.threshold,
                      "last_voiced_sample": ev.last_voiced_sample, "silence_ms": round(ev.silence_ms or 0.0, 1),
                      "input_revision": ev.input_revision} if self.cfg.turn_trace else {})
            if self._turn_model is not None:
                trace = {**trace, "turn_model": getattr(ev, "model", None), "threshold": ev.threshold,
                         **({"fallback_seen": True} if getattr(ev, "fallback_seen", False) else {})}
            await self._emit("turn.end", turn_id=turn_id, at_sample=ev.at_sample, complete_prob=ev.complete_prob,
                             reason=ev.reason, audio_s=len(audio) / UPLINK_RATE, **trace, **self._state_fields())
            if self._addr is not None:
                self._addr_begin(turn_id, audio, ev)  # voice + content verdict in parallel with the reply (before T1)
            if self._held is not None or (self._addressee_hook is not None
                                          and (self._addr is None or self._addressee_hook != self._addr_hook
                                               or self._addressee_owns(turn_id))):
                self._t1_begin(turn_id, audio, ev)    # controller.resume: respond / resume / ignore (core/resume.py)
            self._gen_task = asyncio.create_task(self._generate(turn_id, audio, ev.at_sample))
        finally:
            self._prime_turn_starting = False   # (a prime task made from here on runs after _generate's first step)
        if self.cfg.incomplete_probe and self.overlap is not None:
            ev_fallback = bool(getattr(ev, "fallback_seen", False)
                               or (self.turn_model_router is not None
                                   and getattr(self.turn_model_router, "candidate_fallback_seen", False)))
            self._hold = {"turn_id": turn_id, "epoch": self.session.epoch, "decided": asyncio.Event(),
                          "incomplete": False, "until": None, "write_until": None, "text": "",
                          "ev_reason": ev.reason, "ev_model": getattr(ev, "model", None),
                          "ev_complete_prob": ev.complete_prob, "ev_fallback": ev_fallback}
            if self._pp is not None:
                self._hold["t_turn_end"] = self.clock()
                self._hold["speech_end"] = self.clock() - (ev.silence_ms or 0.0) / 1000.0
            vote = (self._take_vote_handoff(ev, merged=len(audio) != raw_audio_len)
                    if self.cfg.incomplete_probe_reuse_vote else None)
            if vote is None:
                asyncio.create_task(self._incompleteness_probe(turn_id, audio, self.session.epoch, self.clock()))
            else:
                asyncio.create_task(self._incompleteness_probe(turn_id, audio, self.session.epoch, self.clock(),
                                                               vote=vote))
        elif self.cfg.incomplete_probe and self._pp is not None and self._pp.floor_without_model:
            # Zero-ASR pure-audio mode: preserve the exact deterministic PausePolicy floor (e.g. 800 ms)
            # without requiring an ASR overlap worker so FDB v1.0 pause handling stays strictly single-variable.
            ev_fallback = bool(getattr(ev, "fallback_seen", False)
                               or (self.turn_model_router is not None
                                   and getattr(self.turn_model_router, "candidate_fallback_seen", False)))
            hold = {"turn_id": turn_id, "epoch": self.session.epoch, "decided": asyncio.Event(),
                    "incomplete": False, "until": None, "write_until": None, "text": "",
                    "ev_reason": ev.reason, "ev_model": getattr(ev, "model", None),
                    "ev_complete_prob": ev.complete_prob, "ev_fallback": ev_fallback,
                    "t_turn_end": self.clock(),
                    "speech_end": self.clock() - (ev.silence_ms or 0.0) / 1000.0}
            self._pp_release(hold, p=None, inc=False, lang=self.cfg.input_language, failed=False)
            hold["decided"].set()
            self._hold = hold
            if self.cfg.incomplete_probe_reuse_vote:
                self._drop_vote_handoff()
        else:
            self._hold = None
            if self.cfg.incomplete_probe_reuse_vote:
                self._drop_vote_handoff()
        asyncio.create_task(self._transcribe_later(turn_id, audio))
        if echo_check:
            asyncio.create_task(self._echo_turn_check(turn_id, audio, self.session.epoch))

    def _echo_turn_suspect(self, ev: EndpointEvent) -> bool:
        """overlap_echo_filter: a short turn that started while a reply was audible and got no overlap decision."""
        if not self.cfg.overlap_echo_filter or self.overlap is None or ev.turn_start_sample is None:
            return False
        if (ev.speech_ms or 0.0) > self.cfg.overlap_echo_turn_max_s * 1000.0:
            return False
        if self._last_overlap_onset is not None and self._last_overlap_onset >= ev.turn_start_sample - 512:
            return False                     # the overlap path judged this utterance already
        onset_at = self.clock() - max(0, self.detector.position - ev.turn_start_sample) / UPLINK_RATE
        return bool(self._echo_responses(onset_at))

    def _unsent_reply(self) -> ResponseRecord | None:
        """The current reply if it is still open on the client (no response.done / cancel sent for it) and has not
        sent an audio frame, whatever gen_state says: after response.text_done gen_state is idle while the TTS may
        still be working on the first clause, and play_state stays idle until that frame goes out."""
        resp = self.session.current_response
        if (resp is None or resp.final_ack is not None or resp.closed or resp.first_audio_sent_at is not None
                or self.play_state != "idle" or self.gen_state == "cancelling"):
            return None
        return resp

    def _unsent_reply_to_last_turn(self) -> bool:
        """The reply to the user's latest turn exists, is still running and has sent no audio (pause_policy)."""
        resp = self.session.current_response
        hold = self._hold
        if resp is None or resp.status != "active" or resp.first_audio_sent_at is not None or self.play_state != "idle":
            return False
        if resp.turn_id != self._last_turn_id or getattr(resp, "kind", "user") != "user":
            return False
        t_end = hold.get("t_turn_end") if (hold is not None and hold.get("turn_id") == resp.turn_id) else None
        t_end = t_end if t_end is not None else resp.created_at
        return self.clock() - t_end <= self._pp.cancel_unsent_max_s

    def _fresh_reply_to_last_turn(self) -> ResponseRecord | None:
        """D3 (fresh_reply_yield_ms): the reply to the user's latest turn is playing and its first audio went out
        less than fresh_reply_yield_ms ago. Announcements and other replies are left to the overlap path."""
        if self.cfg.fresh_reply_yield_ms <= 0 or self._d3_off:
            return None
        resp = self.session.current_response
        if (resp is None or resp.status != "active" or resp.first_audio_sent_at is None
                or self.play_state not in ("body", "draining")):
            return None
        if resp.turn_id != self._last_turn_id or getattr(resp, "kind", "user") != "user":
            return None
        if (self.clock() - resp.first_audio_sent_at) * 1000.0 >= self.cfg.fresh_reply_yield_ms:
            return None
        return resp

    # ------------------------------------------------------------------ D3 echo guard (fresh_reply_max_misses)
    def _d3_arm(self, resp: ResponseRecord) -> None:
        w = {"resp": resp, "t": self.clock(), "turn_id": None, "done": False}
        self._d3_watch = w
        task = asyncio.create_task(self._d3_timeout(w))
        self._settle_tasks.add(task)
        task.add_done_callback(self._settle_tasks.discard)

    async def _d3_timeout(self, w: dict[str, Any]) -> None:
        await asyncio.sleep(self.cfg.fresh_reply_verify_s)
        # the user is still in the utterance that made D3 yield (a continuation longer than the verify window; the
        # reply stopped playing, so this is not its echo): the turn decides when it closes (_d3_on_turn)
        while (not w["done"] and w["turn_id"] is None and not self.closed
               and self.detector.state is not InputState.SILENCE):
            await asyncio.sleep(0.1)
        if not w["done"] and w["turn_id"] is None and not self.closed:
            await self._d3_miss(w, "no_turn")

    async def _d3_on_turn(self, turn_id: str, ev: EndpointEvent) -> None:
        """A turn closed: the one that follows a D3 yield is checked; any other is a normal turn."""
        w = self._d3_watch
        if w is not None and not w["done"] and w["turn_id"] is None:
            w["turn_id"] = turn_id
            self._d3_watch = None
            if (ev.speech_ms or 0.0) < self.cfg.fresh_reply_min_speech_ms:
                if not self.cfg.fresh_reply_short_by_transcript:
                    await self._d3_miss(w, "short_turn", speech_ms=round(ev.speech_ms or 0.0))
                    return
                w["short_ms"] = round(ev.speech_ms or 0.0)  # short: its transcript decides (「故事。」 is a real one)
                task = asyncio.create_task(self._d3_transcript_timeout(turn_id, w))
                self._settle_tasks.add(task)
                task.add_done_callback(self._settle_tasks.discard)
            self._d3_by_turn[turn_id] = w               # decided by the turn's transcript
            return
        self._d3_misses = 0

    async def _d3_transcript_timeout(self, turn_id: str, w: dict[str, Any]) -> None:
        """A short turn after a D3 yield whose transcript never arrives (an empty transcript emits nothing)."""
        await asyncio.sleep(self.cfg.fresh_reply_verify_s)
        if self._d3_by_turn.get(turn_id) is w and not w["done"] and not self.closed:
            self._d3_by_turn.pop(turn_id, None)
            await self._d3_miss(w, "transcript_empty", speech_ms=w.get("short_ms"))

    async def _d3_on_transcript(self, fields: dict[str, Any]) -> None:
        w = self._d3_by_turn.pop(str(fields.get("turn_id")), None)
        if w is None or w["done"]:
            return
        text = (fields.get("text") or "").strip()
        status = fields.get("status")
        short = {"speech_ms": w["short_ms"]} if "short_ms" in w else {}
        if status in ("unclear", "failed") or not text:
            await self._d3_miss(w, f"transcript_{status if status in ('unclear', 'failed') else 'empty'}", **short)
        elif (self.cfg.overlap_echo_filter
              and _echo_of(text, self._d3_reference(w["resp"]), latin_words=self.cfg.overlap_echo_latin_words,
                           cjk_short_chars=self.cfg.overlap_echo_cjk_short_chars)):
            await self._d3_miss(w, "echo", **short)
        elif short and len(echo_text.norm(text)) < self.cfg.fresh_reply_short_min_chars:
            # a single sound (「啊。」「呵。」: what the leaked first syllable of a reply was transcribed as)
            await self._d3_miss(w, "short_turn", text_chars=len(echo_text.norm(text)), **short)
        else:
            w["done"] = True
            self._d3_misses = 0

    def _d3_reference(self, resp: ResponseRecord) -> str:
        """The withdrawn reply's text, also in the writing given to the Japanese voice (tts.readings)."""
        text = resp.text_full
        if self._readings:
            spoken, hit = self._readings.apply(text)
            if hit:
                text = text + "\n" + spoken
        return text

    async def _d3_miss(self, w: dict[str, Any], reason: str, **extra: Any) -> None:
        w["done"] = True
        resp: ResponseRecord = w["resp"]
        self._d3_misses += 1
        restored = self.session.restore_unheard(resp)
        await self._emit("turn.d3_miss", response_id=resp.response_id, reason=reason, misses=self._d3_misses,
                         restored=restored, **extra)
        # the page shows the withdrawn reply as 没出声 · 已取消 instead of 被打断
        await self._emit("response.withdrawn", response_id=resp.response_id, reason="d3_miss")
        if (self._d3_misses >= self.cfg.fresh_reply_max_misses
                or (reason == "echo" and self.cfg.fresh_reply_off_on_echo)) and not self._d3_off:
            self._d3_off = True
            await self._emit("turn.d3_disabled", misses=self._d3_misses, reason=reason)

    def _pp_release(self, hold: dict, p: float | None, inc: bool, lang: str | None, failed: bool, text: str = "",
                    finished: bool = False) -> None:
        """pause_policy: set the hold window from the release table (silence counted from the last voiced frame).
        ``finished``: finish_check judged the utterance finished - the table's hold rows do not apply.
        ``question_ms_en`` / ``dual_key`` may shorten the audio / read-only hold (``until``) while keeping
        ``write_until`` at the full text-tier release so write tools never run early."""
        cap_reason: str | None = None
        if failed:
            ms = write_ms = self._pp.probe_fail_ms
        elif p is None:
            if inc:
                ms = write_ms = self._pp.rule_incomplete_ms
            elif self._pp.floor_without_model:
                ms = write_ms = self._pp.floor_ms(lang)
            else:
                ms = write_ms = 0.0
        else:
            ms, write_ms, cap_reason = self._pp.release_decision(
                p, lang, text, finished=finished,
                ev_reason=hold.get("ev_reason"), ev_model=hold.get("ev_model"),
                ev_prob=hold.get("ev_complete_prob"), ev_fallback=bool(hold.get("ev_fallback")))
        base = hold.get("speech_end", self.clock())
        now = self.clock()
        hold["release_ms"] = ms
        hold["write_release_ms"] = write_ms
        hold["cap_reason"] = cap_reason
        until = base + ms / 1000.0
        hold["incomplete"] = ms > 0 and until > now
        hold["until"] = until if hold["incomplete"] else None
        w_until = base + write_ms / 1000.0
        hold["write_until"] = w_until if (write_ms > ms and w_until > now) else None

    async def _finish_check(self, turn_id: str, text: str, lang: str | None, p: float) -> bool:
        """pause_policy.finish_check: the release table is about to hold this turn longer than its floor - ask the
        model whether the utterance is structurally finished. True = release at the floor. A turn the table does
        not hold, or in another language, is not asked about (no request, no event)."""
        fc = self._finish_judge.cfg
        if lang not in fc.langs or not (text or "").strip():
            return False
        held = self._pp.release_ms(p, lang, text)
        floor = self._pp.release_ms(p, lang, text, finished=True)
        if held <= floor:
            return False
        t0 = self.clock()
        pu: float | None = None
        info: dict[str, Any] = {}
        timed_out = False
        try:
            pu, info = await asyncio.wait_for(self._finish_judge.judge(text), timeout=fc.timeout_ms / 1000.0)
        except asyncio.TimeoutError:
            timed_out = True
        except Exception as e:  # noqa: BLE001 - no verdict: the table's hold stays
            info = {"error": f"{type(e).__name__}: {e}"[:200]}
        finished = pu is not None and pu < fc.finished_below
        await self._emit("turn.finish_check", turn_id=turn_id, text=text, language=lang, p=p,
                         p_unfinished=None if pu is None else round(pu, 4), finished=finished,
                         ms=(self.clock() - t0) * 1000, timeout=timed_out, error=info.get("error"),
                         held_ms=held, release_ms=floor if finished else held)
        return finished

    @staticmethod
    def _hold_release_at(hold: dict, tier: bool = True) -> float | None:
        """When the pause guard of this hold lets the reply out (controller clock), or None (nothing holds it): the
        later of the probe's window (``until``, only while ``incomplete``) and a weak-evidence hold (``weak_until``,
        controller.resume.resume_evidence; independent of the probe). ``tier=False``: ``weak_until`` only."""
        out = None
        if tier and hold.get("incomplete") and hold.get("until"):
            out = hold["until"]
        w = hold.get("weak_until")
        if w is not None and (out is None or w > out):
            out = w
        return out

    def _holding(self) -> bool:
        """A reply exists whose audio is being held back because the utterance looked unfinished. A weak-evidence /
        pause hold (``weak``: controller.resume.resume_evidence strong, pause_hold) counts while the previous reply is
        still fading out too (its stop ack late): that hold is written right after the user cut her, and the user
        going on must still withdraw the unsent reply. Without ``weak`` only ``idle`` counts, as before."""
        hold = self._hold
        resp = self.session.current_response
        until = self._hold_release_at(hold) if hold is not None else None
        return bool(hold is not None and until is not None and self.clock() < until
                    and hold["epoch"] == self.session.epoch and resp is not None and resp.first_audio_sent_at is None
                    and (self.play_state == "idle" or (self.play_state == "fading" and bool(hold.get("weak")))))

    async def _incompleteness_probe(self, turn_id: str, audio: np.ndarray, epoch: int, t_end: float,
                                    vote: dict[str, Any] | None = None) -> None:
        if self._eou is not None or self.cfg.asr_auto_language:
            if vote is not None:
                return await self._incompleteness_probe_ear(turn_id, audio, epoch, t_end, vote=vote)
            return await self._incompleteness_probe_ear(turn_id, audio, epoch, t_end)
        text, why = "", ""
        try:
            # only the ending matters: transcribe the last 3 s with a short token budget (median probe 576 -> ~300 ms)
            tail = audio[-UPLINK_RATE * 3:]
            il = self.cfg.input_language
            lang_req = self._ear_fixed() or (il if il in ("ja", "zh", "en") else "ja")
            r = await asyncio.wait_for(self.overlap.transcribe(tail, max_new_tokens=24, language=lang_req),
                                       timeout=self.cfg.incomplete_probe_timeout_ms / 1000.0)
            if getattr(r, "error", None):
                raise RuntimeError(str(r.error))
            text = (r.text or "").strip()
            if il == "zh":
                inc, why = looks_incomplete_zh(text)
            elif il == "en":
                inc, why = False, "no_en_rule"
            else:
                inc, why = looks_incomplete(text)
        except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
            inc, why = False, f"probe_failed:{type(e).__name__}"
            if getattr(self.cfg, "benchmark_mode", False):
                await self._emit(
                    "error",
                    code="probe_asr_error",
                    message=f"{type(e).__name__}: {e}",
                    turn_id=turn_id,
                )
        hold = self._hold
        if hold is not None and hold["turn_id"] == turn_id:
            hold["text"] = text
            hold["failed"] = why.startswith("probe_failed")   # (controller.tools: a write does not run on it)
            hold["incomplete"] = inc
            hold["until"] = (t_end + self.cfg.incomplete_hold_ms / 1000.0) if inc else None
            hold["decided"].set()
        if text:
            self._hold_words(turn_id, text, "probe")   # (addressee.split) the ear heard the turn's end
        trace = {"language": (self.cfg.input_language if self.cfg.input_language in ("ja", "zh", "en") else "ja"), "p": None} if self.cfg.turn_trace else {}
        await self._emit("turn.probe", turn_id=turn_id, text=text, incomplete=inc, reason=why, ms=(self.clock() - t_end) * 1000,
                         **trace)

    async def _probe_from_vote(self, v: dict[str, Any], req: str, timeout: float) -> tuple[tuple[str, Any] | None, str]:
        """incomplete_probe_reuse_vote: the bound vote's (text, asr language), waited for at most ``timeout``;
        (None, why) when it cannot be used: another request language or no ASR call ("mismatch": it is stopped, as
        _vote_log stops it when the option is off), it failed ("error"), or it is not in yet ("timeout": left
        running, the probe's own call races it - _probe_own_call)."""
        t = v.get("task")
        if t is None or v.get("req") != req:
            if t is not None and not t.done():
                t.cancel()
            return None, "mismatch"
        if not t.done():
            await asyncio.wait({t}, timeout=timeout)
        if not t.done():
            return None, "timeout"
        asr = v.get("asr")
        return (asr, "vote") if asr is not None else (None, "error")

    async def _probe_own_call(self, call: Awaitable[tuple[str, Any]], v: dict[str, Any] | None,
                              timeout: float) -> tuple[tuple[str, Any], bool]:
        """The probe's own ear call, with ``timeout`` as when incomplete_probe_reuse_vote is off, raced with the
        bound vote ``v`` while that is still running: (transcript, True) when the vote's comes in first. The call's
        error or timeout ends the probe as it does today; whichever has not finished is stopped."""
        own = asyncio.ensure_future(call)
        own.add_done_callback(lambda f: f.cancelled() or f.exception())   # (stopped late: nothing left unread)
        t = v.get("task") if v is not None else None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        try:
            while True:
                left = deadline - loop.time()
                if left <= 0:
                    raise TimeoutError()
                racing = t is not None and not t.done()
                done, _ = await asyncio.wait({own, t} if racing else {own}, timeout=left,
                                             return_when=asyncio.FIRST_COMPLETED)
                if own in done:
                    return own.result(), False
                if racing and t in done and v is not None and v.get("asr") is not None:
                    return v["asr"], True
                # (nothing in time, or the vote failed: the own call goes on, alone, until its deadline)
        finally:
            if not own.done():
                own.cancel()
            if t is not None and not t.done():
                t.cancel()

    async def _incompleteness_probe_ear(self, turn_id: str, audio: np.ndarray, epoch: int, t_end: float,
                                        vote: dict[str, Any] | None = None) -> None:
        """The probe on the new ear: ASR language detection and / or the trained classifier (turn/textclf.py).
        ``vote`` (incomplete_probe_reuse_vote): the turn vote bound to this turn's speech; its transcript is used
        instead of a new ear call when it comes in time (else the probe's own call, with its whole time, while the
        vote may still win)."""
        text, why, lang, p, thr = "", "", None, None, None
        latin: str | None = None
        ac_task = None
        extra_ac: dict[str, Any] = {}
        src: dict[str, Any] = {}
        if self._pp_acoustic is not None:
            ac_task = asyncio.get_running_loop().run_in_executor(None, self._pp_acoustic.p_acoustic, audio)
        try:
            tail = audio[-int(UPLINK_RATE * self.cfg.incomplete_tail_s):]
            req = self._ear_phrase_language()
            if vote is None:
                if self.cfg.incomplete_probe_reuse_vote:
                    src = {"source": "fresh"}
                text, asr_lang = await asyncio.wait_for(
                    self._ear(self.overlap, "transcribe", tail, req, max_new_tokens=self.cfg.incomplete_max_tokens),
                    timeout=self.cfg.incomplete_probe_timeout_ms / 1000.0)
            else:
                # the vote gets PROBE_VOTE_WAIT_SHARE of the probe's time (at most PROBE_VOTE_WAIT_MAX_S); then (or at
                # once after an unusable / failed vote) the probe's own call with its whole time, as when the option
                # is off, raced with the vote if that still runs: a call that is in time today is in time here too,
                # and the verdict is at most that wait later than today's
                budget = self.cfg.incomplete_probe_timeout_ms / 1000.0
                got, how = await self._probe_from_vote(vote, req,
                                                       min(budget * PROBE_VOTE_WAIT_SHARE, PROBE_VOTE_WAIT_MAX_S))
                if got is not None:
                    src = {"source": "vote"}
                    text, asr_lang = got
                else:
                    src = {"source": "fresh", "vote_miss": how}
                    (text, asr_lang), late = await self._probe_own_call(
                        self._ear(self.overlap, "transcribe", tail, req, max_new_tokens=self.cfg.incomplete_max_tokens),
                        vote if how == "timeout" else None, budget)
                    if late:
                        src = {"source": "vote", "vote_late": True}
            if self.cfg.input_language in ("ja", "zh", "en"):
                lang = self.cfg.input_language
            elif asr_lang in ("ja", "zh"):
                lang = asr_lang
            else:
                lang = "zh" if detect_script(text) == "zh" else "ja"
            latin = self._probe_latin(text, asr_lang)
            if latin:
                lang = latin
            use_eou = (self._eou is not None and lang in self._eou.langs
                       and (lang != self.cfg.incomplete_latin_language or latin is not None))
            if use_eou:
                p = self._eou.prob(text, lang)
                if ac_task is not None and lang == "ja":
                    try:
                        p_ac = await asyncio.wait_for(asyncio.shield(ac_task), timeout=0.3)
                        extra_ac = {"p_text": round(p, 4), "p_acoustic": round(p_ac, 4)}
                        p = self._pp_acoustic.fused(p, p_ac)
                    except Exception as e:  # noqa: BLE001
                        extra_ac = {"acoustic_error": type(e).__name__}
                thr = (self.cfg.incomplete_threshold if (self.cfg.incomplete_threshold is not None and not latin)
                       else self._eou.threshold(lang))
                inc, why = p >= thr, f"model:{lang}:p={p:.3f}"
            elif lang == "zh":
                inc, why = looks_incomplete_zh(text)
            elif lang == "en":
                inc, why = False, "no_en_rule"
            else:
                inc, why = looks_incomplete(text)
        except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
            inc, why = False, f"probe_failed:{type(e).__name__}"
            if getattr(self.cfg, "benchmark_mode", False):
                await self._emit(
                    "error",
                    code="probe_asr_error",
                    message=f"{type(e).__name__}: {e}",
                    turn_id=turn_id,
                )
        finished = False
        if (self._finish_judge is not None and p is not None and not why.startswith("probe_failed")
                and self._pp is not None and self._pp.has_table
                and self._hold is not None and self._hold["turn_id"] == turn_id):
            finished = await self._finish_check(turn_id, text, lang, p)
        hold = self._hold
        extra: dict[str, Any] = {"threshold": thr} if self.cfg.turn_trace else {}
        cap_ev: tuple[str, dict[str, Any]] | None = None
        if hold is not None and hold["turn_id"] == turn_id:
            hold["text"] = text
            hold["failed"] = why.startswith("probe_failed")   # (controller.tools: a write does not run on it)
            if self._pp is not None and self._pp.has_table:
                self._pp_release(hold, p, inc, lang, failed=why.startswith("probe_failed"), text=text,
                                 finished=finished)
                extra["release_ms"] = hold["release_ms"]
                cr = hold.get("cap_reason")
                if cr == "question_cap":
                    cap_ev = ("turn.question_cap", {
                        "turn_id": turn_id, "language": lang, "p": p,
                        "release_ms": hold["release_ms"], "write_release_ms": hold.get("write_release_ms"),
                        "ev_reason": hold.get("ev_reason"), "ev_model": hold.get("ev_model"),
                    })
                elif cr == "dual_key":
                    cap_ev = ("turn.dual_key", {
                        "turn_id": turn_id, "language": lang, "p": p,
                        "ev_model": hold.get("ev_model"), "ev_complete_prob": hold.get("ev_complete_prob"),
                        "release_ms": hold["release_ms"], "write_release_ms": hold.get("write_release_ms"),
                    })
            else:
                hold["incomplete"] = inc
                hold["until"] = (t_end + self.cfg.incomplete_hold_ms / 1000.0) if inc else None
            hold["decided"].set()
        if text:
            self._hold_words(turn_id, text, "probe")   # (addressee.split) the ear heard the turn's end
        await self._emit("turn.probe", turn_id=turn_id, text=text, incomplete=inc, reason=why, ms=(self.clock() - t_end) * 1000,
                         language=lang, p=p, **extra, **extra_ac, **src)
        if cap_ev is not None:
            await self._emit(cap_ev[0], **cap_ev[1])

    async def _await_hold(self, epoch: int, *, wait_probe: bool = True) -> None:
        """Before the first audio frame of a reply: wait for the probe, then for the hold window if incomplete (and a
        weak-evidence hold, ``weak_until``). ``wait_probe=False`` (the second wait after the T1 decision): no wait for
        the probe's verdict, only for what holds the reply now."""
        hold = self._hold
        if hold is None or hold["epoch"] != epoch:
            return
        # (a weak-evidence hold checks the session epoch too; without one the events stay as before)
        if hold.get("weak_until") is not None and self.session.epoch != epoch:
            return
        if wait_probe:
            try:
                await asyncio.wait_for(hold["decided"].wait(),
                                       timeout=self.cfg.incomplete_probe_timeout_ms / 1000.0 + 0.3)
            except asyncio.TimeoutError:
                if hold.get("weak_until") is None:
                    return
        until = self._hold_release_at(hold)
        if until is not None:
            remaining = until - self.clock()
            if remaining > 0:
                if hold.get("weak_until") is not None and self.session.epoch != epoch:
                    return
                await self._emit("turn.hold", turn_id=hold["turn_id"], ms=remaining * 1000, text=hold["text"],
                                 **({"weak": True} if hold.get("weak") else {}))
                while True:
                    until = self._hold_release_at(hold)
                    if until is None or self.session.epoch != epoch:
                        break
                    rem = until - self.clock()
                    if rem <= 0:
                        break
                    await asyncio.sleep(min(0.05, rem) if self.cfg.hold_precise_sleep else 0.05)

    async def _await_input_quiet(self, resp: ResponseRecord, epoch: int) -> None:
        """D2 (first_audio_onset_wait_ms): the reply's first audio does not start while the user is starting to talk
        (endpoint in onset_candidate / speaking, i.e. before or just after speech_started): wait until the input is
        quiet again or speech_started has cancelled the unsent reply, at most first_audio_onset_wait_ms."""
        busy = (InputState.ONSET_CANDIDATE, InputState.SPEAKING)
        if self.detector.state not in busy:
            return
        t0 = self.clock()
        limit = self.cfg.first_audio_onset_wait_ms / 1000.0
        while self.detector.state in busy and self.session.epoch == epoch and self.clock() - t0 < limit:
            await asyncio.sleep(0.01)
        await self._emit("response.onset_wait", response_id=resp.response_id, ms=(self.clock() - t0) * 1000,
                         input_state=self.detector.state.value, cancelled=self.session.epoch != epoch)

    async def _transcribe_later(self, turn_id: str, audio: np.ndarray) -> None:
        req_audio = getattr(self, "_split_req_audio", {}).get(turn_id)
        if req_audio is not None:
            audio = req_audio                    # (addressee.split: the request carried an earlier piece's audio too)
        await self._transcribe_later_inner(turn_id, audio)

    async def _transcribe_later_inner(self, turn_id: str, audio: np.ndarray) -> None:
        if self._reply_transcripts:
            # the reply worker transcribes the turn itself (cascade brain): wait for its done (10 s at most) and
            # transcribe here only if that reply ended without a transcript (e.g. cancelled before done)
            # (addressee.split.pending_wait_ms: a reply cancelled because the user went on talking ends this wait at
            # once, ``_split_reply_gone``; off = the poll alone)
            kick = None
            if self._addr is not None and self._split_pending_on():
                kick = self.__dict__.setdefault("_late_kick", {}).setdefault(turn_id, asyncio.Event())
            try:
                for _ in range(100):
                    r0 = self.session.current_response
                    if (turn_id in self._reply_transcribed or r0 is None or r0.turn_id != turn_id
                            or r0.gen_done_at is not None):
                        break
                    if kick is None:
                        await asyncio.sleep(0.1)
                        continue
                    if kick.is_set():
                        break
                    try:
                        await asyncio.wait_for(kick.wait(), timeout=0.1)
                    except asyncio.TimeoutError:
                        pass
            finally:
                if kick is not None:
                    self._late_kick.pop(turn_id, None)
        elif (self.cfg.transcriber or "main") == "main" or (self.cfg.transcriber == "overlap" and self.overlap is None):
            # Never compete with the reply for the main worker: wait until the reply has produced its
            # first token (or 3 s), then transcribe at low priority.
            for _ in range(30):
                r0 = self.session.current_response
                if r0 is None or r0.first_token_at is not None or r0.turn_id != turn_id:
                    break
                await asyncio.sleep(0.1)
        if turn_id in self._reply_transcribed or turn_id in self._echo_dropped:
            if self._addr is not None and not self._reply_transcripts and not self._addr_is_audio_mode():
                self._addr_on_frame(turn_id, {"event": "transcript", "text": "", "status": "empty"})
            return
        if self.overlap is None and not self._reply_transcripts:
            return  # Pure-audio zero-ASR mode: no external ASR transcription worker configured or needed
        try:
            client = await self._transcriber_client()
            if client is self.understand and not self._reply_transcripts:
                # The reply worker itself (Step-Audio): input_language=auto is transcribed in the reply language
                # so the text history stays in one language (it translates foreign speech). Unchecked, as before.
                r = await client.transcribe(audio, language=self._input_asr_language())
                if getattr(r, "error", None):
                    raise RuntimeError(str(r.error))
                if self._resume.enabled and turn_id in self._echo_dropped:
                    return                       # controller.resume: a turn dropped meanwhile (resumed / ignored)
                if r.text:
                    self._companion_scan_crisis_only(r.text)
                    self.session.set_transcript(turn_id, r.text)
                    self._note_user_language(turn_id, r.text)
                    await self._emit("conversation.item.transcript", turn_id=turn_id, text=r.text, status="done",
                                     revision=self.session.history_revision)
                else:
                    self.session.set_transcript(turn_id, "", status="empty")
                    await self._emit("conversation.item.transcript", turn_id=turn_id, text="", status="empty",
                                     revision=self.session.history_revision)
                return

            # An ASR worker (the ear, or a cascade brain that forwards to it): the same language and the same
            # degenerate-transcript check with one retry as the cascade brain's own transcription (asr/retry.py).
            async def call(language: str) -> tuple[str, str | None]:
                r = await client.transcribe(audio, language=language)
                if getattr(r, "error", None):
                    raise RuntimeError(str(r.error))
                return (r.text or "").strip(), getattr(r, "language", None)

            ct = await checked_transcribe(call, self._turn_asr_language(), len(audio) / UPLINK_RATE)
            ct = await apply_short_prior(call, ct, self._asr_prior(turn_id), len(audio) / UPLINK_RATE)
            if self._addr is not None and not self._reply_transcripts and not self._addr_is_audio_mode():
                # Audio-brain addressee rejection frontend: feed the parallel external ASR transcript
                # into the addressee gate so CAM++ + content judge decide before first audio plays.
                self._addr_on_frame(
                    turn_id,
                    {
                        "event": "transcript",
                        "text": ct.text or "",
                        "status": ct.status or ("ok" if ct.text else "empty"),
                    },
                )
            if ct.text:
                # (addressee.split) a pause / stop heard late still halts the draft it was said over, whatever the
                # turn's own verdict was
                self._hold_words(turn_id, ct.text, "late")
                if self._addr is not None:
                    self._addr_late_words(turn_id)       # (split.pending_wait_ms: the gate's transcript wait ends)
            if self._addr is not None:
                await self._addr_wait_decided(turn_id)   # a turn not said to her never reaches history / memory
            if turn_id in self._echo_dropped:
                return
            if ct.status == "unclear":
                if getattr(self.cfg, "benchmark_mode", False) and isinstance(ct.meta, dict) and ct.meta.get("retry_error"):
                    await self._emit(
                        "error",
                        code="asr_retry_error",
                        message=str(ct.meta["retry_error"]),
                        turn_id=turn_id,
                        asr=ct.meta,
                    )
                await self._set_unclear(turn_id, asr=ct.meta)
            elif ct.text:
                self._companion_scan_crisis_only(ct.text)
                self.session.set_transcript(turn_id, ct.text)
                self._ep("on_transcript", turn_id, ct.text, "ok", "late")
                self._note_user_language(turn_id, ct.text)
                await self._emit("conversation.item.transcript", turn_id=turn_id, text=ct.text, status="done",
                                 revision=self.session.history_revision, asr=ct.meta)
                if (self.earfix_link is not None and self._reply_transcripts and self.brain_ab is None
                        and not self.earfix_link.skips(ct.text)):
                    # a cascade reply cancelled before done (barge-in, pause handling, D3, error): its brain-side fix
                    # is lost, so fix the ear's transcript in the background for the model history (no turn waits)
                    self.earfix_link.fix_later(turn_id, ct.text, self._earfix_fix_fields(turn_id),
                                               self._earfix_set_model_text)
            else:
                self.session.set_transcript(turn_id, "", status="empty")
                await self._emit("conversation.item.transcript", turn_id=turn_id, text="", status="empty",
                                 revision=self.session.history_revision, asr=ct.meta)
        except Exception as e:  # noqa: BLE001
            if self._addr is not None and not self._reply_transcripts and not self._addr_is_audio_mode():
                self._addr_on_frame(turn_id, {"event": "transcript", "text": "", "status": "empty"})
            self.session.set_transcript(turn_id, "", status="failed")
            await self._emit("conversation.item.transcript", turn_id=turn_id, text="", status="failed", error=str(e))

    def _start_proactive_voice(self, text: str, *, turn_id: str) -> bool:
        """Speak an idle proactive companion check-in via the standard TTS + barge-in pipeline.

        Strict fail-closed guards: refuses whenever ``benchmark_mode`` is on, the controller is closed,
        the floor is not free, or a generation task is already active.
        """
        clean = (text or "").strip()
        if not clean or self.closed or getattr(self.cfg, "benchmark_mode", False):
            return False
        if self.harness is not None:
            if not self.floor_free():
                return False
        else:
            if (
                self.detector.state.value != "silence"
                or self.gen_state != "idle"
                or self.play_state != "idle"
                or self.session.current_response is not None
                or getattr(self, "_held", None) is not None
                or (self._tts_task is not None and not self._tts_task.done())
):
                return False
        if self._gen_task is not None and not self._gen_task.done():
            return False
        self._hold = None
        self._gen_task = asyncio.create_task(self._generate(turn_id, None, 0, proactive_text=clean))
        return True

    async def on_text_turn(self, text: str, *, author: str | None = None) -> dict[str, Any]:
        """Accept a live-room viewer danmaku / text message and trigger a spoken reply if the floor is free."""
        ctrl_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
        bidi_re = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
        clean = re.sub(r"\s+", " ", ctrl_re.sub(" ", bidi_re.sub("", str(text or "")))).strip()
        if not clean:
            raise ValueError("弹幕或文本消息不能为空")
        if len(clean) > 300:
            raise ValueError("弹幕消息不能超过 300 字")
        clean_author: str | None = None
        if isinstance(author, str) and author.strip():
            a = re.sub(r"\s+", " ", ctrl_re.sub("", bidi_re.sub("", author))).strip()[:32]
            clean_author = a or None
        if self.closed or getattr(self.cfg, "benchmark_mode", False):
            return {"accepted": False, "reason": "unavailable"}
        if (
            self.detector.state.value != "silence"
            or self.gen_state != "idle"
            or self.play_state != "idle"
            or self.session.current_response is not None
            or getattr(self, "_held", None) is not None
            or self._holding()
            or (self._gen_task is not None and not self._gen_task.done())
            or (self._tts_task is not None and not self._tts_task.done())
):
            return {"accepted": False, "reason": "busy"}
        # Reserve the floor synchronously before any await so concurrent announcements/proactive tasks cannot race,
        # and clear any settled probe record left in `_hold` (same pattern as `_start_proactive_voice`).
        self.gen_state = "requested"
        self._hold = None
        # Prefix viewer-attributed danmaku turns as `live-dm-*` so owner long-term memory is not polluted by third parties.
        turn_id = f"{'live-dm' if clean_author else 'live-self'}-{uuid.uuid4().hex[:10]}"
        display_text = f"{clean_author}: {clean}" if clean_author else clean
        model_text = f"[直播间弹幕 · {clean_author}] {clean}" if clean_author else clean
        try:
            self._companion_scan_crisis_only(clean)
            self.session.add_user_turn(turn_id, audio_ref="", audio_s=0.0)
            self.session.set_transcript(turn_id, display_text, status="done", model_text=model_text)
            if not clean_author:
                # Only update ASR language prior on host-authored turns (viewer danmaku must not skew host ASR).
                self._note_user_language(turn_id, clean)
            await self._emit("turn.end", turn_id=turn_id, reason="live_danmaku", speech_ms=0)
            await self._emit(
                "conversation.item.transcript",
                turn_id=turn_id,
                text=display_text,
                status="done",
                revision=self.session.history_revision,
                source="live_danmaku",
                **({"author": clean_author} if clean_author else {}),
)
            self._gen_task = asyncio.create_task(self._generate(turn_id, None, 0, user_text=model_text))
        except BaseException:
            if self._gen_task is None or self._gen_task.done():
                self.gen_state = "idle"
            raise
        return {"accepted": True, "turn_id": turn_id, "text": clean, "author": clean_author}

    async def _generate(self, turn_id: str, audio: np.ndarray | None, end_sample: int,
                        injected: Notification | None = None, presence_batch: Any = None,
                        proactive_text: str | None = None, user_text: str | None = None) -> None:
        is_injected = injected is not None or presence_batch is not None or proactive_text is not None
        if self._stop_blocks(turn_id, is_injected):
            self.session.log("stop.blocked", turn_id=turn_id, injected=is_injected)
            return
        epoch = self.session.epoch
        handle = self.tts.new_handle()
        resp = self.session.begin_response(turn_id, handle)
        if self.cfg.prefix_prime:
            self._cancel_prefix_prime()      # (a prime still in flight never runs beside a real request, of any kind)
        if self._split_stop_on():
            resp.stop_v = getattr(self, "_stop_version", 0)   # (addressee.split: no audio once the stop button is pressed)
        resp.client = self.understand        # the whole reply (tool rounds included) stays on this worker
        resp.brain = self.brain_id
        if self._addr is not None and not is_injected and audio is not None and self._split_stop_on():
            pend = self._split_pending_pieces(turn_id)
            if pend:
                # addressee.split.pending_wait_ms: an earlier piece of this utterance still waits for its verdict
                # (its reply went when the user talked on): the request is built once it is in, or the wait is up
                self.gen_state = "requested"
                await self._split_wait_pending(turn_id, pend)
            self._split_fill_history(turn_id)    # (addressee.split) earlier accepted turns whose words came early
        if self._addr is not None and not is_injected and audio is not None and self._addr_joined_prev(turn_id):
            # addressee.split.joint_verdict: the earlier piece's words go into the history first; both request
            # snapshots (text history, harness items) are taken after, from the same history
            self.gen_state = "requested"
            await self._split_prepare_history(turn_id)
            audio = self._split_request_audio(turn_id, audio)   # (its words never came: its audio goes along)
        if self.harness is not None:
            self._harness_begin(resp, injected, presence_batch=presence_batch)
        if proactive_text is not None:
            resp.kind = "proactive"
        if self.brain_ab is not None and not is_injected and audio is not None:
            self._ab_begin(resp, epoch)          # audio brain: transcript, identity, co-pilot (core/audio_brain.py)
        elif self.brain_ab is not None and injected is not None:
            self._ab_begin_notice(resp)          # audio brain announcing a result: no repeat of the receipt
        self.gen_state = "requested"
        resp_t0 = self.clock()
        history, pending = self.session.history_for_model(exclude_turn=turn_id, merge_user_turns=self.cfg.merge_user_turns,
                                                          max_items=self.cfg.history_max_items)
        # plan §3.3.3: at most one untranscribed previous user turn is fed as raw audio; we
        # simplify for the baseline by sending only text history and the current audio.
        text_history = [h for h in history if h["role"] in ("user", "assistant")]
        lang = self.cfg.reply_language or "ja"
        await self._emit("response.created", response_id=resp.response_id, turn_id=turn_id, epoch=epoch,
                         audio_handle=handle, reply_language=lang, input_language=self.cfg.input_language,
                         n_history=len(text_history), **self._state_fields(),
                         **(self._harness_created_fields(resp) if self.harness is not None
                            else ({"injected": True, "proactive": True} if resp.kind == "proactive" else {})),
                         **({"brain": resp.brain} if resp.brain is not None else {}))
        self._clause_queue = my_queue = asyncio.Queue()
        self._tts_task = asyncio.create_task(self._tts_pump(resp, epoch, queue=my_queue))
        self._track_pump(self._tts_task)
        try:
            # Language guard: a reply that starts in another language is thrown away before anything is spoken
            # and generated once more with its first token forced into the right script (turn/language.py).
            forced = False
            rewrite: str | None = None
            if proactive_text is not None:
                from alicization.harness.runtime import Continuation as _Cont

                cont: Continuation | None = _Cont(
                    kind="fixed", items=[], tools=[], round=0, text=proactive_text
)
            else:
                cont = self._harness_first_continuation(resp) if self.harness is not None else None
            while True:
                r = await self._respond_once(resp, epoch, audio, text_history, lang, resp_t0, forced, cont,
                                             **({"rewrite": rewrite} if rewrite is not None else {}),
                                             **({"user_text": user_text} if user_text is not None else {}))
                if r == "retry":
                    forced = True
                    continue
                if r == "rewrite":                     # controller.language_rewrite: the Chinese text, in Japanese
                    forced, rewrite = True, getattr(resp, "lang_rewrite_text", "") or ""
                    continue
                if r == "say_retry":            # reason.say_check: the think conclusion was not said as it is
                    forced = bool((resp.harness or {}).get("think_said", {}).get("force"))
                    continue
                if r in ("number_retry", "echo_retry"):  # stale_results.number_check / echo_check: once more
                    continue
                if r == "empty_retry":                   # controller.empty_gen_retries: empty completion -> retry
                    continue
                if r == "presence_affirm" and self.harness is not None:
                    cont = self._harness_presence_affirm_continuation(resp)
                    if cont is not None:
                        forced = False
                        continue
                    await self._finish_text(resp, epoch, resp.text_full, {})
                    break
                if r in ("repair", "repair_retry"):    # controller.repair: the corrected request, re-issued
                    cont = await self._repair_redo(resp, epoch, self._repair_last_gate, fresh=r == "repair_retry")
                    if cont is not None:
                        forced = False
                        continue
                    break
                if r == "tools" or r == "ab:copilot":     # harness only: run the round's tool calls, then continue
                    if r == "ab:copilot":
                        self._ab_take_calls(resp)       # the co-pilot's calls (audio brain, core/audio_brain.py)
                    if self._addr is not None:
                        await self._addr_wait_decided(resp.turn_id)   # no tool runs for a turn not said to her
                    cont = await self._harness_tool_round(resp, epoch)
                    if cont is not None and resp.harness.get("copilot") and cont.kind != "fixed":
                        # more rounds by the co-pilot if it needs them; the audio brain then speaks, with no tools
                        cont = await self._ab_after_round(resp, epoch, cont)
                    if cont is not None:
                        forced = False
                        continue
                    await self._finish_text(resp, epoch, resp.text_full, {})
                elif r == "ab:stop":        # audio brain, bare stop: the fixed line went out, nothing follows
                    await self._finish_text(resp, epoch, resp.text_full, {})
                elif r.startswith("ab:"):   # audio-brain guard: this request was dropped before a word of it went out
                    forced = False
                    continue
                break
        except Exception as e:  # noqa: BLE001
            log.exception("generate failed")
            if resp.detached is not None:
                self.session.log("resume.generate_failed", response_id=resp.response_id, error=str(e))
            else:
                resp.status = "failed"
                await self._emit("error", code="generate_failed", message=str(e), response_id=resp.response_id)
                self.gen_state = "idle"
        finally:
            if resp.ab is not None:
                self._ab_end(resp)
            if resp.detached is not None:
                resp.detached.finish()           # held reply (controller.resume): its text source is complete
            elif self._split_stop_on():
                # (addressee.split) the pump has this generation's own queue: end it, whoever holds the shared one now
                # (a resumption that took over must not be ended; this pump must not wait forever)
                await my_queue.put(None)
            elif self._clause_queue is not None and (not self._resume.enabled or self._clause_queue is my_queue):
                # (controller.resume: a cancelled generation whose finally runs after a resumed reply took the queue
                # must not end that reply: seen in the addressee smoke, the resumed response ended with 0 clauses)
                await self._clause_queue.put(None)

    def _echo_template(self, resp: ResponseRecord, lang: str) -> str:
        """stale_results.echo_check, second echo: the result said from a template (the envelope's answer as it is)."""
        from alicization.harness.echo_check import template
        from alicization.harness.number_check import parse_envelope
        env = parse_envelope((resp.harness.get("notification_item") or {}).get("envelope") or "") or {}
        p = env.get("payload") or {}
        answer = (p.get("answer") or p.get("summary") or "") if isinstance(p, dict) else ""
        return template(lang, str(answer))

    async def _number_retry(self, resp: ResponseRecord, lang: str, issues: list[dict[str, Any]]) -> str:
        """stale_results.number_check: a clause of an announcement said a number its result does not have. The clause
        was not spoken; the announcement is generated once more with the result's numbers (and what was already
        said) in the reminder."""
        from alicization.harness.number_check import envelope_answers, number_note, parse_envelope
        env = parse_envelope((resp.harness.get("notification_item") or {}).get("envelope") or "") or {}
        resp.harness["number_retried"] = True
        resp.harness["number_said"] = [c.text for c in resp.clauses]
        units = self.harness.stale_cfg.get("number_note_units", "always")
        resp.harness["number_note"] = number_note(
            lang, envelope_answers(env), resp.text_full,
            context=self.harness.stale_cfg.get("number_context", "off") == "on",
            **({"units": units} if units != "always" else {}))
        await self._emit("harness.number_check", response_id=resp.response_id, action="retry",
                         issues=_number_issues(issues), said=resp.text_full)
        return "number_retry"

    def _push_tws_playback_state(self, resp: ResponseRecord | None, *, force: bool = False,
                                 tts_lead_s: float | None = None) -> None:
        """Push real downlink playback watermark to an active TWS brain worker (inert for non-TWS brains)."""
        active = getattr(self, "_tws_active", None)
        if active is None or resp is None or active.get("response_id") != resp.response_id:
            return
        if tts_lead_s is not None and tts_lead_s >= 0:
            prev = active.get("tts_lead_s")
            active["tts_lead_s"] = tts_lead_s if prev is None else 0.5 * (prev + tts_lead_s)
        now = self.clock()
        if not force and now - float(active.get("last_push_t", 0.0)) < 0.04:
            return
        active["last_push_t"] = now
        client = active.get("client")
        rid = active.get("rid")
        if client is None or not rid or not callable(getattr(client, "playback_state", None)):
            return
        unplayed_s = max(0, resp.sent_samples - resp.rendered_samples) / DOWNLINK_RATE
        pending_clauses = sum(1 for c in resp.clauses if c.end_sample is None and not c.skipped)
        payload = {
            "unplayed_s": round(unplayed_s, 3),
            "pending_clauses": pending_clauses,
            "seen_clauses": len(resp.clauses),
            "tts_lead_s": round(float(active.get("tts_lead_s") or 0.0), 3),
        }
        try:
            task = asyncio.get_running_loop().create_task(client.playback_state(rid, **payload))
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        except RuntimeError:
            pass

    async def _respond_once(self, resp: ResponseRecord, epoch: int, audio: np.ndarray | None,
                            text_history: list[dict[str, str]], lang: str, resp_t0: float, forced: bool,
                            cont: Continuation | None = None, rewrite: str | None = None,
                            user_text: str | None = None) -> str:
        """One generation request. Returns "retry" when the reply started in the wrong language (nothing of it
        was shown or spoken), "tools" (harness only) when it ended in tool calls, otherwise "done". ``cont``
        (harness only) replaces the user's audio with typed items: a tool continuation or a notification."""
        rid = uuid.uuid4().hex
        und = resp.client if resp.client is not None else self.understand
        start_clauses = len(resp.clauses)
        guard = self.cfg.language_guard
        sampling = dict(self.cfg.sampling, **FORCED_SAMPLING.get(lang, {})) if forced else self.cfg.sampling
        if rewrite is not None:
            from alicization.turn.language import ZH_GRAMMAR_CHARS
            sampling = dict(sampling, ban_chars="".join(sorted(ZH_GRAMMAR_CHARS)))
        # fragments too short to tell the language (「大丈夫？」) or only weakly Chinese (a kana-free run of 8+
        # kanji such as 「完全自律型音声対話基盤、」, turn/language.guard_script): wait for a decisive one
        pending: list[Clause] = []
        confirmed = not guard        # a clause in the reply language has been accepted
        # audio-brain guards (core/audio_brain.py): clauses are held until the turn's decision, then released, dropped
        # or the request is redone; only a user turn's own request (not a tool continuation / announcement)
        gated = resp.ab is not None and (cont is None or bool(resp.ab.get("notice")))
        gate = None              # reason.triage (harness/reason/triage.py): set below for a turn offered think
        rgate = None             # controller.repair (core/repair_hooks.py): a turn that may correct the pending request
        ls_on = False            # controller.language_switch_hint: the early transcript is checked for a language request
        ls_hit = None            # ... and asked for one (turn/lang_request.LanguageRequest): the fixed line went out
        pres_hit = None          # harness presence_check: pre-LLM affirm / defer / dismiss interception
        pres_finished = False
        # reason.say_check: the brain's words after a think conclusion are held and checked at the end of the request
        tsaid = (resp.harness or {}).get("think_said") if (cont is not None and cont.kind == "tool"
                                                             and resp.ab is None and not gated) else None
        say_hold: list[Clause] | None = [] if tsaid is not None else None

        # stale_results.number_check: the clauses of an announced search result are checked for its numbers
        nguard = self._harness_number_guard(resp, cont, lang) if self.harness is not None else None
        nheld: list[Clause] = []     # a clause ending in "12," waits for the rest of its number
        num_fail: list[dict[str, Any]] | None = None
        # stale_results.number_hold: reply - the checked clauses of such an announcement wait for the end of the
        # reply: nothing is spoken before the whole reply passed the check, a redo replaces all of it
        nhold: list[Clause] | None = [] if (nguard is not None and self.harness.stale_cfg.get(
            "number_hold", "clause") == "reply") else None
        # the redo of a number_check failure: clauses repeating the ones already spoken are skipped (from the start)
        nsaid: list[str] = list(resp.harness.get("number_said") or []) if (nguard is not None and resp.harness) else []
        nskip: list[int] = [0] if nsaid else []
        if nsaid:
            from alicization.harness.number_check import same_clause

        rep_first: list[str] = []    # controller.repeat_cut: the first clause of this generation
        rep_hit: list[str] = []      # ... and the clause that said it again (the generation is cut there)
        rguard = None
        if self.cfg.repeat_cut and self.cfg.repeat_cut_mode == "opening":
            from alicization.core.repeat_cut import OpeningGuard
            rguard = OpeningGuard()
        # stale_results.echo_check: an announcement that reads like the task's receipt is held until it departs from it
        eguard = self._harness_echo_guard(resp, cont) if self.harness is not None else None

        async def accept(item: Clause) -> None:
            nonlocal num_fail
            if num_fail is not None or rep_hit:
                return                                # this generation is being redone (number_check) / was cut
            if self.cfg.repeat_cut and rguard is not None:
                verdict, out = rguard.feed(item)      # controller.repeat_cut_mode: opening
                if verdict == "cut":
                    if not rep_first:
                        rep_first.append(rguard.opening)
                    rep_hit.append(item.text)
                    return
                for x in out:
                    await accept_rest(x)
                return
            if self.cfg.repeat_cut:
                if not rep_first:
                    rep_first.append(item.text)
                elif repeats_opening(item.text, rep_first[0]):
                    rep_hit.append(item.text)         # the reply starting over: nothing from here on goes out
                    return
            await accept_rest(item)

        async def accept_rest(item: Clause) -> None:
            nonlocal num_fail
            if num_fail is not None or rep_hit:
                return
            if rgate is not None and not await rgate.admit():
                return                                # a correction: the brain's words are dropped (re-issued)
            if gate is not None and not await gate.admit():
                return                                # the triage took over: the brain's words are dropped
            if eguard is not None:
                out = eguard.feed(item)
                if eguard.dropped and not resp.harness.get("echo_dropped"):
                    resp.harness["echo_dropped"] = True
                    await self._emit("harness.echo_check", response_id=resp.response_id, action="dropped_prefix",
                                     text=eguard.dropped)
                for x in out:
                    await num_stage(x)
                return
            await num_stage(item)

        async def num_stage(item: Clause) -> None:
            nonlocal num_fail
            if num_fail is not None:
                return
            if nguard is not None and nskip and nskip[0] < len(nsaid) and same_clause(item.text, nsaid[nskip[0]]):
                nskip[0] += 1                         # the redo opened by repeating what was already spoken
                return
            if nskip:
                nskip[0] = len(nsaid)                 # (only a repeat of the opening counts)
            if nguard is not None:
                verdict, issues = nguard.feed(item.text, bool(item.final))
                if verdict == "hold":
                    nheld.append(item)
                    return
                if verdict == "fail":
                    if not resp.harness.get("number_retried"):
                        num_fail = issues             # nothing of this clause goes out; the loop redoes the request
                        return
                    # the second try failed as well: the misread numbers said as the result has them, or the
                    # clause (with any clause held for the rest of its number) left out - never a wrong number
                    bad = nguard.last_chunk
                    fixed = nguard.fallback(issues, lang)
                    passing = fixed is None and self.harness.stale_cfg.get("number_fallback", "drop") == "pass"
                    await self._emit("harness.number_check", response_id=resp.response_id,
                                     action="fixed" if fixed is not None else ("passed" if passing else "dropped"),
                                     issues=_number_issues(issues), text=bad, **({"fixed": fixed} if fixed else {}))
                    if passing:
                        # stale_results.number_fallback: pass - spoken as it is rather than leaving a hole
                        nguard.accept_anyway(nguard.last_chunk)
                        out_items = nheld + [item]
                        nheld.clear()
                        for x in out_items:
                            await nrelease(x)
                        return
                    nheld.clear()
                    if fixed is not None:
                        await nrelease(dataclasses.replace(item, text=fixed))
                    return
                out_items = nheld + [item]
                nheld.clear()
                for x in out_items:
                    await nrelease(x)
                return
            await release(item)

        async def nrelease(item: Clause) -> None:
            if nhold is not None:
                nhold.append(item)                    # number_hold: reply - spoken when the reply has ended
                return
            await release(item)

        async def nflush() -> None:
            if nhold:
                out_items = list(nhold)
                nhold.clear()
                for x in out_items:
                    await release(x)

        async def release(item: Clause) -> None:
            if gated:
                out = await self._ab_push(resp, item)
                if self.session.epoch != epoch:
                    return                            # superseded while the guards waited: the loop cancels it
                for c in out:
                    await emit_clause(c)
                self._ab_stop_after_release(resp)     # its own preamble of a co-pilot tool turn is out: stop here
                return
            await emit_clause(item)

        async def emit_clause(item: Clause) -> None:
            if resp.detached is not None:
                resp.detached.push(item.text)        # held reply (controller.resume): text only, no event, no TTS
                return
            c = ClauseRecord(index=len(resp.clauses), text=item.text, tokens=item.tokens, t_text=self.clock())
            resp.clauses.append(c)
            resp.text_full += item.text
            if resp.first_clause_at is None:
                resp.first_clause_at = c.t_text
            await self._emit("response.text.delta", response_id=resp.response_id, epoch=epoch,
                             text=item.text, clause_index=c.index, tokens=item.tokens)
            assert self._clause_queue is not None
            await self._clause_queue.put((c, item.final))
            self._push_tws_playback_state(resp)
            if c.index == 0 and self._addr is not None and resp.kind == "user":
                self._addr_reply_progress(resp.turn_id, "first_clause")   # addressee.judge_start: the TTS has it now

        async def finish(text: str, timing: dict[str, Any]) -> None:
            await self._finish_text(resp, epoch, text, timing)

        if cont is not None and cont.kind == "fixed":
            # harness client_tools.denied_reply: fixed - the round's calls were all declined; the fixed line goes
            # out like model text (clause, TTS, history) and nothing is requested from the brain
            await emit_clause(Clause(cont.text, 0, 0, 0.0, True))
            await finish(resp.text_full, {})
            return "done"

        if gated:
            early = await self._ab_before(resp)
            if early is not None:
                return early
            line = self._ab_stop_line(resp)          # a bare stop known before the request: the fixed line only
            if line:
                await self._emit("audio_brain.stop", response_id=resp.response_id, text=line, before_request=True)
                await emit_clause(Clause(line, 0, 2, 0.0, True))
                await finish(line, {})
                return "done"

        extra = self._harness_respond_fields(resp, cont) if self.harness is not None else {}
        if cont is None and user_text:
            extra["user_text"] = user_text
        if self.harness is not None:
            gate = self._harness_triage_gate(resp, cont)
            if gate is not None:
                extra["early_transcript"] = True      # the triage starts on the cascade worker's transcript frame
            pg = getattr(self.harness, "presence_gate", None)
            if cont is None and pg is not None and pg.active_ping_batch() is not None:
                extra["early_transcript"] = True      # presence_check: intercept reply before LLM / stop_phrases
        if self._repair is not None:
            rgate = self._repair_gate(resp, cont)
            if rgate is not None:
                extra["early_transcript"] = True      # the gate starts on the cascade worker's transcript frame
                self._repair_last_gate = rgate
        if self.harness is not None:
            await self.harness.await_retrieval()     # retrieval.wait_ms (default 0: never waits)
        asr_lang = self._turn_asr_language()
        if cont is None and asr_lang != lang:
            extra["asr_language"] = asr_lang      # a cascade brain transcribes the turn in it (as _transcribe_later)
        if cont is None:
            prior = self._asr_prior(resp.turn_id)
            if prior is not None:
                extra["asr_prior"] = prior        # short-utterance language prior (asr/prior.py; older workers ignore it)
        if cont is None and self._t1 is not None and self._t1["turn_id"] == resp.turn_id:
            extra["early_transcript"] = True          # controller.resume: T1 decides on the turn's transcript
        if cont is None:
            unclear = self._unclear_reply_override(lang)
            if unclear:
                extra["unclear_reply"] = unclear  # said instead of a reply when the turn cannot be transcribed
            if self.harness is not None and resp.kind == "user" and self.harness.stale_cfg.get("stop_phrases"):
                # stale_results.stop_phrases: the turn's words as soon as the cascade worker has them (a stop applies
                # before the reply), and with stop_reply the fixed line for a bare stop (no LLM call)
                extra["early_transcript"] = True
                if self.harness.stale_cfg.get("stop_reply"):
                    from alicization.turn.stop_intent import stop_reply
                    extra["stop_reply"] = stop_reply(lang, self._persona_line("stop_reply", lang))
                if self.harness.stale_cfg.get("stop_redirect") == "rest":
                    extra["stop_redirect"] = "rest"
            if (self.cfg.language_switch_hint and resp.kind == "user" and not gated and resp.ab is None
                    and self._reply_transcripts):
                # a turn asking for another reply language is answered on the cascade worker's transcript frame
                extra["early_transcript"] = True
                ls_on = True
            if (self.earfix_link is not None and resp.kind == "user" and not gated and resp.ab is None
                    and self._reply_transcripts):
                # cascade brain only: it asks the earfix worker before the LLM call (brain/openai_worker._earfix)
                extra["earfix"] = self.earfix_link.request_block(
                    persona=self.persona_id, user=self._earfix_user(), session=self.session.session_id,
                    history=self.session.history, exclude_turn=resp.turn_id)
                if self._repair is not None and self._repair.cfg.ask:
                    extra["earfix"]["ask"] = True     # controller.repair.ask: a place name of two real places -> ask
            if self._addr is not None and resp.kind == "user" and audio is not None:
                self._addr_request_fields(resp, extra)   # early transcript + earfix correction frames
            if self.cfg.bare_retry and resp.kind == "user" and not gated and resp.ab is None:
                extra["bare_retry"] = True        # cascade worker: a bare one-line reply is generated once more
            if (self.cfg.cut_switch_note and resp.kind == "user" and not gated and resp.ab is None
                    and self._reply_transcripts):
                cut_words = self._cut_switch_pending(resp.turn_id)
                if cut_words is not None:
                    from alicization.brain.cut_switch import note_for
                    extra["cut_switch"] = {"note": note_for(lang), "pending": cut_words}
            if (self.cfg.persona_guard and resp.kind == "user" and not gated and resp.ab is None
                    and self._reply_transcripts):
                extra["persona_guard"] = self._persona_guard_payload(lang)
        cur_text: str | None = (extra.get("user_text") or "").strip() or None
        if gated and cont is None:
            hint = await self._ab_hint(resp)         # transcript_hint: get ear's words BEFORE turn-bound retrieval
            if hint:
                extra["user_text"] = hint
            if cur_text is None and resp.ab and resp.ab.get("transcript"):
                cur_text = str(resp.ab["transcript"]).strip() or None
        if cur_text is None and resp.kind == "user":
            cur_text = next((h.text_for_model for h in reversed(self.session.history)
                             if h.role == "user" and h.turn_id == resp.turn_id and h.text), None)
        # the early transcript of this turn, to patch the reminder before the reply is written: for turn-bound
        # memory retrieval, and for the canvas (core/canvas_hooks.py: a spoken command, a stop of a walkthrough)
        patch_retrieval = bool(self.harness is not None and self.harness.retrieval_cfg.get("turn_bound")
                               and self.harness._retrieval_on())
        patch_canvas = self._canvas_early_text()
        want_ctx_patch = (
            self.harness is not None and cont is None and resp.kind == "user" and cur_text is None
            and not gated and resp.ab is None and self._reply_transcripts
            and (patch_retrieval or patch_canvas)
            and hasattr(und, "patch")
)
        patch_wait_ms = 0.0
        if want_ctx_patch:
            extra["early_transcript"] = True
            pw_raw = (self.harness.cfg.retrieval or {}).get("patch_wait_ms")
            if pw_raw is not None:
                patch_wait_ms = max(0.0, float(pw_raw))
            else:
                patch_wait_ms = max(float(self.harness.retrieval_cfg.get("patch_wait_ms") or 25.0),
                                    float(self.harness.retrieval_cfg.get("wait_ms") or 0.0))
            extra["ctx_patch"] = {"wait_ms": patch_wait_ms}
        if (self.harness is not None and cont is None and resp.kind == "user" and cur_text
                and self.harness.retrieval_cfg.get("turn_bound")
                and hasattr(self.harness, "retrieve_for_turn")):
            await self.harness.retrieve_for_turn(cur_text, turn_id=resp.turn_id)
        reminder_base = self.reminder(turn_id=resp.turn_id if resp.kind == "user" else None, user_text=cur_text)
        reminder = reminder_base
        if self.cfg.persona_guard and not gated and resp.kind == "user" and cur_text:
            pg_note = self._persona_guard_note(cur_text, lang)
            if pg_note and pg_note not in (reminder or ""):
                reminder = "\n".join(x for x in (reminder, pg_note) if x)
        if gated:
            reminder = self._ab_reminder(resp, reminder)
        elif resp.ab is not None and cont is not None and cont.kind == "tool":
            reminder = self._ab_cont_reminder(resp, reminder)     # after co-pilot tool rounds: receipt or result
        elif resp.ab is None and self.brain_ab is not None and cont is not None and cont.kind == "notification":
            reminder = self._ab_notice_reminder(resp, reminder)   # audio brain announcing a result
        if cont is not None and cont.kind == "notification" and resp.harness and resp.harness.get("echo_note"):
            # stale_results.echo_check: the redo after the announcement only said the receipt again
            reminder = "\n".join(x for x in (reminder, resp.harness["echo_note"]) if x)
        if cont is not None and cont.kind == "notification" and resp.harness and resp.harness.get("number_note"):
            # stale_results.number_check: the redo after a clause said a number the result does not have
            reminder = "\n".join(x for x in (reminder, resp.harness["number_note"]) if x)
        if cont is not None and cont.kind == "tool" and resp.text_full.strip() and self.cfg.continuation_note != "none":
            # Real models (Qwen3.8 with polite persona cards) opened the continuation with a second preamble
            # (「確認してみますね。…詳細を確認してみますね。」) despite the harness rule: say what was already said.
            said = resp.text_full.strip()
            said = said if len(said) <= 80 else "…" + said[-80:]
            tpl = (CONTINUATION_NOTES.get(lang, CONTINUATION_NOTE)
                   if self.cfg.continuation_note == "localized" else CONTINUATION_NOTE)
            reminder = "\n".join(x for x in (reminder, tpl.format(said=said)) if x)
        if rewrite is not None:
            # controller.language_rewrite: no tools (the whole-reply regex needs none) and the text to say in Japanese
            extra["tools"] = None
            from alicization.turn.language import REWRITE_NOTES
            quoted = rewrite if len(rewrite) <= 300 else rewrite[:300] + "…"
            reminder = "\n".join(x for x in (reminder, REWRITE_NOTES.get(lang, "").format(text=quoted)) if x)
        if self.cfg.cut_switch_note and cont is not None and cont.kind == "tool" and resp.kind == "user":
            # the tool round of a turn that started over a cut-off reply: the note again (the turn's words are in the
            # history by now; without it Qwen3.8 opened the continuation by finishing the cut reply - SWITCH-v1 dev)
            from alicization.brain.cut_switch import note_for
            from alicization.turn.stop_intent import new_content
            words = self._cut_switch_pending(None)
            if words and new_content(words):
                reminder = "\n".join(x for x in (reminder, note_for(lang)) if x)
        if tsaid is not None and tsaid.get("note"):
            reminder = "\n".join(x for x in (reminder, tsaid["note"]) if x)      # reason.say_check: the retry
        rem_tail_notes: list[str] = []
        if self.cfg.unanswered_note and (cont is None or cont.kind == "tool") and resp.kind == "user":
            note = self._unanswered_note(text_history, lang)
            if note:
                reminder = "\n".join(x for x in (reminder, note) if x)
                rem_tail_notes.append(note)
        if gated:
            self._ab_bind(resp, und, rid)
        if gate is not None:
            gate.arm(lambda: und.cancel(rid))
        if rgate is not None:
            rgate.arm(lambda: und.cancel(rid))
        if self.cfg.perf_trace:
            extra["perf_trace"] = True
        if cont is None and resp.kind == "user" and self._cut_switch_pending(resp.turn_id) is not None:
            extra["after_cut"] = True
        try:
            persona_sent = self.system_prompt()
            if cont is None and resp.kind == "user":
                self._last_persona_sent = (self._prime_clock_key(lang), lang, self.persona_id, persona_sent)
                self._last_persona_rev = self._harness_prompt_rev()
                if self.cfg.prefix_prime:
                    self._prime_note_respond(persona_sent, extra.get("items"))
            async for item in und.respond(audio if cont is None else None, text_history,
                                                      persona=persona_sent,
                                                      language=lang, reminder=reminder,
                                                      max_new_tokens=self.cfg.max_new_tokens, sampling=sampling,
                                                      first_fragment_tokens=self.cfg.first_fragment_tokens, rid=rid,
                                                      **extra):
                if self.session.epoch != epoch and (resp.detached is None or resp.detached.capped):
                    await und.cancel(rid)
                    break
                if (ls_hit is not None or pres_hit is not None) and not isinstance(item, RespondResult):
                    continue          # language_switch_hint / presence_check: already handled; drain cancelled request
                if isinstance(item, dict) and item.get("event") == "first_token":
                    if resp.first_token_at is None:
                        resp.first_token_at = self.clock()
                        await self._emit("response.first_token", response_id=resp.response_id,
                                         ms_since_turn_end=(resp.first_token_at - resp_t0) * 1000)
                    if resp.detached is None:
                        self.gen_state = "streaming_text"
                elif isinstance(item, dict) and item.get("event") == "tool_call":
                    if rgate is not None:
                        rgate.on_tool_call(item.get("name"))
                    if self._addr is not None and cont is None and resp.kind == "user":
                        self._addr_reply_progress(resp.turn_id, "tool_call")   # addressee.judge_start: no clause first
                    if gate is not None:
                        gate.on_tool_call(item.get("name"))
                    # a reply that is only a tool call has no first_token (no text): the call is its first output
                    if resp.first_token_at is None:
                        resp.first_token_at = self.clock()
                        await self._emit("response.first_token", response_id=resp.response_id, via="tool_call",
                                         ms_since_turn_end=(resp.first_token_at - resp_t0) * 1000)
                    if resp.detached is None:
                        self.gen_state = "streaming_text"
                elif isinstance(item, dict) and item.get("event") == "transcript":
                    if ls_on and cont is None and item.get("status", "ok") == "ok":
                        from alicization.turn.lang_request import detect_language_request
                        ls_hit = detect_language_request(item.get("text") or "", lang)
                        if ls_hit is not None:
                            await und.cancel(rid)      # no reply from the brain (its transcript still comes in done)
                            await self._language_switch_say(resp, epoch, ls_hit, lang, resp_t0, emit_clause)
                    if cont is None and self._t1 is not None:
                        self._t1_on_transcript(resp.turn_id, item)     # controller.resume (core/resume.py)
                    # early transcript of a cascade brain (request field early_transcript): presence_check runs BEFORE stop_phrases
                    if self.harness is not None and cont is None and resp.kind == "user" and item.get("status", "ok") == "ok":
                        tr_text = (item.get("text") or "").strip()
                        pg = getattr(self.harness, "presence_gate", None)
                        if ls_hit is None and pg is not None and pg.active_ping_batch() is not None:
                            pres_hit = self._harness_presence_intercept(resp, tr_text, lang)
                            if pres_hit is not None:
                                await und.cancel(rid)
                                p_intent, p_line, _ = pres_hit
                                if p_intent in ("defer", "dismiss") and p_line:
                                    await emit_clause(Clause(p_line, 0, 0, 0.0, True))
                                continue
                        self._harness_check_stop(resp.turn_id, tr_text, "early")
                        if item.get("patch") and tr_text and ls_hit is None and hasattr(self.harness, "retrieve_for_turn"):
                            q_text = tr_text
                            bare_stop = False
                            if self.harness.stale_cfg.get("stop_phrases"):
                                from alicization.turn.stop_intent import detect_stop
                                sit = detect_stop(tr_text)
                                if sit is not None and sit.kind == "bare" and self.harness.stale_cfg.get("stop_reply"):
                                    bare_stop = True
                                elif sit is not None and sit.kind == "redirect" and self.harness.stale_cfg.get("stop_redirect") == "rest":
                                    q_text = sit.rest or tr_text
                            if bare_stop:
                                with contextlib.suppress(Exception):
                                    await und.patch(rid, reminder=reminder_base or "")
                            else:
                                if patch_retrieval:
                                    await self.harness.retrieve_for_turn(q_text, turn_id=resp.turn_id,
                                                                         deadline_ms=patch_wait_ms)
                                if self.cfg.perf_trace and patch_retrieval:
                                    lr = getattr(self.harness, "last_retrieval", None) or {}
                                    mem = getattr(self.harness, "memory", None)
                                    ls = getattr(getattr(mem, "store", None), "last_search", None) or {}
                                    await self._emit(
                                        "harness.retrieval", response_id=resp.response_id, turn_id=resp.turn_id,
                                        status=lr.get("status"), n=lr.get("n"),
                                        ms=round(float(lr["ms"]), 2) if lr.get("ms") is not None else None,
                                        mode=ls.get("mode"),
                                        fts_ms=round(float(ls["fts_ms"]), 2) if ls.get("fts_ms") is not None else None,
                                        store_ms=round(float(ls["ms"]), 2) if ls.get("ms") is not None else None,
                                        candidates=ls.get("candidates"),
)
                                patched_rem = self.reminder(turn_id=resp.turn_id, user_text=q_text)
                                if rem_tail_notes:
                                    patched_rem = "\n".join(x for x in (patched_rem, *rem_tail_notes) if x)
                                with contextlib.suppress(Exception):
                                    await und.patch(rid, reminder=patched_rem or "")
                        if gate is not None and ls_hit is None:
                            self._harness_triage_start(gate, tr_text)
                    if rgate is not None and cont is None and item.get("status", "ok") == "ok" and ls_hit is None:
                        rgate.start(item.get("text") or "")
                    if self._addr is not None and cont is None and resp.kind == "user":
                        self._addr_on_frame(resp.turn_id, item)
                elif isinstance(item, dict) and item.get("event") == "transcript_fixed":
                    # the earfix correction of the early transcript (request field addressee_frames)
                    if self._addr is not None and cont is None and resp.kind == "user":
                        self._addr_on_frame(resp.turn_id, item)
                elif isinstance(item, dict) and item.get("event") == "tws_ready":
                    self._tws_active = {
                        "client": und,
                        "rid": rid,
                        "response_id": resp.response_id,
                        "last_push_t": 0.0,
                        "tts_lead_s": None,
                    }
                    self._push_tws_playback_state(resp, force=True)
                elif isinstance(item, dict) and item.get("event") in ("tws_think_start", "tws_step"):
                    tws_fields = {
                        ("step_kind" if k == "kind" else k): v
                        for k, v in item.items()
                        if k not in ("id", "event", "response_id")
                    }
                    self.session.log(
                        str(item["event"]),
                        response_id=resp.response_id,
                        **tws_fields,
                    )
                    if (
                        getattr(self.cfg, "benchmark_mode", False)
                        and item.get("event") == "tws_step"
                        and str(item.get("ended_by") or "").startswith("error:")
                    ):
                        await self._emit(
                            "error",
                            code="tws_step_error",
                            message=f"TWS {item.get('kind', 'step')} backend error: {item.get('ended_by')}",
                            response_id=resp.response_id,
                            step_kind=item.get("kind"),
                            ended_by=item.get("ended_by"),
                        )
                elif isinstance(item, dict) and item.get("event") == "asr_conf":
                    # the transcription's confidence (request field asr_conf: controller.addressee.asr_conf only)
                    if self._addr is not None and cont is None and resp.kind == "user":
                        self._addr_on_frame(resp.turn_id, item)
                elif isinstance(item, Clause):
                    if not item.text or (gate is not None and gate.dropping) or (rgate is not None and rgate.dropping):
                        continue
                    if (cont is not None and cont.kind == "repair" and not resp.text_full.strip()
                            and self._repair_copied(resp, item.text)):
                        # controller.repair copy_check: the redo opened like her previous reply: once more
                        await und.cancel(rid)
                        await self._emit("repair.copy_retry", response_id=resp.response_id, text=item.text)
                        return "repair_retry"
                    if say_hold is not None:
                        say_hold.append(item)         # reason.say_check: judged (language included) at the end
                        continue
                    if guard:
                        # until a clause is confirmed, judge the held-back fragments together with this one
                        script = self._guard_script(item.text if confirmed else "".join(c.text for c in pending) + item.text,
                                                    lang)
                        if script == "unknown" and not confirmed:
                            pending.append(item)
                            continue
                        if wrong_language(script, lang):
                            if not confirmed and not forced:
                                await und.cancel(rid)
                                await self._emit("response.language_retry", response_id=resp.response_id, detected=script,
                                                 reply_language=lang, text="".join(c.text for c in pending) + item.text)
                                return "retry"
                            if confirmed and script != "en":
                                # the reply switched between Japanese and Chinese part-way: end it at the last clause
                                # in the right language. (An English clause inside a reply is a quoted phrase -
                                # "Thank you." - and is left in; the multilingual voice reads it.)
                                await und.cancel(rid)
                                await self._emit("response.language_cut", response_id=resp.response_id, detected=script,
                                                 reply_language=lang, text=item.text)
                                await nflush()
                                await finish(resp.text_full, {})
                                break
                            if not confirmed and self._lang_rewrite_on(lang, rewrite):
                                await und.cancel(rid)
                                return await self._lang_rewrite(resp, lang, script,
                                                                "".join(c.text for c in pending) + item.text)
                            if not confirmed:
                                # the forced regeneration is in another language too: let it through (the TTS pump
                                # sends it to the voice that can read it) rather than say nothing
                                await self._emit("response.language_unfixed", response_id=resp.response_id, detected=script,
                                                 reply_language=lang)
                                guard = False
                                resp.language_unfixed = True
                        confirmed = True
                    for held in pending:
                        await accept(held)
                    pending.clear()
                    await accept(item)
                    if num_fail is not None:
                        await und.cancel(rid)
                        return await self._number_retry(resp, lang, num_fail)
                    if rep_hit:
                        await und.cancel(rid)
                        await self._emit("response.repeat_cut", response_id=resp.response_id, text=rep_hit[0],
                                         first=rep_first[0])
                        await nflush()
                        await finish(resp.text_full, {})
                        break
                elif isinstance(item, RespondResult) and ls_hit is not None:
                    # language_switch_hint: the turn's transcript goes into the history; the reply is the fixed line
                    if self._addr is not None and cont is None:
                        await self._addr_wait_decided(resp.turn_id)
                    if item.transcript and self.cfg.use_reply_transcript:
                        await self._apply_reply_transcript(resp.turn_id, item, brain=resp.brain,
                                                           requested=extra.get("asr_language") or lang)
                    await finish(resp.text_full, item.timing)
                    break
                elif isinstance(item, RespondResult) and pres_hit is not None:
                    pres_finished = True
                    if self._addr is not None and cont is None:
                        await self._addr_wait_decided(resp.turn_id)
                    if item.transcript and self.cfg.use_reply_transcript:
                        await self._apply_reply_transcript(resp.turn_id, item, brain=resp.brain,
                                                           requested=extra.get("asr_language") or lang)
                    if pres_hit[0] == "affirm":
                        return "presence_affirm"
                    await finish(resp.text_full, item.timing)
                    break
                elif isinstance(item, RespondResult):
                    if self.cfg.prefix_prime and self.cfg.perf_trace and cont is None and resp.kind == "user":
                        self._prime_note_usage(item.timing)      # (the per-session prime digest)
                    if say_hold is not None:
                        held, say_hold = say_hold, None
                        if held and not item.tool_calls and not item.error and not item.cancelled:
                            out = await self._think_say_verdict(resp, tsaid, held, lang)
                            if out == "retry":
                                await und.cancel(rid)
                                return "say_retry"
                            if out is not None:          # the conclusion itself, as a fixed line
                                await emit_clause(Clause(out, 0, 0, 0.0, True))
                                await finish(resp.text_full, item.timing)
                                break
                        for c in held:
                            await accept(c)
                    if guard and pending:
                        # the reply ended while still held back: weak Chinese evidence now decides (8+ kanji, no kana)
                        script = detect_script("".join(c.text for c in pending))
                        if (script == "unknown" and self.cfg.language_guard_kanji_zh and lang == "ja"
                                and kanji_zh_evidence("".join(c.text for c in pending), **self._kanji_zh_options())):
                            script = "zh"
                        if wrong_language(script, lang):
                            if not forced:
                                await self._emit("response.language_retry", response_id=resp.response_id, detected=script,
                                                 reply_language=lang, text="".join(c.text for c in pending))
                                return "retry"
                            if self._lang_rewrite_on(lang, rewrite):
                                return await self._lang_rewrite(resp, lang, script, "".join(c.text for c in pending))
                            await self._emit("response.language_unfixed", response_id=resp.response_id, detected=script,
                                             reply_language=lang)
                            resp.language_unfixed = True
                    for held in pending:      # the whole reply was too short to tell: take it as it is
                        await accept(held)
                    pending.clear()
                    if eguard is not None and not rep_hit and num_fail is None:
                        verdict, held_e = eguard.finish()
                        if verdict == "question" and not resp.harness.get("question_retried"):
                            from alicization.harness.echo_check import echo_note
                            resp.harness["question_retried"] = True
                            resp.harness["echo_note"] = echo_note(lang, "question")
                            if resp.text_full.strip():
                                from alicization.harness.number_check import SAID_NOTE
                                said = resp.text_full.strip()
                                said = said if len(said) <= 80 else "…" + said[-80:]
                                resp.harness["echo_note"] += SAID_NOTE.get(lang, SAID_NOTE["ja"]).format(said=said)
                                resp.harness["number_said"] = [c.text for c in resp.clauses]
                            await self._emit("harness.echo_check", response_id=resp.response_id, action="retry_question",
                                             text="".join(c.text for c in held_e))
                            return "echo_retry"
                        if verdict == "question":
                            await self._emit("harness.echo_check", response_id=resp.response_id, action="pass_question",
                                             text="".join(c.text for c in held_e))
                            verdict = "ok"
                        if verdict == "echo":
                            said = "".join(c.text for c in held_e)
                            if not resp.harness.get("echo_retried"):
                                from alicization.harness.echo_check import echo_note
                                resp.harness["echo_retried"] = True
                                resp.harness["echo_note"] = echo_note(lang)
                                await self._emit("harness.echo_check", response_id=resp.response_id, action="retry",
                                                 text=said)
                                return "echo_retry"
                            line = self._echo_template(resp, lang)
                            await self._emit("harness.echo_check", response_id=resp.response_id, action="template",
                                             text=said, line=line)
                            await num_stage(Clause(line, 0, 0, 0.0, True))
                        else:
                            for x in held_e:
                                await num_stage(x)
                    if num_fail is not None:
                        return await self._number_retry(resp, lang, num_fail)
                    if rep_hit:
                        await self._emit("response.repeat_cut", response_id=resp.response_id, text=rep_hit[0],
                                         first=rep_first[0])
                    if rguard is not None and not rep_hit and num_fail is None:
                        for x in rguard.flush():      # repeat_cut_mode opening: held, the reply ended - say it
                            await accept_rest(x)
                    if nheld and not rep_hit:  # number_check: a clause still waiting for the rest of its number
                        for x in nheld:
                            await nrelease(x)
                        nheld.clear()
                    await nflush()            # number_hold: reply - the whole reply passed (or was repaired): say it
                    if gated:                 # audio brain: what the guards still hold is decided now (may redo)
                        out = await self._ab_finish(resp)
                        if self.session.epoch != epoch:
                            break
                        for c in out:
                            await emit_clause(c)
                        self._ab_stop_after_release(resp)
                    if item.error and resp.detached is None:
                        resp.status = "failed"
                        if getattr(self.cfg, "benchmark_mode", False):
                            await self._emit(
                                "error",
                                code="generation_error",
                                message=str(item.error),
                                response_id=resp.response_id,
                            )
                    if self.harness is not None and cont is None and item.transcript and item.stop_intent:
                        self._harness_check_stop(resp.turn_id, item.transcript, "reply", worker=item.stop_intent)
                    if (self._repair is not None and cont is None and isinstance(item.earfix, dict)
                            and item.earfix.get("ambiguous") and resp.harness is not None):
                        resp.harness["repair_ambiguous"] = item.earfix["ambiguous"]   # she was told to ask which one
                    if self._addr is not None and cont is None and audio is not None:
                        await self._addr_wait_decided(resp.turn_id)   # a turn not said to her never reaches history
                    asr_ok = (item.transcript_source == "asr" and item.transcript_status == "ok"
                              and not item.error and not item.cancelled)
                    if ((item.transcript or item.transcript_status == "unclear" or asr_ok) and cont is None
                            and self.cfg.use_reply_transcript and user_text is None):
                        await self._apply_reply_transcript(resp.turn_id, item, brain=resp.brain,
                                                           requested=extra.get("asr_language") or lang)
                    if resp.detached is not None:
                        # held reply (controller.resume): its text is complete; tool calls / a think hand-over that
                        # would follow are not run for a reply that is no longer on the floor (resume.tools_on_resume:
                        # the calls stay with the held text; a resumption that says it out may run them)
                        if item.tool_calls and not (self._resume.tools_on_resume and self._resume_keep_tools(resp, item)):
                            self.session.log("resume.tools_dropped", response_id=resp.response_id,
                                             calls=[c.get("name") for c in item.tool_calls])
                        await finish(resp.text_full, item.timing)
                        break
                    if gate is not None and rgate is not None and self._askback_supply_first(gate) and await gate.final():
                        # askback.supply_first: the user gave the condition of a provisional search (「不是明天，是
                        # 下个月三号」) - that is a supply, not the repair of a misheard word
                        if self.session.epoch != epoch:
                            break
                        self._harness_triage_think(resp, gate)
                        return "tools"
                    if rgate is not None and await rgate.final():
                        if self.session.epoch != epoch:
                            break
                        return "repair"                          # the corrected request in place of this round
                    if gate is not None and await gate.final():
                        if self.session.epoch != epoch:
                            break
                        self._harness_triage_think(resp, gate)   # think in place of the dropped brain round
                        return "tools"
                    if item.usage:
                        await self._emit("response.usage", response_id=resp.response_id, usage=item.usage)
                    if self.harness is not None and self._harness_take_calls(resp, cont, item):
                        return "tools"
                    if self.harness is not None:
                        # (after the round's calls, also one made in her place: a cut call that was made after
                        # all is not said to be lost)
                        self._harness_note_cut_call(resp, item)
                    has_user_input = (
                        cont is not None
                        or bool((item.transcript or "").strip())
                        or bool(cur_text)
                        or (audio is not None and item.transcript is None and item.transcript_status != "unclear")
)
                    if (self.cfg.empty_gen_retries > 0
                            and has_user_input
                            and resp.kind == "user" and resp.detached is None
                            and resp.status == "active" and self.session.epoch == epoch
                            and not item.error and not item.cancelled and not item.tool_calls
                            and not gated and ls_hit is None
                            and len(resp.clauses) == start_clauses
                            and not (item.text or "").strip()):
                        retries = int(getattr(resp, "_empty_retries", 0))
                        if retries < self.cfg.empty_gen_retries:
                            setattr(resp, "_empty_retries", retries + 1)
                            await self._emit(
                                "response.empty_retry",
                                response_id=resp.response_id,
                                attempt=retries + 1,
                                max_retries=self.cfg.empty_gen_retries,
                                continuation=cont.kind if cont is not None else None,
)
                            return "empty_retry"
                    await finish(item.text if cont is None and not (gated and resp.ab["stripped"]) else resp.text_full,
                                 item.timing)
            if pres_hit is not None and not pres_finished:
                if pres_hit[0] == "affirm":
                    return "presence_affirm"
                await finish(resp.text_full, {})
        except AbRedo as e:      # audio-brain guard (only raised when gated): drop this request, nothing went out
            await und.cancel(rid)
            return await self._ab_on_redo(resp, e)
        finally:
            if getattr(self, "_tws_active", None) is not None and self._tws_active.get("rid") == rid:
                self._tws_active = None
            if gate is not None:
                self._harness_triage_close(resp, gate)
            if rgate is not None:
                self._repair_close(resp, rgate)
        return "done"

    def _guard_script(self, text: str, lang: str) -> str:
        """turn/language.guard_script; with controller.language_guard_kanji_zh (reply language ja) a text with a
        kana-free stretch of Chinese grammar (kanji_zh_evidence: 「草莓的話，」 also after 「ふふっ、」) reads zh."""
        s = guard_script(text, lang)
        if s in ("unknown", "ja") and self.cfg.language_guard_kanji_zh and lang == "ja" and kanji_zh_evidence(
                text, **self._kanji_zh_options()):
            return "zh"
        return s

    def _kanji_zh_options(self) -> dict[str, Any]:
        """kanji_zh_evidence options: language_guard_decimal, language_guard_kanji_zh_mode (none set = as V22)."""
        out: dict[str, Any] = {}
        if self.cfg.language_guard_decimal:
            out["decimal"] = True
        if self.cfg.language_guard_kanji_zh_mode != "v1":
            out["mode"] = self.cfg.language_guard_kanji_zh_mode
        return out

    def _lang_rewrite_on(self, lang: str, rewrite: str | None) -> bool:
        return bool(self.cfg.language_rewrite) and lang == "ja" and rewrite is None

    async def _lang_rewrite(self, resp: ResponseRecord, lang: str, script: str, text: str) -> str:
        """controller.language_rewrite: the forced regeneration was in ``script`` too: rewrite ``text`` in ``lang``."""
        resp.lang_rewrite_text = text
        await self._emit("response.language_rewrite", response_id=resp.response_id, detected=script,
                         reply_language=lang, text=text)
        return "rewrite"

    async def _think_say_verdict(self, resp: ResponseRecord, tsaid: dict[str, Any], held: list[Clause],
                                 lang: str) -> str | None:
        """reason.say_check: None = what she said after think fits the conclusion (the held clauses go out);
        "retry" = once more with a note (the forced script when it was the language); else the line to say instead
        (the conclusion, harness/reason/saycheck.fallback_line)."""
        from alicization.harness.reason.saycheck import SAY_RETRY_NOTES, check_said, fallback_line
        texts = [c.text for c in held]
        why = check_said(texts, tsaid.get("answer", ""), tsaid.get("reason", ""), today=tsaid.get("today"),
                         question=tsaid.get("question", ""), language=lang, work=tsaid.get("work", ""))
        tries = int(tsaid.get("tries") or 0)
        action = "ok" if why is None else ("retry" if tries == 0 else "fallback")
        await self._emit("harness.reason_say_check", response_id=resp.response_id, verdict=why or "ok",
                         action=action, attempt=tries + 1, text="".join(texts), answer=tsaid.get("answer", ""))
        if why is None:
            return None
        tsaid["tries"] = tries + 1
        if tries == 0:
            tsaid["force"] = why.startswith("language:")
            tsaid["note"] = SAY_RETRY_NOTES.get(lang, SAY_RETRY_NOTES["ja"]).format(answer=tsaid.get("answer", ""))
            return "retry"
        return fallback_line(tsaid.get("answer", ""), lang)

    def _cut_switch_pending(self, turn_id: str | None) -> str | None:
        """controller.cut_switch_note: the user's words (other than this turn's) after the last item of the history
        when that item is a reply of hers the user cut off (``HistoryItem.cut`` or status ``interrupted``); None when
        the history does not end so ("" = only this turn's words follow the cut reply)."""
        words: list[str] = []
        for h in reversed(self.session.history):
            if h.role == "user":
                if h.turn_id != turn_id and h.status == "done" and h.text_for_model.strip():
                    words.append(h.text_for_model.strip())
                continue
            if h.role == "notification" and STOPPED_KIND in str((h.data or {}).get("envelope") or ""):
                continue                              # (the note of this stop stands after its words: not a reply)
            # (a cut inside the reply's last clause commits the whole clause and is not ``cut``: still "interrupted")
            if h.role == "assistant" and (h.cut or h.status == "interrupted"):
                return " ".join(reversed(words))
            return None
        return None

    def _unanswered_note(self, text_history: list[dict[str, str]], lang: str) -> str | None:
        """controller.unanswered_note: the user's words at the end of the history that got no reply (their reply was
        dropped before it sounded), as a note for this turn's request; None when the history ends with her reply."""
        k = len(text_history)
        while k > 0 and text_history[k - 1].get("role") == "user":
            k -= 1
        pending = " ".join((h.get("content") or h.get("text") or "").strip() for h in text_history[k:]).strip()
        if not pending:
            return None
        return UNANSWERED_NOTES.get(lang, UNANSWERED_NOTES["ja"])

    async def _language_switch_say(self, resp: ResponseRecord, epoch: int, req: Any, lang: str, resp_t0: float,
                                   emit_clause: Any) -> None:
        """controller.language_switch_hint: the turn only asked for replies in ``req.target`` (turn/lang_request.py).
        The page is offered the switch (language.switch_suggested) and one fixed line says where the setting is,
        in the language asked for (its voice; the reply-language guard does not see it). Without a voice for that
        language (no multilingual TTS worker) the line is in the reply language."""
        from alicization.turn.lang_request import language_switch_line, language_switched_line
        target = req.target
        has_voice = target == "ja" or self.tts_multi is not None
        spoken = target if has_voice else lang
        kind = getattr(req, "kind", "request")
        if self.cfg.language_switch_mode == "auto" and has_voice:
            # auto: the session answers in ``target`` from now on (the same path as the page's session.update)
            self.update_languages(target, source="voice_request", phrase=req.phrase, request_kind=kind,
                                  response_id=resp.response_id, turn_id=resp.turn_id)
            await self._emit("session.updated", reply_language=self.cfg.reply_language,
                             input_language=self.cfg.input_language, reason="voice_request")
            await self._emit("language.switched", response_id=resp.response_id, turn_id=resp.turn_id, **{"from": lang},
                             to=target, reason="voice_request", phrase=req.phrase, request_kind=kind)
            line = language_switched_line(target, kind, self._persona_line("lang_switched_reply", target))
        else:
            line = language_switch_line(target, spoken, self._persona_line("lang_switch_reply", target), kind)
            await self._emit("language.switch_suggested", response_id=resp.response_id, turn_id=resp.turn_id,
                             target=target, reply_language=lang, input_language=self.cfg.input_language,
                             phrase=req.phrase, request_kind=kind, spoken=spoken, line=line)
        resp.voice_language = spoken
        if resp.first_token_at is None:
            resp.first_token_at = self.clock()
            await self._emit("response.first_token", response_id=resp.response_id, via="language_switch",
                             ms_since_turn_end=(resp.first_token_at - resp_t0) * 1000)
        if resp.detached is None:
            self.gen_state = "streaming_text"
        await emit_clause(Clause(line, 0, 0, 0.0, True))

    async def _apply_reply_transcript(self, turn_id: str, r: RespondResult, brain: str | None = None,
                                      requested: str | None = None) -> None:
        """The reply worker's own transcript of the turn (cascade brain) -> history, once per turn.
        ``transcript_status: unclear`` (newer workers): the turn could not be transcribed and the reply is the fixed
        "please say it again" line -> placeholder history item, no memory. ``transcript_meta`` (no text) goes into
        the event and the session log; a worker without it gets the unchecked metadata (``requested`` = the
        language the controller asked for)."""
        source = r.transcript_source or "reply"
        meta = r.transcript_meta
        if (
            r.transcript_status == "unclear"
            and getattr(self.cfg, "benchmark_mode", False)
            and isinstance(meta, dict)
            and meta.get("retry_error")
        ):
            await self._emit(
                "error",
                code="asr_retry_error",
                message=str(meta["retry_error"]),
                turn_id=turn_id,
                source=source,
                asr=meta,
            )
        if brain == self.brain_id:
            # learned for the current brain only (a late reply of a brain switched away from teaches nothing)
            self._reply_transcripts = True
        if turn_id in self._reply_transcribed:
            return
        self._reply_transcribed.add(turn_id)
        if turn_id in self._echo_dropped:
            return                               # the assistant's own voice (echo filter): not a user turn
        if any(h.role == "user" and h.turn_id == turn_id and h.status == "done" and h.text for h in self.session.history):
            return    # the separate transcription was faster (first turn, before the worker was known to do this)
        if meta is None and source == "asr":
            meta = self._unchecked_asr_meta(r.transcript or "", (r.timing or {}).get("audio_s"), requested)
        asr = {"asr": meta} if meta else {}
        if r.transcript_status == "unclear":
            await self._set_unclear(turn_id, source=source, **asr)
            return
        if source == "asr" and r.transcript_status == "ok" and not (r.transcript or "").strip():
            # A cascade can return None for successful ASR with no words. Settle before the tool round.
            if any(h.role == "user" and h.turn_id == turn_id and h.status in ("unclear", "failed")
                   for h in self.session.history):
                return
            self.session.set_transcript(turn_id, "", status="empty")
            await self._emit("conversation.item.transcript", turn_id=turn_id, text="", status="empty",
                             revision=self.session.history_revision, source=source, **asr)
            return
        ef = r.earfix if self.earfix_link is not None and isinstance(r.earfix, dict) else None
        model_text = ef.get("history_text") if ef else None
        if model_text == (r.transcript or ""):
            model_text = None
        # the raw transcript stays the turn's text (page, turn-taking, stop words); the model history uses model_text
        tr_text = r.transcript or ""
        if self._companion_active():
            cleaned_tr, was_echo_only, ux_tr = self._companion_on_user_transcript(tr_text)
            if was_echo_only:
                self._echo_dropped.add(turn_id)
                self.session.drop_user_turn(turn_id)
                await self._emit("ux.short_filler_echo_dropped", turn_id=turn_id, text=tr_text)
                cur_r = self.session.current_response
                if cur_r is not None and cur_r.turn_id == turn_id and cur_r.sent_samples == 0 and cur_r.rendered_samples == 0:
                    asyncio.ensure_future(self._cancel_generation(reason="short_filler_echo"))
                return
            tr_text = cleaned_tr
            if ux_tr is not None and ux_tr.action != "noop":
                await self._emit("ux.presence.transition", turn_id=turn_id, action=ux_tr.action,
                                 reason=ux_tr.reason, task_ids=list(ux_tr.task_ids))
        self.session.set_transcript(turn_id, tr_text, model_text=model_text)
        self._note_user_language(turn_id, tr_text)
        keep = ("action", "history_text", "note", "candidates", "probs", "ms", "timing", "error", "reason")
        fx = {"earfix": {k: ef[k] for k in keep if k in ef}} if ef else {}
        await self._emit("conversation.item.transcript", turn_id=turn_id, text=tr_text, status="done",
                         revision=self.session.history_revision, source=source, **asr, **fx)

    def _earfix_user(self) -> str | None:
        return getattr(self.harness, "user_id", None) if self.harness is not None else None

    def _earfix_fix_fields(self, turn_id: str) -> dict[str, Any]:
        blk = self.earfix_link.request_block(persona=self.persona_id, user=self._earfix_user(),
                                             session=self.session.session_id, history=self.session.history,
                                             exclude_turn=turn_id)
        return {k: v for k, v in blk.items() if k not in ("socket", "timeout_ms", "skip_latin")}

    def _earfix_set_model_text(self, turn_id: str, raw: str, fixed: str) -> None:
        """Late fix of a turn's transcript: only the model history changes (no commit, no event)."""
        for h in self.session.history:
            if h.role == "user" and h.turn_id == turn_id and h.text == raw and fixed != raw:
                h.model_text = fixed
                self.session.log("earfix.late_fix", turn_id=turn_id, model_text=fixed)

    def _earfix_idle(self) -> bool:
        """Nobody speaking and no reply in progress (earfix learns only then)."""
        return (self.detector.state.value == "silence" and self.gen_state == "idle" and self.play_state == "idle"
                and self.session.current_response is None)

    def _earfix_learn(self, resp: ResponseRecord, text: str) -> None:
        """After a cascade reply to a user turn: learn once the session is idle (earfix off -> nothing)."""
        if self.earfix_link is None or resp.kind != "user" or resp.ab is not None or not self._reply_transcripts:
            return
        self.earfix_link.mark_turn(resp.turn_id)

    async def _finish_text(self, resp: ResponseRecord, epoch: int, text: str, timing: dict[str, Any]) -> None:
        self._earfix_learn(resp, text)
        resp.gen_done_at = self.clock()
        if self.session.epoch == epoch:
            self.gen_state = "idle"
            # text generation finished; the protocol-level response.done is emitted by the
            # TTS pump once the last audio frame has been sent (clients treat done+drained
            # as "ended", so it must not precede the audio).
            await self._emit("response.text_done", response_id=resp.response_id, epoch=epoch,
                             n_clauses=len(resp.clauses), text=text, timing=timing, **self._state_fields())

    def _track_pump(self, task: asyncio.Task) -> None:
        """(addressee.split) every TTS pump is registered: close cancels and awaits all of them."""
        if not self._split_stop_on():
            return
        pumps = self.__dict__.setdefault("_tts_pumps", set())
        pumps.add(task)
        task.add_done_callback(pumps.discard)

    async def _tts_pump(self, resp: ResponseRecord, epoch: int, resume_parts: int | None = None,
                        queue: asyncio.Queue | None = None) -> None:
        """Synthesise clauses sequentially (prefetch depth 1) and stream audio to the sink. ``resume_parts``
        (controller.resume): a resumed reply continuing a sentence that had this many clauses before the cut.
        ``queue``: this pump's clause queue (default: the shared one at the time it starts)."""
        q = queue if queue is not None else self._clause_queue
        assert q is not None
        seq = 0
        sent = 0
        prev_emotion: str | None = None
        cur_rid: str | None = None
        cur_tts: Any = None
        cache_pcm = (resp.kind == "user" and self._resume.enabled and self._resume.pcm_tail != "off")
        pcm_max_bytes = int(self._resume.pcm_tail_max_s * DOWNLINK_RATE * 2) if cache_pcm else 0
        style_exec = getattr(self, "_style_executor", None)
        can_prefetch = (
            bool(self.cfg.style_prefetch)
            and callable(getattr(self.director, "predict_clean", None))
            and callable(getattr(self.director, "render_from_prediction", None))
)
        _empty = object()
        buffered_item: Any = _empty
        prefetch_fut: asyncio.Future[Any] | None = None
        prefetch_clause_idx: int | None = None
        ms = self._multi_style

        def _torch_threads() -> int | None:
            tm = sys.modules.get("torch")
            if tm is None:
                return None
            try:
                return int(tm.get_num_threads())
            except Exception:  # noqa: BLE001
                return None

        def _timed_call(fn: Callable[..., Any], *args: Any) -> Callable[[], tuple[Any, float, float, int | None]]:
            t_sched = time.monotonic()

            def _run() -> tuple[Any, float, float, int | None]:
                t_start = time.monotonic()
                out = fn(*args)
                t_end = time.monotonic()
                return out, (t_start - t_sched) * 1000.0, (t_end - t_start) * 1000.0, _torch_threads()

            return _run

        def _route_and_skip(clause_text: str) -> tuple[TtsClient | None, str, bool]:
            if not self.cfg.tts_emotion:
                t_cli, v_lang = (self._tts_for(clause_text, weak_zh_is_ja=not resp.language_unfixed)
                                 if resp.voice_language is None else
                                 self._tts_for(clause_text, voice=resp.voice_language))
                return t_cli, v_lang, True
            if not self.cfg.tts_multilingual_skip_director:
                return None, "ja", False
            t_cli, v_lang = (self._tts_for(clause_text, weak_zh_is_ja=not resp.language_unfixed)
                             if resp.voice_language is None else
                             self._tts_for(clause_text, voice=resp.voice_language))
            skip = (
                v_lang != "ja"
                and not self._has_finetuned_tts(v_lang)
                and not ms.tags_on(v_lang)
                and not ms.voices_on(v_lang)
)
            return t_cli, v_lang, skip

        def _discard_prefetch() -> None:
            nonlocal prefetch_fut, prefetch_clause_idx
            fut = prefetch_fut
            prefetch_fut = None
            prefetch_clause_idx = None
            if fut is not None:
                if not fut.done():
                    fut.cancel()
                elif not fut.cancelled():
                    with contextlib.suppress(Exception):
                        fut.exception()

        def _maybe_prefetch() -> None:
            nonlocal buffered_item, prefetch_fut, prefetch_clause_idx
            if not can_prefetch or buffered_item is not _empty or prefetch_fut is not None:
                return
            if self.session.epoch != epoch or q.empty():
                return
            try:
                nxt = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            buffered_item = nxt
            if nxt is None:
                return
            nxt_clause, _ = nxt
            _, _, nxt_skip = _route_and_skip(nxt_clause.text)
            if nxt_skip:
                return
            prefetch_clause_idx = nxt_clause.index
            prefetch_fut = asyncio.get_running_loop().run_in_executor(
                style_exec, _timed_call(self.director.predict_clean, nxt_clause.text),
)
        try:
            sentences = sentence_tracker(self.cfg.tts_sentence_mode, self.cfg.tts_sentence_style,
                                         resp.tts_context_id or resp.response_id)
            if sentences is not None and resume_parts is not None:
                sentences._new_sentence = resume_parts == 0
            skipped_director: list[tuple[int, str]] = []
            while True:
                if buffered_item is not _empty:
                    item = buffered_item
                    buffered_item = _empty
                else:
                    item = await q.get()
                if item is None:
                    break
                clause, _final = item
                if self.session.epoch != epoch:
                    break
                if clause.index == 0 and resp.resume_tail_pcm is not None and len(resp.resume_tail_pcm) >= 2:
                    # V27-5 (C1-A): stream the exact unplayed source-PCM tail of the cut clause (with 15 ms linear
                    # fade-in and zero added/removed samples) through all normal first-audio gates, without calling TTS.
                    from alicization.core.resume import apply_pcm16_fade_in
                    raw_tail = resp.resume_tail_pcm
                    if sentences is not None and clause.text.strip():
                        sentences.next(clause.text, self.cfg.default_emotion)
                    skipped_director.append((clause.index, clause.text))
                    clause.start_sample = sent
                    clause.used_tts_context = False
                    faded_tail = apply_pcm16_fade_in(raw_tail, int(0.015 * DOWNLINK_RATE))
                    if cache_pcm and not resp.pcm_cache_overflow:
                        if resp.pcm_cache_bytes + len(raw_tail) > pcm_max_bytes:
                            resp.pcm_cache_overflow = True
                            resp.clear_pcm_cache()
                        else:
                            clause.pcm = bytearray(raw_tail)
                            resp.pcm_cache_bytes += len(raw_tail)
                    chunk_bytes = 1764 * 2   # 40 ms @ 44.1 kHz int16 mono
                    tail_aborted = False
                    for off in range(0, len(faded_tail), chunk_bytes):
                        if self.session.epoch != epoch:
                            tail_aborted = True
                            break
                        chunk = faded_tail[off : off + chunk_bytes]
                        n_s = len(chunk) // 2
                        if n_s == 0:
                            continue
                        if resp.first_audio_sent_at is None:
                            if self._addr is not None:
                                await self._addr_gate(resp, epoch)
                            await self._await_hold(epoch)
                            if self._t1 is not None:
                                await self._await_t1(resp, epoch)
                            hw = self._hold
                            if (hw is not None and hw.get("weak_until") is not None and self.clock() < hw["weak_until"]
                                    and self.session.epoch == epoch):
                                await self._await_hold(epoch, wait_probe=False)
                            if self.cfg.first_audio_onset_wait_ms > 0 and self.session.epoch == epoch:
                                await self._await_input_quiet(resp, epoch)
                            if self.session.epoch != epoch:
                                tail_aborted = True
                                break
                        if resp.stop_v is not None and resp.stop_v != getattr(self, "_stop_version", 0):
                            tail_aborted = True
                            break
                        if self.play_state == "idle":
                            self.play_state = "body"
                        if resp.first_audio_sent_at is None:
                            resp.first_audio_sent_at = self.clock()
                            resp.resume_tail_pcm = None
                            await self._emit("response.first_audio", response_id=resp.response_id,
                                             ms_since_turn_end=(resp.first_audio_sent_at - resp.created_at) * 1000,
                                             clause_index=clause.index)
                            if self._held is not None:
                                self._split_first_audio(resp)
                        if clause.t_first_audio is None:
                            clause.t_first_audio = self.clock()
                            if clause.t_text is not None:
                                self._push_tws_playback_state(resp, tts_lead_s=max(0.0, clause.t_first_audio - clause.t_text))
                        resp.inflight_sent_samples = max(resp.inflight_sent_samples, sent + n_s)
                        await self.sink.send_audio(epoch, resp.audio_handle, seq, sent, chunk)
                        seq += 1
                        sent += n_s
                        resp.sent_samples = sent
                    if tail_aborted:
                        break
                    clause.end_sample = sent
                    await self._emit("tts.clause_done", response_id=resp.response_id, clause_index=clause.index,
                                     timing={"pcm_tail": True},
                                     audio_s=(sent - clause.start_sample) / DOWNLINK_RATE,
                                     error=None, path={"pcm_tail": True})
                    _maybe_prefetch()
                    if clause.done_event is not None:
                        clause.done_event.set()
                    continue
                rid = uuid.uuid4().hex
                tts_emotion_on = bool(self.cfg.tts_emotion)
                tts, voice_lang, skip_director = _route_and_skip(clause.text)
                style_q_ms: float | None = None
                style_infer_ms: float | None = None
                style_threads: int | None = None
                style_prefetched = False
                if skip_director:
                    # Multilingual voice with tags and per-emotion voices both off (or user disabled tts_emotion)
                    # discards style_director's output; skip the ~30 ms CPU inference while stripping leaked bracket
                    # tags (N8) and deferring prev_emotion catch-up if a later clause routes to Japanese (B6).
                    rendered = None
                    clean_text = TAG_RE.sub("", clause.text).strip()
                    if not tts_emotion_on:
                        emotion, text = None, clean_text
                        render_reason = "tts_emotion_off"
                    else:
                        emotion, text = self.cfg.default_emotion, (clause.text if clean_text else "")
                        render_reason = "skipped_multilingual"
                    render_events: list[Any] = []
                    intensity = None
                    skipped_director.append((clause.index, clause.text))
                else:
                    # B6: if earlier clauses in this reply skipped director, catch up prev_emotion before rendering
                    # so a later Japanese clause gets the exact same sticky emotion as without skipping.
                    loop = asyncio.get_running_loop()
                    if skipped_director:
                        for s_idx, s_text in skipped_director:
                            s_ren = await loop.run_in_executor(
                                style_exec, self.director.render, s_text,
                                RenderContext(clause_index=s_idx, prev_emotion=prev_emotion,
                                              persona_default=self.cfg.default_emotion))
                            prev_emotion = s_ren.emotion
                        skipped_director.clear()
                    # Style rendering (plain reply text -> TTS control text) is a separate module, never
                    # the understanding model's job (曾畅 2026-11-09). Baseline: rule-based director.
                    # The learned director costs ~30 ms on CPU: run it off the event loop.
                    ctx_render = RenderContext(clause_index=clause.index, prev_emotion=prev_emotion,
                                               persona_default=self.cfg.default_emotion)
                    if prefetch_fut is not None and prefetch_clause_idx == clause.index:
                        pfut, prefetch_fut, prefetch_clause_idx = prefetch_fut, None, None
                        (p_text, p_pred), style_q_ms, style_infer_ms, style_threads = await pfut
                        rendered = self.director.render_from_prediction(p_text, p_pred, ctx_render)
                        style_prefetched = True
                    else:
                        _discard_prefetch()
                        rendered, style_q_ms, style_infer_ms, style_threads = await loop.run_in_executor(
                            style_exec, _timed_call(self.director.render, clause.text, ctx_render),
)
                    prev_emotion = rendered.emotion
                    emotion, text = rendered.emotion, rendered.text
                    render_events = rendered.events
                    render_reason = rendered.reason
                    intensity = rendered.intensity
                extra: dict[str, Any] = {}
                if sentences is not None and text.strip():
                    s_emo, extra = sentences.next(clause.text, emotion)
                    if tts_emotion_on:
                        emotion = s_emo
                    if self._resume.enabled and "context" in extra:
                        resume_parts = self._resume_tts_context(resp, clause, extra, resume_parts)
                style_trace = (
                    {
                        "queue_ms": round(style_q_ms, 2) if style_q_ms is not None else None,
                        "infer_ms": round(style_infer_ms, 2) if style_infer_ms is not None else None,
                        "torch_threads": style_threads,
                        "prefetched": style_prefetched,
                    }
                    if self.cfg.perf_trace and not skip_director else {}
)
                if self.cfg.strip_markdown_for_tts and text:
                    text = clean_spoken_markdown(text)
                await self._emit("style.render", response_id=resp.response_id, clause_index=clause.index,
                                 emotion=emotion, events=render_events, reason=render_reason, text=text, **style_trace)
                if not text.strip():
                    clause.skipped = True            # (controller.resume.tools_on_resume: no audio of it will come)
                    if clause.done_event is not None:
                        clause.done_event.set()
                    continue
                if tts is None:
                    # N2: when skip_director is off, resolve _tts_for after render in the exact V25 order.
                    tts, voice_lang = (self._tts_for(clause.text, weak_zh_is_ja=not resp.language_unfixed)
                                       if resp.voice_language is None else
                                       self._tts_for(clause.text, voice=resp.voice_language))
                clause.start_sample = sent
                ref_audio, ref_text = self.cfg.reference_audio, self.cfg.reference_text
                tts_mode: str | None = None
                if not tts_emotion_on:
                    if voice_lang != "ja":
                        voice_cfg = (self.cfg.voices or {}).get(voice_lang) or {}
                        ref_audio = voice_cfg.get("reference_audio") or ref_audio
                        ref_text = voice_cfg.get("reference_text") or ref_text
                        if self._tts_multi_has_base or (tts is self.tts and self.tts_multi is self.tts):
                            tts_mode = "base"
                        lang_readings = self._readings_by_lang.get(voice_lang)
                        if lang_readings:
                            text, replaced = lang_readings.apply(text)
                            if replaced:
                                await self._emit("tts.readings", response_id=resp.response_id, clause_index=clause.index,
                                                 voice=voice_lang, replaced=replaced)
                        extra = {k: v for k, v in extra.items() if k == "context"} if ms.context_on(voice_lang) else {}
                    else:
                        if self._tts_primary_has_base:
                            tts_mode = "base"
                        elif self.tts_multi is not None and self.tts_multi is not self.tts and self._tts_multi_has_base:
                            tts = self.tts_multi
                            tts_mode = "base"
                        if self._readings:
                            text, replaced = self._readings.apply(text)
                            if replaced:
                                await self._emit("tts.readings", response_id=resp.response_id, clause_index=clause.index,
                                                 replaced=replaced)
                        extra = {k: v for k, v in extra.items() if k == "context"}
                    emotion, intensity = None, None
                    route_off: dict[str, Any] = {"tts_emotion": False}
                    if tts_mode is not None:
                        route_off["mode"] = tts_mode
                    await self._emit("tts.route", response_id=resp.response_id, clause_index=clause.index,
                                     voice=voice_lang, **route_off)
                elif voice_lang != "ja":
                    voice_cfg = (self.cfg.voices or {}).get(voice_lang) or {}
                    if self._has_finetuned_tts(voice_lang):
                        # Dedicated fine-tuned LoRA for this language (e.g. Alice-TTS-ZH / Alice-TTS-EN):
                        # keep calm language-matched reference voice, pass style_director emotion/events/intensity
                        # (with conservative probability gate for cross-lingual tagger) and explicit LoRA mode.
                        tts_mode = voice_lang
                        ref_audio = voice_cfg.get("reference_audio") or ref_audio
                        ref_text = voice_cfg.get("reference_text") or ref_text
                        prob_floor = max(0.65, ms.min_prob)
                        if rendered is not None and rendered.emotion_prob is not None and rendered.emotion_prob < prob_floor:
                            emotion, intensity = None, None
                        lang_readings = self._readings_by_lang.get(voice_lang)
                        if lang_readings:
                            text, replaced = lang_readings.apply(text)
                            if replaced:
                                await self._emit("tts.readings", response_id=resp.response_id, clause_index=clause.index,
                                                 voice=voice_lang, replaced=replaced)
                        await self._emit("tts.route", response_id=resp.response_id, clause_index=clause.index,
                                         voice=voice_lang, mode=tts_mode, emotion=emotion, finetuned=True)
                    else:
                        # Legacy Fish S2-Pro base voice: calm reference (or per-emotion reference where
                        # voice_languages allows), optional base [tag]s where tag_languages allows, no intensity.
                        # When sharing a single-socket unified worker (tts_multi is tts), explicitly select
                        # mode="base" so non-JA clauses without a dedicated LoRA do not fall into default "ja".
                        if tts is self.tts and self.tts_multi is self.tts:
                            tts_mode = "base"
                        if rendered is not None:
                            voice, voice_emotion = ms.voice(voice_cfg, voice_lang, rendered, emotion)
                        else:
                            voice, voice_emotion = voice_cfg, None
                        ref_audio = voice.get("reference_audio") or ref_audio
                        ref_text = voice.get("reference_text") or ref_text
                        route: dict[str, Any] = {"voice_emotion": voice_emotion} if ms.voices_on(voice_lang) else {}
                        if rendered is not None and ms.tags_on(voice_lang):
                            text, tagged = ms.render(rendered, emotion)
                            route.update(emotion=tagged, text=text)
                        else:
                            text = clause.text
                        lang_readings = self._readings_by_lang.get(voice_lang)
                        if lang_readings:
                            text, replaced = lang_readings.apply(text)
                            if replaced:
                                await self._emit("tts.readings", response_id=resp.response_id, clause_index=clause.index,
                                                 voice=voice_lang, replaced=replaced)
                        extra = {k: v for k, v in extra.items() if k == "context"} if ms.context_on(voice_lang) else {}
                        emotion, intensity = None, None
                        await self._emit("tts.route", response_id=resp.response_id, clause_index=clause.index,
                                         voice=voice_lang, **route)
                elif self._readings:
                    text, replaced = self._readings.apply(text)
                    if replaced:
                        await self._emit("tts.readings", response_id=resp.response_id, clause_index=clause.index,
                                         replaced=replaced)
                clause.used_tts_context = "context" in extra
                # The voice model does not reliably end a very short clause, least of all one sent with an emotion
                # (tts/length.py): an interjection goes out in the plain voice, and every clause with a frame limit
                # that follows from its length.
                if emotion is not None and is_short(text):
                    emotion, intensity = None, None
                tts_frame_cap = frame_cap(text)
                if tts_frame_cap >= _TTS_WORKER_MAX_FRAMES:
                    tts_frame_cap = None                 # (the worker's own limit is the tighter one)
                cur_rid, cur_tts = rid, tts
                self._tts_rid, self._tts_active = rid, tts
                self._refresh_local_gpu_qos(tts_busy=True)
                tts_clause_err: str | None = None
                pro_cache_key: tuple[Any, ...] | None = None
                if resp.kind == "proactive" and not extra and 0 < len(text) <= 200:
                    tts_id = getattr(getattr(tts, "_c", None), "path", None) or id(tts)
                    pro_cache_key = (tts_id, voice_lang, tts_mode, ref_audio, ref_text, text, emotion, intensity, 1)
                pro_cached = _proactive_tts_cache_get(pro_cache_key) if pro_cache_key is not None else None
                pro_rec_buf: list[tuple[int, bytes]] | None = ([] if (pro_cache_key is not None and pro_cached is None) else None)
                pro_rec_bytes = 0

                async def _clause_tts_events():
                    if pro_cached is not None:
                        chunks, cached_audio_s = pro_cached
                        off = 0
                        for idx_c, (n_s, pcm_b) in enumerate(chunks):
                            yield PcmFrame(
                                epoch=epoch, audio_handle=resp.audio_handle, seq=idx_c,
                                start_sample=off, n_samples=n_s, sample_rate=DOWNLINK_RATE, flags=0, pcm=pcm_b,
)
                            off += n_s
                        yield TtsResult(
                            frames=len(chunks), samples=off, audio_s=cached_audio_s, natural_eos=True,
                            timing={"cache_hit": True, "first_chunk_ms": 0.0},
                            path={"proactive_pcm_cache": True},
)
                        return
                    synth_extra = {**extra, "mode": tts_mode} if tts_mode is not None else extra
                    async for raw_ev in tts.synthesize(text, audio_handle=resp.audio_handle, epoch=epoch,
                                                       emotion=emotion, intensity=intensity, reference_audio=ref_audio,
                                                       reference_text=ref_text, seed=1, max_frames=tts_frame_cap,
                                                       chunk_ramp=self._effective_chunk_ramp(), rid=rid, **synth_extra):
                        yield raw_ev

                async for ev in _clause_tts_events():
                    if self.session.epoch != epoch:
                        if pro_cached is None:
                            await tts.cancel(rid)
                        break
                    if isinstance(ev, PcmFrame):
                        if ev.n_samples == 0:
                            continue
                        if pro_rec_buf is not None:
                            if pro_rec_bytes + len(ev.pcm) <= _PROACTIVE_TTS_CACHE_MAX_ENTRY_BYTES:
                                pro_rec_buf.append((ev.n_samples, bytes(ev.pcm)))
                                pro_rec_bytes += len(ev.pcm)
                            else:
                                pro_rec_buf = None
                        first_pcm_ms: float | None = None
                        addr_wait_ms = 0.0
                        hold_wait_ms = 0.0
                        if resp.first_audio_sent_at is None:
                            t_pcm = self.clock()
                            first_pcm_ms = (t_pcm - resp.created_at) * 1000.0
                            if self._addr is not None:
                                t_addr0 = self.clock()
                                await self._addr_gate(resp, epoch)   # is this turn said to her? (bounded wait)
                                addr_wait_ms = (self.clock() - t_addr0) * 1000.0
                            t_hold0 = self.clock()
                            await self._await_hold(epoch)          # frames keep buffering in the worker client meanwhile
                            if self._t1 is not None:
                                await self._await_t1(resp, epoch)  # controller.resume: the T1 decision first
                            hw = self._hold
                            if (hw is not None and hw.get("weak_until") is not None and self.clock() < hw["weak_until"]
                                    and self.session.epoch == epoch):
                                # a weak-evidence hold written by a decision that came after the first wait (the
                                # probe's verdict was waited for once already)
                                await self._await_hold(epoch, wait_probe=False)
                            if self.cfg.first_audio_onset_wait_ms > 0 and self.session.epoch == epoch:
                                await self._await_input_quiet(resp, epoch)
                            hold_wait_ms = (self.clock() - t_hold0) * 1000.0
                            if self.session.epoch != epoch:
                                if pro_cached is None:
                                    await tts.cancel(rid)
                                break
                        if self.play_state == "idle":
                            self.play_state = "body"
                        if resp.first_audio_sent_at is None:
                            resp.first_audio_sent_at = self.clock()
                            fa_trace = (
                                {
                                    "first_pcm_ms": round(first_pcm_ms, 2) if first_pcm_ms is not None else None,
                                    "addr_wait_ms": round(addr_wait_ms, 2),
                                    "hold_wait_ms": round(hold_wait_ms, 2),
                                }
                                if self.cfg.perf_trace else {}
)
                            await self._emit("response.first_audio", response_id=resp.response_id,
                                             ms_since_turn_end=(resp.first_audio_sent_at - resp.created_at) * 1000,
                                             clause_index=clause.index, **fa_trace)
                            if self._held is not None:
                                self._split_first_audio(resp)   # addressee.split.hold_draft_until_audio
                        if clause.t_first_audio is None:
                            clause.t_first_audio = self.clock()
                            if clause.t_text is not None:
                                self._push_tws_playback_state(resp, tts_lead_s=max(0.0, clause.t_first_audio - clause.t_text))
                        if resp.stop_v is not None and resp.stop_v != getattr(self, "_stop_version", 0):
                            if pro_cached is None:
                                await tts.cancel(rid)            # (addressee.split) the stop button since it began
                            break
                        if cache_pcm and not resp.pcm_cache_overflow and not clause.used_tts_context:
                            if len(ev.pcm) == ev.n_samples * 2:
                                if resp.pcm_cache_bytes + len(ev.pcm) > pcm_max_bytes:
                                    resp.pcm_cache_overflow = True
                                    resp.clear_pcm_cache()
                                else:
                                    if clause.pcm is None:
                                        clause.pcm = bytearray()
                                    clause.pcm.extend(ev.pcm)
                                    resp.pcm_cache_bytes += len(ev.pcm)
                            else:
                                clause.pcm = None
                        resp.inflight_sent_samples = max(resp.inflight_sent_samples, sent + ev.n_samples)
                        await self.sink.send_audio(epoch, resp.audio_handle, seq, sent, ev.pcm)
                        seq += 1
                        sent += ev.n_samples
                        resp.sent_samples = sent
                        self._refresh_local_gpu_qos()
                        self._push_tws_playback_state(resp)
                        _maybe_prefetch()
                    elif isinstance(ev, TtsResult):
                        clause.end_sample = sent
                        self._push_tws_playback_state(resp, force=True)
                        if ev.error:
                            clause.tts_error = True
                            tts_clause_err = str(ev.error)
                        elif (pro_cache_key is not None and pro_rec_buf and ev.natural_eos
                              and not ev.cancelled and self.session.epoch == epoch):
                            _proactive_tts_cache_put(pro_cache_key, pro_rec_buf, float(ev.audio_s or 0.0))
                        await self._emit("tts.clause_done", response_id=resp.response_id, clause_index=clause.index,
                                         timing=ev.timing, audio_s=ev.audio_s, error=ev.error,
                                         **({"path": ev.path} if getattr(ev, "path", None) else {}),
                                         # cut at the frame limit: the model had not ended the clause by itself
                                         **({"cut_at_frames": tts_frame_cap}
                                            if (tts_frame_cap and not ev.natural_eos and not ev.cancelled and not ev.error
                                                and (ev.frames or 0) >= tts_frame_cap) else {}))
                        _maybe_prefetch()
                        if clause.done_event is not None:
                            clause.done_event.set()
                if cur_rid is not None and self._tts_rid == cur_rid:
                    self._tts_rid = None
                cur_rid = None
                cur_tts = None
                self._refresh_local_gpu_qos(tts_busy=False)
                if tts_clause_err is not None:
                    await self._emit("error", code="tts_failed", message=tts_clause_err,
                                     response_id=resp.response_id)
                    if (self.session.epoch == epoch and self.session.current_response is resp and not resp.closed
                            and resp.final_ack is None):
                        resp.status = "failed"
                        if self._gen_task is not None and not self._gen_task.done():
                            self._gen_task.cancel()
                        if resp.resume_source is not None:
                            resp.resume_source.cancel()
                        self.gen_state = "idle"
                    break
            if self.session.epoch == epoch and resp.status in ("active", "failed"):
                await self._end_response(resp, epoch, sent)
        except asyncio.CancelledError:
            # Cancelled from outside (held reply dropped, generation cancelled): stop ONLY this pump's own in-flight
            # synthesis handle so a late cleanup can never cancel or clear a newer response's TTS request (V27-2).
            if cur_rid is not None and cur_tts is not None:
                if self._tts_rid == cur_rid:
                    self._tts_rid = None
                try:
                    await asyncio.shield(cur_tts.cancel(cur_rid))
                except Exception:  # noqa: BLE001
                    pass
                cur_rid = None
                cur_tts = None
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("tts pump failed")
            await self._emit("error", code="tts_failed", message=str(e), response_id=resp.response_id)
            if (self.session.epoch == epoch and self.session.current_response is resp and not resp.closed
                    and resp.final_ack is None):
                # state-machine.md rule 20: a TTS error ends the reply with response.done(failed), the audio sent so
                # far still plays out. An error event alone left the response open on the page (its playback queue
                # waited for it forever) and here (current_response kept the floor busy). Nothing more of the
                # reply can be spoken, so its generation stops too.
                resp.status = "failed"
                if self._gen_task is not None and not self._gen_task.done():
                    self._gen_task.cancel()
                if resp.resume_source is not None:
                    resp.resume_source.cancel()          # a resumed reply: the held generation behind it too
                self.gen_state = "idle"
                await self._end_response(resp, epoch, sent)
            elif self.session.epoch == epoch and self.session.current_response is resp:
                self.play_state = "idle"
        finally:
            if cur_rid is not None and self._tts_rid == cur_rid:
                self._tts_rid = None
            self._refresh_local_gpu_qos(tts_busy=False)
            _discard_prefetch()
            for _c in resp.clauses:
                if _c.done_event is not None:
                    _c.done_event.set()

    async def _end_response(self, resp: ResponseRecord, epoch: int, sent: int) -> None:
        """All audio of the reply is sent: response.audio_complete + response.done, then wait for the client to finish
        rendering (playback.ended / final ack); a reply that sent nothing settles at once."""
        if resp.status == "active" and resp.kind == "user" and not resp.resume_merge and sent == 0:
            has_tools = bool(resp.extra_items) or bool((resp.harness or {}).get("round"))
            if not resp.clauses and not has_tools:
                resp.status = "failed"
                await self._emit("error", code="generation_empty",
                                 message="model produced no speakable text or tool calls",
                                 response_id=resp.response_id)
            elif any(not c.skipped for c in resp.clauses):
                resp.status = "failed"
                await self._emit("error", code="tts_empty",
                                 message="TTS produced zero audio samples for non-empty clauses",
                                 response_id=resp.response_id)
        resp.closed = True
        self.play_state = "draining" if sent > 0 else "idle"
        await self._emit("response.audio_complete", response_id=resp.response_id, samples=sent)
        await self._emit("response.done", response_id=resp.response_id, epoch=epoch,
                         status="completed" if resp.status == "active" else resp.status,
                         n_clauses=len(resp.clauses), text=resp.text_full, **self._state_fields())
        if sent == 0:
            # nothing was spoken -> settle immediately
            self.session.apply_final_ack(resp.response_id, epoch, {"reason": "ended", "rendered_samples": 0})
            resp.clear_pcm_cache()
            resp.resume_tail_pcm = None
            self.play_state = "idle"

    def _has_finetuned_tts(self, lang: str) -> bool:
        """True if the connected TTS worker has a dedicated fine-tuned LoRA loaded for ``lang``."""
        modes = getattr(self, "_tts_lora_modes", frozenset({"ja"}))
        return lang in modes

    def _tts_for(self, text: str, weak_zh_is_ja: bool = True, voice: str | None = None) -> tuple[TtsClient, str]:
        """(TTS client, language) for one clause: Japanese text goes to the Japanese voice, Chinese / English
        text to the multilingual voice when there is one; text too short to tell follows the reply language.
        With a Japanese reply, weakly Chinese text (kana-free 8+ kanji, turn/language.zh_evidence) is Japanese,
        unless the guard gave up on the reply (``weak_zh_is_ja=False`` after response.language_unfixed).
        ``voice`` (the language_switch_hint line): that language's voice, whatever the script says."""
        lang = self.cfg.reply_language or "ja"
        if self.tts_multi is None:
            return self.tts, "ja"
        if voice in ("ja", "zh", "en"):
            return (self.tts, "ja") if voice == "ja" else (self.tts_multi, voice)
        script = detect_script(text)
        if script == "unknown" or (script == "zh" and lang == "ja" and weak_zh_is_ja and zh_evidence(text) == "weak"):
            script = lang
        return (self.tts, "ja") if script == "ja" else (self.tts_multi, script)

    # ------------------------------------------------------------------ interruption / cancellation
    async def _cancel_generation(self, reason: str, keep_source: bool = False) -> None:
        """Cancel generation with no audio playing yet (rule #18). ``keep_source`` (controller.resume): a resumption's
        held text source goes on (it is held again)."""
        self._cancel_prefix_prime()
        resp = self.session.current_response
        self.session.bump_epoch()
        self.gen_state = "idle"
        if self._gen_task:
            self._gen_task.cancel()
        if self._tts_task:
            self._tts_task.cancel()
        # the event names the reply it ends (pages before 2026-11-12 apply it to their current response), unless its
        # response.done is out already: every response gets one closing event
        named = {"response_id": resp.response_id} if (resp is not None and not resp.closed) else {}
        if resp is not None and resp.resume_source is not None and not keep_source:
            resp.resume_source.cancel()                  # a resumed reply: the held generation behind it too
        if resp is not None:
            resp.cancel_reason = resp.cancel_reason or reason
            resp.status = "cancelled"
            resp.closed = True
            self.session.apply_final_ack(resp.response_id, resp.epoch, {"reason": "cancel", "rendered_samples": 0})
            if reason != "resume_rehold":
                resp.clear_pcm_cache()
                resp.resume_tail_pcm = None
            if self._addr is not None:
                self._split_reply_gone(resp, reason)     # (addressee.split.pending_wait_ms; no-op when off)
        await self._emit("response.cancelled_before_audio", reason=reason, new_epoch=self.session.epoch, **named)

    async def _interrupt(self, reason: str, *, onset_sample: int | None = None, wait: bool = True,
                         then: Callable[[], Awaitable[None]] | None = None, ack_timeout_s: float | None = None,
                         **fields: Any) -> None:
        """Full cancellation transaction (plan §3.5.2).

        ``onset_sample``: uplink position where the user speech that caused it began; ``playback.cancel`` then
        carries ``onset_sample`` and ``since_onset_ms`` (onset to cancel, what the page shows as 开口后 X 秒停下).
        ``wait=False``: return once the client has been told and the workers stopped; the final ack is awaited in a
        task, which then runs ``then()`` (callers on the uplink path: the ack comes in on the WebSocket loop that is
        feeding the uplink, so awaiting it there would only end at final_ack_timeout_s). ``ack_timeout_s``: the
        inline wait's limit (wait=True only; None = final_ack_timeout_s)."""
        caller_fields = dict(fields)             # (a continuation that interrupts again passes these on, unchanged)
        self._cancel_prefix_prime()
        resp = self.session.current_response
        if resp is None or self.play_state == "fading":
            if (resp is not None and resp.first_audio_sent_at is None and not resp.closed and resp.final_ack is None
                    and self.gen_state != "cancelling"):
                # a reply that has made no sound while the previous one is still fading out (its final ack late):
                # closed here, or nothing would ever close it (_unsent_reply needs play_state idle)
                await self._cancel_generation(reason=f"{reason}:unsent_while_fading")
            pend = self._cancel_settle
            if pend is not None and not pend.done() and then is not None:
                # a stop-button cancel is still settling (client_cancel_nowait): the continuation waits for it, so the
                # stopped reply is committed to the history before the next turn's request is built. Continuations
                # queued meanwhile run one after another; one that finds a reply already started goes through the
                # ordinary busy path (that reply is interrupted, then the turn starts). (Callers without a
                # continuation - interrupt_nowait off - are not held: waiting here would block the WebSocket loop
                # that carries the ack.)
                prev = self._cancel_chain

                async def after() -> None:
                    await asyncio.wait({pend} | ({prev} if prev is not None and not prev.done() else set()))
                    if self.closed:
                        return
                    await self._continue_after_stop(reason, onset_sample, then, fields)
                task = asyncio.create_task(after())
                self._cancel_chain = task
                self._settle_tasks.add(task)
                task.add_done_callback(self._settle_tasks.discard)
                return
            if then is not None:
                await then()
            return
        old_epoch = self.session.epoch
        new_epoch = self.session.bump_epoch()
        self._last_overlap = None
        self.gen_state = "cancelling"
        self.play_state = "fading"
        if reason != "user_resumed_after_audio":
            self._d3_misses = 0          # a normal interruption: the D3 echo guard starts counting again
        if resp.first_audio_sent_at is None:
            resp.cancel_reason = resp.cancel_reason or reason
        held = self._resume_hold(resp, reason) if self._resume.enabled else None
        if held is not None:
            fields = {**fields, "held": True}
        t0 = self.clock()
        # register the final-ACK waiter *before* telling the client, so a fast client cannot race us
        fut: asyncio.Future[dict[str, Any]] = self._loop.create_future()
        self._final_ack_waiters[resp.response_id] = fut
        if onset_sample is not None:
            fields = {"onset_sample": onset_sample,
                      "since_onset_ms": round(max(0, self.detector.position - onset_sample) * 1000 / UPLINK_RATE), **fields}
        await self._emit("playback.cancel", cancel_id=uuid.uuid4().hex[:8], response_id=resp.response_id,
                         cancelled_epoch=old_epoch, new_epoch=new_epoch, reason=reason, **fields, **self._state_fields())
        # asynchronously stop workers
        if self._gen_task:
            if held is not None and held["keep_gen"]:
                self._gen_task = None    # controller.resume: the held reply's generation goes on (core/resume.py)
            else:
                self._gen_task.cancel()
        if self._tts_task:
            self._tts_task.cancel()
        if wait:
            if ack_timeout_s is None:
                await self._settle_interrupt(resp, fut, old_epoch, reason, t0)
            else:
                await self._settle_interrupt(resp, fut, old_epoch, reason, t0, ack_timeout_s=ack_timeout_s)
            return
        task = asyncio.create_task(self._settle_interrupt(resp, fut, old_epoch, reason, t0, then=then, guard=True,
                                                          onset_sample=onset_sample, fields=caller_fields))
        self._settle_tasks.add(task)
        task.add_done_callback(self._settle_tasks.discard)
        if reason == "client_cancel":
            self._cancel_settle = task

    async def _continue_after_stop(self, reason: str, onset_sample: int | None,
                                   then: Callable[[], Awaitable[None]], fields: dict[str, Any]) -> None:
        """A turn queued behind the stop button's settlement (client_cancel_nowait), when it runs: the same busy check
        as any turn, made now, not when it was queued. A generation in progress counts as busy also before it has made
        its reply (a joined turn waits for the earlier piece's words first): with no reply yet it is cancelled and
        awaited here; a reply that is still open goes through the busy path (cancelled and closed - also while the
        stopped one is still fading - before this turn starts)."""
        g = self._gen_task
        cur = self.session.current_response
        if g is not None and not g.done() and (cur is None or cur.closed):
            g.cancel()
            await asyncio.wait({g})
            if self._gen_task is g:
                self._gen_task = None
            cur = self.session.current_response
        if cur is not None and not cur.closed and cur.final_ack is None:
            await self._interrupt(reason=reason, onset_sample=onset_sample, wait=False, then=then, **fields)
            return
        await then()

    async def _settle_interrupt(self, resp: ResponseRecord, fut: asyncio.Future[dict[str, Any]], old_epoch: int,
                                reason: str, t0: float, then: Callable[[], Awaitable[None]] | None = None,
                                guard: bool = False, onset_sample: int | None = None,
                                fields: dict[str, Any] | None = None, ack_timeout_s: float | None = None) -> None:
        n_hist = len(self.session.history)
        try:
            ack = await asyncio.wait_for(fut, timeout=(self.cfg.final_ack_timeout_s if ack_timeout_s is None
                                                       else ack_timeout_s))
            self.session.apply_final_ack(resp.response_id, old_epoch, ack)
            await self._emit("interrupt.settled", response_id=resp.response_id, reason=reason,
                             rendered_samples=resp.rendered_samples, stop_ms=(self.clock() - t0) * 1000)
        except asyncio.TimeoutError:
            self.session.settle_unknown(resp.response_id)
            await self._emit("interrupt.settled", response_id=resp.response_id, reason=reason, playback_unknown=True)
        finally:
            self._final_ack_waiters.pop(resp.response_id, None)
            if self._held is not None and self._held["resp"] is resp:
                self._resume_on_settle(resp, n_hist)   # controller.resume: where it was cut; keep or drop
            resp.clear_pcm_cache()
            resp.resume_tail_pcm = None
            # (guard, the detached settle: a newer reply that began meanwhile keeps its states)
            if not guard or self.session.current_response is None:
                self.gen_state = "idle"
                self.play_state = "idle"
        if then is not None and not self.closed:
            if guard and self.cfg.client_cancel_nowait:
                # (client_cancel_nowait) a turn may have started while this settled: the continuation checks again now
                await self._continue_after_stop(reason, onset_sample, then, dict(fields or {}))
            else:
                await then()

    # ------------------------------------------------------------------ client events
    async def on_playback_ack(self, ack: dict[str, Any]) -> None:
        rid = ack.get("response_id")
        epoch = int(ack.get("epoch", -1))
        r_existing = self.session.responses.get(rid) if rid else None
        if r_existing is not None and r_existing.epoch != epoch:
            if r_existing.final_ack is None:
                r_existing.ack_trusted = False
            self.session.log("playback.ack_wrong_epoch", response_id=rid, ack_epoch=epoch,
                             expected_epoch=r_existing.epoch, final=bool(ack.get("final")))
            return
        if ack.get("final"):
            if rid and rid not in self._played_end:
                self._played_end[rid] = self.clock()        # echo filter: the reply that just ended still counts
            fut = self._final_ack_waiters.get(rid)
            if fut is not None and not fut.done():
                fut.set_result(ack)
                return
            r = self.session.apply_final_ack(rid, epoch, ack)  # idempotent settlement (rule #19b)
            if r is not None and (self._held is None or self._held["resp"] is not r):
                r.clear_pcm_cache()
                r.resume_tail_pcm = None
            if r is not None and self.session.current_response is None and self.play_state in ("draining", "body"):
                self.play_state = "idle"
                self._refresh_local_gpu_qos(tts_busy=False)
                if r.status == "completed":
                    self._last_play_settled_at = self.clock()
                await self._emit("playback.settled", response_id=rid, status=r.status, rendered_samples=r.rendered_samples)
                self._maybe_schedule_prefix_prime(r)
        else:
            if self.session.apply_progress_ack(rid, epoch, int(ack.get("rendered_samples", 0))) and r_existing is not None:
                if not ack.get("provisional"):
                    r_existing.prune_pcm_cache()
                self._refresh_local_gpu_qos()
                self._push_tws_playback_state(r_existing)

    # ------------------------------------------------------------------ prefix cache pre-warming (OPT-3)
    def _cancel_prefix_prime(self) -> None:
        """Cancel any in-flight background prefix-cache priming request immediately."""
        task = getattr(self, "_prime_task", None)
        rid = getattr(self, "_prime_rid", None)
        client = getattr(self, "_prime_client", None)
        self._prime_task = None
        self._prime_rid = None
        self._prime_client = None
        if task is not None and not task.done():
            task.cancel()
            self._prime_last_sig = None          # (not primed after all: the same prefix may be primed again)
            sent = getattr(self, "_prime_sent", None)
            if sent is not None and sent.get("rid") == rid and sent.get("status") == "inflight":
                sent["status"] = "cancelled"     # (now: the task sees its CancelledError only on its next step)
        if rid and client is not None and callable(getattr(client, "cancel", None)):
            try:
                c_task = asyncio.get_running_loop().create_task(client.cancel(rid))
                c_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
            except RuntimeError:
                pass

    def _prime_clock_key(self, lang: str) -> str:
        """Pure clock-line key matching ``system_prompt()`` without touching harness or memory state ("" when the
        prompt has no clock line or when clock_in_reminder keeps the clock out of System Message #0)."""
        if self.cfg.clock_in_reminder or not self.cfg.timezone or not getattr(self.cfg, "clock_line", True):
            return ""
        return time_line(datetime.now(ZoneInfo(self.cfg.timezone)), lang, spoken=getattr(self, "brain_spoken_time", False))

    def _harness_prompt_rev(self) -> int | None:
        h = getattr(self, "harness", None)
        return getattr(h, "prompt_rev", None) if h is not None else None

    def _persona_with_current_clock(self, cached: tuple[str, str, str | None, str], cur_clock: str) -> str | None:
        """The cached system prompt (``_last_persona_sent``) with its clock line brought up to ``cur_clock``. The
        clock line is the prompt's last part (system_prompt / HarnessRuntime.compose_system_prompt), so a prompt
        that ends with the line it was built with differs from the next one only there. None when it does not end
        with it (nothing is primed then)."""
        c_clock, _lang, _pid, persona = cached
        if c_clock == cur_clock:
            return persona
        if not c_clock or not cur_clock or not persona.endswith(c_clock):
            return None
        return persona[: len(persona) - len(c_clock)] + cur_clock

    def _prime_persona(self, lang: str, cur_clock: str) -> tuple[str | None, str]:
        """(system prompt for a prime, where it came from | why there is none): the last user-turn request's prompt
        with the current clock line while nothing else in it moved (persona, harness prompt_rev, reply language),
        else - with the harness - a side-effect-free compose (``_peek_system_prompt``; also after a persona or brain
        switch, which drops the cached prompt). Nothing while the harness reloads this language's memory block: the
        prompt moves again (prompt_rev) when it lands."""
        h = getattr(self, "harness", None)
        settling = getattr(h, "prompt_settling", None) if h is not None else None
        if callable(settling) and settling(lang):
            return None, "preload"
        cached = getattr(self, "_last_persona_sent", None)
        moved = ("no_persona" if cached is None
                 else "persona" if cached[2] != getattr(self, "persona_id", None)
                 else "lang" if cached[1] != lang
                 else "prompt_rev" if self._harness_prompt_rev() != getattr(self, "_last_persona_rev", None)
                 else None)
        if moved is not None or cached is None:
            if not self.cfg.prefix_prime_extended:
                return None, moved or "no_persona"
            peek = self._peek_system_prompt()
            return (peek, "peek") if peek is not None else (None, moved or "no_persona")
        if cached[0] != cur_clock and not self.cfg.prefix_prime_extended:
            return None, "clock"
        swapped = self._persona_with_current_clock(cached, cur_clock)
        if swapped is None:
            return None, "clock"
        return swapped, ("cached" if cached[0] == cur_clock else "clock_swap")

    def _prime_skip(self, reason: str) -> None:
        st = getattr(self, "_prime_stats", None)
        if st is not None:
            st["skips"][reason] = st["skips"].get(reason, 0) + 1

    def _on_prompt_rev(self) -> None:
        """HarnessRuntime.on_prompt_change: the memory block / session notes / persona / language may have moved.
        Re-prime on the next loop step when the floor is idle then (the move may come from inside a compose)."""
        if (not self.cfg.prefix_prime or not self.cfg.prefix_prime_extended
                or self.closed or getattr(self, "_prime_rev_pending", False)):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._prime_rev_pending = True
        loop.call_soon(self._prime_after_prompt_rev)

    def _prime_after_prompt_rev(self) -> None:
        self._prime_rev_pending = False
        if self.closed:
            return
        # (also with no cached prompt, e.g. after a persona switch: _prime_persona composes it from cached state)
        self._maybe_schedule_prefix_prime(None, trigger="prompt_rev")

    def _prime_floor_busy(self) -> bool:
        """Something is generated or played, or a user turn is between its prime cancel and its request."""
        return (self.play_state != "idle" or self.gen_state != "idle" or self.session.current_response is not None
                or bool(getattr(self, "_prime_turn_starting", False)))

    def _maybe_schedule_prefix_prime(self, r: ResponseRecord | None, trigger: str = "settled") -> None:
        """Asynchronously pre-warm vLLM's KV/Mamba prefix cache for the exact next user turn's
        ``[system + tools + history/items]`` prefix (max_tokens=1; no prompt change and no harness / memory / notes
        side effects). Triggers: ``settled`` - a completed reply (a user turn's, an announcement, a presence ping, a
        voice outreach: PRIME_AFTER_KINDS) settled and the floor is idle; ``prompt_rev`` - the harness prompt
        revision moved (a session-notes pass, a memory block reload) while the floor is idle; ``speech_start``
        (prefix_prime_on_speech_start) - the user starts talking while nothing is generated or played. The system
        prompt is the last user-turn request's with the current clock line, or a side-effect-free compose when its
        memory / notes moved (``_prime_persona``). A prime with the last one's signature is not sent again; one
        whose epoch moved or whose floor got busy (a user turn starting meanwhile) before it went out is dropped."""
        if not self.cfg.prefix_prime or self.closed:
            return
        if self.cfg.local_gpu_qos:
            from alicization.harness.llm_gate import GATE
            if GATE.local_gpu_busy():
                self._prime_skip("gpu_busy")
                return
        if trigger == "prompt_rev" and not self.cfg.prefix_prime_extended:
            self._prime_skip("extended_off")
            return
        if r is not None and r.status != "completed":
            self._prime_skip("not_completed")
            return
        allowed_kinds = PRIME_AFTER_KINDS if self.cfg.prefix_prime_extended else frozenset({"user"})
        if r is not None and getattr(r, "kind", "user") not in allowed_kinds:
            self._prime_skip("kind")
            return
        if self._prime_floor_busy():
            self._prime_skip("floor")
            return
        if trigger != "speech_start" and self.detector.state.value != "silence":
            self._prime_skip("input")
            return
        if getattr(self, "brain_ab", None) is not None:
            return
        und = self.understand
        if not callable(getattr(und, "prime", None)):
            return
        lang = self.cfg.reply_language or "ja"
        clock = self._prime_clock_key(lang)
        persona, source = self._prime_persona(lang, clock)
        if persona is None:
            self._prime_skip(source)
            return
        items: list[dict[str, Any]] | None = None
        tools: list[dict[str, Any]] | None = None
        history: list[dict[str, str]] = []
        if self.harness is not None:
            # what _harness_begin / _harness_respond_fields build for a user turn (whatever kind of reply came last)
            items = self.session.items_for_model(merge_user_turns=self.cfg.merge_user_turns,
                                                 max_items=self.cfg.history_max_items)
            if not getattr(self, "brain_office", True):
                from alicization.harness.builtin.office import withhold_office_results
                items = withhold_office_results(items)
            if getattr(self, "brain_tools", True):
                h = self.harness
                reason = (h.reason_cfg is not None and h.reason_on() and getattr(self, "brain_ab", None) is None)
                t_list = h.tool_schemas(reason=reason)
                if not getattr(self, "brain_office", True):
                    t_list = [t for t in t_list if t["function"]["name"] not in self._office_names()]
                tools = t_list or None
            n_hist = len(items)
        else:
            raw_h, _ = self.session.history_for_model(merge_user_turns=self.cfg.merge_user_turns,
                                                      max_items=self.cfg.history_max_items)
            history = [h for h in raw_h if h["role"] in ("user", "assistant")]
            n_hist = len(history)
        if n_hist == 0:
            self._prime_skip("no_history")
            return
        sig = (clock, getattr(self, "persona_id", None), lang, hash(persona), len(self.session.history), n_hist,
               hash(repr(items if items is not None else history)),
               tuple(t.get("function", {}).get("name") for t in tools) if tools else None)
        if sig == getattr(self, "_prime_last_sig", None):
            self._prime_skip("same")
            return
        self._cancel_prefix_prime()
        self._prime_last_sig = sig
        rid = uuid.uuid4().hex
        self._prime_rid = rid
        self._prime_client = und
        epoch = self.session.epoch
        stats = getattr(self, "_prime_stats", None)

        async def _run() -> None:
            sent: dict[str, Any] | None = None
            try:
                why = ("epoch" if self.closed or self.session.epoch != epoch      # a turn / interruption since
                       else "floor" if self._prime_floor_busy() else None)        # a turn's request on its way
                if why is not None:
                    self._prime_skip(why)         # not sent
                    if getattr(self, "_prime_last_sig", None) == sig:
                        self._prime_last_sig = None
                    return
                if stats is not None:
                    stats["n_primes"] += 1
                    stats["by_trigger"][trigger] = stats["by_trigger"].get(trigger, 0) + 1
                sent = {"persona": persona, "items": items, "trigger": trigger, "source": source, "rid": rid,
                        "status": "inflight"}
                self._prime_sent = sent
                res = await und.prime(history, persona=persona, items=items, tools=tools, language=lang, rid=rid)
                t = res.get("timing") or {}
                if sent["status"] == "inflight":
                    sent["status"] = ("cancelled" if res.get("cancelled") else "skipped" if res.get("skipped")
                                      else "error" if res.get("error") else "done")
                if stats is not None:
                    stats["prime_prompt_tokens"] += int(t.get("prompt_tokens") or 0)
                    stats["prime_cached_tokens"] += int(t.get("cached_tokens") or 0)
                if sent["status"] != "done" and getattr(self, "_prime_last_sig", None) == sig:
                    self._prime_last_sig = None    # not primed (worker busy / cancelled / failed): may be sent again
                if self.cfg.perf_trace and not self.closed:
                    await self._emit(
                        "prefix.prime", response_id=r.response_id if r is not None else None,
                        cancelled=bool(res.get("cancelled")), skipped=res.get("skipped"),
                        prompt_tokens=t.get("prompt_tokens"), cached_tokens=t.get("cached_tokens"),
                        ms=round(float(t["total_ms"]), 2) if t.get("total_ms") is not None else None,
                        trigger=trigger, source=source,
)
            except asyncio.CancelledError:
                if sent is not None and sent["status"] == "inflight":
                    sent["status"] = "cancelled"
                raise
            except Exception:  # noqa: BLE001 - priming is best-effort; never disrupt session
                if sent is not None and sent["status"] == "inflight":
                    sent["status"] = "error"
                if getattr(self, "_prime_last_sig", None) == sig:
                    self._prime_last_sig = None
            finally:
                if getattr(self, "_prime_rid", None) == rid:
                    self._prime_rid = None
                    self._prime_client = None
                    self._prime_task = None

        self._prime_task = asyncio.create_task(_run())

    def _prime_note_respond(self, persona: str, items: list[dict[str, Any]] | None) -> None:
        """A user turn's request is being sent: did the last prime carry the same system prompt (and items)? Perf
        telemetry only (the per-session prime digest; with perf_trace a prefix.prime_check session-log line). Only a
        prime that completed (warmed the cache) counts as a match / mismatch; one cancelled (by a turn start or an
        interruption, often mid-prefill), skipped by the worker, failed or still in flight counts under ``unwarmed``
        by that status."""
        sent, self._prime_sent = getattr(self, "_prime_sent", None), None
        st = getattr(self, "_prime_stats", None)
        if sent is None or st is None:
            return
        status = sent.get("status", "done")
        if status != "done":
            uw = st.setdefault("unwarmed", {})
            uw[status] = uw.get(status, 0) + 1
            if self.cfg.perf_trace:
                self.session.log("prefix.prime_check", match=None, items_match=None, status=status,
                                 trigger=sent["trigger"], source=sent["source"])
            return
        same = sent["persona"] == persona
        st["match" if same else "mismatch"] += 1
        same_items = None
        if items is not None and sent["items"] is not None:
            same_items = sent["items"] == items
            st["items_match" if same_items else "items_mismatch"] += 1
        if self.cfg.perf_trace:
            self.session.log("prefix.prime_check", match=same, items_match=same_items, trigger=sent["trigger"],
                             source=sent["source"])

    def _prime_note_usage(self, timing: dict[str, Any] | None) -> None:
        st = getattr(self, "_prime_stats", None)
        if st is None:
            return
        t = timing or {}
        st["respond_n"] += 1
        st["prompt_tokens"] += int(t.get("prompt_tokens") or 0)
        st["cached_tokens"] += int(t.get("cached_tokens") or 0)

    def prime_digest(self) -> dict[str, Any]:
        """Per-session prefix-prime telemetry: primes sent (by trigger), skips by reason, how often the next user
        turn's system prompt / items equalled the last completed prime's (``match_rate``; primes that did not warm
        the cache are counted apart, ``unwarmed`` by status), and the user turns' prompt / cached token sums (the
        latter need the backend's --enable-prompt-tokens-details)."""
        st = getattr(self, "_prime_stats", None) or {}
        n = st.get("match", 0) + st.get("mismatch", 0)
        p = st.get("prompt_tokens", 0)
        return {**st, "skips": dict(st.get("skips") or {}), "by_trigger": dict(st.get("by_trigger") or {}),
                "unwarmed": dict(st.get("unwarmed") or {}),
                "match_rate": round(st["match"] / n, 4) if n else None,
                "cached_share": round(st.get("cached_tokens", 0) / p, 4) if p else None}

    async def on_playback_ended(self, ev: dict[str, Any]) -> None:
        ack = dict(ev)
        ack.setdefault("final", True)
        ack.setdefault("reason", "ended")
        await self.on_playback_ack(ack)

    @staticmethod
    def _cancel_from_page(ev: Any) -> bool:
        """The page's stop button: serving/app.py passes the protocol's ResponseCancel, whose wire form always carries
        its type and the page's instance_id. Its final ack travels on the serial /ws loop the stop handler holds. (The
        OpenAI Realtime adapter calls with {"reason": ...}; its final ack comes from a task of its own.)"""
        return isinstance(ev, dict) and ev.get("type") == "response.cancel" and "instance_id" in ev

    async def on_client_cancel(self, ev: dict[str, Any]) -> None:
        self._stop_version = getattr(self, "_stop_version", 0) + 1   # (also when idle: a pending restore checks it)
        self._ep("on_stop")                   # (controller.addressee.split: the episode side record)
        if self._held is not None and (self._held.get("await_audio") is not None or self._split_stop_on()):
            self._discard_held("client_cancel")   # (addressee.split: the stop button ends any held draft)
        if self.play_state in ("body", "draining"):
            # client_cancel_nowait: do not hold the WebSocket loop (it carries the final ack and the microphone)
            if (not self.cfg.client_cancel_nowait and self.cfg.client_cancel_ack_wait_s is not None
                    and self._cancel_from_page(ev)):
                # client_cancel_ack_wait_s: the inline wait cannot see that ack (the loop it holds carries it), so it
                # ends after this long instead of final_ack_timeout_s; a late ack meets the settled reply (a no-op)
                await self._interrupt(reason="client_cancel", wait=True,
                                      ack_timeout_s=max(0.0, float(self.cfg.client_cancel_ack_wait_s)))
            else:
                await self._interrupt(reason="client_cancel", wait=not self.cfg.client_cancel_nowait)
        elif self.gen_state in ("requested", "streaming_text") or self._unsent_reply() is not None:
            # (also a reply whose text is all out and whose first frame is not: the page's stop button is live)
            await self._cancel_generation(reason="client_cancel")

    async def close(self) -> None:
        first_close = not getattr(self, "closed", False)
        self.closed = True
        self._cancel_prefix_prime()
        if (first_close and self.cfg.prefix_prime and self.cfg.perf_trace
                and getattr(self, "_prime_stats", None) is not None):
            self.session.log("prefix.prime_digest", **self.prime_digest())
        if getattr(self, "_vote_handoff", None) is not None:
            self._drop_vote_handoff()            # (incomplete_probe_reuse_vote: a vote no probe took)
        self._refresh_local_gpu_qos(tts_busy=False)
        if getattr(self, "_turn_score_task", None) is not None and not self._turn_score_task.done():
            self._turn_score_task.cancel()
        if hasattr(self.detector, "close"):
            self.detector.close()                # vad.word_layer: stop its recognizer thread
        if self.harness is not None and hasattr(self.harness, "stop_notes"):
            self.harness.stop_notes()            # session notes: nothing applies after this point
        self._resume_close()
        self._companion_close()
        pumps = list(getattr(self, "_tts_pumps", ()))
        for t in (self._gen_task, self._tts_task, self._overlap_task, *getattr(self, "_bg_tasks", ()),
                  *getattr(self, "_settle_tasks", ()), *pumps):
            if t:
                t.cancel()
        if pumps:
            # bounded: a pump whose TTS cancel never returns (a worker that does not read any more) does not hold
            # close - after 2 s it is cancelled once more, which ends its shielded wait (no timer on every cancel)
            _done, stuck = await asyncio.wait(pumps, timeout=2.0)
            for t in stuck:
                t.cancel()
            if stuck:
                await asyncio.wait(stuck, timeout=0.5)
        with contextlib.suppress(Exception):
            if self.session.current_response is not None:
                self.session.settle_unknown(self.session.current_response.response_id)
        for r in self.session.responses.values():
            r.clear_pcm_cache()
            r.resume_tail_pcm = None
        if self._transcriber is not None:
            with contextlib.suppress(Exception):
                self._transcriber.close()
        if getattr(self, "_finish_judge", None) is not None:
            await self._finish_judge.aclose()
        if getattr(self, "_addr", None) is not None:
            # (before the harness: verdicts already reached have queued their memory retractions, and no verdict
            # runs against a closed memory writer)
            await self._addr_close()
        if self.harness is not None:
            await self._harness_close()
        if getattr(self, "earfix_link", None) is not None:
            self.earfix_link.close()
        if self._repair is not None:
            await self._repair_close_session()
        if getattr(self, "_ovl2", None) is not None:
            await self._ovl2_close()
        style_exec = getattr(self, "_style_executor", None)
        if style_exec is not None:
            self._style_executor = None
            style_exec.shutdown(wait=False, cancel_futures=True)
        turn_exec = getattr(self, "_turn_executor", None)
        if turn_exec is not None:
            self._turn_executor = None
            turn_exec.shutdown(wait=False, cancel_futures=True)
