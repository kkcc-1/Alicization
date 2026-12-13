"""Audio brains (``arch: audio``: the turn's audio goes straight into the model, e.g. MOSS-Audio) brought close to the
cascade without changing the cascade (internal architecture, ./deploy).

Everything here is per brain item (``brains.items[]`` of the desk config, serving/brains.py) and off unless the
item asks for it; the controller calls in only when the current brain has settings (``ctl.brain_ab``):

* ``copilot`` - a text co-pilot (a cascade brain worker, e.g. qwen38) makes the harness tool decision of every user
  turn from the ear's transcript, with the cascade's own system prompt, tool schemas and rules plus one instruction
  ("decide only"). No tool -> the audio brain answers from the audio as before. Tool calls -> they run through the
  harness tool round (sync results / async receipts) and the audio brain speaks from the results in a text-only
  continuation (no tools offered to it). Modes: ``speculative`` (the audio brain starts at once; its clauses are held
  until the decision and it is cancelled before any audio when a tool is needed) or ``wait`` (the decision first).
* ``persona_profile: compact`` - the character card's compact variant (no examples, no self-introduction line; the
  card's ``compact`` section) and its reminder; on a turn the transcript shows is asking who she is, the
  identity reminder brings the self-introduction line back (turn/identity.py).
* ``identity_guard`` (default on with the compact profile) - deterministic safety net: a first sentence that is the
  card's self-introduction line on a turn that is not an identity question is dropped before it is spoken; a reply
  that was nothing else is generated once more.
* ``echo_guard`` - a first sentence that mostly restates the user's transcript is regenerated once with a note.

The guards hold the reply's clauses until they can decide (the decision; the first sentence only while it looks like
the self-introduction or an echo), so nothing that is later withdrawn is ever shown or spoken.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from alicization.turn import echo as echo_text
from alicization.turn.boundaries import boundary_topics
from alicization.turn.identity import is_identity_question
from alicization.understand.client import Clause, RespondResult

if TYPE_CHECKING:
    from alicization.core.session import ResponseRecord
    from alicization.harness.runtime import Continuation

log = logging.getLogger("controller.audio_brain")

COPILOT_KEYS = frozenset({"brain", "socket", "mode", "transcript_wait_ms", "timeout_ms", "max_new_tokens",
                          "instruction", "sampling"})
ECHO_KEYS = frozenset({"enabled", "share", "max_new_chars"})
MODES = ("speculative", "wait")
PROFILES = ("full", "compact")

# Appended to the co-pilot's reminder: the decision only (the audio brain says the reply). Measured against the
# cascade's own first round in ./deploy (M2).
COPILOT_NOTE = ("（このターンは、道具を使うかどうかだけを決める。道具が要るなら、前置きを書かずにすぐ道具を呼ぶ。"
                "要らなければ「なし」とだけ書く。返事の文は書かない。）")
# transcript_hint: the ear's transcript next to the audio in the audio brain's user turn (MOSS-Audio-8B misheard
# Japanese the ear got right: 祖母 -> 「すぼ」, persona bench 2026-11-13)
HINT = {"ja": "（耳の書き起こし（参考）：「{t}」）", "zh": "（语音转写（参考）：「{t}」）", "en": "(Transcript of the audio, for reference: \"{t}\")"}
# The next round of a co-pilot tool turn (the cascade's tool loop: another tool after seeing a result, e.g. the date
# and then a search)
COPILOT_MORE_NOTE = ("（道具の結果を見て、ほかにも道具が要るかだけを決める。要るなら、前置きを書かずにすぐ呼ぶ。"
                     "要らなければ「なし」とだけ書く。返事の文は書かない。）")
# Regeneration notes (reminder of the second request of a reply, per reply language)
ECHO_NOTES = {
    "ja": "（ユーザーの言葉をそのままくり返さないで、言われたことに答える。）",
    "zh": "（不要重复用户的话，直接回答用户说的内容。）",
    "en": "(Do not repeat the user's words; answer what they said.)",
}
# The audio brain's request after a co-pilot tool round: what the results are (MOSS-Audio-8B, 2026-11-13: after a
# search receipt it said 「…調べておきました。今日は特に大きな発表はありませんでした」, a result it never had).
RECEIPT_NOTES = {
    "ja": "（いま調べもの・作業を頼んだところで、結果はまだ届いていない。「お調べしますね、わかったらお知らせします」のように一言だけ言う。結果や中身は言わない。）",
    "zh": "（刚刚开始查询或委托，结果还没有回来。只说一句“我去查一下，查到了告诉你”之类的话，不要说结果或内容。）",
    "en": "(The lookup or task has only just started; there is no result yet. Say one short line such as \"I'll look it up "
          "and let you know\". Do not state any result.)",
}
RESULT_NOTES = {
    "ja": "（道具の結果が届いた。結果に書いてあることだけを使って、質問に短く答える。結果にないことは言わない。）",
    "zh": "（工具结果已经回来了。只用结果里写的内容简短回答，结果里没有的不要说。）",
    "en": "(The tool results are in. Answer briefly using only what the results say.)",
}
NOTICE_NOTES = {
    "ja": "（前の返事をくり返さない。届いた結果の中身を、元の質問への答えとして一、二文で言う。「調べます」とは言わない。）",
    "zh": "（不要重复上一句话。把收到的结果内容当作对原来问题的回答，用一两句话说出来。不要说“我去查”。）",
    "en": "(Do not repeat your previous line. Give the content of the result as the answer to the original question, "
          "in one or two sentences. Do not say you will look it up.)",
}
MARKUP_NOTES = {
    "ja": "（記号や [NOTIFICATION]、JSON は書かない。ふつうの話し言葉で、言われたことに答える。）",
    "zh": "（不要写符号、[NOTIFICATION] 或 JSON，用平常的口语回答。）",
    "en": "(No symbols, [NOTIFICATION] or JSON; answer in plain spoken words.)",
}
NO_INTRO_NOTES = {
    "ja": "（今は名乗らない。決まり文句の自己紹介を言わずに、言われたことに答える。）",
    "zh": "（现在不要自我介绍，不说招牌台词，直接回答用户说的内容。）",
    "en": "(Do not introduce yourself now; answer what the user said.)",
}
SENTENCE_END = frozenset("。．.！!？?…♪")
# The audio brain's own first sentence may stand as the preamble of a tool turn (as the cascade's 「ちょっと調べて
# みますね。」 does) when it only says it will look / check: MOSS-Audio-8B said 「わかりました、ちょっと調べてみますね。」
# to most lookup requests (2026-11-13, V14 repro). Not when it states a fact, a number or that it does not know.
# a promise to look something up / report back (future, not 「調べました」「お調べした件ですが」)
_RECEIPT_LIKE = re.compile(r"調べ(てみ|ます|ておき|させ|に行)|しらべ(てみ|ます)|お調べ(します|いたします|しましょう)|確認(してみ|します|いたします)|"
                           r"探して(みま|きま)|検索します|お待ち(ください|くださ|を)|少々お待ち|待っていて|見てみます|聞いてみます|"
                           r"わかったら|分かったら|お知らせします|お伝えします|查一下|查查|我去查|帮你查|找一下|搜一下|看一下|"
                           r"稍等|等一下|确认一下|look (?:it )?up|let me check|i'll check|let you know", re.I)
_NOT_RECEIPT = re.compile(r"[0-9０-９]|ません|ない|ではなく|知ら|存じ|聞いたこと|没有|不知道|不清楚|没听说|晴|雨|曇|度|円|ドル|"
                          r"don't|not|never", re.I)
RECEIPT_MAX_CHARS = 40
_MARKUP = re.compile(r"\s*(\[NOTIFICATION\]|\{\s*\"|<tool_call>|<function=|```|##\s)")


def receipt_like(sentence: str) -> bool:
    """A short first sentence that only says the speaker will look something up / check (no fact, no refusal)."""
    t = sentence.strip()
    return bool(t) and len(t) <= RECEIPT_MAX_CHARS and bool(_RECEIPT_LIKE.search(t)) and not _NOT_RECEIPT.search(t)
_NONE_ANSWER = re.compile(r"^\s*[「『\"']?(なし|無し|ない|不要|无|無|none|no)[」』\"']?\s*[。.！!]?\s*$", re.I)


@dataclass(frozen=True)
class AudioBrainSettings:
    """Per-brain settings (parsed from a ``brains.items[]`` entry; see ``parse_settings``)."""
    copilot: dict[str, Any] | None = None
    persona_profile: str = "full"
    identity_guard: bool = False
    echo_guard: dict[str, Any] | None = None
    # the ear's transcript of the turn goes to the audio brain as a text hint next to the audio; its first request
    # waits up to this many ms for it (0 = off)
    transcript_hint_ms: float = 0.0

    @property
    def active(self) -> bool:
        return bool(self.copilot or self.persona_profile != "full" or self.identity_guard or self.echo_guard
                    or self.transcript_hint_ms)

    @property
    def mode(self) -> str:
        return (self.copilot or {}).get("mode", "speculative")


def parse_settings(raw: dict[str, Any], bid: str = "?") -> AudioBrainSettings | None:
    """The audio-brain keys of one ``brains.items[]`` entry -> settings, None when it sets none. Raises ValueError on
    a bad value (unknown key, mode, profile)."""
    cop = raw.get("copilot")
    prof = raw.get("persona_profile", "full")
    idg = raw.get("identity_guard")
    eg = raw.get("echo_guard")
    th = raw.get("transcript_hint")
    if cop is None and prof == "full" and not idg and not eg and not th:
        return None
    if raw.get("arch") != "audio":
        raise ValueError(f"brain {bid}: copilot / persona_profile / identity_guard / echo_guard / transcript_hint are "
                         "for arch: audio only")
    hint_ms = 0.0
    if th:
        hint_ms = 400.0 if th is True else float(th)
        if hint_ms <= 0:
            raise ValueError(f"brain {bid}: transcript_hint must be true or a positive wait in ms")
    copilot = None
    if cop:
        if not isinstance(cop, dict):
            raise ValueError(f"brain {bid}: copilot must be a mapping")
        bad = sorted(set(cop) - COPILOT_KEYS)
        if bad:
            raise ValueError(f"brain {bid}: unknown copilot keys {bad}")
        if not (cop.get("brain") or cop.get("socket")):
            raise ValueError(f"brain {bid}: copilot needs brain (a cascade brain id) or socket")
        mode = cop.get("mode", "speculative")
        if mode not in MODES:
            raise ValueError(f"brain {bid}: copilot.mode must be one of {MODES}")
        copilot = {"mode": mode, "transcript_wait_ms": float(cop.get("transcript_wait_ms", 2000)),
                   "timeout_ms": float(cop.get("timeout_ms", 3500)), "max_new_tokens": int(cop.get("max_new_tokens", 96)),
                   "instruction": bool(cop.get("instruction", True)), "sampling": cop.get("sampling"),
                   **({"brain": str(cop["brain"])} if cop.get("brain") else {}),
                   **({"socket": str(cop["socket"])} if cop.get("socket") else {})}
    if prof not in PROFILES:
        raise ValueError(f"brain {bid}: persona_profile must be one of {PROFILES}")
    echo = None
    if eg:
        e = {"enabled": True} if eg is True else dict(eg)
        bad = sorted(set(e) - ECHO_KEYS)
        if bad:
            raise ValueError(f"brain {bid}: unknown echo_guard keys {bad}")
        if e.get("enabled", True):
            echo = {"share": float(e.get("share", 0.6)), "max_new_chars": int(e.get("max_new_chars", 4))}
    return AudioBrainSettings(copilot=copilot, persona_profile=prof,
                              identity_guard=bool(idg if idg is not None else prof == "compact"), echo_guard=echo,
                              transcript_hint_ms=hint_ms)


@dataclass
class Verdict:
    """What the controller knows about a user turn of an audio brain once the ear and the co-pilot are done."""
    transcript: str = ""
    status: str = "ok"                 # ok | unclear | no_transcript
    identity: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)
    copilot: str = "off"               # off | ok | timeout | error | skipped
    said: str = ""                     # what the co-pilot wrote besides calls (diagnostics; never spoken)
    transcript_ms: float | None = None
    copilot_ms: float | None = None
    # harness stale_results.stop_phrases (V15): "bare" (only "stop": the fixed stop_reply line, no co-pilot, nothing
    # of the audio brain's reply) or "redirect" (stop + a request: the co-pilot decides on ``stop_rest`` only)
    stop: str | None = None
    stop_rest: str = ""


class AbRedo(Exception):
    """Raised by the clause gate: cancel this generation request and go on as ``kind`` says."""

    def __init__(self, kind: str, text: str = "", keep: bool = False):
        super().__init__(kind)
        self.kind = kind
        self.text = text
        self.keep = keep          # what was released stays (the audio brain's own preamble of a tool turn)


# ---------------------------------------------------------------------------------------------- text checks
def _ends_sentence(text: str) -> bool:
    t = text.rstrip()
    return bool(t) and t[-1] in SENTENCE_END


def identity_share(text: str, lines: list[str]) -> float:
    """Largest share of ``text``'s characters (normalised) in blocks of 3+ characters that also occur in one of the
    self-introduction ``lines``."""
    best = 0.0
    for ln in lines:
        share, _rest, _n = echo_text.echo_match(text, ln, min_block=3)
        best = max(best, share)
    return best


def echo_score(sentence: str, transcript: str) -> tuple[float, int, float]:
    """(share of the sentence's normalised characters in 2+ character blocks also in the transcript, number of its
    characters that are not, share of the transcript's characters the sentence repeats)."""
    share, _rest, n_rest = echo_text.echo_match(sentence, transcript, min_block=2)
    cover, _r, _n = echo_text.echo_match(transcript, sentence, min_block=2)
    return share, n_rest, cover


def is_echo(sentence: str, transcript: str, share_min: float = 0.6, max_new: int = 4, cover_min: float = 0.5) -> bool:
    """The sentence restates the user's turn: mostly made of the transcript's words (``share_min``), adds at most
    ``max_new`` characters of its own (「…ですか」), and repeats at least ``cover_min`` of the transcript (a shared
    「そうですね」 is not an echo of a longer turn). Turns under 6 characters are never echoed."""
    if len(echo_text.norm(sentence)) < 3 or len(echo_text.norm(transcript)) < 6:
        return False                     # greetings and thanks are answered in kind (「こんにちは」→「こんにちは。」)
    share, new, cover = echo_score(sentence, transcript)
    return share >= share_min and new <= max_new and cover >= cover_min


def _named_tool(said: str, tools: list[dict[str, Any]] | None) -> str | None:
    """The co-pilot's text is just the name of an offered tool (「web_search」, 「`get_weather`」)."""
    t = re.sub(r"[`'\"「」『』\s。.()（）]", "", said or "")
    for tool in tools or []:
        name = tool["function"]["name"]
        if t == name or t.startswith(name + "{") or t.startswith("<function=" + name):
            return name
    return None


def _only_receipts(items: list[dict[str, Any]]) -> bool:
    """The last tool round only started background work (every result is an accepted / queued receipt): the cascade
    then just says it will report back, so the co-pilot is not asked for another round."""
    import json
    results = []
    for it in reversed(items):
        if it.get("type") != "tool_result":
            break
        results.append(it)
    if not results:
        return False
    for it in results:
        try:
            st = json.loads(it.get("content") or "{}").get("status")
        except (TypeError, ValueError):
            return False
        if st not in ("accepted", "queued"):
            return False
    return True


class AudioBrainHooks:
    """Mixin for ``DuplexController`` (uses session, cfg, clock, harness, _emit, reminder, system_prompt ...)."""

    brain_ab: AudioBrainSettings | None = None
    _ab_copilot_connect: Callable[[], Awaitable[Any]] | None = None

    # ------------------------------------------------------------------ setup per brain
    def _ab_apply(self, settings: AudioBrainSettings | None, copilot_connect: Any = None) -> None:
        """``set_brain``: the new brain's settings; the harness prompt follows (compact card, speaker rules)."""
        self.brain_ab = settings if (settings is not None and settings.active) else None
        if copilot_connect is not None and not callable(copilot_connect):
            client = copilot_connect

            async def _same() -> Any:
                return client
            copilot_connect = _same
        self._ab_copilot_connect = copilot_connect if self.brain_ab is not None and self.brain_ab.copilot else None
        h = getattr(self, "harness", None)
        if h is not None:
            h.persona_profile = self.brain_ab.persona_profile if self.brain_ab is not None else "full"
            h.speaker_rules = bool(self.brain_ab is not None and self.brain_ab.copilot)

    # ------------------------------------------------------------------ one response
    def _ab_begin(self, resp: ResponseRecord, epoch: int) -> None:
        """A real user turn on an audio brain with settings: start the decision (transcript, identity, co-pilot)."""
        s = self.brain_ab
        assert s is not None
        copilot = bool(s.copilot and self._ab_copilot_connect is not None and self.harness is not None)
        resp.ab = {"settings": s, "mode": s.mode if copilot else "speculative", "copilot": copilot, "t0": self.clock(),
                   "verdict": None, "released": False, "held": [], "redo": [], "notes": [], "stripped": [],
                   "identity_in_prompt": False, "und": None, "rid": None, "lang": self.cfg.reply_language or "ja"}
        # V15 stop / redirect, as the cascade brain applies them (brain/openai_worker.py): the audio brain's worker
        # never sees the turn's words, so the controller does it here from the ear's transcript
        h = self.harness
        sc = h.stale_cfg if h is not None else {}
        if sc.get("stop_phrases") and (sc.get("stop_reply") or sc.get("stop_redirect") == "rest"):
            from alicization.turn.stop_intent import stop_reply
            lang = resp.ab["lang"]
            resp.ab["stop_line"] = (stop_reply(lang, self._persona_line("stop_reply", lang))
                                    if sc.get("stop_reply") else None)
            resp.ab["stop_redirect"] = sc.get("stop_redirect") == "rest"
        resp.ab["task"] = asyncio.create_task(self._ab_decide(resp, epoch))

    def _ab_begin_notice(self, resp: ResponseRecord) -> None:
        """An announcement on an audio brain with settings: its first sentence is held until it is known not to
        repeat the previous reply or a 「調べてみますね」 (MOSS-Audio-8B, 2026-11-13: 4 of 9 search results announced as
        the receipt again)."""
        prev = next((h.text for h in reversed(self.session.history) if h.role == "assistant" and h.text), "")
        resp.ab = {"settings": self.brain_ab, "notice": True, "prev": prev, "verdict": Verdict(copilot="off"),
                   "released": False, "held": [], "redo": [], "notes": [], "stripped": [], "identity_in_prompt": True,
                   "und": None, "rid": None, "lang": self.cfg.reply_language or "ja", "t0": self.clock()}

    def _ab_lines(self, lang: str) -> list[str]:
        p = getattr(self, "persona_provider", None)
        fn = getattr(p, "identity_lines", None)
        return [x for x in (fn(lang) if callable(fn) else []) if x]

    def _ab_names(self) -> list[str]:
        p = getattr(self, "persona_provider", None)
        name = getattr(p, "character_name", None)
        return [name] if isinstance(name, str) and name else []

    async def _ab_transcript(self, turn_id: str, wait_s: float) -> tuple[str, str]:
        """(text, ok | unclear | no_transcript): the ear's transcript of this turn, waited for at most ``wait_s``."""
        deadline = self.clock() + wait_s
        while True:
            for h in self.session.history:
                if h.role == "user" and h.turn_id == turn_id:
                    if h.status == "done" and h.text:
                        return h.text, "ok"
                    if h.status == "unclear":
                        return "", "unclear"
            if self.clock() >= deadline:
                return "", "no_transcript"
            await asyncio.sleep(0.02)

    async def _ab_decide(self, resp: ResponseRecord, epoch: int) -> Verdict:
        ab = resp.ab
        s: AudioBrainSettings = ab["settings"]
        cop = s.copilot or {}
        v = Verdict()
        t0 = ab["t0"]
        wait_s = float(cop.get("transcript_wait_ms", 2000)) / 1000.0
        v.transcript, v.status = await self._ab_transcript(resp.turn_id, wait_s)
        v.transcript_ms = round((self.clock() - t0) * 1000, 1)
        lang = ab["lang"]
        if v.transcript:
            v.identity = is_identity_question(v.transcript, self._ab_names())
            if "stop_line" in ab:
                from alicization.turn.stop_intent import detect_stop
                it = detect_stop(v.transcript)
                if it is not None and it.kind == "bare" and ab["stop_line"]:
                    v.stop = "bare"
                elif it is not None and it.kind == "redirect" and ab["stop_redirect"]:
                    v.stop, v.stop_rest = "redirect", it.rest
        if ab["copilot"] and v.status == "ok" and self.session.epoch == epoch and v.stop != "bare":
            t1 = self.clock()
            budget = max(0.2, float(cop.get("timeout_ms", 3500)) / 1000.0 - (t1 - t0))
            ask = v.stop_rest if v.stop == "redirect" else v.transcript
            if (self.harness is not None and self.harness.retrieval_cfg.get("turn_bound")
                    and hasattr(self.harness, "retrieve_for_turn")):
                with contextlib.suppress(Exception):
                    await self.harness.retrieve_for_turn(ask, turn_id=resp.turn_id)
            try:
                v.calls, v.said = await asyncio.wait_for(
                    self._ab_copilot_calls(resp, ask, lang, redirect=v.stop == "redirect"), budget)
                v.copilot = "ok"
            except asyncio.TimeoutError:
                v.copilot = "timeout"
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - the audio brain answers as before
                log.warning("co-pilot failed: %s", e)
                v.copilot = "error"
            v.copilot_ms = round((self.clock() - t1) * 1000, 1)
        elif ab["copilot"]:
            v.copilot = "skipped"
        ab["verdict"] = v
        if self.session.epoch == epoch:
            await self._emit("audio_brain.decision", response_id=resp.response_id, turn_id=resp.turn_id,
                             mode=ab["mode"], transcript_status=v.status, transcript_ms=v.transcript_ms,
                             identity=v.identity, copilot=v.copilot, copilot_ms=v.copilot_ms,
                             calls=[{"id": c.get("id"), "name": c.get("name")} for c in v.calls],
                             said=v.said[:80] if v.said else None, **({"stop": v.stop} if v.stop else {}))
        # the speculative request is now wrong (a tool is needed, or the identity line belongs in the prompt): stop it
        # at once if nothing of it was let through, so the one-at-a-time model server is free for the next request.
        # A tool turn whose reply has begun is left to the clause gate: its first sentence may be the preamble.
        kind = self._ab_needs_redo(resp, v)
        if (kind is not None and not ab["released"] and ab["und"] is not None and ab["rid"] is not None
                and not (kind == "copilot" and ab["held"])):
            with contextlib.suppress(Exception):
                await ab["und"].cancel(ab["rid"])
        return v

    def _ab_needs_redo(self, resp: ResponseRecord, v: Verdict) -> str | None:
        ab = resp.ab
        if v.stop == "bare":
            return "stop"
        if v.calls and "copilot" not in ab["redo"]:
            return "copilot"
        s: AudioBrainSettings = ab["settings"]
        if (v.identity and s.persona_profile == "compact" and not ab["identity_in_prompt"]
                and "identity" not in ab["redo"] and self._ab_lines(ab["lang"])):
            return "identity"
        return None

    async def _ab_verdict(self, resp: ResponseRecord) -> Verdict:
        """The decision, waited for until the co-pilot's ``timeout_ms`` (counted from the response start)."""
        ab = resp.ab
        if ab["verdict"] is not None:
            return ab["verdict"]
        cop = ab["settings"].copilot or {}
        # the decision task ends by itself within max(transcript wait, co-pilot timeout) of the response start
        wait_s = float(cop.get("transcript_wait_ms", 2000)) / 1000.0
        limit = (max(wait_s, float(cop.get("timeout_ms", 3500)) / 1000.0) if ab["copilot"] else wait_s) + 0.3
        remaining = max(0.05, limit - (self.clock() - ab["t0"]))
        try:
            return await asyncio.wait_for(asyncio.shield(ab["task"]), remaining)
        except asyncio.TimeoutError:
            ab["task"].cancel()
            v = Verdict(status="no_transcript", copilot="timeout" if ab["copilot"] else "off")
            ab["verdict"] = v
            await self._emit("audio_brain.decision", response_id=resp.response_id, turn_id=resp.turn_id,
                             mode=ab["mode"], transcript_status=v.status, transcript_ms=None, identity=False,
                             copilot=v.copilot, copilot_ms=None, calls=[], said=None, timeout=True)
            return v

    # ------------------------------------------------------------------ the co-pilot request
    def _ab_prompt_as_cascade(self, *, turn_id: str | None = None, user_text: str | None = None) -> tuple[str, str | None]:
        """(system prompt, reminder) exactly as a cascade brain of this session would get them: full card, the
        usual tool rules, no spoken-time line (the co-pilot's words are never spoken)."""
        h = self.harness
        saved = (h.persona_profile, h.speaker_rules, self.brain_spoken_time)
        try:
            h.persona_profile, h.speaker_rules, self.brain_spoken_time = "full", False, False
            return self.system_prompt(), self.reminder(turn_id=turn_id, user_text=user_text)
        finally:
            h.persona_profile, h.speaker_rules, self.brain_spoken_time = saved

    async def _ab_copilot_calls(self, resp: ResponseRecord, text: str | None, lang: str,
                                items: list[dict[str, Any]] | None = None,
                                tools: list[dict[str, Any]] | None = None,
                                redirect: bool = False) -> tuple[list[dict[str, Any]], str]:
        """Ask the co-pilot for this turn's tool calls: the cascade request (system prompt, typed history, tools,
        reminder) with the transcript as the user turn and ``COPILOT_NOTE`` after the reminder. With ``items`` /
        ``tools`` (a later round): the cascade's continuation request (the turn and its tool results in the items,
        the tools not used yet) and ``COPILOT_MORE_NOTE``."""
        cop = resp.ab["settings"].copilot or {}
        client = await self._ab_copilot_connect()
        later = items is not None
        if tools is None and not later:
            tools = self.harness.tool_schemas()
            if not resp.harness.get("office", True):
                tools = [t for t in tools if t["function"]["name"] not in self._office_names()]
        persona, reminder = self._ab_prompt_as_cascade(turn_id=resp.turn_id, user_text=text)
        if redirect:
            # as the cascade worker does for stop_redirect: rest (the request after the stop words, and this note)
            from alicization.turn.stop_intent import REDIRECT_NOTE
            reminder = "\n".join(x for x in (reminder, REDIRECT_NOTE) if x)
        if cop.get("instruction", True):
            reminder = "\n".join(x for x in (reminder, COPILOT_MORE_NOTE if later else COPILOT_NOTE) if x)
        history, _ = self.session.history_for_model(exclude_turn=resp.turn_id, merge_user_turns=self.cfg.merge_user_turns,
                                                    max_items=self.cfg.history_max_items)
        text_history = [h for h in history if h["role"] in ("user", "assistant")]
        if not later:
            items = resp.harness["base_items"]
        rid = "cp-" + uuid.uuid4().hex
        said = ""
        calls: list[dict[str, Any]] = []
        sampling = cop.get("sampling") or self.cfg.sampling
        done = False
        try:
            async for item in client.respond(None, text_history, persona=persona, user_text=text, language=lang,
                                             reminder=reminder, max_new_tokens=int(cop.get("max_new_tokens", 96)),
                                             sampling=sampling, first_fragment_tokens=self.cfg.first_fragment_tokens,
                                             rid=rid, tools=tools or None, items=items):
                if isinstance(item, Clause):
                    said += item.text
                    if cop.get("instruction", True) and _NONE_ANSWER.match(said) and item.final:
                        done = True
                        break
                elif isinstance(item, RespondResult):
                    calls = list(item.tool_calls or [])
                    said = item.text or said
                    done = True
                    break
        finally:
            if not done:
                with contextlib.suppress(Exception):
                    await client.cancel(rid)
        named = _named_tool(said, tools) if not calls else None
        if named is not None:
            # Qwen3.8 sometimes wrote the tool's name as plain text instead of calling it (toolprobe tp-L011
            # 「今日のトップニュースを教えて。」 -> 「web_search」): ask once more with that function forced
            calls = await self._ab_copilot_forced(client, text_history, persona, text, lang, reminder, cop,
                                                  sampling, tools, items, named)
        for i, c in enumerate(calls):
            c.setdefault("id", f"cp_{i}")
        return calls, said

    async def _ab_copilot_forced(self, client: Any, text_history: list[dict[str, str]], persona: str,
                                 text: str | None, lang: str, reminder: str | None, cop: dict[str, Any],
                                 sampling: dict[str, Any], tools: list[dict[str, Any]] | None,
                                 items: list[dict[str, Any]] | None, name: str) -> list[dict[str, Any]]:
        rid = "cp-" + uuid.uuid4().hex
        done = False
        calls: list[dict[str, Any]] = []
        try:
            async for item in client.respond(None, text_history, persona=persona, user_text=text, language=lang,
                                             reminder=reminder, max_new_tokens=int(cop.get("max_new_tokens", 96)),
                                             sampling=sampling, first_fragment_tokens=self.cfg.first_fragment_tokens,
                                             rid=rid, tools=tools, items=items,
                                             tool_choice={"type": "function", "function": {"name": name}}):
                if isinstance(item, RespondResult):
                    calls = [c for c in (item.tool_calls or []) if c.get("name") == name]
                    done = True
                    break
        finally:
            if not done:
                with contextlib.suppress(Exception):
                    await client.cancel(rid)
        return calls

    # ------------------------------------------------------------------ the generation requests of the reply
    def _ab_reminder(self, resp: ResponseRecord, reminder: str | None) -> str | None:
        """The audio brain's reminder plus this reply's notes: the identity line on an identity question (wait mode,
        or the regenerated request), a no-echo / no-introduction note after a redo."""
        ab = resp.ab
        if ab.get("notice"):
            reminder = self._ab_notice_reminder(resp, reminder)
            return "\n".join(x for x in (reminder, *ab["notes"]) if x) if ab["notes"] else reminder
        v: Verdict | None = ab["verdict"]
        extra: list[str] = []
        s: AudioBrainSettings = ab["settings"]
        # the turn's words are known before this request: the decision is in, or transcript_hint waited for them
        text = v.transcript if v is not None else ab.get("transcript")
        identity = (v.identity if v is not None else
                    bool(text) and is_identity_question(text, self._ab_names()))
        p = getattr(self, "persona_provider", None)
        guard_on = bool(getattr(getattr(self, "cfg", None), "persona_guard", False))
        if identity and (s.persona_profile == "compact" or guard_on):
            fn = getattr(p, "identity_reminder", None)
            line = fn(ab["lang"]) if callable(fn) else None
            if line:
                extra.append(line)
                ab["identity_in_prompt"] = True
        if v is not None and v.stop == "redirect":
            from alicization.turn.stop_intent import REDIRECT_NOTE
            extra.append(REDIRECT_NOTE)
        if text and (s.persona_profile == "compact" or guard_on):
            if guard_on and callable(getattr(p, "guard_boundary_reminders", None)):
                table = p.guard_boundary_reminders(ab["lang"])
            elif guard_on:
                from alicization.brain.persona import guard_boundary_reminders
                table = guard_boundary_reminders(None, ab["lang"], name=(self._ab_names() or [None])[0])
            else:
                fn = getattr(p, "boundary_reminders", None)
                table = fn(ab["lang"]) if callable(fn) else {}
            topics = [t for t in boundary_topics(text) if t in table]
            if topics:
                extra += [table[t] for t in topics]
                ab["boundaries"] = topics
        extra += ab["notes"]
        if not extra:
            return reminder
        return "\n".join(x for x in (reminder, *extra) if x)

    async def _ab_before(self, resp: ResponseRecord) -> str | None:
        """Before the audio brain's first request of a user turn. Wait mode: the decision first; a tool call
        means the request is never sent ("ab:copilot")."""
        ab = resp.ab
        if ab.get("mode") != "wait":
            return None
        v = await self._ab_verdict(resp)
        if v.calls and "copilot" not in ab["redo"]:
            ab["redo"].append("copilot")
            await self._emit("audio_brain.redo", response_id=resp.response_id, reason="copilot", before_request=True)
            return "ab:copilot"
        return None

    async def _ab_hint(self, resp: ResponseRecord) -> str | None:
        """transcript_hint: the ear's transcript of this turn (waited for at most ``transcript_hint_ms``) as a text
        part of the audio brain's user turn, or None."""
        ab = resp.ab
        s: AudioBrainSettings = ab["settings"]
        if not s.transcript_hint_ms or ab.get("notice"):
            return None
        v: Verdict | None = ab["verdict"]
        if v is not None:
            text = v.transcript
        else:
            left = s.transcript_hint_ms / 1000.0 - (self.clock() - ab["t0"])
            text, _status = await self._ab_transcript(resp.turn_id, max(0.0, left))
        ab["hint"] = bool(text)
        ab["transcript"] = text
        return HINT.get(ab["lang"], HINT["ja"]).format(t=text) if text else None

    def _ab_stop_line(self, resp: ResponseRecord) -> str | None:
        """The fixed stop line when the decision (made before this request: wait mode, or already in) is a bare stop:
        the audio brain is not asked at all."""
        ab = resp.ab
        v: Verdict | None = ab.get("verdict")
        if v is not None and v.stop == "bare" and not ab.get("notice") and not ab["released"]:
            ab["released"] = True
            return ab["stop_line"]
        return None

    def _ab_bind(self, resp: ResponseRecord, und: Any, rid: str) -> None:
        resp.ab["und"], resp.ab["rid"] = und, rid
        resp.ab["held"] = []

    async def _ab_push(self, resp: ResponseRecord, clause: Clause, final: bool = False) -> list[Clause]:
        """A clause of the audio brain's reply -> the clauses that may be spoken now (possibly none yet). Raises
        ``AbRedo`` when this request has to be dropped (tool call, identity question, echo, nothing but the
        self-introduction)."""
        ab = resp.ab
        if ab["released"]:
            return [clause] if clause is not None else []
        if clause is not None:
            ab["held"].append(clause)
        if ab.get("notice"):
            return self._ab_push_notice(resp, final)
        v = await self._ab_verdict(resp)
        kind = self._ab_needs_redo(resp, v)
        s: AudioBrainSettings = ab["settings"]
        held: list[Clause] = ab["held"]
        if kind == "stop":
            # a bare stop: the fixed line instead of anything the audio brain says (the cascade worker's stop_reply)
            held.clear()
            ab["released"] = True
            ab["after_release"] = "stop"
            await self._emit("audio_brain.stop", response_id=resp.response_id, text=ab["stop_line"])
            return [Clause(ab["stop_line"], 0, 2, 0.0, True)]
        if kind == "copilot":
            # the reply's own first sentence can be the tool turn's preamble when it only says it will look it up;
            # the rest of this request is dropped and the tool round follows (receipt: done; result: continuation)
            end = next((i for i, c in enumerate(held) if _ends_sentence(c.text)), None)
            sofar = "".join(c.text for c in held)
            if end is None and not final and len(sofar) <= RECEIPT_MAX_CHARS and not _NOT_RECEIPT.search(sofar):
                return []                            # could become 「わかりました、ちょっと調べてみますね。」: wait
            first = "".join(c.text for c in (held if end is None else held[:end + 1]))
            if (end is not None or final) and receipt_like(first):
                out = list(held if end is None else held[:end + 1])
                ab["released"] = True
                ab["after_release"] = "copilot"     # the controller stops this request once these are out
                held.clear()
                await self._emit("audio_brain.preamble", response_id=resp.response_id, text=first)
                return out
            raise AbRedo(kind)
        if kind is not None:
            raise AbRedo(kind)
        if not final and held:
            end = next((i for i, c in enumerate(held) if _ends_sentence(c.text)), None)
            if end is None and len(echo_text.norm("".join(c.text for c in held))) < 6:
                return []                            # too short to judge (「わたくしは、」): wait for more
        # identity guard: drop a first sentence that is the self-introduction on a turn that does not ask for it
        lines = self._ab_lines(ab["lang"]) if s.identity_guard and not v.identity else []
        while lines and held:
            end = next((i for i, c in enumerate(held) if _ends_sentence(c.text)), None)
            text = "".join(c.text for c in (held if end is None else held[:end + 1]))
            if end is None and not final:
                if identity_share(text, lines) >= 0.5:
                    return []                        # looks like the line: wait for the sentence end
                break
            if identity_share(text, lines) < 0.5:
                break
            cut = len(held) if end is None else end + 1
            ab["stripped"].append(text)
            del held[:cut]
            await self._emit("audio_brain.strip", response_id=resp.response_id, reason="identity_line", text=text)
        if not held:
            if final and ab["stripped"] and "persona" not in ab["redo"]:
                raise AbRedo("persona")
            if not final:
                return []
        # markup guard: a reply that starts by writing out the prompt's machinery (MOSS-Audio-4B began replies with
        # 「[NOTIFICATION] {"kind": ...」 copied from the rules, 2026-11-13) is generated once more
        if held and "markup" not in ab["redo"] and _MARKUP.match("".join(c.text for c in held)):
            raise AbRedo("markup", "".join(c.text for c in held))
        # echo guard: a first sentence that mostly restates what the user just said
        eg = s.echo_guard
        if eg and held and v.transcript and "echo" not in ab["redo"]:
            end = next((i for i, c in enumerate(held) if _ends_sentence(c.text)), None)
            text = "".join(c.text for c in (held if end is None else held[:end + 1]))
            if end is None and not final:
                if len(echo_text.norm(v.transcript)) >= 6 and echo_score(text, v.transcript)[0] >= eg["share"]:
                    return []                        # could be an echo: wait for the sentence end
            elif is_echo(text, v.transcript, eg["share"], eg["max_new_chars"]):
                raise AbRedo("echo", text)
        ab["released"] = True
        out = list(held)
        held.clear()
        return out

    def _ab_push_notice(self, resp: ResponseRecord, final: bool) -> list[Clause]:
        """Announcement: the first sentence must not be the previous reply again or only a look-it-up line."""
        ab = resp.ab
        held: list[Clause] = ab["held"]
        end = next((i for i, c in enumerate(held) if _ends_sentence(c.text)), None)
        if end is None and not final:
            return []
        first = "".join(c.text for c in (held if end is None else held[:end + 1]))
        if "markup" not in ab["redo"] and _MARKUP.match(first):
            raise AbRedo("markup", first)
        if "notice" not in ab["redo"] and first.strip():
            prev = ab.get("prev") or ""
            again = (len(echo_text.norm(prev)) >= 6 and len(echo_text.norm(first)) >= 3
                     and echo_score(first, prev)[0] >= 0.6 and echo_score(first, prev)[1] <= 4)
            if again or receipt_like(first):
                raise AbRedo("notice", first)
        ab["released"] = True
        out = list(held)
        held.clear()
        return out

    def _ab_stop_after_release(self, resp: ResponseRecord) -> None:
        """After the released clauses went out: the audio brain's own preamble stood in for the tool turn's
        (``_ab_push``), so this request ends here and the co-pilot's tool round runs."""
        kind = resp.ab.pop("after_release", None)
        if kind is not None:
            raise AbRedo(kind, keep=True)

    async def _ab_finish(self, resp: ResponseRecord) -> list[Clause]:
        """The audio brain's request ended: what is still held is decided now."""
        if resp.ab["released"]:
            return []
        return await self._ab_push(resp, None, final=True)  # type: ignore[arg-type]

    async def _ab_on_redo(self, resp: ResponseRecord, e: AbRedo) -> str:
        """Bookkeeping of a dropped request; returns the loop signal for ``_generate``."""
        ab = resp.ab
        ab["redo"].append(e.kind)
        lang = ab["lang"]
        held = "".join(c.text for c in ab["held"])
        ab["held"] = []
        if e.keep:
            await self._emit("audio_brain.redo", response_id=resp.response_id, reason=e.kind, kept=resp.text_full[:120])
            return f"ab:{e.kind}"
        if e.kind == "echo":
            ab["notes"].append(ECHO_NOTES.get(lang, ECHO_NOTES["ja"]))
        elif e.kind == "notice":
            ab["notes"].append(NOTICE_NOTES.get(lang, NOTICE_NOTES["ja"]))
        elif e.kind == "markup":
            ab["notes"].append(MARKUP_NOTES.get(lang, MARKUP_NOTES["ja"]))
        elif e.kind == "persona":
            ab["notes"].append(NO_INTRO_NOTES.get(lang, NO_INTRO_NOTES["ja"]))
        await self._emit("audio_brain.redo", response_id=resp.response_id, reason=e.kind, text=(e.text or held)[:120])
        return f"ab:{e.kind}"

    def _ab_take_calls(self, resp: ResponseRecord) -> None:
        """The co-pilot's calls become this reply's tool round (core/harness_hooks._harness_tool_round)."""
        v: Verdict = resp.ab["verdict"]
        resp.harness["calls"] = [dict(c) for c in v.calls]
        resp.harness["copilot"] = True
        self.gen_state = "streaming_text"

    async def _ab_after_round(self, resp: ResponseRecord, epoch: int, cont: Continuation) -> Continuation | None:
        """After a co-pilot tool round: the co-pilot decides whether the turn needs another tool (the cascade's tool
        loop, up to the harness's ``max_tool_rounds``: a continuation that still offers tools); more calls run as
        further rounds. Then the audio brain speaks from all the results, offered no tools. None = the reply is
        finished (the tool round said so)."""
        cop = resp.ab["settings"].copilot or {}
        while cont is not None and cont.tools and self.session.epoch == epoch and not _only_receipts(cont.items):
            t0 = self.clock()
            try:
                calls, said = await asyncio.wait_for(
                    self._ab_copilot_calls(resp, None, resp.ab["lang"], items=cont.items, tools=cont.tools),
                    float(cop.get("timeout_ms", 3500)) / 1000.0)
                status = "ok"
            except asyncio.TimeoutError:
                calls, said, status = [], "", "timeout"
            except Exception as e:  # noqa: BLE001
                log.warning("co-pilot (next round) failed: %s", e)
                calls, said, status = [], "", "error"
            await self._emit("audio_brain.decision", response_id=resp.response_id, turn_id=resp.turn_id,
                             round=cont.round + 1, copilot=status, copilot_ms=round((self.clock() - t0) * 1000, 1),
                             calls=[{"id": c.get("id"), "name": c.get("name")} for c in calls],
                             said=said[:80] if said else None)
            if not calls or self.session.epoch != epoch:
                break
            resp.harness["calls"] = calls
            cont = await self._harness_tool_round(resp, epoch)
        if cont is not None:
            cont.tools = None
            notes = RECEIPT_NOTES if _only_receipts(cont.items) else RESULT_NOTES
            resp.ab["cont_note"] = notes.get(resp.ab["lang"], notes["ja"])
        return cont

    def _ab_notice_reminder(self, resp: ResponseRecord, reminder: str | None) -> str | None:
        """An announcement on an audio brain with settings: the envelope's own handling instruction (written by the
        harness, not the payload) again as the last system line. MOSS-Audio-8B repeated its previous receipt
        (「調べておきますね。」) instead of reporting the search result (2026-11-13)."""
        import json
        item = (resp.harness or {}).get("notification_item") or {}
        env = str(item.get("envelope") or "")
        try:
            ins = json.loads(env[env.index("{"):]).get("instruction") if "{" in env else None
        except (ValueError, AttributeError):
            ins = None
        if not ins:
            return reminder
        return "\n".join(x for x in (reminder, f"（いま届いた知らせ：{ins}）") if x)

    def _ab_cont_reminder(self, resp: ResponseRecord, reminder: str | None) -> str | None:
        """The audio brain's continuation after co-pilot tool rounds: what kind of result it has (receipt / result)."""
        note = resp.ab.get("cont_note")
        return "\n".join(x for x in (reminder, note) if x) if note else reminder

    def _ab_end(self, resp: ResponseRecord) -> None:
        ab = getattr(resp, "ab", None)
        if ab is not None and ab.get("task") is not None and not ab["task"].done():
            ab["task"].cancel()
