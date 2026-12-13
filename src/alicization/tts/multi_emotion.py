"""Several emotions in one sentence without a timbre jump (internal architecture).

Today every clause of a reply is an independent TTS request that starts from the reference prompt alone, so
when the style director gives two clauses of one sentence different emotions, nothing ties the second clause's
voice to the first one's. This module holds the two worker-side alternatives and the controller-side helper:

* **merge** (``segments`` in a request): the clauses become one control line with in-line emotion tags,
  ``[happy]A[sad]B`` - the mid-line transition format Alice-TTS V1 was GRPO-trained on - and one generation.
* **continue** (``context`` in a request): every clause is still its own request (the first one can start as soon
  as its text exists), but a clause continues the sentence so far:

  - style ``turn``: Fish S2's multi-segment form. The earlier clauses are user / assistant turns of the
    conversation (their control line, then their generated codes), the new clause is the next user turn. The
    KV entries of the previous clause's prompt *and generated frames* are still in the fast-AR cache, so the
    prefill only runs the ~30 new text tokens (``FastAR.frames(keep_generated=True)``).
  - style ``line``: one user line holding all clauses with in-line tags, and the earlier clauses' codes forced as
    the start of the assistant's voice turn: the model continues the trained transition format from where the
    previous clause ended.

Nothing here runs unless a request carries ``segments`` / ``context``; the default path of the worker is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# whole-line emotion -> Fish tag (same table as emotts.prompt.EMOTION_TAGS, kept here so the controller side
# does not import the TTS package)
EMOTION_TAGS = {"joy": "happy", "anger": "angry", "sadness": "sad", "surprise": "surprised"}
EMOTION_TAG_NAMES = frozenset(EMOTION_TAGS.values())
NEUTRAL_TAG = "[neutral]"      # trained in GRPO transitions ("[X]A[neutral]B"); the release's build_text rejects it
SENTENCE_END = "。！？!?…‥"
MODES = ("clause", "continue", "merge", "sticky")
STYLES = ("turn", "line")
MAX_CONTEXT_FRAMES = 800       # a sentence context larger than this starts over (attention window, prefill cost)


def ends_sentence(text: str) -> bool:
    """True if a clause closes its sentence (ends with a terminator, closing brackets / quotes ignored)."""
    t = text.rstrip().rstrip("」』）)\"'")
    return bool(t) and t[-1] in SENTENCE_END


def leading_tag(line: str) -> str | None:
    """Name of the emotion tag a control line starts with, if any."""
    s = line.lstrip()
    if s.startswith("["):
        name = s[1:s.find("]")] if "]" in s else ""
        if name in EMOTION_TAG_NAMES:
            return name
    return None


def compose_line(parts: list[tuple[str, str | None]], neutral_tag: bool = True) -> str:
    """Join (line, emotion tag name or None) pieces into one control line with in-line emotion changes.

    ``line`` is a clause's text as the engine would give it to the model (readings rewritten, may start with its
    own emotion tag or hold event tags); ``emotion`` the Fish tag to put in front of it (None = untagged). A tag is
    written where the emotion changes; a return to no emotion is written ``[neutral]`` (the GRPO transition form)
    unless ``neutral_tag`` is False, in which case the untagged clause just follows."""
    out: list[str] = []
    current: str | None = None
    for i, (line, tag) in enumerate(parts):
        own = leading_tag(line)
        if own is not None:
            out.append(line)
            current = own
            continue
        if tag is not None and tag != current:
            out.append(f"[{tag}]" + line)
            current = tag
        elif tag is None and current is not None:
            out.append((NEUTRAL_TAG if neutral_tag else "") + line)
            current = None
        else:
            out.append(line)
    return "".join(out)


# ------------------------------------------------------------------ worker side (needs the fish_speech package)
@dataclass
class SentenceContext:
    """What a continue-mode context has said so far (worker memory, one per context id)."""

    style: str
    parts: list[tuple[str, str | None]] = field(default_factory=list)     # (line, tag) per finished clause
    codes: list[Any] = field(default_factory=list)                         # (codebooks, n) CPU tensor per clause
    # controller.resume: the clause's position in its reply (context field ``seq``; None when not sent)
    seqs: list[int | None] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return sum(int(c.shape[-1]) for c in self.codes)


@dataclass
class Plan:
    """How one request is turned into a prompt (worker side)."""

    prompt: Any                      # (1 + codebooks, L) token matrix
    line: str                        # control line of this request alone (for intensity / guidance checks)
    emotion: str | None              # whole-line emotion of this request (None when the line carries its tags)
    context_id: str | None = None    # commit the generated codes here afterwards
    part: tuple[str, str | None] | None = None
    keep_kv: bool = False            # the next request of this context can reuse the generated frames' K/V
    info: dict = field(default_factory=dict)
    seq: int | None = None           # context field ``seq`` (controller.resume)


def _system(reference_text, reference_codes):
    from fish_speech.content_sequence import TextPart, VQPart  # type: ignore

    if reference_codes is None:
        return [TextPart(text="convert the provided text to speech", cal_loss=False)]
    return [TextPart(text="convert the provided text to speech reference to the following:\n\nText:\n", cal_loss=False),
            TextPart(text="<|speaker:0|>" + reference_text, cal_loss=False),
            TextPart(text="\n\nSpeech:\n", cal_loss=False),
            VQPart(codes=reference_codes.cpu(), cal_loss=False)]


def encode_turns(model, turns: list[tuple[str, Any]], line: str, reference_text=None, reference_codes=None):
    """Fish S2 multi-segment prompt: system, then (user line_i, assistant codes_i) per earlier clause, then the
    new user line and an open voice turn. With no earlier turns this is token for token
    ``emotts.prompt.encode_prompt(model, line, None, ...)``."""
    import torch  # noqa: F401  (fish_speech needs it loaded)
    from fish_speech.content_sequence import TextPart, VQPart  # type: ignore
    from fish_speech.conversation import Conversation, Message  # type: ignore

    msgs = [Message(role="system", parts=_system(reference_text, reference_codes), cal_loss=False)]
    for prev_line, codes in turns:
        msgs.append(Message(role="user", parts=[TextPart(text="<|speaker:0|>" + prev_line, cal_loss=False)], cal_loss=False))
        msgs.append(Message(role="assistant", parts=[VQPart(codes=codes.cpu(), cal_loss=False)], cal_loss=False,
                            modality="voice", add_im_end=True))
    msgs.append(Message(role="user", parts=[TextPart(text="<|speaker:0|>" + line, cal_loss=False)], cal_loss=False))
    msgs.append(Message(role="assistant", parts=[], cal_loss=False, modality="voice", add_im_end=False))
    encoded, _, _ = Conversation(messages=msgs).encode_for_inference(model.tokenizer, num_codebooks=model.config.num_codebooks)
    return encoded


def encode_line_prefix(model, line: str, prefix_codes, reference_text=None, reference_codes=None):
    """One user line (all clauses, in-line tags) and the earlier clauses' codes as the start of the voice turn."""
    from fish_speech.content_sequence import TextPart, VQPart  # type: ignore
    from fish_speech.conversation import Conversation, Message  # type: ignore

    parts = [VQPart(codes=prefix_codes.cpu(), cal_loss=False)] if prefix_codes is not None else []
    msgs = [Message(role="system", parts=_system(reference_text, reference_codes), cal_loss=False),
            Message(role="user", parts=[TextPart(text="<|speaker:0|>" + line, cal_loss=False)], cal_loss=False),
            Message(role="assistant", parts=parts, cal_loss=False, modality="voice", add_im_end=False)]
    encoded, _, _ = Conversation(messages=msgs).encode_for_inference(model.tokenizer, num_codebooks=model.config.num_codebooks)
    return encoded


class ContextStore:
    """Sentence contexts of one worker (the worker serves one request at a time; a few contexts are kept)."""

    def __init__(self, keep: int = 4, keep_prev: int = 3):
        self.keep = keep
        self._ctx: dict[str, SentenceContext] = {}
        # controller.resume: the last few finished sentences of a context whose requests carry ``seq`` (a resumed reply
        # may continue a sentence that a prefetched later sentence has already replaced)
        self.keep_prev = keep_prev
        self._prev: dict[str, list[SentenceContext]] = {}

    def __len__(self) -> int:
        return len(self._ctx)

    def get(self, cid: str) -> SentenceContext | None:
        return self._ctx.get(cid)

    def drop(self, cid: str | None) -> None:
        if cid is not None:
            self._ctx.pop(cid, None)

    def start(self, cid: str, style: str) -> SentenceContext:
        old = self._ctx.pop(cid, None)
        if old is not None and old.parts and any(x is not None for x in old.seqs):
            prev = self._prev.setdefault(cid, [])
            prev.append(old)
            del prev[:-self.keep_prev]
        while len(self._ctx) >= self.keep:
            gone = next(iter(self._ctx))
            self._ctx.pop(gone)
            self._prev.pop(gone, None)
        while len(self._prev) > self.keep * 2:
            self._prev.pop(next(iter(self._prev)))
        ctx = self._ctx[cid] = SentenceContext(style=style)
        return ctx

    def commit(self, plan: Plan, codes) -> None:
        """Record a finished clause (its generated codes, CPU) in its context."""
        if plan.context_id is None or plan.part is None:
            return
        ctx = self._ctx.get(plan.context_id)
        if ctx is None:
            return
        ctx.parts.append(plan.part)
        ctx.codes.append(codes)
        ctx.seqs.append(plan.seq)

    def restore(self, cid: str, upto: int) -> bool:
        """controller.resume: make the context ``cid`` hold the clauses with ``seq`` < ``upto`` of the sentence that
        clause ``upto - 1`` belongs to (from the current context or a kept earlier sentence). False when no kept context
        ends its run of clauses at ``upto - 1`` contiguously (the context is then started afresh)."""
        cands = ([self._ctx[cid]] if cid in self._ctx else []) + list(reversed(self._prev.get(cid, [])))
        for c in cands:
            if (upto - 1) not in c.seqs:
                continue
            n = c.seqs.index(upto - 1) + 1
            seqs = c.seqs[:n]
            if any(s is None for s in seqs) or seqs != list(range(seqs[0], seqs[0] + n)):
                continue
            ctx = SentenceContext(style=c.style, parts=list(c.parts[:n]), codes=list(c.codes[:n]), seqs=seqs)
            self._ctx.pop(cid, None)
            self._ctx[cid] = ctx
            return True
        return False


def plan_request(eng, encode_prompt, store: ContextStore, text: str | None, emotion: str | None,
                 segments: list[dict] | None, context: dict | None, reference_text, reference_codes,
                 neutral_tag: bool = True) -> Plan:
    """Prompt for a request that carries ``segments`` (merge) or ``context`` (continue).

    ``eng``: the emotts engine (``build_text``); ``encode_prompt``: ``emotts.prompt.encode_prompt``. The first
    clause of a context (``reset``) uses exactly today's prompt, so its audio and latency are those of a plain
    request."""
    model = eng.model
    if segments is not None:
        if context is not None:
            raise ValueError("segments and context do not go together")
        if not segments:
            raise ValueError("segments is empty")
        parts = []
        for s in segments:
            line, emo = eng.build_text(str(s.get("text", "")), s.get("emotion"))
            parts.append((line, EMOTION_TAGS.get(emo) if emo else None))
        joined = compose_line(parts, neutral_tag)
        if len(parts) == 1:
            line, emo = eng.build_text(str(segments[0].get("text", "")), segments[0].get("emotion"))
            return Plan(encode_prompt(model, line, emo, reference_text, reference_codes), line, emo,
                        info={"mode": "merge", "line": joined})
        return Plan(encode_prompt(model, joined, None, reference_text, reference_codes), joined, None,
                    info={"mode": "merge", "line": joined})

    assert context is not None
    cid = str(context.get("id") or "")
    style = context.get("style", "turn")
    if not cid:
        raise ValueError("context.id is required")
    if style not in STYLES:
        raise ValueError(f"context.style must be one of {STYLES}, not {style!r}")
    line, emo = eng.build_text(text or "", emotion)
    part = (line, EMOTION_TAGS.get(emo) if emo else None)
    seq = context.get("seq")
    seq = int(seq) if seq is not None else None
    restored = None
    if context.get("resume_seq") is not None and not context.get("reset"):
        restored = store.restore(cid, int(context["resume_seq"]))
    ctx = store.get(cid)
    if (context.get("reset") or ctx is None or ctx.style != style or ctx.frames > MAX_CONTEXT_FRAMES or not ctx.parts
            or restored is False):
        why = "reset" if (context.get("reset") or ctx is None) else ("resume_lost" if restored is False else "restart")
        store.start(cid, style)
        return Plan(encode_prompt(model, line, emo, reference_text, reference_codes), line, emo, context_id=cid,
                    part=part, keep_kv=(style == "turn"), info={"mode": "continue", "style": style, "context": why},
                    seq=seq)
    import torch

    if style == "turn":
        turns = [(compose_line([p], neutral_tag) if p[1] else p[0], c) for p, c in zip(ctx.parts, ctx.codes)]
        own = compose_line([part], neutral_tag) if part[1] else part[0]
        prompt = encode_turns(model, turns, own, reference_text, reference_codes)
        return Plan(prompt, line, emo, context_id=cid, part=part, keep_kv=True,
                    info={"mode": "continue", "style": "turn", "context": len(ctx.parts), "context_frames": ctx.frames,
                          **({"resumed": True} if restored else {})}, seq=seq)
    joined = compose_line(ctx.parts + [part], neutral_tag)
    prefix = torch.cat(ctx.codes, dim=1)
    prompt = encode_line_prefix(model, joined, prefix, reference_text, reference_codes)
    return Plan(prompt, line, emo, context_id=cid, part=part, keep_kv=False,
                info={"mode": "continue", "style": "line", "context": len(ctx.parts), "context_frames": ctx.frames,
                      "line": joined, **({"resumed": True} if restored else {})}, seq=seq)


# ------------------------------------------------------------------ controller side
@dataclass
class SentenceTracker:
    """Controller helper: per clause, the extra ``synthesize`` arguments of a sentence mode.

    ``clause`` (default): none - today's independent requests. ``continue``: a ``context`` that resets at the first
    clause of each sentence. ``sticky``: the first clause's emotion is kept for the rest of its sentence (the
    emotion argument is rewritten, no worker support needed). ``merge`` is handled by the caller (it needs the
    queue); the tracker treats it like ``clause``."""

    mode: str = "clause"
    style: str = "turn"
    context_id: str = ""
    _new_sentence: bool = True
    _sentence_emotion: str | None = None
    _n: int = 0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"tts_sentence_mode must be one of {MODES}, not {self.mode!r}")
        if self.style not in STYLES:
            raise ValueError(f"tts_sentence_style must be one of {STYLES}, not {self.style!r}")

    def next(self, text: str, emotion: str | None) -> tuple[str | None, dict]:
        """(emotion to send, extra synthesize kwargs) for the next clause of the reply, in order."""
        first = self._new_sentence
        self._new_sentence = ends_sentence(text)
        self._n += 1
        if self.mode == "sticky":
            if first:
                self._sentence_emotion = emotion
            return self._sentence_emotion, {}
        if self.mode == "continue":
            return emotion, {"context": {"id": self.context_id, "style": self.style, "reset": first}}
        return emotion, {}


def sentence_tracker(mode: str, style: str, context_id: str) -> SentenceTracker | None:
    """The controller's per-reply helper, or None in the default ``clause`` mode (nothing changes then)."""
    if mode == "clause":
        return None
    if mode == "merge":
        raise ValueError("tts_sentence_mode 'merge' is an experiment arm only (internal architecture)")
    return SentenceTracker(mode=mode, style=style, context_id=context_id)
