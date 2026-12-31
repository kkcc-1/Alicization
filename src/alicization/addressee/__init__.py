"""Addressee gate: is the user's turn said to her? (internal architecture)

Speaker similarity (CAM++, speaker.py / profile.py), a content judge on the local LLM (judge.py), the fusion rule
(fuse.py) and the "say it again" rule (repeat.py); the controller side (per-turn state, the gate before a
reply's first audio) is core/addressee_hooks.py. Everything is behind ``controller.addressee.enabled`` (default off)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .fuse import Thresholds
from .judge import JudgeConfig
from .repeat import RepeatConfig
from .speaker import SpeakerConfig


@dataclass
class T0VetoConfig:
    """Experimental arm (PLAN revision 3, item 6): at the 700 ms overlap decision also compare the voice; clearly
    another voice -> the interrupt waits until the episode has ``recheck_voiced_s`` of voiced speech and is judged
    on the voice again; still another voice -> no interrupt. Off by default."""
    enabled: bool = False
    veto_below: float = 0.20         # cosine to the main profile below this = clearly another voice
    min_voiced_s: float = 0.5        # less voiced audio than this at the decision: no voice check
    recheck_voiced_s: float = 1.0
    max_wait_ms: float = 1500.0      # waiting for the recheck audio; then the interrupt goes ahead

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "T0VetoConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.t0_speaker_veto keys: {sorted(unknown)}")
        return cls(**m)


@dataclass
class SplitConfig:
    """A sentence cut in two by a pause (controller.addressee.split; all off = the earlier behaviour).

    hold_draft_until_audio: a held reply of hers (controller.resume) that a turn decided "respond" is not dropped at
      that decision but when a new reply of hers makes its first sound; a later piece that is not said to her can
      still resume it.
    joint_verdict: a turn that follows, within ``window_s``, a turn said to her whose reply was cancelled before any
      sound (the user / someone went on talking), and whose own verdict had no voice evidence (too short) or only the
      "louder" rule, is judged on both pieces: the words joined, the voice on both voiced parts, the louder of the two
      levels; the verdict covers both (not said to her -> neither is kept, a held reply is resumed).
    restore_cancelled: a turn said to her on its own whose reply was cancelled before any sound by a following turn
      that is then judged not said to her: that reply is asked for again (the history without the other turn).
    """
    hold_draft_until_audio: bool = False
    joint_verdict: bool = False
    restore_cancelled: bool = False
    window_s: float = 3.0            # the second piece starts at most this long after the first one ended
    # piece_set_resume: talking on over an interruption is decided on all the pieces of that interruption (every turn
    # since the hold): an older piece judged a real turn ("respond") makes this one a real turn too; an older piece
    # without a verdict yet is waited for (at most gate_cap_ms; then as before). A piece with no words (empty /
    # unclear transcript) does not by itself talk her on: speech that starts within resume.decide_wait_ms is waited for.
    piece_set_resume: bool = False
    # pending_wait_ms (V23-S; 0 = off, the earlier behaviour): a piece that is judged on its own (it has a voice of its
    # own) and whose reply went before any sound because the user went on talking can still be waiting for its verdict
    # when the next piece asks for its reply; that request was then built without the earlier piece's words (they came
    # into the history only after its verdict), and she answered the second half of the sentence alone. With this on:
    # (1) at that cancel the earlier piece's words and verdict are fetched at once - the ear's late transcription
    #     starts now (not at its next 100 ms poll), and with the early transcript already in the content judge is sent
    #     now (the first clause that judge_start first_clause waits for will not come);
    # (2) the ear's late words end the gate's wait for a transcript (it otherwise sat until no_transcript_ms although
    #     the words and the judge's answer were there);
    # (3) the next piece's request waits for the pending earlier pieces' verdicts, at most this long, before its
    #     history is read; a piece judged said to her by then has its words in that history, in order. No verdict in
    #     time: the request goes as before.
    # A turn with no pending earlier piece is not touched (no wait, the same request).
    pending_wait_ms: float = 0.0

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "SplitConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.split keys: {sorted(unknown)}")
        return cls(**m)


@dataclass
class AsrConfConfig:
    """Recognition-confidence rule (controller.addressee.asr_conf; off by default = the earlier behaviour).

    On: the cascade brain also asks its ear for the mean text-token log-probability of the turn's transcription in
    ``auto`` (asr/confidence.py; the transcription request itself is unchanged), and a turn whose value is below
    ``theta_auto`` is taken for not said to her (rule ``low_asr_conf``: the same "ignore / talk on" path as the other
    rules). A turn without a value (fixed-language request, retried transcription, no answer before the verdict,
    error) is never dropped for it. The verdict waits for the value at most until its usual deadline.
    ``theta_auto`` = ./deploy (frozen.auto.theta);
    in test it dropped 74.6% of the worded cafeteria-noise segments, 1.12% / 2.83% of real speech (quiet / noisy)."""
    enabled: bool = False
    theta_auto: float = -0.4544
    # (2026-11-22, all off = f2ed4c1) holes seen in the stage-2 noisy sample:
    # joined: a turn judged together with an earlier piece (split.joint_verdict) is dropped when every piece has an
    #   auto value and the highest of them is below theta (off: joined turns are never judged on confidence)
    joined: bool = False
    # not_first: the transcript used came from a retry / the short-utterance prior (another language): judged on the
    #   value of the first, auto attempt of the same audio (off: no value for such turns)
    not_first: bool = False
    # ignore_empty: neither the transcription nor the confidence request's own decoding has any words, she has said
    #   nothing in this session (her_prev empty) and is not speaking: not said to her (rule no_words)
    ignore_empty: bool = False

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "AsrConfConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.asr_conf keys: {sorted(unknown)}")
        c = cls(**m)
        for k in ("enabled", "joined", "not_first", "ignore_empty"):
            if not isinstance(getattr(c, k), bool):
                raise ValueError(f"addressee.asr_conf.{k}: true | false")
        if not c.enabled and (c.joined or c.not_first or c.ignore_empty):
            raise ValueError("addressee.asr_conf.joined / not_first / ignore_empty need asr_conf.enabled")
        c.theta_auto = float(c.theta_auto)
        return c

    @property
    def wants_all(self) -> bool:
        """The brain also sends the value for empty / replaced transcripts (request field asr_conf_all)."""
        return self.enabled and (self.not_first or self.ignore_empty)


@dataclass
class LoneFillerConfig:
    """controller.addressee.lone_filler (default off): a turn whose words are only a non-lexical filler
    (addressee/filler.py, R's frozen list) while she has said nothing in the session (her_prev empty) and is not
    speaking, and the user did not ask her to answer it, is not said to her (rule lone_filler). Every input language."""
    enabled: bool = False

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "LoneFillerConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.lone_filler keys: {sorted(unknown)}")
        c = cls(**m)
        if not isinstance(c.enabled, bool):
            raise ValueError("addressee.lone_filler.enabled: true | false")
        return c


@dataclass
class AddresseeConfig:
    enabled: bool = False
    wait_ms: float = 250.0           # verdict deadline after the judge was sent; then the reply goes ahead
    # the same deadline for a turn that comes while a reply of hers is held (None = wait_ms). There the judge shares
    # the LLM server with the held reply's generation and the new reply (it missed 250 ms in 5-10% of such turns),
    # while the new reply's first audio is 0.5 s and more away: a longer deadline costs nothing and a missed one
    # answers a turn that was not said to her.
    wait_ms_held: float | None = None
    no_transcript_ms: float = 1500.0  # no transcript this long after the turn end: the reply goes ahead
    gate_cap_ms: float = 2500.0      # safety cap on how long a reply's first audio ever waits for the gate
    multi_party: bool = False        # speaker rule off; content judge only
    # Allow gating non-transcribing audio brains via the controller's external ASR worker (e.g. Qwen3-ASR)
    # when paired with a turn-taking-only detector (Smart Turn / VoxTurn) that lacks native rejection.
    allow_audio_brain: bool = False
    # Pure-audio zero-ASR mode for non-transcribing audio brains: combines CPU CAM++ speaker voiceprint with
    # a 1-token multimodal 3-way judge (A=backchannel, B=not_addressed, C=interrupt) on the Audio LLM itself
    # directly over raw input_audio (zero external ASR, zero extra LLM VRAM). Cascade brains stay untouched.
    audio_mode: bool = False
    # Canonical Bayes (0.5) decision boundaries for zero-shot 3-way audio_mode (no benchmark-specific tuning):
    # reject when P(not_addressed) > 0.5 (i.e. p_addressed < audio_strict_p); treat held overlap as backchannel
    # when P(backchannel) > P(interrupt) and P(backchannel) >= audio_backchannel_p.
    audio_strict_p: float = 0.5
    audio_backchannel_p: float = 0.5
    # with controller.repair on: a turn in an explicit correction form (repair/detect.explicit, 「杉树的杉」「AじゃなくてB」)
    # is said to her (rule repair_pass), whatever the content judge says; the voice rule still applies
    repair_pass: bool = False
    keep_ignored: int = 5            # turns kept for "answer this" (page button)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    thresholds: Thresholds = field(default_factory=Thresholds)
    repeat: RepeatConfig = field(default_factory=RepeatConfig)
    t0_speaker_veto: T0VetoConfig = field(default_factory=T0VetoConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    asr_conf: AsrConfConfig = field(default_factory=AsrConfConfig)
    lone_filler: LoneFillerConfig = field(default_factory=LoneFillerConfig)
    # When the content judge is sent.
    #   transcript    as soon as the brain's early transcript is in, i.e. alongside the brain's own LLM request. On a
    #                 vLLM shared with the brain the two requests are served one after the other: the brain's first
    #                 token came 46 ms later in the 2026-11-16 regression (first audio +33.5 ms), 66 -> 135 ms in
    #                 isolation; a longer cached prefix does not change it (internal architecture, "时间").
    #   first_clause  once the reply's first clause is at the TTS (or the reply turns out to be a tool call, or
    #                 something needs the verdict now, or judge_start_max_ms after the transcript): the judge runs
    #                 while the TTS makes the first audio, on the earfix-corrected words when there are any, in one
    #                 request. The verdict is due wait_ms after the judge was sent.
    # judge_start_held: the same choice for a turn that comes while a reply of hers is held (controller.resume: she
    # was talking and got interrupted). There the verdict is what the held reply waits for to be resumed, and the
    # new turn's reply is thrown away when it is not said to her: "transcript" keeps the pause before she talks on
    # short (with first_clause it grew by 0.3 s under three concurrent sessions: the judge waited for the first clause
    # of a reply nobody will hear).
    judge_start: str = "transcript"
    judge_start_held: str = "transcript"
    judge_start_max_ms: float = 400.0

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "AddresseeConfig":
        m = dict(m or {})
        sub = {"speaker": SpeakerConfig, "judge": JudgeConfig, "thresholds": Thresholds, "repeat": RepeatConfig,
               "t0_speaker_veto": T0VetoConfig, "split": SplitConfig, "asr_conf": AsrConfConfig,
               "lone_filler": LoneFillerConfig}
        kw: dict[str, Any] = {}
        for k, v in m.items():
            if k in sub:
                kw[k] = sub[k].from_mapping(v)
            elif k in cls.__dataclass_fields__:
                kw[k] = v
            else:
                raise ValueError(f"unknown controller.addressee key: {k}")
        for k in ("judge_start", "judge_start_held"):
            if kw.get(k, "transcript") not in ("transcript", "first_clause"):
                raise ValueError(f"controller.addressee.{k}: transcript | first_clause, not {kw[k]!r}")
        return cls(**kw)
