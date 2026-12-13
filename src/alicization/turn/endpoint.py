"""End-of-turn detection policy: Silero VAD + smart-turn completeness.

Runs on the controller side, fed with 512-sample (32 ms) 16 kHz frames. It owns the *input*
state of the three-group state machine (internal architecture):

    silence -> onset_candidate -> speaking -> endpoint_candidate -> (turn_end | speaking)

smart-turn is CPU bound (~25-30 ms); it is invoked through ``score_fn`` which the caller may run
in a thread. The policy itself is synchronous and deterministic so it can be unit-tested with
synthetic probability sequences.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

FRAME = 512
SR = 16000
FRAME_MS = FRAME * 1000 / SR  # 32 ms


class InputState(str, Enum):
    SILENCE = "silence"
    ONSET_CANDIDATE = "onset_candidate"
    SPEAKING = "speaking"
    ENDPOINT_CANDIDATE = "endpoint_candidate"


@dataclass(slots=True)
class EndpointConfig:
    speech_threshold: float = 0.5
    end_threshold: float = 0.35          # frames below this count as silence once speaking
    onset_frames: int = 2                # frames >= threshold to become onset candidate
    confirm_frames: int = 3              # further frames to confirm speaking (~160 ms total)
    candidate_silence_ms: float = 200.0  # silence before asking smart-turn
    complete_threshold: float = 0.5
    max_incomplete_wait_ms: float = 2000.0   # force turn_end after this much silence
    recheck_interval_ms: float = 400.0       # re-ask smart-turn while incomplete
    min_turn_ms: float = 150.0               # ignore blips shorter than this (energy/VAD only)


@dataclass(slots=True)
class EndpointEvent:
    kind: str                 # speech_started | speech_stopped | turn_end | revision | score (trace only)
    at_sample: int            # absolute 16 kHz sample position
    input_revision: int
    turn_start_sample: int | None = None
    complete_prob: float | None = None
    reason: str = ""
    silence_ms: float | None = None   # turn_end: silence since the last voiced frame when the turn was closed
    speech_ms: float | None = None    # turn_end: voiced time of the turn (frames >= end_threshold)
    stop_v: int | None = None         # turn_end made from an older piece: the stop generation it was spoken in
    # trace fields (filled always, logged only with the controller's turn_trace): the last smart-turn probability of
    # the turn (score: this judgement's), the end of the last voiced frame, the completeness threshold
    last_prob: float | None = None
    last_voiced_sample: int | None = None
    threshold: float | None = None
    # vad.word_layer (turn/word_layer.py) only: where the turn's audio starts / ends when the word layer moved it
    # (absolute 16 kHz positions; None = the controller's usual pre-roll rule / the turn_end position)
    audio_start_sample: int | None = None
    audio_end_sample: int | None = None
    model: str | None = None          # the model of that judgement when score_fn returns a TurnScore, else None
    fallback_seen: bool = False       # True if TurnModelRouter fell back to smart-turn earlier in this candidate
    audio_snapshot: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass(slots=True)
class TurnScore:
    """What a score_fn may return instead of a bare probability: the judgement's model and the threshold / re-check
    interval that apply to it (controller.turn_model, turn/voxturn.py). A bare float uses EndpointConfig's."""
    p: float
    model: str
    threshold: float
    recheck_interval_ms: float


@dataclass
class EndpointDetector:
    cfg: EndpointConfig
    score_fn: Callable[[np.ndarray], float | TurnScore] | None = None   # smart-turn on current-turn audio
    state: InputState = InputState.SILENCE
    input_revision: int = 0
    turn_start: int | None = None
    _pos: int = 0
    _run_speech: int = 0
    _run_silence_ms: float = 0.0
    _last_score_at_ms: float = -1e9
    _turn_audio: list[np.ndarray] = field(default_factory=list)
    _speech_frames_in_turn: int = 0
    # turn_trace: a ``score`` event per smart-turn judgement (off = never emitted; nothing else depends on it)
    trace: bool = False
    _last_prob: float | None = None
    _last_voiced: int | None = None
    # controller.turn_vote: called on every silent frame of an endpoint candidate after smart-turn said wait, with
    # (turn_start, input_revision, last_voiced_sample, silence_ms); True = end the turn now (reason text_vote). None = off.
    vote_fn: Callable[[int | None, int, int | None, float], bool] | None = None
    # the latest judgement's TurnScore of this candidate (None: EndpointConfig's threshold / interval apply)
    _ts: TurnScore | None = None
    # Opt-in non-blocking turn scoring: push() records a pending score job instead of calling score_fn synchronously.
    async_scoring: bool = False
    _score_inflight: bool = False
    _pending_score: tuple[int | None, int, int, np.ndarray] | None = None

    def reset(self) -> None:
        self.state = InputState.SILENCE
        self.turn_start = None
        self._run_speech = 0
        self._run_silence_ms = 0.0
        self._turn_audio.clear()
        self._speech_frames_in_turn = 0
        self._last_score_at_ms = -1e9
        self._last_prob = None
        self._last_voiced = None
        self._ts = None
        self._score_inflight = False
        self._pending_score = None

    @property
    def position(self) -> int:
        return self._pos

    def turn_audio(self) -> np.ndarray:
        return np.concatenate(self._turn_audio) if self._turn_audio else np.zeros(0, np.float32)

    def push(self, frame: np.ndarray, prob: float) -> list[EndpointEvent]:
        """Feed one 512-sample frame with its Silero probability. Returns emitted events."""
        events: list[EndpointEvent] = []
        c = self.cfg
        self._pos += len(frame)
        speech = prob >= c.speech_threshold
        if self.state in (InputState.SPEAKING, InputState.ENDPOINT_CANDIDATE):
            self._turn_audio.append(frame)

        if self.state == InputState.SILENCE:
            if speech:
                self._run_speech += 1
                if self._run_speech >= c.onset_frames:
                    self._last_prob = None
                    self._last_voiced = self._pos
                    self.state = InputState.ONSET_CANDIDATE
                    self.turn_start = self._pos - self._run_speech * FRAME
                    self._turn_audio = [frame]  # keep from onset (approximate)
            else:
                self._run_speech = 0
            return events

        if self.state == InputState.ONSET_CANDIDATE:
            self._turn_audio.append(frame)
            if speech:
                self._last_voiced = self._pos
                self._run_speech += 1
                if self._run_speech >= c.onset_frames + c.confirm_frames:
                    self.state = InputState.SPEAKING
                    self._speech_frames_in_turn = self._run_speech
                    self._run_silence_ms = 0.0
                    events.append(EndpointEvent("speech_started", self.turn_start or self._pos,
                                                self.input_revision, self.turn_start))
            else:
                self.state = InputState.SILENCE
                self._run_speech = 0
                self._turn_audio.clear()
                self.turn_start = None
            return events

        if self.state == InputState.SPEAKING:
            if prob >= c.end_threshold:
                self._speech_frames_in_turn += 1
                self._last_voiced = self._pos
                self._run_silence_ms = 0.0
            else:
                self._run_silence_ms += FRAME_MS
                if self._run_silence_ms >= c.candidate_silence_ms:
                    self.state = InputState.ENDPOINT_CANDIDATE
                    self._last_score_at_ms = -1e9
                    self._ts = None
                    events.append(EndpointEvent("speech_stopped", self._pos, self.input_revision,
                                                self.turn_start))
                    events.extend(self._maybe_score())
            return events

        if self.state == InputState.ENDPOINT_CANDIDATE:
            if speech:
                # user resumed: invalidate pending endpoint
                self.input_revision += 1
                self._last_voiced = self._pos
                self._last_prob = None
                self._score_inflight = False
                self._pending_score = None
                self.state = InputState.SPEAKING
                self._run_silence_ms = 0.0
                events.append(EndpointEvent("revision", self._pos, self.input_revision, self.turn_start,
                                            reason="resumed"))
                return events
            self._run_silence_ms += FRAME_MS
            if self._run_silence_ms >= c.candidate_silence_ms + c.max_incomplete_wait_ms:
                events.append(self._turn_end("max_wait", None))
                return events
            if (self.vote_fn is not None and self._last_prob is not None and self._last_prob < self._threshold()
                    and self.vote_fn(self.turn_start, self.input_revision, self._last_voiced, self._run_silence_ms)):
                events.append(self._turn_end("text_vote", self._last_prob))
                return events
            events.extend(self._maybe_score())
            return events
        return events

    def _maybe_score(self) -> list[EndpointEvent]:
        c = self.cfg
        now_ms = self._pos * 1000 / SR
        if now_ms - self._last_score_at_ms < (c.recheck_interval_ms if self._ts is None else self._ts.recheck_interval_ms):
            return []
        if self.async_scoring and self._score_inflight:
            return []
        self._last_score_at_ms = now_ms
        speech_ms = self._speech_frames_in_turn * FRAME_MS
        if speech_ms < c.min_turn_ms:
            # too short to be a turn; keep waiting (it may be noise) but never discard on duration alone:
            # caller still receives speech_started/stopped and may route the segment to overlap handling.
            return [self._score_event(None, "too_short")] if self.trace else []
        if self.score_fn is None:
            return [self._turn_end("no_scorer", None)]
        if self.async_scoring:
            self._score_inflight = True
            self._pending_score = (self.turn_start, self.input_revision, self._pos, self.turn_audio())
            return []
        r = self.score_fn(self.turn_audio())
        return self._finish_score(r)

    def take_pending_score(self) -> tuple[int | None, int, int, np.ndarray] | None:
        """Pop the pending async turn-scoring job ``(turn_start, input_revision, at_sample, audio)`` if any."""
        p, self._pending_score = self._pending_score, None
        return p

    def apply_score_result(self, turn_start: int | None, input_revision: int,
                           result: float | TurnScore | None) -> list[EndpointEvent]:
        """Apply an off-loop score result on the event loop; stale results are discarded silently."""
        self._score_inflight = False
        if (result is None or self.state != InputState.ENDPOINT_CANDIDATE
                or self.turn_start != turn_start or self.input_revision != input_revision):
            return []
        return self._finish_score(result)

    def _finish_score(self, r: float | TurnScore) -> list[EndpointEvent]:
        self._ts = r if isinstance(r, TurnScore) else None
        p = float(r.p if self._ts is not None else r)
        self._last_prob = p
        done = p >= self._threshold()
        out = [self._score_event(p, "end" if done else "wait")] if self.trace else []
        if done:
            out.append(self._turn_end("complete", p))
        return out

    def _score_event(self, p: float | None, decision: str) -> EndpointEvent:
        return EndpointEvent("score", self._pos, self.input_revision, self.turn_start, complete_prob=p,
                             reason=decision, silence_ms=self._run_silence_ms,
                             speech_ms=self._speech_frames_in_turn * FRAME_MS, last_prob=p,
                             last_voiced_sample=self._last_voiced, threshold=self._threshold(), model=self._model())

    def _threshold(self) -> float:
        return self.cfg.complete_threshold if self._ts is None else self._ts.threshold

    def _model(self) -> str | None:
        return None if self._ts is None else self._ts.model

    def _turn_end(self, reason: str, p: float | None) -> EndpointEvent:
        ev = EndpointEvent("turn_end", self._pos, self.input_revision, self.turn_start,
                           complete_prob=p, reason=reason, silence_ms=self._run_silence_ms,
                           speech_ms=self._speech_frames_in_turn * FRAME_MS, last_prob=self._last_prob,
                           last_voiced_sample=self._last_voiced, threshold=self._threshold(), model=self._model(),
                           audio_snapshot=self.turn_audio())
        self._last_prob = None
        self._ts = None
        self._score_inflight = False
        self._pending_score = None
        self.state = InputState.SILENCE
        self._run_speech = 0
        self._run_silence_ms = 0.0
        self._speech_frames_in_turn = 0
        return ev
