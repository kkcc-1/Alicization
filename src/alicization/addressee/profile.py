"""Per-session speaker profiles for the addressee gate (params v2, ``speaker``).

No enrolment: the first answered user turn with at least ``min_voiced_s`` of voiced speech gives the main profile
(the embedding of the whole turn); later answered turns judged to be the main speaker update it by EMA,
v = normalize((1 - ema) v + ema e). Other voices that were answered anyway (the content judge was sure they talked
to her) are registered as further speakers; a turn in a registered voice is judged like the main speaker's.

``match`` returns a ``SpeakerMatch``: ``label`` main | known | other | unknown (no profile yet, too little voiced
audio, no embedding), and with per-session calibration (``calib``, speaker.SpeakerConfig.calibrate) also uncertain.

Per-session calibration: the global threshold (.32) was set on voices that stay the same from turn to turn (real
recordings: the main speaker's similarity to the profile has a median of .65-.73 and never fell below .44). A
session whose main speaker varies more (the multi-turn dialogue benchmark: median .41, a fifth of the turns below
.32) loses turns to it. So the session keeps the similarities of its own answered main-speaker turns (the evidence)
and uses ``min(threshold, low quantile of the evidence - margin)``; before there is evidence (the first turns) a
slightly lower threshold; and a voice just below the session threshold (down to ``band_lo``) is "uncertain": the
content judge decides it, with a bar well above the main speaker's and below another voice's."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else np.asarray(v, np.float32)


@dataclass
class SpeakerMatch:
    label: str                       # main | known | uncertain | other | unknown
    sim: float | None = None         # cosine to the main profile
    sim_known: float | None = None   # best cosine to a registered other speaker
    reason: str = ""                 # why unknown: no_profile | short | no_embedding
    known_index: int | None = None   # which registered speaker (1 = second speaker)


@dataclass
class SpeakerProfile:
    threshold: float = 0.32          # cosine to the profile below this = another person
    ema: float = 0.2
    max_speakers: int = 3
    main: np.ndarray | None = None
    main_turns: int = 0
    others: list[np.ndarray] = field(default_factory=list)
    calib: Any = None                # speaker.SpeakerConfig with calibrate on; None = the fixed threshold
    evidence: list[float] = field(default_factory=list)   # similarities of this session's answered main-speaker turns

    @property
    def ready(self) -> bool:
        return self.main is not None

    def session_threshold(self) -> tuple[float, float | None, str]:
        """(threshold in force, low end of the uncertain band or None, mode fixed | cold | calibrated)."""
        c = self.calib
        if c is None:
            return self.threshold, None, "fixed"
        if len(self.evidence) < c.calib_min_turns:
            thr, mode = min(self.threshold, c.cold_threshold), "cold"
        else:
            ev = sorted(self.evidence)
            low = ev[int(c.calib_quantile * (len(ev) - 1))]
            thr, mode = min(self.threshold, max(low - c.calib_margin, c.band_lo)), "calibrated"
        return thr, (c.band_lo if c.band_lo < thr else None), mode

    def note_answered(self, m: "SpeakerMatch") -> None:
        """An answered turn: its similarity is evidence when the turn was taken for the main speaker (label main, or
        uncertain and let in by the content judge). A registered further speaker's turns are not."""
        if self.calib is None or m.sim is None or m.label not in ("main", "uncertain"):
            return
        self.evidence.append(float(m.sim))
        del self.evidence[: -int(self.calib.calib_window)]

    def match(self, e: np.ndarray | None, *, voiced_s: float, min_voiced_s: float) -> SpeakerMatch:
        if self.main is None:
            return SpeakerMatch("unknown", reason="no_profile")
        if voiced_s < min_voiced_s:
            return SpeakerMatch("unknown", reason="short")
        if e is None:
            return SpeakerMatch("unknown", reason="no_embedding")
        sim = float(e @ self.main)
        thr, band_lo, _mode = self.session_threshold()
        # at or above the global threshold: the main speaker. Between the session threshold and the global one a
        # registered further speaker is checked first (a session threshold lowered by calibration must not turn the
        # second speaker into the main one, whose similarity would then become evidence and lower it further)
        if sim >= min(thr, self.threshold) and (sim >= self.threshold or not self.others):
            return SpeakerMatch("main", sim)
        best, idx = None, None
        for i, o in enumerate(self.others):
            s = float(e @ o)
            if best is None or s > best:
                best, idx = s, i + 1
        if best is not None and best >= self.threshold:
            return SpeakerMatch("known", sim, best, known_index=idx)
        if sim >= thr:
            return SpeakerMatch("main", sim, best)
        if band_lo is not None and sim >= band_lo:
            return SpeakerMatch("uncertain", sim, best)
        return SpeakerMatch("other", sim, best)

    def update_main(self, e: np.ndarray) -> None:
        """First call: the profile; later: EMA (only answered turns judged to be the main speaker)."""
        e = _unit(np.asarray(e, np.float32))
        self.main = e if self.main is None else _unit((1 - self.ema) * self.main + self.ema * e)
        self.main_turns += 1

    def add_other(self, e: np.ndarray) -> int:
        """Register ``e`` as (or update) another speaker; returns its index (1 = the second speaker)."""
        e = _unit(np.asarray(e, np.float32))
        for i, o in enumerate(self.others):
            if float(e @ o) >= self.threshold:
                self.others[i] = _unit((1 - self.ema) * o + self.ema * e)
                return i + 1
        self.others.append(e)
        del self.others[: -self.max_speakers]
        return len(self.others)

    def summary(self) -> dict:
        return {"main_turns": self.main_turns, "others": len(self.others)}
