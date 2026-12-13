"""Reply-release policy at a user's pause (``controller.pause_policy``).

The controller starts generating a reply as soon as the endpoint closes the turn (speculatively) and gates the
first audio frame according to the pause policy:

* ``release_table``: required silence (ms, from the last voiced frame of the turn) before the first reply audio
  may be emitted, as a function of the end-of-utterance classifier's unfinished probability ``p``: rows
  ``[p_min, silence_ms]``; the row with the largest ``p_min <= p`` applies, and below all rows release is
  immediate. ``release_table_zh`` and ``release_table_en`` override it per language.
* ``cancel_unsent``: silently cancel an unsent speculative reply if the user resumes speaking within
  ``cancel_unsent_max_s`` seconds of turn_end.
* ``probe_fail_ms``: release silence when the probe fails or times out (default 0).
* ``rule_incomplete_ms``: release silence when no text classifier is loaded and the heuristic flags unfinished.
* ``question_ms`` / ``question_ms_zh`` / ``question_ms_en``: per-language release caps for clear questions.
* ``preface_ms``: optional release silence after explanatory statements (Japanese).
* ``dual_key``: dual-key release cap when high-confidence acoustic EOT agrees with release.

Every key is inert unless set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("turn_pause_policy")
_PREFACE_RE = re.compile(_LEX["preface_pattern"])
_QUESTION_ZH_RE = re.compile(_LEX["question_zh_pattern"])
_Q_ENDS = ("\uff1f", "?")


def is_question_zh(text: str) -> bool:
    return bool(_QUESTION_ZH_RE.search((text or "").strip()))


def is_preface(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and not t.endswith(_Q_ENDS) and bool(_PREFACE_RE.search(t))


@dataclass
class PausePolicy:
    release_table: list[tuple[float, float]] = field(default_factory=list)
    release_table_zh: list[tuple[float, float]] | None = None
    # English (controller.incomplete_latin_language: en): per-language hold rows
    release_table_en: list[tuple[float, float]] | None = None
    cancel_unsent: bool = False
    cancel_unsent_max_s: float = 4.0
    probe_fail_ms: float = 0.0
    rule_incomplete_ms: float = 2400.0
    preface_ms: float = 0.0
    acoustic: dict[str, Any] | None = None
    question_ms: float | None = None          # question-mark release cap (None = off)
    question_ms_zh: float | None = None       # Chinese question floor cap (None = off)
    question_ms_en: float | None = None       # English question on complete EOT: audio/read cap (at least floor; None = off)
    # Dual-key release for long hold tiers: {langs: [en, ja], model: voxturn, ceiling: {en: 0.95, ...}, writes: false}
    dual_key: dict[str, Any] | None = None
    finish_check: Any = None

    @classmethod
    def from_config(cls, d: dict[str, Any] | None) -> "PausePolicy | None":
        if not d:
            return None
        known = {"release_table", "release_table_zh", "release_table_en", "cancel_unsent", "cancel_unsent_max_s", "probe_fail_ms",
                 "rule_incomplete_ms", "preface_ms", "acoustic", "question_ms", "question_ms_zh", "question_ms_en",
                 "dual_key", "finish_check"}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown controller.pause_policy keys: {sorted(unknown)}")
        def table(x):
            if x is None:
                return None
            rows = [(float(a), float(b)) for a, b in x]
            return sorted(rows)
        fc = None
        if d.get("finish_check") and bool((d["finish_check"] or {}).get("enabled")):
            raise ValueError("controller.pause_policy.finish_check is not supported in this branch")
        q_en_raw = d.get("question_ms_en")
        q_en = None
        if q_en_raw is not None:
            if isinstance(q_en_raw, bool) or not isinstance(q_en_raw, (int, float)) or float(q_en_raw) < 0.0:
                raise ValueError(f"controller.pause_policy.question_ms_en: null or number >= 0, got {q_en_raw!r}")
            q_en = float(q_en_raw)
        dk_raw = d.get("dual_key")
        dk = None
        if dk_raw:
            if not isinstance(dk_raw, dict):
                raise ValueError("controller.pause_policy.dual_key must be a mapping or null")
            dk_unknown = set(dk_raw) - {"langs", "model", "ceiling", "writes"}
            if dk_unknown:
                raise ValueError(f"unknown controller.pause_policy.dual_key keys: {sorted(dk_unknown)}")
            langs = dk_raw.get("langs") or []
            if isinstance(langs, str) or not all(isinstance(x, str) for x in langs):
                raise ValueError("controller.pause_policy.dual_key.langs must be a list of language codes")
            model = str(dk_raw.get("model") or "voxturn")
            ceil_raw = dk_raw.get("ceiling") or {}
            if not isinstance(ceil_raw, dict):
                raise ValueError("controller.pause_policy.dual_key.ceiling must be a mapping {lang: float}")
            ceiling: dict[str, float] = {}
            for k, v in ceil_raw.items():
                if v is None:
                    continue
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 <= float(v) <= 1.0):
                    raise ValueError(f"controller.pause_policy.dual_key.ceiling.{k}: number in [0, 1], got {v!r}")
                ceiling[str(k)] = float(v)
            writes = dk_raw.get("writes", False)
            if not isinstance(writes, bool):
                raise ValueError("controller.pause_policy.dual_key.writes must be bool")
            if langs and ceiling:
                dk = {"langs": list(langs), "model": model, "ceiling": ceiling, "writes": writes}
        return cls(finish_check=fc,
                   release_table=table(d.get("release_table")) or [], release_table_zh=table(d.get("release_table_zh")),
                   release_table_en=table(d.get("release_table_en")),
                   cancel_unsent=bool(d.get("cancel_unsent", False)),
                   cancel_unsent_max_s=float(d.get("cancel_unsent_max_s", 4.0)),
                   probe_fail_ms=float(d.get("probe_fail_ms", 0.0)),
                   rule_incomplete_ms=float(d.get("rule_incomplete_ms", 2400.0)),
                   preface_ms=float(d.get("preface_ms", 0.0)), acoustic=d.get("acoustic") or None,
                   question_ms=None if d.get("question_ms") is None else float(d["question_ms"]),
                   question_ms_zh=None if d.get("question_ms_zh") is None else float(d["question_ms_zh"]),
                   question_ms_en=q_en, dual_key=dk)

    @property
    def has_table(self) -> bool:
        return bool(self.release_table)

    def floor_ms(self, lang: str | None = None) -> float:
        """Largest release silence among the floor rows (p_min <= 0) for ``lang``, or 0.0."""
        if lang == "en" and self.release_table_en:
            rows = self.release_table_en
        elif lang == "zh" and self.release_table_zh:
            rows = self.release_table_zh
        else:
            rows = self.release_table
        vals = [ms for p_min, ms in rows if p_min <= 0.0]
        return max(vals) if vals else 0.0

    def max_release_ms(self) -> float | None:
        """The largest release silence of any row of the tables (all languages), None without a row. The
        weak-evidence hold of controller.resume.resume_evidence lasts this long by default."""
        rows = list(self.release_table) + list(self.release_table_zh or []) + list(self.release_table_en or [])
        return max(ms for _p, ms in rows) if rows else None

    def release_ms(self, p: float | None, lang: str | None = None, text: str = "", finished: bool = False) -> float:
        """Silence after the last voiced frame before the first audio may go out. ``finished`` (finish_check judged
        the utterance structurally finished): the hold rows (``p_min`` > 0) do not apply, only the floor rows - at
        least ``finish_check.release_ms`` when that is set (a question is still capped by ``question_ms_zh``)."""
        if p is None:
            return self.probe_fail_ms
        # finish_check.release_ms: a turn judged finished waits at least this long (None / 0 = the floor rows as is)
        fin_ms = (self.finish_check.release_ms if (finished and self.finish_check is not None) else None) or 0.0
        if lang == "en" and self.release_table_en:
            return max([ms for p_min, ms in self.release_table_en if p >= p_min and not (finished and p_min > 0.0)]
                       + [fin_ms])
        rows = self.release_table_zh if (lang == "zh" and self.release_table_zh) else self.release_table
        out = self.preface_ms if (self.preface_ms and lang != "zh" and is_preface(text)) else 0.0
        q_zh = self.question_ms_zh is not None and lang == "zh" and is_question_zh(text)
        for p_min, ms in rows:
            if finished and p_min > 0.0:
                continue
            if p >= p_min:
                if q_zh and p_min <= 0.0:
                    ms = min(ms, self.question_ms_zh)     # the floor does not hold a Chinese question
                out = max(out, ms)
        if fin_ms and not q_zh:
            out = max(out, fin_ms)                        # (a Chinese question judged finished: question_ms_zh, as above)
        if self.question_ms is not None and lang != "zh" and (text or "").rstrip().endswith(_Q_ENDS):
            out = min(out, self.question_ms)
        return out

    def release_decision(self, p: float | None, lang: str | None = None, text: str = "", finished: bool = False,
                         *, ev_reason: str | None = None, ev_model: str | None = None,
                         ev_prob: float | None = None, ev_fallback: bool = False) -> tuple[float, float, str | None]:
        """Return ``(audio_ms, write_ms, cap_reason)`` for a turn whose probe returned ``p``.

        * ``question_ms_en`` caps English questions (on acoustic ``complete``) at ``max(floor_ms, question_ms_en)``
          for first audio and read-only tools; write tools keep ``base_ms``.
        * ``dual_key`` releases turns held past the floor when acoustic EOT ended by ``complete`` with ``ev_model``
          matching ``dual_key["model"]``, no prior fallback on this candidate (``not ev_fallback``), and
          ``ev_prob >= ceiling[lang]``; writes stay on ``base_ms`` unless ``dual_key["writes"]`` is True.
        """
        base_ms = self.release_ms(p, lang, text, finished=finished)
        audio_ms = base_ms
        write_ms = base_ms
        cap_reason: str | None = None
        if p is not None and not finished and ev_reason == "complete":
            if (self.question_ms_en is not None and lang == "en"
                    and (text or "").rstrip().endswith("?")):
                cap = max(self.floor_ms("en"), self.question_ms_en)
                if cap < audio_ms:
                    audio_ms = cap
                    cap_reason = "question_cap"
            if (self.dual_key is not None and not ev_fallback and lang in self.dual_key["langs"]
                    and ev_model == self.dual_key["model"] and ev_prob is not None):
                ceil = self.dual_key["ceiling"].get(lang)
                if ceil is not None and float(ev_prob) >= ceil:
                    dk_ms = self.release_ms(p, lang, text, finished=True)
                    if dk_ms < audio_ms:
                        audio_ms = dk_ms
                        cap_reason = "dual_key"
                    if self.dual_key.get("writes", False) and dk_ms < write_ms:
                        write_ms = dk_ms
        return audio_ms, write_ms, cap_reason
