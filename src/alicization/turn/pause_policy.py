"""Reply-release policy at a user's pause (W10, internal architecture).

The controller starts generating a reply as soon as the endpoint closes the turn (speculatively) and gates the
first audio frame. The W8 gate was binary: when the end-of-utterance classifier said "unfinished", hold the audio
until ``incomplete_hold_ms`` after turn_end. This policy replaces it, when configured (``controller.pause_policy``):

* ``release_table``: the silence (ms, counted from the last voiced frame of the turn) that must pass before the
  first reply audio may go out, as a function of the classifier's probability ``p`` that the utterance is
  unfinished: rows ``[p_min, silence_ms]``; the row with the largest ``p_min <= p`` applies, below every row the
  release is immediate. A clearly finished sentence goes out as soon as it is ready; a likely unfinished one waits
  longer the surer the classifier is. ``release_table_zh`` overrides it for Chinese (the two languages' scores are
  calibrated differently).
* ``cancel_unsent``: when the user starts speaking again while the reply to their last turn has not produced any
  audio yet, cancel it silently (the old rule did this only within ``resume_window_ms`` of turn_end, or while a
  hold was active). The user's continuation then forms the next turn and the reply is regenerated with it.
* ``cancel_unsent_max_s``: only within this many seconds after turn_end (a reply still silent much later is waiting
  for something else, e.g. a slow tool).
* ``probe_fail_ms``: release silence when the probe failed or timed out (default 0 = immediate, as before).
* ``rule_incomplete_ms``: release silence when no trained model is loaded and the rule says "unfinished".
* ``acoustic``: ``{model, onnx}``: fuse the classifier's p with acoustic evidence at the end of the segment
  (turn/acoustic.py; Japanese only); on any failure the text p is used.
* ``question_ms``: the ASR wrote a question mark (Japanese): release after at most this much silence. The
  classifier flags elliptical questions (「意見をまとめるコツは？」 p=.81) as unfinished; in every Japanese set a
  transcript ending in ？ was a pause prefix in 4 of ~2,300 cases (pool), 0 elsewhere. Not for Chinese (13 % of the
  zh pool's pause prefixes end in ？).
* ``question_ms_zh``: a Chinese transcript that ends in a question mark or a sentence-final particle
  (``is_question_zh``: 吗 / 呢 / 吧 / 么 / 嘛) is released after at most this much silence by the table's floor rows
  (``p_min`` <= 0, turnfix K2); the classifier's hold rows still apply, because 10-13 % of Chinese pause prefixes end
  in ？ (Qwen3-ASR writes ？ on 41 of 42 test questions; no pause prefix in the zh sets ends in a bare particle).
* ``preface_ms``: release silence after an explanatory statement (``is_preface``: 「〜んだ。」「〜んです。」) that the
  classifier calls finished; the larger of this and the table's value applies. Japanese only.

* ``finish_check``: a second opinion on a turn the table is about to hold longer than its floor (Chinese; one
  single-token question to the local model, turn/finish_check.py): judged structurally finished, the hold rows
  (``p_min`` > 0) do not apply and the turn is released at the floor. Off unless ``enabled: true``.

Every key is inert unless set; ``{}`` keeps the W8 behaviour exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# An explanatory statement (「〜んだ」「〜んです」「〜なんだ」「〜のです」): in Japanese it very often sets up what the speaker
# is about to say (「新しいスマホを買ったんだ。設定を手伝ってくれる？」). The text classifier calls it finished (it is a
# complete sentence); ``preface_ms`` gives it a moderate release silence of its own.
_PREFACE_RE = re.compile(r"(んだ|んです|のだ|のです)(けど|よ|よね|ね)?[。．.!！]*$")


_QUESTION_ZH_RE = re.compile(r"(？|\?|[吗嗎呢吧么麼嘛][。．.!！?？…]*)$")


def is_question_zh(text: str) -> bool:
    return bool(_QUESTION_ZH_RE.search((text or "").strip()))


def is_preface(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and not t.endswith(("？", "?")) and bool(_PREFACE_RE.search(t))


@dataclass
class PausePolicy:
    release_table: list[tuple[float, float]] = field(default_factory=list)
    release_table_zh: list[tuple[float, float]] | None = None
    # English (controller.incomplete_latin_language: en): its own rows (the English half's scores); when set, English
    # transcripts get neither the question_ms exception nor the (Japanese) preface rule
    release_table_en: list[tuple[float, float]] | None = None
    cancel_unsent: bool = False
    cancel_unsent_max_s: float = 4.0
    probe_fail_ms: float = 0.0
    rule_incomplete_ms: float = 2400.0
    preface_ms: float = 0.0
    acoustic: dict[str, Any] | None = None   # {model: <json>, onnx: <smart-turn emb onnx>} (turn/acoustic.py), Japanese
    question_ms: float | None = None          # Japanese transcript ending in ？: release at most this (None = off)
    question_ms_zh: float | None = None       # Chinese question: floor rows release at most this (None = off)
    question_ms_en: float | None = None       # English question on complete EOT: audio/read cap (at least floor; None = off)
    # Dual-key release for long hold tiers (V26): {langs: [en, ja], model: voxturn, ceiling: {en: 0.95, ...}, writes: false}
    dual_key: dict[str, Any] | None = None
    # Opt-in zero-training floor: when no trained EOU classifier is loaded (p is None and rule did not flag
    # incomplete), still respect floor_ms(lang) (e.g. 800 ms) instead of releasing at 0 ms.
    floor_without_model: bool = False
    # turn/finish_check.py FinishCheckConfig when the block is present and enabled, else None (off)
    finish_check: Any = None

    @classmethod
    def from_config(cls, d: dict[str, Any] | None) -> "PausePolicy | None":
        if not d:
            return None
        known = {"release_table", "release_table_zh", "release_table_en", "cancel_unsent", "cancel_unsent_max_s", "probe_fail_ms",
                 "rule_incomplete_ms", "preface_ms", "acoustic", "question_ms", "question_ms_zh", "question_ms_en",
                 "dual_key", "finish_check", "floor_without_model"}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown controller.pause_policy keys: {sorted(unknown)}")
        def table(x):
            if x is None:
                return None
            rows = [(float(a), float(b)) for a, b in x]
            return sorted(rows)
        fc = None
        if d.get("finish_check"):
            from alicization.turn.finish_check import FinishCheckConfig
            fc = FinishCheckConfig.from_mapping(d["finish_check"])   # unknown keys raise, also when not enabled
            fc = fc if fc.enabled else None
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
                   question_ms_en=q_en, dual_key=dk,
                   floor_without_model=bool(d.get("floor_without_model", False)))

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
        if self.question_ms is not None and lang != "zh" and (text or "").rstrip().endswith(("？", "?")):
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
