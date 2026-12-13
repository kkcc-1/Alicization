"""Judge settings for turns with persona candidates (``persona_judge``; off by default).

The context prompt is the evaluation's "p3" (configs/earfix/params-v3.json = the evaluation's final params,
judges.context_p3; built by eval/earfix/e6.ctx_messages): the library's neutral English system line plus a Japanese
user turn with the situation, her previous line, the transcript and options with readings and source notes.

modes:
  off     the default no-context judge only (final params)
  switch  a turn whose candidates include a persona-layer entry is judged with the context prompt and
          ``rewrite_min_prob`` (0.8 on dev); other turns with the default judge
  union   both judges run concurrently on every turn with candidates; each one that passes its own threshold
          proposes its option; if they disagree the higher probability wins; judge time = the slower of the two
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .match import Candidate

# judges.context_p3 of configs/earfix/params-v3.json (unchanged since sha256 06833259..., 2026-11-14)
P3_SYSTEM = ("A speech recogniser transcribed what the user said. It sometimes mishears names and special terms as "
             "similar-sounding words. Decide which correction, if any, matches what the user most likely said, "
             "judging from meaning, the situation and what each candidate is. Answer with a single digit only.")
P3_PERSONA_LINE = ("ユーザーは、デスクトップの音声コンパニオン「アリス（ALICE）」と、"
                   "日本語か中国語でおしゃべりしています。話題は日常、仕事、技術や趣味など何でもあります。")
P3_PREV_DEFAULT = "よければ、お話を聞かせてくださいね。"
P3_SOURCE_NOTES = {
    "memory": "ユーザーの記憶にある名前（知人・よく話題にする場所や会社など）",
    "character": "アニメ・ゲームのキャラクター名（一般の辞書）",
    "work": "アニメ・ゲームなどの作品名（一般の辞書）",
    "term": "アニメ・ゲームのファン用語（一般の辞書）",
    "otaku_term": "アニメ・ゲームのファン用語（一般の辞書）",
    "work_or_character": "アニメ・ゲームの作品名かキャラクター名（一般の辞書）",
    "person": "実在の人名（一般の辞書：声優・作者など）",
    "place": "作品の中の地名（一般の辞書）",
    "org": "作品の中の組織名（一般の辞書）",
}


@dataclass
class PersonaJudgeConfig:
    mode: str = "off"                       # off | switch | union
    rewrite_min_prob: float = 0.8           # context_p3 rewrite_only.hi (dev v1.1)
    system: str = P3_SYSTEM
    persona_line: str = P3_PERSONA_LINE     # "" = the line built from the persona card
    prev_default: str = P3_PREV_DEFAULT     # her "previous line" when she has not spoken yet
    source_notes: dict = field(default_factory=lambda: dict(P3_SOURCE_NOTES))
    self_note: str = "{name}自身の名前"
    relation_note: str = "{name}の身近な人：{who}"
    persona_note: str = "{name}の世界の人・場所・言葉"   # other persona-card words (e.g. persona lore terms)
    other_note: str = "一般の辞書の固有名詞"
    session_note: str = "この会話で出てきた言葉"
    top_logprobs: int = 10

    @classmethod
    def from_mapping(cls, m: dict | None) -> "PersonaJudgeConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown persona_judge keys: {sorted(unknown)}")
        c = cls(**m)
        if c.mode not in ("off", "switch", "union"):
            raise ValueError(f"persona_judge.mode must be off | switch | union, not {c.mode!r}")
        if m.get("source_notes") is not None:
            c.source_notes = {**P3_SOURCE_NOTES, **m["source_notes"]}
        return c


def source_note(c: Candidate, layer: str, name: str, cfg: PersonaJudgeConfig) -> str:
    """What the candidate is, by the layer it came from (persona / user / session / domain)."""
    e = c.entry
    if layer == "persona":
        if e.category == "persona_name":
            return cfg.self_note.format(name=name)
        if e.note.startswith("キャラクターの身近な人："):
            return cfg.relation_note.format(name=name, who=e.note.split("：", 1)[1])
        return cfg.persona_note.format(name=name)
    if layer == "user":
        return cfg.source_notes.get("memory", "")
    if layer == "session":
        return cfg.session_note
    return cfg.source_notes.get(e.category, cfg.other_note)


def persona_messages(text: str, candidates: Sequence[Candidate], *, writes: Sequence[str], readings: Sequence[str],
                     notes: Sequence[str], persona_line: str, prev: str, name: str,
                     system: str = P3_SYSTEM) -> list[dict]:
    """The p3 context prompt (as eval/earfix/e6.ctx_messages)."""
    opts = ["0: どれでもない（聞こえたとおりで正しい）"]
    for k, c in enumerate(candidates[:3], 1):
        rd = f"（{readings[k - 1]}）" if readings[k - 1] else ""
        note = notes[k - 1]
        opts.append(f"{k}: 「{c.heard}」は本当は「{writes[k - 1]}」{rd}" + (f" ― {note}" if note else ""))
    user = (f"【状況】{persona_line}\n" + (f"【{name}の直前の言葉】{prev}\n" if prev else "") +
            f"【ユーザーの発話（音声認識の結果）】{text}\n【選択肢】\n" + "\n".join(opts) + "\n答え（数字一文字）：")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def pick(probs: dict[str, float], n: int, threshold: float) -> tuple[int | None, float]:
    """(option, p) of the best non-zero option when p >= threshold and p > p("0"), else (None, best p)."""
    best_k, best_p = None, 0.0
    for k, p in probs.items():
        if k != "0" and k.isdigit() and 1 <= int(k) <= n and p > best_p:
            best_k, best_p = int(k), p
    if best_k is not None and best_p >= threshold and best_p > probs.get("0", 0.0):
        return best_k, best_p
    return None, best_p
