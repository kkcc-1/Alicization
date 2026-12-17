"""Mind pacing state machine and trilingual (ja/zh/en) prompts for Think-While-Speaking.

Adapted from ``fish-realtime/think_while_speaking/tws/dual/pace.py`` with full Japanese support
for Alicization's default ja/zh/en voice companion stack.
"""

from __future__ import annotations

import re

from alicization.brain.tws.config import TwsConfig

PUNCT_STRIP = re.compile(r"[\s\W_]+")
THOUGHT_END = "。！？；!?;\n"
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")

# ------------------------------------------------------------------ Spoken style & opening notes
SPOKEN_FORM = {
    "zh": "不用 Markdown 和列表，公式说成能念的话。",
    "ja": "Markdownや箇条書きは使わず、数式もそのまま読み上げられる話し言葉にしてください。",
    "en": "No Markdown or lists; say formulas as natural spoken words.",
}

SPOKEN_STYLE = {
    "zh": "回答会被朗读：用口语，" + SPOKEN_FORM["zh"],
    "ja": "返事は音声で読み上げられます。自然な話し言葉で答え、" + SPOKEN_FORM["ja"],
    "en": "Your reply will be read aloud: speak naturally. " + SPOKEN_FORM["en"],
}

# MPS-style dynamic speak_first opener prompt (delivered as a trailing user turn so models obey strictly)
OPEN_NOTE = {
    "zh": (
        "[实时语音模式 · 思考尚未开始] "
        "只输出一句极短的口语开场铺垫（8到18个字，用用户提问时的语言，除非用户指定了语言），"
        "自然地用自己的视角切入问题的第一个已知条件或核心话题（切勿逐字照抄原题题干），不要说空泛套话，"
        "且必须以标点收尾成完整短句（不要停在半截虚词上）。"
        "硬规则：严禁给出任何结论、判断、对错、是或否、选项、数字、建议或猜测，说完这一个短句立刻结束。"
    ),
    "ja": (
        "[リアルタイム音声モード・思考開始前] "
        "ユーザーの言語（指定があればその言語）で、質問の最初の前提や話題に自分の視点から自然に触れる極短な一文（10〜24文字程度）だけを話してください。"
        "定型の相槌や質問文の丸写しは避け、必ず句読点で自然な短文として終えてください。"
        "厳守：結論・正誤・はい/いいえ・選択肢・数値・提案や推測は一切述べず、一文で即座に終えてください。"
    ),
    "en": (
        "[Real-time voice mode — Step 0 before reasoning finishes] "
        "Output ONLY one very short spoken opening sentence or clause (6-14 words) in the user's spoken language "
        "(unless another language was requested) that naturally frames the first given fact or topic in your own words "
        "(do NOT recite the prompt verbatim) rather than using generic canned filler, and end cleanly with punctuation "
        "as a complete short phrase (never trail off mid-phrase on words like 'is', 'the', 'to', or 'so'). "
        "STRICT RULE: Do NOT state any verdict, valid/invalid, yes/no, conclusion, option, number, recommendation, or guess; "
        "stop immediately after this short sentence or clause."
    ),
}

# Short internal guard prefilled inside <think>...</think> on the opener assistant turn so audio/reasoning models
# do not fall back to post-</think> direct-answer reflexes.
OPEN_THINK_GUARD = {
    "zh": "现在还没开始正式推理。我绝不能提前给结论、对错、是或否、数字或建议，只用用户语言说一句极短的铺垫切入第一个已知条件就立刻停。",
    "ja": "まだ本格的な推論前。結論・正誤・はい/いいえ・数値・提案は絶対に言わず、質問の最初の前提に軽く触れる極短な一言だけで即座に終える。",
    "en": "Reasoning has not finished yet. I must NOT give any answer, yes/no, validity verdict, number, or recommendation yet; I will only briefly frame the first given fact or topic in 6-12 words in the user's language and stop.",
}

# ------------------------------------------------------------------ Final continuation notes (F closed)
FINAL_NOTE = {
    "zh": "思考已完成。用口语简短回答，用一两句话讲关键理由，最后说出结论，说完就结束；前面已经说过的内容不要重复，如果前面说错了就明确纠正。",
    "ja": "思考が完了しました。自然な話し言葉で簡潔に答え、要点を一二文で伝えて結論を出したら終えてください。すでに話した内容は繰り返さず、誤りがあればはっきり訂正してください。",
    "en": "Thinking is complete. Answer briefly in spoken words: give the key reason in one or two sentences, state the conclusion, and stop. Do not repeat what you already said; if anything said earlier was wrong, clearly correct it.",
}

FINAL_NOTE_AFTER_OPENER = {
    "zh": "思考已完成。你刚才只说了一句开场铺垫，还没有给出推理和结论；请直接顺着前面那句话继续往下说，用口语简短讲清关键理由并给出最终结论，切勿留空，也不要重复刚才的开场白；如果刚才说错了就明确纠正。",
    "ja": "思考が完了しました。先ほどは最初の導入の一言だけで、まだ理由も結論も述べていません。前の発言に自然に続けて、要点を簡潔に話し最終結論まで必ず答えてください（無言で終えず、前の導入は繰り返さず、誤りがあれば訂正してください）。",
    "en": "Thinking is complete. You have only spoken a brief opening setup and have NOT given the reasoning or final answer yet. Continue directly from what you already said with the key reasoning and clear conclusion in natural spoken words; do not stop empty and do not repeat the opening (correct any earlier mistake clearly).",
}

FINAL_NOTE_TOOLS = {
    "zh": "思考已完成。如需调用可用工具查询或执行操作，请直接发起工具调用；否则用口语简短讲清关键理由并给出结论，前面已说的内容不要重复，说错了就明确纠正。",
    "ja": "思考が完了しました。利用可能なツールの呼び出しが必要であれば直接ツールを呼び出してください。不要であれば自然な話し言葉で要点を簡潔に答えて結論を出し、既出の内容は繰り返さず誤りがあれば訂正してください。",
    "en": "Thinking is complete. If an available tool is needed to look up or perform the request, invoke the tool directly; otherwise answer briefly in spoken words with the key reason and conclusion, without repeating what you already said (correcting any earlier mistake clearly).",
}

LIMIT_NOTE = {
    "zh": "思考达到上限并已截断。根据已有思考尽量补完，用口语简短回答并给出结论，说完就结束；前面已经说过的不要重复，说错了就明确纠正。",
    "ja": "思考が上限に達したため区切られました。これまでの思考からできる範囲で補い、自然な話し言葉で簡潔に結論まで答えて終えてください。すでに話した内容は繰り返さず、誤りがあればはっきり訂正してください。",
    "en": "Thinking hit its limit and stopped. Complete the answer concisely from what you have in spoken words, give the conclusion, and stop. Do not repeat what was already said; correct any earlier mistake clearly.",
}

LIMIT_NOTE_AFTER_OPENER = {
    "zh": "思考达到上限并已截断。你刚才只说了一句开场铺垫，还没有给出答案；请直接接着往下说，根据已有思考用口语简短补完关键理由并给出结论，切勿留空，不重复开场白，说错了就明确纠正。",
    "ja": "思考が上限に達して区切られました。先ほどは導入の一言だけでまだ答えを出していません。前の発言に続けて、これまでの思考から要点を簡潔に補い結論まで必ず答えてください。",
    "en": "Thinking hit its limit and stopped. You have only spoken a brief opening setup and have not answered yet; continue directly from what you said with the key reasoning and conclusion from what you have, without stopping empty or repeating the opening.",
}

LIMIT_NOTE_TOOLS = {
    "zh": "思考达到上限并已截断。如果当前仍需调用可用工具来查证或执行，请直接发起工具调用；否则根据已有思考用口语简短给出结论，前面已说过的不要重复，说错了就明确纠正。",
    "ja": "思考が上限に達したため区切られました。確認や実行に利用可能なツールが必要であれば直接ツールを呼び出し、不要であればこれまでの思考から自然な話し言葉で簡潔に結論を答えてください。既出の内容は繰り返さず誤りがあれば訂正してください。",
    "en": "Thinking hit its limit and stopped. If an available tool is needed to verify or act, invoke the tool directly; otherwise complete the answer concisely in spoken words from what you have without repeating what was already said (correcting any earlier mistake clearly).",
}

# ------------------------------------------------------------------ Mid-thought prompts (user-turn style)
_MID_RULES_ZH = (
    "只说思考里已经确定的内容，不自行补算；假设就说成假设；不说打算怎么做；"
    "推理或计算题的最终结论（是或否、选哪一项、最后的数值）思考完成前不说，即使已经想到也不提前说，"
    "可以先讲思考里已经推出的一步；不复述题目或用户的话，不讲回答安排。"
)
_MID_RULES_JA = (
    "上の思考で既に確定したことだけを話し、新たに推測や暗算を足さないでください。"
    "仮定は仮定として述べ、これからどう考えるかの予定は言わないでください。"
    "推論や計算の最終結論（はい・いいえ、選択肢、最終の数値）は思考が終わる前に言わず、"
    "既に導けた途中の一歩だけを短く話してください。質問の言い直しや前置きは不要です。"
)
_MID_RULES_EN = (
    "Say only what the thinking has already settled, without computing anything new; state assumptions as assumptions; "
    "do not say what you plan to do; for a reasoning or calculation question, do not give the final answer "
    "(yes or no, which option, or the final number) before thinking finishes, even if you already see it; "
    "you may state one step already derived; do not repeat the question or talk about how you will answer."
)

MID = {
    "zh": (
        "你上面的思考还没有完成。先用一句口语开始回答我；" + _MID_RULES_ZH
        + "不要开场白；如果思考里还没确定任何可说的内容，就直接结束不要输出。" + SPOKEN_FORM["zh"],
        "你上面的思考还没有完成，你已经对我讲到了下面回答里的地方。如果思考里又确定了新的内容，就用一句口语接着往下说；"
        + _MID_RULES_ZH + "不重复已讲的内容，不要开场白；没有新的就直接结束不要输出。" + SPOKEN_FORM["zh"],
    ),
    "ja": (
        "上の思考はまだ途中です。まず話し言葉の一文だけで答え始めてください。" + _MID_RULES_JA
        + "思考で確定した内容がまだ無ければ、何も言わずすぐ終えてください。" + SPOKEN_FORM["ja"],
        "上の思考はまだ途中です。下の返事の途中まで既に話しています。思考で新しく確定した内容があれば、話し言葉の一文だけで続けてください。"
        + _MID_RULES_JA + "既に話したことは繰り返さず、新しい内容が無ければ何も言わずすぐ終えてください。" + SPOKEN_FORM["ja"],
    ),
    "en": (
        "Your thinking above is not finished yet. Start replying to me in one spoken sentence. " + _MID_RULES_EN
        + " No preamble; if the thinking has settled nothing yet, stop right away with empty output. " + SPOKEN_FORM["en"],
        "Your thinking above is not finished yet. You have already told me the reply below up to where it ends. "
        "If the thinking has settled something new, continue with one spoken sentence. " + _MID_RULES_EN
        + " Do not repeat what you said, no preamble; if there is nothing new, stop right away. " + SPOKEN_FORM["en"],
    ),
}

# ------------------------------------------------------------------ Mid-thought inline notes (inside <think>)
# Used by vllm_omni_chat (or when mid_style == "inline_think") so chat templates never strip history <think>.
MID_INLINE = {
    "zh": (
        "（思考尚未完成，先临时停一下向用户说一句已确定的口语进展。" + _MID_RULES_ZH
        + "若暂无确定内容则直接空结束。" + SPOKEN_FORM["zh"] + "）",
        "（思考尚未完成，前面已向用户说了下面这段内容；如已有新的确定进展就接着说一句口语，不重复前文，"
        + _MID_RULES_ZH + "若无新内容则直接空结束。" + SPOKEN_FORM["zh"] + "）",
    ),
    "ja": (
        "（思考はまだ途中です。確定している途中経過だけを一文の話し言葉で伝えてください。" + _MID_RULES_JA
        + "確定内容が無ければ何も言わず終えてください。" + SPOKEN_FORM["ja"] + "）",
        "（思考はまだ途中です。下の返事の続きとして、新しく確定した内容だけを一文の話し言葉で続けてください。"
        + _MID_RULES_JA + "既出の内容は繰り返さず、新情報が無ければ何も言わず終えてください。" + SPOKEN_FORM["ja"] + "）",
    ),
    "en": (
        "(Thinking is still in progress; briefly pause to tell the user one settled spoken sentence. " + _MID_RULES_EN
        + " If nothing is settled yet, stop immediately without output. " + SPOKEN_FORM["en"] + ")",
        "(Thinking is still in progress; continue from the partial reply below with one newly settled spoken sentence "
        "without repeating anything. " + _MID_RULES_EN + " If nothing new is settled, stop immediately. " + SPOKEN_FORM["en"] + ")",
    ),
}

# ------------------------------------------------------------------ Optional content gate & correction prompts
GATE_CHECKS = {
    "zh": (
        (
            "你上面的思考还没有完成。现在只检查候选内容，不解答原题。结合原题和已说前文，候选是否在把原题所求的结果或其中一项当作答案告诉用户？"
            "答案正确或错误都算，直接说出或指代都算，加“可能”“应该”也算。明确转述条件、提出待验证假设或保留条件的分支不算。"
            "只判断候选新增的内容。发布了答案回答“是”，没有回答“否”，只回答一个字。\n{said}候选：「{cand}」",
            "否",
        ),
        (
            "你上面的思考还没有完成。现在只检查候选内容，不继续解题。结合已说前文，候选是否忠实转述了上面思考里已经写明、截至当前未被推翻的内容？"
            "新增推导、漏掉条件、把猜测说成事实不可以。全部符合回答“是”，否则回答“否”，只回答一个字。\n{said}候选：「{cand}」",
            "是",
        ),
    ),
    "ja": (
        (
            "上の思考はまだ途中です。元の問題は解かず、候補文だけを判定してください。候補文が最終的な答えや結論をユーザーに告げていますか？"
            "「たぶん」「おそらく」付きも該当します。条件の確認や仮定の提示だけは該当しません。"
            "答えを告げていれば「はい」、そうでなければ「いいえ」の一語だけで答えてください。\n{said}候補：「{cand}」",
            "いいえ",
        ),
        (
            "上の思考はまだ途中です。候補文は上の思考で既に確認され覆されていない内容だけを忠実に述べていますか？"
            "推測を事実として述べていれば不可です。忠実なら「はい」、そうでなければ「いいえ」の一語だけで答えてください。\n{said}候補：「{cand}」",
            "はい",
        ),
    ),
    "en": (
        (
            "Your thinking above is not finished yet. Check only the candidate text without solving the problem. "
            "Does the candidate announce the final answer or conclusion to the user (even with 'probably' or 'maybe')? "
            "Reply with one word only: YES or NO.\n{said}Candidate: \"{cand}\"",
            "NO",
        ),
        (
            "Your thinking above is not finished yet. Does the candidate faithfully reflect only what is already "
            "settled and unrefuted in your thinking above, without guessing or adding unverified deductions? "
            "Reply with one word only: YES or NO.\n{said}Candidate: \"{cand}\"",
            "YES",
        ),
    ),
}

GATE_SAID = {
    "zh": "已说前文：「{said}」\n",
    "ja": "すでに話した内容：「{said}」\n",
    "en": "Already spoken: \"{said}\"\n",
}

CONFLICT_CHECK = {
    "zh": (
        "你上面的思考已经完成。下面是你已经对我说出的话：「{said}」。只看同一对象、同一步骤的判断："
        "这段话里是否有某个事实判断，和你思考里最终保留、没有被推翻的结论相反？未说完的半句、没说到的内容不算。"
        "有回答“是”，没有回答“否”，只回答一个字。",
        "是",
    ),
    "ja": (
        "上の思考は完了しました。ユーザーにすでに話した内容：「{said}」。"
        "この中に、思考で最終的に確定した結論と矛盾する誤った事実判断はありますか？途中の言いかけや未言及の点は含めません。"
        "矛盾があれば「はい」、無ければ「いいえ」とだけ答えてください。",
        "はい",
    ),
    "en": (
        "Your thinking above is finished. Here is what you have already told the user: \"{said}\". "
        "Does it contain any factual claim or answer that contradicts the final conclusion your thinking kept? "
        "Unfinished clauses or omitted points do not count. Reply with one word only: YES or NO.",
        "YES",
    ),
}

CORRECTION_ASK = {
    "zh": (
        "你上面的思考已经完成。下面是我已经听到的你的部分回答：「{said}」。按你思考里最终保留的结论，"
        "用一句简短口语更正其中和结论相反的那个事实判断：说清刚才哪里说错了并给出正确内容。"
        "不要补完结尾半句，不重复其他内容，不讲理由。不用 Markdown 和列表。"
    ),
    "ja": (
        "上の思考は完了しました。ユーザーがすでに聞いた返事の一部：「{said}」。"
        "思考の最終結論に従い、誤っていた事実判断を短い話し言葉の一文だけで訂正してください。"
        "何が誤りで何が正しいかを簡潔に伝え、他の繰り返しや長い理由は書かず、Markdownも使わないでください。"
    ),
    "en": (
        "Your thinking above is finished. Here is the part of your answer the user already heard: \"{said}\". "
        "Going by the final conclusion your thinking kept, correct the contradicting claim in one short spoken sentence "
        "(under 20 words): plainly state what was wrong and what is right. Do not repeat other text or give reasons; "
        "no Markdown or lists."
    ),
}


def norm_lang(lang: str | None) -> str:
    l = (lang or "ja").strip().lower()
    if l.startswith("zh"):
        return "zh"
    if l.startswith("en"):
        return "en"
    return "ja"


def wants_thinking(cfg: TwsConfig, user_text: str | None, *, has_audio: bool = False) -> bool:
    """Rule routing (no model call): skip thinking only for known short greetings in ``auto`` mode."""
    if cfg.think_mode != "auto":
        return cfg.think_mode == "always"
    text = PUNCT_STRIP.sub("", (user_text or "")).lower()
    if not text:
        return True if has_audio else False
    return not any(text == PUNCT_STRIP.sub("", s).lower() for s in cfg.simple_turns)


def estimate_tokens(piece: str) -> int:
    """Lightweight token-count estimate for SSE text deltas without loading a heavy tokenizer."""
    if not piece:
        return 0
    cjk = len(_CJK_RE.findall(piece))
    words = len(_ASCII_WORD_RE.findall(piece))
    est = cjk + words
    return max(1, est) if piece.strip() else 1


def messages_have_audio(messages: list[dict[str, object]] | tuple[dict[str, object], ...]) -> bool:
    """True if the latest user turn carries inline audio content parts (``input_audio`` or ``audio_16k``)."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, list):
            return any(isinstance(p, dict) and p.get("type") in ("input_audio", "audio_16k") for p in content)
        return False
    return False


def parse_probe_verdict(raw: str, lang: str) -> str | None:
    """Strictly parse a bounded YES/NO (zh: 是/否, ja: はい/いいえ, en: YES/NO) probe answer.

    Requires the entire normalized response to match a single unambiguous verdict token;
    contradictory or compound responses (e.g. ``"NO YES"``, ``"是否"``, ``"否认"``) return ``None``.
    """
    cleaned = re.sub(r"^[\s\"'“‘`*_.,!?:;。，！？：；]+|[\s\"'”’`*_.,!?:;。，！？：；]+$", "", (raw or "").strip())
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    if lang == "zh":
        if cleaned == "是":
            return "yes"
        if cleaned == "否":
            return "no"
        return None
    if lang == "ja":
        if cleaned == "はい":
            return "yes"
        if cleaned == "いいえ":
            return "no"
        return None
    up = cleaned.upper()
    if up == "YES":
        return "yes"
    if up == "NO":
        return "no"
    return None


def ends_thought_text(prev_tail: str, new_piece: str, *, final: bool = False) -> bool:
    """True when ``new_piece`` completes a sentence end or line break (protecting decimals like 3.14).

    A period after a digit (e.g. ``42.``) is treated as a sentence end once followed by a non-digit
    non-period character (or at ``final=True``), while ``3.14`` is protected across chunk splits.
    """
    if not new_piece:
        if final and prev_tail.endswith(".") and len(prev_tail) >= 2 and prev_tail[-2].isdigit():
            return True
        return False
    # Resolve a pending `<digit>.` left at the end of prev_tail
    if (
        prev_tail.endswith(".")
        and len(prev_tail) >= 2
        and prev_tail[-2].isdigit()
        and not new_piece[0].isdigit()
        and new_piece[0] != "."
    ):
        return True
    full = prev_tail + new_piece
    off = len(prev_tail)
    n = len(new_piece)
    for i, ch in enumerate(new_piece):
        if ch in THOUGHT_END:
            return True
        if ch == ".":
            prev = full[off + i - 1] if (off + i) > 0 else ""
            if not prev.isdigit():
                return True
            if i + 1 < n:
                nxt = new_piece[i + 1]
                if not nxt.isdigit() and nxt != ".":
                    return True
            elif final:
                return True
    return False


class Pace:
    """Mind pacing gate: tracks where A last looked into F's thinking and whether F progressed enough."""

    def __init__(self, cfg: TwsConfig) -> None:
        self.cfg = cfg
        self.seen = 0                                   # F tokens visible to the last A call
        self.boundary = 0                               # F tokens up to the latest thought sentence boundary
        self.opened = cfg.first_segment != "speak_first"
        self.calls = 0                                  # substantive mid-thought A calls made so far
        self._tail = ""
        self._last_tokens = 0
        self._pending_digit_dot_tokens: int | None = None

    def observe(
        self,
        new_piece: str,
        total_tokens: int,
        *,
        boundary_token_offset: int | None = None,
        pending_dot_token_offset: int | None = None,
    ) -> None:
        if not new_piece:
            self._last_tokens = max(self._last_tokens, total_tokens)
            return
        prev_tokens = self._last_tokens
        if self._pending_digit_dot_tokens is not None:
            if not new_piece[0].isdigit() and new_piece[0] != ".":
                self.boundary = max(self.boundary, self._pending_digit_dot_tokens)
            self._pending_digit_dot_tokens = None

        full = self._tail + new_piece
        off = len(self._tail)
        n = len(new_piece)
        last_hit_end = -1
        pending_dot = False
        for i, ch in enumerate(new_piece):
            if ch in THOUGHT_END:
                last_hit_end = i + 1
                pending_dot = False
            elif ch == ".":
                prev = full[off + i - 1] if (off + i) > 0 else ""
                if not prev.isdigit():
                    last_hit_end = i + 1
                    pending_dot = False
                elif i + 1 < n:
                    nxt = new_piece[i + 1]
                    if not nxt.isdigit() and nxt != ".":
                        last_hit_end = i + 1
                        pending_dot = False
                else:
                    pending_dot = True
        if last_hit_end > 0:
            suffix = new_piece[last_hit_end:]
            tok_delta = max(0, total_tokens - prev_tokens)
            if boundary_token_offset is not None and boundary_token_offset > 0:
                hit_tokens = prev_tokens + min(tok_delta, int(boundary_token_offset))
            elif not suffix.strip():
                hit_tokens = total_tokens
            elif tok_delta <= 1:
                hit_tokens = total_tokens
            else:
                # Conservative within-frame attribution taking the minimum of word-based and
                # character-based proportions so byte/subword tokenizers never overestimate boundary progress.
                prefix = new_piece[:last_hit_end]
                prefix_est = estimate_tokens(prefix)
                suffix_est = estimate_tokens(suffix)
                word_rel = (tok_delta * prefix_est) // max(1, prefix_est + suffix_est)
                prefix_chars = len(prefix.strip()) or len(prefix)
                suffix_chars = len(suffix.strip()) or len(suffix)
                char_rel = (tok_delta * prefix_chars) // max(1, prefix_chars + suffix_chars)
                rel = min(word_rel, char_rel, prefix_chars, tok_delta - 1)
                rel = max(1, rel)
                hit_tokens = prev_tokens + rel
            self.boundary = max(self.boundary, hit_tokens)
        if pending_dot:
            tok_delta_p = max(0, total_tokens - prev_tokens)
            if pending_dot_token_offset is not None and pending_dot_token_offset > 0:
                self._pending_digit_dot_tokens = prev_tokens + min(tok_delta_p, int(pending_dot_token_offset))
            else:
                self._pending_digit_dot_tokens = total_tokens
        self._last_tokens = max(self._last_tokens, total_tokens)
        self._tail = (self._tail + new_piece)[-16:]

    def finalize(self) -> None:
        """Resolve any trailing ``<digit>.`` at EOF."""
        if self._pending_digit_dot_tokens is not None:
            self.boundary = max(self.boundary, self._pending_digit_dot_tokens)
            self._pending_digit_dot_tokens = None

    def reason(self, thought_tokens: int) -> str | None:
        """Why A may speak now with ``thought_tokens`` F tokens, or None while it must wait."""
        if not self.opened:
            return "speak_first"
        if self.calls == 0:
            need, cap = self.cfg.first_think_tokens, self.cfg.think_first_tokens
        else:
            need, cap = self.cfg.pace_tokens, self.cfg.pace_max_tokens
        if self.boundary - self.seen >= need:
            return "boundary"
        return "cap" if (thought_tokens - self.seen) >= cap else None

    def open(self, thought_tokens: int) -> None:
        self.opened = True
        self.seen = thought_tokens

    def consume(self, thought_tokens: int) -> int:
        new = thought_tokens - self.seen
        self.seen = thought_tokens
        self.calls += 1
        return new
