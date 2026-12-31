"""Second look at user speech over her reply (controller.overlap2, internal architecture).

The overlap classifier (turn/overlap.py) decides interrupt / backchannel on a short transcript without context. A
"backchannel" / "ignore" verdict there used to swallow the utterance: no turn, no history. The second look asks the
local LLM, with the context, what the utterance wants from her:

* ``backchannel``   (A) pure acknowledgement: 「嗯」「对对」「なるほど」, laughing, repeating one of her words back
* ``content_keep``  (B) says something but does not need her to stop: agreeing with an opinion, a comment, an anecdote,
  a cooperative addition. She talks on; the utterance goes into the history.
* ``yield``         (C) wants her to stop or change what she is saying: a correction (including 「杉树的杉」 spelling
  hints), an objection, a new request / condition / question, an answer to the question she just asked, "I know that
  already", a change of topic.

One single-token question (A / B / C) to an OpenAI-compatible endpoint (local Qwen3.8, thinking off); the three
probabilities come from the first token's top logprobs, renormalised over A / B / C (as earfix/choose.py and
addressee/judge.py). Any failure gives ``label = None`` and the caller keeps the classifier's verdict.

Also here: the closed backchannel class used to decide which short utterances may go on without stopping her
(``in_backchannel_class``), for Chinese and Japanese, and the position of an utterance in her reply.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from alicization.earfix import llm
from alicization.turn.overlap import (CLOSED_CLASS_DEFAULTS, LISTS_ASR_JA, LISTS_ASR_ZH, OVERLAP_STRIP_RE,
                                       closed_class)

LABELS = ("backchannel", "content_keep", "yield")
TOKENS = ("A", "B", "C")
POSITIONS = ("start", "mid", "end", "after_question", "after_end")

SYSTEM = (
    "你在给一个语音助手做判断。助手正在说话的时候，用户插进来一句话（语音识别结果，可能有错字）。"
    "判断这句话要助手怎么办，只输出一个字母：\n"
    "A = 纯附和：只是应声、表示在听或在笑（嗯、对对、是啊、好的、うん、なるほど、哈哈），"
    "或者只是把助手刚说的词重复一遍（「五点啊」「清水寺ね」），不需要助手停下。\n"
    "B = 有内容但不需要停：同意并加上自己的看法、评论、讲自己的经历、配合着补充一句"
    "（「对，我也去过」「それいいね」「那个配乐真的神了」），助手可以先把话说完。\n"
    "C = 要她停下或改变正在说的：纠正她（或纠正之前听错的词，包括「杉树的杉」「木へんの杉」这种按字说明）、"
    "否定或反对、提出新要求或新条件（「要便宜的」「土日で」）、问新问题、回答她刚问的问题（哪怕只有一个词）、"
    "说已经知道了想跳过、换话题、开了个头但话还没说完（「我是」「あの、」后面跟着要说的事）。\n"
    "拿不准是 B 还是 C 时：会改变她该说的内容就选 C。")

POSITION_TEXT = {
    "start": "她刚开口",
    "mid": "她说到中间",
    "end": "她快说完了",
    "after_question": "她刚问了用户一个问题",
    "after_end": "她已经说完了",
}

LINES = {
    "user_prev": "用户上一句：{text}",
    "spoken": "助手已经说出的部分：{text}",
    "rest": "助手接下来要说：{text}",
    "position": "插话的位置：{text}",
    "heard": "插话：{text}",
}

# Hand-written examples (not from any test set): (user_prev, spoken, rest, position, utterance, answer)
FEWSHOT: list[tuple[str, str, str, str, str, str]] = [
    ("周末去哪里玩比较好？", "可以去镰仓走走，那边有很多寺庙，", "还能顺便去海边吃海鲜。", "mid", "嗯嗯。", "A"),
    ("周末去哪里玩比较好？", "可以去镰仓走走，那边有很多寺庙，", "还能顺便去海边吃海鲜。", "mid", "镰仓啊。", "A"),
    ("周末去哪里玩比较好？", "可以去镰仓走走，那边有很多寺庙，", "还能顺便去海边吃海鲜。", "mid",
     "对，我去年去过，人挺多的。", "B"),
    ("周末去哪里玩比较好？", "可以去镰仓走走，那边有很多寺庙，", "还能顺便去海边吃海鲜。", "mid", "要室内的。", "C"),
    ("帮我查一下武藏小山的区役所几点开门。", "武藏小山附近的区役所，", "工作日一般是八点半开门。", "mid",
     "我是说，杉树的杉。", "C"),
    ("帮我订个餐厅。", "好的，请问一共几位呢？", "", "after_question", "两个。", "C"),
    ("帮我订个餐厅。", "好的，", "我先帮你看看附近评价高的店。", "start", "我是", "C"),
    ("明日の天気は？", "明日は一日中晴れの予報で、", "最高気温は二十五度くらいになりそうです。", "mid", "うんうん。", "A"),
    ("明日の天気は？", "明日は一日中晴れの予報で、", "最高気温は二十五度くらいになりそうです。", "mid",
     "洗濯日和だね。", "B"),
    ("おすすめの映画ある？", "最近ですと、『星の旅人』という作品が", "とても評判がよくて、", "mid", "それもう見た。", "C"),
    ("おすすめの映画ある？", "最近ですと、『星の旅人』という作品が", "とても評判がよくて、", "mid", "へえ、星の旅人か。", "A"),
    ("ラーメンの作り方教えて。", "まずスープですが、鶏ガラを", "二時間ほど煮込みます。", "mid", "いや、豚骨で。", "C"),
]


@dataclass
class SecondLookConfig:
    endpoint: llm.EndpointConfig = field(default_factory=lambda: llm.EndpointConfig(
        base_url="http://127.0.0.1:18882/v1", model="qwen3.8-27b", timeout_s=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    fewshot: bool = True
    top_logprobs: int = 20
    # yield when P(C) >= yield_p; else content_keep when P(B) >= keep_p (and > P(A)); else backchannel
    yield_p: float = 0.7
    keep_p: float = 0.5
    spoken_max_chars: int = 120      # her played text: the last this many characters
    rest_max_chars: int = 60         # what she was about to say: the first this many characters
    system: str | None = None
    examples: list[list[Any]] | None = None

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "SecondLookConfig":
        m = dict(m or {})
        epm = m.pop("endpoint", None)
        ep = cls().endpoint
        if epm is not None:
            base = {"base_url": ep.base_url, "model": ep.model, "timeout_s": ep.timeout_s, "extra_body": ep.extra_body}
            ep = llm.EndpointConfig.from_mapping({**base, **dict(epm)})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown controller.overlap2.second_look keys: {sorted(unknown)}")
        return cls(endpoint=ep, **m)


@dataclass
class LookInput:
    text: str                       # the utterance (transcript)
    spoken: str = ""                # what she has said of the current reply
    rest: str = ""                  # what she was about to say
    user_prev: str = ""             # the user's previous turn
    position: str = "mid"           # POSITIONS


def _cut_tail(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if n <= 0 or len(s) <= n else "…" + s[-n:]


def _cut_head(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if n <= 0 or len(s) <= n else s[:n] + "…"


def user_message(cfg: SecondLookConfig, it: LookInput) -> str:
    out = []
    if it.user_prev:
        out.append(LINES["user_prev"].format(text=_cut_tail(it.user_prev, 80)))
    out.append(LINES["spoken"].format(text=_cut_tail(it.spoken, cfg.spoken_max_chars) or "（还没说出声）"))
    if it.rest:
        out.append(LINES["rest"].format(text=_cut_head(it.rest, cfg.rest_max_chars)))
    out.append(LINES["position"].format(text=POSITION_TEXT.get(it.position, POSITION_TEXT["mid"])))
    out.append(LINES["heard"].format(text=it.text))
    return "\n".join(out)


def build_messages(cfg: SecondLookConfig, it: LookInput) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": cfg.system or SYSTEM}]
    if cfg.fewshot:
        for ex in (cfg.examples or FEWSHOT):
            prev, spoken, rest, pos, utt, ans = ex
            msgs.append({"role": "user", "content": user_message(cfg, LookInput(utt, spoken, rest, prev, pos))})
            msgs.append({"role": "assistant", "content": ans})
    msgs.append({"role": "user", "content": user_message(cfg, it)})
    return msgs


def parse_probs(resp: dict) -> dict[str, float] | None:
    """{backchannel, content_keep, yield} renormalised over A / B / C from the first token's top logprobs; None when
    the response has no logprobs or none of the three letters is among them."""
    try:
        first = resp["choices"][0]["logprobs"]["content"][0]
    except Exception:
        return None
    acc = dict.fromkeys(TOKENS, 0.0)
    for t in first.get("top_logprobs") or [{"token": first.get("token"), "logprob": first.get("logprob")}]:
        tok = (t.get("token") or "").strip().upper()
        if tok in acc and t.get("logprob") is not None:
            acc[tok] += math.exp(t["logprob"])
    s = sum(acc.values())
    if s <= 0:
        return None
    return {lab: acc[tok] / s for lab, tok in zip(LABELS, TOKENS)}


def label_of(probs: dict[str, float], cfg: SecondLookConfig) -> str:
    if probs["yield"] >= cfg.yield_p:
        return "yield"
    if probs["content_keep"] >= cfg.keep_p and probs["content_keep"] > probs["backchannel"]:
        return "content_keep"
    return "backchannel"


class SecondLook:
    def __init__(self, cfg: SecondLookConfig, *, transport: Any = None):
        self.cfg = cfg
        self._transport = transport
        self._client: Any = None

    def _http(self) -> Any:
        if self._client is None:
            import httpx
            from alicization.net_utils import httpx_trust_env, shared_ssl_context
            t = self.cfg.endpoint.timeout_s
            te = httpx_trust_env(self.cfg.endpoint.url())
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(t, connect=min(1.0, t)), transport=self._transport,
                                             trust_env=te,
                                             verify=shared_ssl_context(te) if self._transport is None else True)
        return self._client

    async def look(self, it: LookInput) -> tuple[str | None, dict[str, Any]]:
        """(label or None, info {probs?, ms, error?})."""
        t0 = time.perf_counter()
        if not (it.text or "").strip():
            return None, {"ms": 0.0, "error": "empty"}
        body = self.cfg.endpoint.body(build_messages(self.cfg, it), max_tokens=1, temperature=0, logprobs=True,
                                      top_logprobs=self.cfg.top_logprobs)
        try:
            r = await llm.post_async(self.cfg.endpoint, body, client=self._http())
        except Exception as e:  # noqa: BLE001 - no verdict
            return None, {"ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(e)[:200]}
        probs = parse_probs(r)
        info: dict[str, Any] = {"ms": round((time.perf_counter() - t0) * 1000, 1)}
        if probs is None:
            info["error"] = "no usable logprobs"
            return None, info
        info["probs"] = {k: round(v, 4) for k, v in probs.items()}
        return label_of(probs, self.cfg), info

    async def aclose(self) -> None:
        if self._client is not None:
            c, self._client = self._client, None
            try:
                await c.aclose()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------- closed backchannel class
# One or two characters are a backchannel only when they are one of these (the overlap judge calls every one- or
# two-character transcript "ignore", so 「我是」 used to be swallowed like 「嗯」). Normalised forms (no punctuation).
SHORT_BACKCHANNELS = {
    "zh": {"嗯", "嗯嗯", "嗯呢", "哦", "哦哦", "噢", "喔", "啊", "啊啊", "哎", "诶", "欸", "嗯哼", "对", "对对", "对的", "對", "是",
           "是的", "是啊", "是呀", "好", "好的", "好呀", "好啊", "行", "行吧", "可以", "嗯好", "嗯对", "哦对", "哈", "哈哈", "呵呵",
           "嘿嘿", "哇", "哇哦", "真的", "没错", "确实", "明白", "懂了", "了解", "收到", "原来", "这样", "厉害", "不错", "然后",
           "然后呢", "继续", "你说", "在听", "也是", "是吗", "是嘛", "真的吗", "好吧", "嗯啊", "啊对", "对啊", "对呀", "对哦"},
    "ja": {"うん", "うんうん", "ううん", "ええ", "えー", "へえ", "へー", "へぇ", "ほう", "ほー", "はい", "はいはい", "はあ", "ああ",
           "あー", "おお", "おー", "ふん", "ふーん", "ふむ", "そう", "そうか", "そっか", "なるほど", "ほんと", "本当", "マジ", "うわ",
           "わあ", "あっ", "ん", "んー", "ふふ", "あはは", "はは", "ははは", "確かに", "たしかに", "了解", "うそ", "やば", "すごい",
           "嗯", "嗯嗯", "哦", "啊", "Hmm", "hmm", "Mm", "mm", "OK", "ok", "Okay", "okay", "Yeah", "yeah"},
}
# whole short reactions that also count (beyond the aizuchi-opening rule of turn/overlap.closed_class)
PHRASE_BACKCHANNELS = {
    "zh": ("我在听", "在听呢", "听着呢", "你继续", "继续说", "接着说", "原来如此", "原来是这样", "这样啊", "这样子啊", "是这样",
           "有道理", "太好了", "太棒了", "好厉害", "真厉害", "笑死", "哈哈哈", "明白了", "知道了", "懂了懂了", "好的好的",
           "对对对", "嗯嗯嗯", "是是是", "好好好", "没问题"),
    "ja": ("なるほどね", "なるほどですね", "そうなんだ", "そうなんですね", "そうですね", "そうだね", "そうだよね", "そうなの",
           "そうですか", "わかった", "わかりました", "了解です", "いいね", "いいですね", "すごいね", "知らなかった",
           "はいはいはい", "うんうんうん", "そうそう", "そうそうそう"),
}
# two-character words of the overlap lists' aizuchi that are also plain answers / content (「不会」 = "no")
_SHORT_NOT_BACKCHANNEL = {"不会", "我的", "接下"}
_LATIN_ONLY = re.compile(r"^[A-Za-z' ]+$")


# English closed class (used only with overlap_judge.latin_language: en): a transcript of at most four words, every one
# of them a listening word, at least one of them a core backchannel word.
EN_CORE = frozenset("uh huh uhhuh mm mhm mmhm mmhmm mhmm mmm hmm hm yeah yes yep yup ya right okay ok sure cool wow oh ah aha really "
                    "nice true exactly totally interesting gotcha absolutely definitely seriously neat alright awesome "
                    "great wild crazy indeed".split())
EN_FILL = frozenset("i see got it no way that's thats so fair enough makes sense my gosh god good all go on and then "
                    "of course sounds is that".split())


def in_backchannel_class_en(text: str) -> bool:
    words = re.findall(r"[a-z']+", (text or "").lower().replace("-", ""))
    if not words:
        return True
    if len(words) > 4:
        return False
    return all(w in EN_CORE or w in EN_FILL for w in words) and (any(w in EN_CORE for w in words)
                                                                   or " ".join(words) in ("i see", "got it", "no way", "makes sense", "fair enough", "go on"))


def in_backchannel_class(text: str, lang: str, max_chars: int | None = None, en_class: bool = False) -> bool:
    """Is this transcript a closed-class backchannel in ``lang`` (zh | ja)? Empty / noise counts as one (no reason to
    stop for it). One or two characters: only the listed short forms. Longer: a listed phrase, or the aizuchi-opening
    rule of turn/overlap.closed_class (no negation, no question, short), with the Qwen3-ASR word lists."""
    norm = OVERLAP_STRIP_RE.sub("", text or "")
    if not norm:
        return True
    if en_class and lang == "en":
        return in_backchannel_class_en(text)
    lang = "zh" if lang == "zh" else "ja"
    if _LATIN_ONLY.match(norm):
        return norm.lower() in {s.lower() for s in SHORT_BACKCHANNELS["ja"]}
    lists = LISTS_ASR_ZH if lang == "zh" else LISTS_ASR_JA
    if len(norm) <= 2:
        # the listed short forms, or exactly one of the overlap word lists' aizuchi words (「我懂」「そう」)
        return norm in SHORT_BACKCHANNELS[lang] or (norm in lists.aizuchi and norm not in _SHORT_NOT_BACKCHANNEL)
    if norm in PHRASE_BACKCHANNELS[lang] or norm in SHORT_BACKCHANNELS[lang]:
        return True
    # a run of short forms (「嗯嗯对」「はい、うんうん」)
    parts = [p for p in re.split(r"[\s。、，．,.!！?？…・「」『』（）()]+", text or "") if p]
    if parts and all(p in SHORT_BACKCHANNELS[lang] or p in PHRASE_BACKCHANNELS[lang] for p in parts):
        return True
    lim = max_chars if max_chars is not None else int(CLOSED_CLASS_DEFAULTS[lang]["max_chars"])
    ok, why = closed_class(text, lang, lists, lim, 2)
    return ok and why not in ("short", "no_cjk")


# ---------------------------------------------------------------- an answer to her yes / no question
# controller.overlap2.confirm_after_question: a closed-class backchannel that is also a plain "yes" (「对的」「是的，没错」
# 「うん」「はい」) right after she asked a yes / no question (「你是想说美国长滩吗？」「お調べしましょうか？」) answers it: a turn
# for the brain, not an aside. 「嗯」「哦」「へえ」 are not in the list (they only say she is heard).
AFFIRMATIVES = {
    "zh": {"对", "对的", "对对", "对对对", "對", "是", "是的", "是啊", "是呀", "没错", "對的", "对啊", "对呀", "对哦", "嗯对", "嗯是",
           "嗯好", "啊对", "哦对", "好", "好的", "好呀", "好啊", "好吧", "行", "可以", "就是", "就是它", "就是这个", "就是那个",
           "对就是", "要", "需要", "麻烦了", "麻烦你了", "拜托了", "查吧", "查一下", "嗯嗯对"},
    "ja": {"はい", "うん", "ええ", "そう", "そうそう", "そうそうそう", "そうです", "そうだよ", "そうだね", "そうなの", "はいはい",
           "うんうん", "うんそう", "そうそれ", "それ", "それです", "お願い", "お願いします", "うんお願い", "はいお願いします",
           "はいそうです", "うんそうだよ", "ok", "okay"},
    "en": {"yes", "yeah", "yep", "yup", "right", "correct", "exactly", "sure", "ok", "okay", "yes please", "thats right",
           "that's right", "yes thats right", "yes that's right", "uh huh", "yeah please"},
}
_ALL_YES = frozenset().union(*AFFIRMATIVES.values())
# rhetorical / tag questions: a 「对」 after them agrees, it does not answer (「你知道吗？」「很漂亮对吧？」「でしょ？」)
_RHETORICAL = re.compile(r"(?i)(你知道吗|知道吗|你猜怎么着|你猜|对吧|是吧|对不对|是不是很|知ってる|知ってます|ですよね|でしょ|じゃない|"
                         r"you know|right\?|isn'?t it|don'?t you think)[」』）)]?[？?]$")
_YN_ZH = re.compile(r"[吗嘛么吧][呀啊呢]?[？?]$|是不是|要不要|好不好|行不行|可不可以|需不需要|能不能|会不会|用不用|有没有")
_YN_JA = re.compile(r"(か|かな|ね|よね|でしょうか|ましょうか|ませんか|ですか|ますか|の)[」』）)]?[？?]$")
_YN_EN = re.compile(r"(?i)\b(do|does|did|is|are|was|were|shall|should|would|will|can|could|may|want|need|have|has)\b[^?]*\?$")
_OR_Q = re.compile(r"还是|或者|哪|什么|几|谁|怎么|どちら|どっち|どれ|どこ|なに|何|いつ|だれ|誰|どう|\bor\b|\bwhich\b|\bwhat\b|\bwhere\b|"
                   r"\bwhen\b|\bwho\b|\bhow\b", re.I)


def is_affirmative(text: str, lang: str) -> bool:
    """A plain "yes" (whole utterance, or a run of them: 「是的，没错」「うん、そう」)."""
    words = _ALL_YES                 # the language guess of a two-character transcript is often off (「对的」 as ja)
    norm = OVERLAP_STRIP_RE.sub("", text or "").lower()
    if not norm:
        return False
    if norm in words:
        return True
    parts = [p.strip().lower() for p in re.split(r"[\s。、，．,.!！?？…・「」『』（）()]+", text or "") if p.strip()]
    return bool(parts) and all(p in words or OVERLAP_STRIP_RE.sub("", p).lower() in words for p in parts)


def asked_yes_no(spoken: str, max_tail_chars: int = 30) -> bool:
    """Her played text has a yes / no question (not a choice or wh-question) and at most ``max_tail_chars``
    (normalised) were said after it."""
    s = (spoken or "").strip()
    qs = list(re.finditer(r"[^。！!？?\n]*[？?]", s))
    if not qs:
        return False
    q = qs[-1]
    if len(OVERLAP_STRIP_RE.sub("", s[q.end():])) > max_tail_chars:
        return False
    sent = q.group(0).strip().rstrip("」』）)")
    sent_c = re.sub(r"[“”\"「」『』]", "", sent)
    if _RHETORICAL.search(sent_c):
        return False
    if _OR_Q.search(re.sub(r"“[^”]*”|「[^」]*」|\"[^\"]*\"", "", sent)):
        return False                 # a choice or wh-question: 「对」 does not answer it
    return bool(_YN_ZH.search(sent_c) or _YN_JA.search(sent_c) or _YN_EN.search(sent_c))


# ---------------------------------------------------------------- position of the utterance in her reply
def position_of(spoken: str, rest: str, finished: bool, start_chars: int = 12, end_chars: int = 12) -> str:
    """start | mid | end | after_question | after_end from what she has said and what is left."""
    s = (spoken or "").strip()
    r = (rest or "").strip()
    if finished and not r:
        return "after_question" if s.endswith(("？", "?")) else "after_end"
    if s.endswith(("？", "?")) or re.search(r"[？?][」』)）]?$", s):
        return "after_question"
    if r.endswith(("？", "?")) and len(OVERLAP_STRIP_RE.sub("", r)) <= 20 and not re.search(r"[。！!？?]", r[:-1]):
        return "after_question"          # she is asking it right now (one short question left)
    if len(OVERLAP_STRIP_RE.sub("", s)) <= start_chars:
        return "start"
    if len(OVERLAP_STRIP_RE.sub("", r)) <= end_chars:
        return "end"
    return "mid"
