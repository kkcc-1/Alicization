"""Is this turn a correction of the pending request? (controller.repair)

Order (the routing rule of PLAN revision 2, item 9): an explicit correction form (``hint.looks_like_hint``: 「W的C」
「不是A，是B」「我是说B」「WのC」「AじゃなくてB」「…と書いてB」 ...) counts by itself; forms without a marker (a name alone,
the request said again) count only when the deterministic resolution changed something AND, if ``judge`` is on, the
single-token judge says so. An utterance opening with an agreement / thanks and no explicit form is never a correction.
The judge runs in parallel with the brain's request (like reason.triage) and is asked only in that one case, so a turn
that is not a correction never waits for it.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from alicization.net_utils import httpx_trust_env, shared_ssl_context, strip_forbidden_body_keys

from .hint import looks_like_hint

AGREE_RX = re.compile(r"^(?:好的|好啊|好|行|可以|谢谢|多谢|对的|对对|是的|嗯嗯|没错|ok|OK|はい|うん|そう(?:そう|だね|です)?|"
                      r"ありがとう|了解|オッケー|いいね|なるほど|ええ)[、，,。！!\s]")

JUDGE_SYSTEM = (
    "A voice assistant misheard words before. Decide whether the user's new message corrects how a word of their "
    "earlier request was heard or written (a misheard name, a wrong character, saying the name again with the right "
    "sound, spelling it out) - as opposed to a new request, a follow-up question, agreement, or small talk. "
    "Answer with one letter: Y (a correction) or N.")
JUDGE_USER = "Earlier request (as recognised): {request}\nAssistant's reply: {reply}\nUser now: {text}\n\nAnswer (Y or N):"

# (r6) the judge with the candidate: what taking the turn as a correction would do. The examples are hand-written
# (none from a test set): hard negatives - a translation / quote, a comparison, writing practice, a report of what
# someone else says, a question about a character, an ordinary 「不是…是…」, a correction-shaped remark whose change is
# nonsense - and hard positives: corrections with other words around them.
CAND_SYSTEM = (
    "You check one step of a voice assistant. The speech recogniser may have written a word of the user's earlier "
    "request wrongly (a homophone, a wrong character). The user has now said something. A rule-based parser read it "
    "as a correction and proposes what the system would do. Answer Y only if the user really is correcting how a "
    "word of the earlier request was heard or written AND the proposed action is what they mean (the corrected "
    "request reads as a sensible request). Answer N if the user is doing something else - asking for a translation, "
    "quoting or reporting what someone said, comparing places or things, practising or asking about characters, "
    "joking, making an ordinary statement with 'not X but Y', changing their plan - or if the proposed action would "
    "produce a wrong or garbled request. Note that the user's new words are speech-recognised too: names and "
    "characters in them may be written with other characters of the same sound (the user describes 尾 as 'the 尾 "
    "of 尾巴' and it comes out as 伟巴的伟; the user says the right name and it is written like the wrong one). So "
    "a proposed word that sounds like what the user said, or that the description points to, is fine even when the "
    "characters differ - judge what the user means. Answer with one letter: Y or N.")
CAND_USER = ("Earlier request (as recognised): {request}\nAssistant's last reply: {reply}\nUser now: {text}\n"
             "Proposed action: {cand}\n\nAnswer (Y or N):")
CAND_SHOTS: list[tuple[str, str, str, str, str]] = [
    # (request, reply, user, proposed action, answer)
    ("梅天的商场几点关门", "抱歉，没有查到梅天的商场。", "刚才没说清楚，不是梅天，是梅田",
     "rewrite the request to 「梅田的商场几点关门」 (梅天 -> 梅田)", "Y"),
    ("帮我查一下梅田的商场营业时间", "梅田的商场一般十点开门。", "这句话用日语怎么说：不是梅天，是梅田",
     "take 「梅田」 in the request as already right and do the request again", "N"),
    ("新塾站附近的酒店", "没有找到新塾站。", "宿舍的宿",
     "rewrite the request to 「新宿站附近的酒店」 (塾 -> 宿)", "Y"),
    ("品川附近有什么好吃的", "品川站附近有很多拉面店。", "不是品川，是涩谷更热闹吧",
     "rewrite the request to 「涩谷更热闹吧附近有什么好吃的」 (品川 -> 涩谷更热闹吧)", "N"),
    ("介绍一下王小明", "我不太了解王小明这个人。", "不是王小明，是汪小明，你再查查",
     "rewrite the request to 「介绍一下汪小明」 (王小明 -> 汪小明)", "Y"),
    ("新宿明天的天气", "新宿明天多云。", "我在练字，先写新闻的新，再写宿舍的宿",
     "take 「新宿」 in the request as already right and do the request again", "N"),
    ("大阪城的门票多少钱", "大阪城天守阁的门票是六百日元。", "我朋友老说不是大板，是大阪，笑死我了",
     "take 「大阪」 in the request as already right and do the request again", "N"),
    ("帮我找中田医生的电话", "没找到中田医生的信息。", "不是中田",
     "ask the user which they meant: 「仲田」 or 「中畑」", "Y"),
    ("荻洼的拉面店", "荻洼有几家很有名的拉面店。", "荻洼的荻是草字头的那个吗",
     "rewrite the request to 「荻窪的拉面店」 (洼 -> 窪)", "N"),
    ("推荐一下京都的寺庙", "清水寺很值得去。", "不是我不想去，是最近太忙了",
     "rewrite the request to 「推荐一下最近太忙了的寺庙」 (京都 -> 最近太忙了)", "N"),
    ("品河水族館の営業時間", "品河水族館は見つかりませんでした。", "ごめん、言い方が悪かった。品河じゃなくて品川",
     "rewrite the request to 「品川水族館の営業時間」 (品河 -> 品川)", "Y"),
    ("中野のカフェを探して", "中野駅の近くにいくつかありますよ。", "「中村じゃなくて中野」って英語でどう言うの？",
     "take 「中野」 in the request as already right and do the request again", "N"),
    ("渋谷の天気", "渋谷は明日晴れです。", "渋谷じゃなくて原宿のほうが好きかな",
     "rewrite the request to 「原宿の天気」 (渋谷 -> 原宿)", "N"),
    ("大板城の入場料", "大板城は見つかりませんでした。", "いや、あの、大阪城だってば。調べ直して",
     "rewrite the request to 「大阪城の入場料」 (大板城 -> 大阪城)", "Y"),
    ("神田の古本屋", "神田神保町には古本屋がたくさんありますよ。", "今、習字で神様の神を練習してるんだ",
     "take 「神田」 in the request as already right and do the request again", "N"),
    ("目黒の桜の見頃", "目黒川の桜は三月下旬が見頃です。", "友達がね、目白じゃなくて目黒だっていつも言うの",
     "take 「目黒」 in the request as already right and do the request again", "N"),
    ("吉祥時の雑貨屋", "吉祥時という場所は見つかりませんでした。", "お寺の寺じゃなくて、吉祥寺の寺です",
     "rewrite the request to 「吉祥寺の雑貨屋」 (時 -> 寺)", "Y"),
    ("周末去品河逛逛", "没找到品河这个地方。", "是穿流的穿，品穿",
     "rewrite the request to 「周末去品川逛逛」 (河 -> 川)", "Y"),
    ("梅田站附近有便宜的酒店吗", "梅田站附近有几家商务酒店。", "我说的是梅田，梅花的梅",
     "take 「梅田」 in the request as already right and do the request again", "Y"),
    ("新宿の天気", "新宿は明日くもりです。", "新宿の新って新聞の新だよね、読み方はしんでいいの？",
     "take 「新宿」 in the request as already right and do the request again", "N"),
    ("横宾的中华街", "没有查到横宾。", "横宾，横宾",
     "rewrite the request to 「横滨的中华街」 (宾 -> 滨)", "Y"),
    ("给王晓的生日加个提醒", "好的，已经记下王晓的生日。", "名字不对不是王晓是王晓",
     "ask the user which character they meant in 「王晓」", "Y"),
    ("帮我写一张给王小明的生日卡", "好的，先写称呼。", "卡片上要引用他的口头禅“不是王小明，是汪小明”，原样写",
     "rewrite the request to 「帮我写一张给汪小明的生日卡」 (王小明 -> 汪小明)", "N"),
    ("帮我查一下梅天的商场", "没有查到梅天的商场。", "你听错了不是梅天是梅天",
     "rewrite the request to 「帮我查一下梅田的商场」 (梅天 -> 梅田)", "Y"),
]


# (r6) for a correction form the parser could not resolve: what the upgrade tier would do
ESCALATE_CANDIDATE = ("work out which word of the request the user is correcting and how it should be written, then "
                      "do the request again")


def describe_candidate(res: dict[str, Any] | None) -> str:
    """What taking the turn as a correction would do, in the judge's words (the worker's resolution)."""
    r = res or {}
    if r.get("ok") and r.get("fixed"):
        ch = f" ({r.get('old')} -> {r.get('new')})" if r.get("old") and r.get("new") else ""
        return f"rewrite the request to 「{r['fixed']}」{ch}"
    if r.get("ask"):
        opts = [o.get("write", "") for o in (r["ask"].get("options") or []) if o.get("write")]
        if opts:
            return "ask the user which they meant: " + " or ".join(f"「{o}」" for o in opts)
        return f"ask the user which character they meant in 「{r['ask'].get('heard', '')}」"
    if r.get("confirm"):
        return f"take 「{r['confirm']}」 in the request as already right and do the request again"
    return "nothing"


def candidate_messages(request: str, reply: str, text: str, cand: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": CAND_SYSTEM}]
    for rq, rp, u, c, a in CAND_SHOTS:
        msgs.append({"role": "user", "content": CAND_USER.format(request=rq, reply=rp, text=u, cand=c)})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": CAND_USER.format(request=request[:400], reply=(reply or "")[:300],
                                                             text=text[:300], cand=cand[:500])})
    return msgs


def explicit(text: str, lang: str | None) -> str | None:
    """The explicit correction form of ``text`` (pattern name), or None."""
    return looks_like_hint(text or "", lang)


def her_question(reply: str) -> bool:
    """(r6) Her last reply ends in a question (「是武藏小杉吗？」「どっちの字？」): an unmarked 「W的C」 right after it
    answers it."""
    r = re.sub(r"[\s」』”\"）)]+$", "", reply or "")
    return bool(re.search(r"[？?]$|(?:吗|呢|か)$", r))


def agreement(text: str) -> bool:
    return bool(AGREE_RX.search((text or "").strip() + " "))


@dataclass
class JudgeResult:
    p_yes: float | None
    error: str = ""
    ms: float = 0.0


class Judge:
    """Single-token Y / N with logprobs on an OpenAI-compatible endpoint (the local Qwen3.8 by default)."""

    def __init__(self, endpoint: dict[str, Any], timeout_ms: float = 600.0, transport: Any = None):
        self.ep = dict(endpoint or {})
        self.timeout_s = timeout_ms / 1000.0
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _c(self) -> httpx.AsyncClient:
        if self._client is None:
            trust_env = httpx_trust_env(str(self.ep.get("base_url", "")))
            kw: dict[str, Any] = {
                "timeout": httpx.Timeout(self.timeout_s, connect=min(1.0, self.timeout_s)),
                "trust_env": trust_env,
            }
            if self._transport is not None:
                kw["transport"] = self._transport
            else:
                kw["verify"] = shared_ssl_context(trust_env)
            self._client = httpx.AsyncClient(**kw)
        return self._client

    async def p_yes(self, request: str, reply: str, text: str, cand: str | None = None) -> JudgeResult:
        """P(Y). ``cand``: (r6) what taking the turn would do (``describe_candidate``) - the candidate prompt; None =
        the plain 5d prompt."""
        t0 = time.perf_counter()
        url = str(self.ep.get("base_url", "")).rstrip("/")
        url = url if url.endswith("/chat/completions") else url + "/chat/completions"
        if cand is not None:
            msgs = candidate_messages(request, reply, text, cand)
        else:
            msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": JUDGE_USER.format(request=request[:400], reply=(reply or "")[:300],
                                                                  text=text[:300])}]
        body = {"model": self.ep.get("model", ""), "max_tokens": 1, "temperature": 0, "logprobs": True,
                "top_logprobs": 10, "messages": msgs, **(self.ep.get("extra_body") or {})}
        strip_forbidden_body_keys(body)
        headers = {"Content-Type": "application/json"}
        if self.ep.get("api_key_env"):
            import os
            key = os.environ.get(self.ep["api_key_env"], "")
            if key:
                headers["Authorization"] = f"Bearer {key}"
        try:
            r = await self._c().post(url, json=body, headers=headers)
            if r.status_code >= 400:
                return JudgeResult(None, f"HTTP {r.status_code}", (time.perf_counter() - t0) * 1000)
            ch = (r.json().get("choices") or [{}])[0]
            tops = (((ch.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or [])
            py = sum(math.exp(t["logprob"]) for t in tops if t.get("token", "").strip().upper().startswith("Y"))
            pn = sum(math.exp(t["logprob"]) for t in tops if t.get("token", "").strip().upper().startswith("N"))
            if py + pn <= 0:
                tok = ((ch.get("message") or {}).get("content") or "").strip().upper()
                return JudgeResult(1.0 if tok.startswith("Y") else 0.0, "no logprobs",
                                   (time.perf_counter() - t0) * 1000)
            return JudgeResult(py / (py + pn), "", (time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            return JudgeResult(None, f"{type(e).__name__}: {e}"[:120], (time.perf_counter() - t0) * 1000)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def decide(*, pattern: str | None, resolved: bool, judge_p: float | None, threshold: float, judge_on: bool,
           agree: bool) -> tuple[bool, str]:
    """(is a correction, why). ``resolved``: the deterministic resolution changed the request."""
    if pattern:
        return True, f"pattern:{pattern}"
    if agree:
        return False, "agreement"
    if not resolved:
        return False, "no_change"
    if not judge_on:
        return False, "no_judge"
    if judge_p is None:
        return False, "judge_error"
    return (judge_p >= threshold), f"judge:{judge_p:.2f}"


def needs_judge(*, pattern: str | None, resolved: bool, agree: bool, judge_on: bool) -> bool:
    return judge_on and not pattern and resolved and not agree
