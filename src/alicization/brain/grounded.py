"""``web_search.backend: grounded`` (V23 draft, 2026-11-19): ask a model that searches by itself, keep its answer.

The classic lookup (``brain.delegate.web_lookup``) fetches snippets and has deepseek-flash extract one fact under a set
of rules (exact name match, NOT_FOUND when results disagree ...). This backend hands the brain's query to a model with
its own search tool (Gemini ``generateContent`` + ``google_search``) and trusts what comes back: a non-empty answer is
the result (``status: ok``). Our side only tidies it for speech: Markdown marks, links and citation markers are
removed, and an answer longer than ``max_chars`` is cut at a sentence end. The model is only told about the format
(one or two sentences, direct, no Markdown or links, when the information is from, currency with prices, say so in
one sentence when nothing is found); no judging rules.

An empty answer, an HTTP error or a timeout (``timeout_s``) falls back to the classic lookup within the time left
of the whole lookup (``web_search.timeout_s``). Only the query is sent (never the user's words or the history). The
key is read at call time from the environment variable ``api_key_env`` and never logged.

Providers (``provider``): ``gemini`` - Google's ``generateContent`` with the ``google_search`` tool; ``openai_search``
(2026-11-19, the official key's daily search quota ran out) - an OpenAI-compatible ``POST {base}/chat/completions``
with ``web_search_options: {}`` (a relay that serves Gemini models: only this form searches there). Its address comes
from the environment variable named by ``base_url_env`` (not from the repository), the key from ``api_key_env``; the
searches the model ran (``usage.web_search_queries``, else whether the message has ``annotations``) and the
request's ``usage.cost`` go to the diagnostics.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout

from alicization.brain.delegate import WEEKDAYS, LookupResult

GROUNDED_DEFAULTS: dict[str, Any] = {
    "provider": "gemini",
    "model": "gemini-flash-lite-latest",
    "api_key_env": "GEMINI_API_KEY",
    "base_url": "https://generativelanguage.googleapis.com/v1beta",
    "base_url_env": None,        # the address from this environment variable instead (base_url must then be unset)
    "timeout_s": 4.5,            # the grounded call; what is left of web_search.timeout_s goes to the fallback
    "max_chars": 160,            # tidy answer cap (one or two spoken sentences)
    "thinking": None,            # Gemini generationConfig.thinkingConfig, e.g. {thinkingBudget: 0}; None = model default
    "prompt": "g1",
    "answer_language": "query",  # query: the question's language (g1 as is) | reply: the conversation's reply language
                                 # (ja when unknown) | ja: always Japanese
    "min_fallback_s": 2.0,       # a fallback with less time than this is not started
    "hedge_s": None,             # grounded call still running after this many seconds: start the fallback alongside
                                 # (used only when grounded then fails); None = fallback only after grounded failed
}
PROVIDERS = ("gemini", "openai_search")
_ERR_CODE_RE = re.compile(r"[A-Z_]{1,40}")

# The model's instructions: format only (see the module docstring). {date} ... are filled per call.
# USER_TEMPLATES (optional, per prompt): the user turn around the query; absent = the query alone.
PROMPTS: dict[str, str] = {
    "g1": ("あなたは音声アシスタントの裏で動く調査係です。今は{date}（{wd}曜日）{hh}時{mm}分（日本時間）です。\n"
           "必ずGoogle検索で調べてから、質問に答えてください。\n"
           "- 質問と同じ言語で、1〜2文で直接答える。前置きはしない。\n"
           "- Markdown、箇条書き、URL、出典番号は書かない。\n"
           "- いつの時点の情報かを添える。\n"
           "- 価格や金額には通貨を付ける。\n"
           "- 見つからないときは、見つからなかったと一文で言う（近い名前があれば一つだけ挙げてよい）。"),
    "g2": ("あなたは音声アシスタントの裏で動く調査係です。今は{date}（{wd}曜日）{hh}時{mm}分（日本時間）です。\n"
           "質問について、まずGoogle検索を使って最新の情報を調べ、その結果をもとに答えてください。\n"
           "- 質問と同じ言語で、1〜2文で直接答える。前置きはしない。\n"
           "- Markdown、箇条書き、URL、出典番号は書かない。\n"
           "- いつの時点の情報かを添える。\n"
           "- 価格や金額には通貨を付ける。\n"
           "- 見つからないときは、見つからなかったと一文で言う（近い名前があれば一つだけ挙げてよい）。"),
}
# g3 : g1 plus one wording line. With g1 a question for one day's price got the going
# rate back without a word about that day, and she told it as that day's price (test3: hW01, hR02, hR03, hK01 ...).
# The line asks for no judgement beyond saying which of the two the answer is.
PROMPTS["g3"] = PROMPTS["g1"] + (
    "\n- 質問に日付・人数・部屋タイプなどの条件があるのに、その条件どおりの料金が見つからず、一般的な相場や別の時期の料金しか"
    "分からないときは、まず「◯月◯日の具体的な料金は見つかりませんでした」のように条件を挙げてそう言い、そのあとで相場を目安として述べる。"
    "その条件どおりの料金が見つかったときは、そのまま答える。")
# g4 (dev 1 of round 3): with g3 the model said so in 2 of 9 dev answers that were a going rate; in the others it
# wrote the going rate as 「12月19日の料金は…が目安」, several without having searched. g4 makes the first sentence
# say which of the two it is.
PROMPTS["g4"] = PROMPTS["g1"] + (
    "\n- 質問に日付・人数・部屋タイプなどの条件があるときは、最初の文でどちらなのかをはっきりさせる。"
    "(a) その条件そのものの料金が見つかった（その日付で予約サイトや公式サイトに出ている料金、日付別の公式料金、日によって変わらない定価）"
    "→ そのまま答える。"
    "(b) 見つかったのが地域の相場・平均・目安や、別の時期・時期の分からない料金だけ → 必ず「◯月◯日の具体的な料金は見つかりませんでした。」"
    "のように条件を挙げた一文から始め、そのあとで相場を目安として述べる。その日付の料金を実際に確認していないときは (b)。")
# g5 (dev 2 of round 3): g4's first sentence said so in 8 of 11 going-rate answers, but the announcing brain shortened
# some of them to the going rate alone. g5 has the model put a mark in front (``BASIS_MARK``); the mark is taken off
# the answer and travels as the result's ``basis`` (exact | guide), so the announcement's instruction can be exact
# about it (harness/askback.py ``basis_note``). No mark (a question without a condition, the classic fallback): None.
PROMPTS["g5"] = PROMPTS["g1"] + (
    "\n- 質問に日付・人数・部屋タイプなどの条件があって料金や価格を聞いているときだけ、答えの先頭に [EXACT] か [GUIDE] のどちらかを付ける。"
    "[EXACT] = その条件そのものの料金が見つかった（その日付で予約サイトや公式サイトに出ている特定の施設・便・チケットの料金、日付別の公式料金、"
    "日によって変わらない定価）。[GUIDE] = 見つかったのが地域の相場・平均・目安や、別の時期・時期の分からない料金だけ。"
    "その日付の料金を実際に確認していないときは [GUIDE]。印のあとに、いつもどおり答えを続ける。")
BASIS_MARK = re.compile(r"^\s*[\[【(（]\s*(EXACT|GUIDE)\s*[\]】)）]\s*[:：]?\s*", re.I)
USER_TEMPLATES: dict[str, str] = {"g2": "検索して答えて：{query}"}


def split_basis(raw: str) -> tuple[str, str | None]:
    """(the answer without a leading [EXACT] / [GUIDE] mark, "exact" | "guide" | None)."""
    m = BASIS_MARK.match(raw or "")
    if not m:
        return raw or "", None
    return (raw or "")[m.end():], m.group(1).lower()
ANSWER_LANGUAGES = ("query", "reply", "ja")
LANGUAGE_NAMES = {"ja": "日本語", "zh": "中国語（簡体字）", "en": "英語"}
_SAME_LANGUAGE = "質問と同じ言語で、"


def language_line(lang: str) -> str:
    """Replaces 「質問と同じ言語で、」 when the answer language is fixed (answer_language reply / ja)."""
    return f"{LANGUAGE_NAMES.get(lang, LANGUAGE_NAMES['ja'])}で（固有名詞は店名・ホテル名・人名なども原文の表記のまま）、"


class GroundedError(Exception):
    """A failure with a short, key-free code (``no_key``, ``http_429 RESOURCE_EXHAUSTED``, ``empty`` ...)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------------------------------------- tidying
_LINK_MD = re.compile(r"\[([^\]\n]{1,200})\]\((?:https?://|www\.)[^)\s]*\)")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_CITE = re.compile(r"\[(?:\d{1,3}(?:\s*[,，、\-–]\s*\d{1,3})*|searches=[^\]]*|cite[^\]]*|source[^\]]*)\]|【\d{1,3}(?:[,，、]\d{1,3})*】",
                   re.I)
_LINE_MARK = re.compile(r"^\s*(?:[-*•・]\s+|\d{1,2}[.)]\s+|#{1,6}\s*|>\s*)")
_SENT_END = "。！？.!?"
_CLAUSE = "、，,;；：:"


def _width(t: str) -> float:
    """Spoken length: an ASCII character counts half (an English answer is about twice as many characters)."""
    return sum(0.5 if c.isascii() else 1.0 for c in t)


def _fit(t: str, cap: float) -> int:
    """Number of leading characters of ``t`` whose width is <= ``cap``."""
    w = 0.0
    for i, c in enumerate(t):
        w += 0.5 if c.isascii() else 1.0
        if w > cap:
            return i
    return len(t)


def tidy(text: str, max_chars: int = GROUNDED_DEFAULTS["max_chars"]) -> str:
    """Speech-ready answer: links -> their text, URLs / citation markers / Markdown marks removed, lines joined,
    capped at ``max_chars`` (ASCII characters count half): cut after the last sentence end that fits when it is
    past a third of the cut, else at the last clause / word boundary, else hard."""
    t = _LINK_MD.sub(r"\1", text or "")
    t = _URL.sub("", t)
    t = _CITE.sub("", t)
    lines = []
    for ln in t.splitlines():
        ln = _LINE_MARK.sub("", ln).strip()
        if ln:
            lines.append(ln)
    t = " ".join(lines)
    t = re.sub(r"\*{1,3}|_{2,}|`+|~~", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([。、，．！？,.!?])", r"\1", t)
    if _width(t) > max_chars:
        cut = t[:_fit(t, max_chars)]
        end = max(cut.rfind(c) for c in _SENT_END)
        if end >= len(cut) // 3:
            t = cut[:end + 1]
        else:                          # no sentence end in reach: cut at a clause / word boundary, not inside a word
            clause = max(cut.rfind(c) for c in _CLAUSE)
            soft = clause if clause >= len(cut) // 3 else cut.rfind(" ")
            t = cut[:soft] if soft >= len(cut) // 3 else cut
    return t.strip()


# ------------------------------------------------------------------------------------------------ gemini
def _default_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        code = ""
        try:
            st = str((json.loads(e.read().decode("utf-8", "replace")).get("error") or {}).get("status") or "")
            code = st if _ERR_CODE_RE.fullmatch(st) else ""
        except Exception:  # noqa: BLE001
            pass
        raise GroundedError(f"http_{e.code}" + (f" {code}" if code else "")) from None


def gemini_request(query: str, now: datetime, cfg: dict[str, Any], language: str | None = None) -> dict[str, Any]:
    """The ``generateContent`` body for one query (no key, no user words besides the query). ``language``
    (``ja`` / ``zh`` / ``en``) fixes the answer language; None keeps the prompt's own wording."""
    sys_text = PROMPTS[cfg["prompt"]].format(date=f"{now.year}年{now.month}月{now.day}日", wd=WEEKDAYS[now.weekday()],
                                              hh=now.hour, mm=f"{now.minute:02d}")
    if language is not None:
        sys_text = sys_text.replace(_SAME_LANGUAGE, language_line(language))
    body: dict[str, Any] = {"systemInstruction": {"parts": [{"text": sys_text}]},
                            "contents": [{"role": "user", "parts": [{"text": USER_TEMPLATES.get(cfg["prompt"], "{query}")
                                                                      .format(query=query)}]}],
                            "tools": [{"google_search": {}}]}
    if cfg.get("thinking"):
        body["generationConfig"] = {"thinkingConfig": dict(cfg["thinking"])}
    return body


def parse_gemini(d: dict[str, Any]) -> tuple[str, int, str]:
    """-> (answer text without thought parts, number of searches the model ran, finish reason)."""
    cands = (d or {}).get("candidates") or []
    if not cands:
        return "", 0, str(((d or {}).get("promptFeedback") or {}).get("blockReason") or "no_candidates")
    c = cands[0] or {}
    text = "".join(p.get("text", "") for p in ((c.get("content") or {}).get("parts") or [])
                   if isinstance(p, dict) and not p.get("thought"))
    n = len(((c.get("groundingMetadata") or {}).get("webSearchQueries")) or [])
    return text.strip(), n, str(c.get("finishReason") or "")


def make_gemini_call(cfg: dict[str, Any], post: Callable[..., dict[str, Any]] | None = None
) -> Callable[[str, datetime, float], tuple[str, int, str]]:
    """``(query, now, timeout) -> (raw answer, searches, finish reason)``; raises ``GroundedError``."""
    def call(query: str, now: datetime, timeout: float, language: str | None = None) -> tuple[str, int, str]:
        base = (os.environ.get(cfg["base_url_env"], "") if cfg.get("base_url_env") else cfg.get("base_url") or "").strip()
        if not base:
            raise GroundedError("no_base_url")
        url = base.rstrip("/") + f"/models/{cfg['model']}:generateContent"
        key = os.environ.get(cfg.get("api_key_env") or "", "").strip()
        if not key:
            raise GroundedError("no_key")
        headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
        return parse_gemini((post or _default_post)(url, gemini_request(query, now, cfg, language), headers, timeout))

    return call


# ----------------------------------------------------------------------------------------- openai_search
def system_text(cfg: dict[str, Any], now: datetime, language: str | None = None) -> str:
    """The prompt's instructions for one call (the same text ``gemini_request`` sends as systemInstruction)."""
    sys_text = PROMPTS[cfg["prompt"]].format(date=f"{now.year}年{now.month}月{now.day}日", wd=WEEKDAYS[now.weekday()],
                                              hh=now.hour, mm=f"{now.minute:02d}")
    if language is not None:
        sys_text = sys_text.replace(_SAME_LANGUAGE, language_line(language))
    return sys_text


def openai_search_request(query: str, now: datetime, cfg: dict[str, Any], language: str | None = None) -> dict[str, Any]:
    """The ``chat/completions`` body for one query: the prompt as the system message, the query as the user message,
    ``web_search_options`` (the only form the relay searches with)."""
    return {"model": cfg["model"],
            "messages": [{"role": "system", "content": system_text(cfg, now, language)},
                         {"role": "user", "content": USER_TEMPLATES.get(cfg["prompt"], "{query}").format(query=query)}],
            "web_search_options": {}}


def parse_openai_search(d: dict[str, Any]) -> tuple[str, int, str, dict[str, Any]]:
    """-> (answer text, searches the model ran, finish reason, {"cost": the request's usage.cost when given})."""
    ch = ((d or {}).get("choices") or [{}])[0] or {}
    msg = ch.get("message") or {}
    text = msg.get("content")
    text = text.strip() if isinstance(text, str) else ""
    usage = (d or {}).get("usage") or {}
    n = usage.get("web_search_queries")
    if not isinstance(n, int) or isinstance(n, bool):
        n = 1 if msg.get("annotations") else 0
    extra: dict[str, Any] = {}
    try:
        if usage.get("cost") is not None:
            extra["cost"] = round(float(usage["cost"]), 6)
    except (TypeError, ValueError):
        pass
    return text, n, str(ch.get("finish_reason") or ""), extra


def make_openai_search_call(cfg: dict[str, Any], post: Callable[..., dict[str, Any]] | None = None
) -> Callable[..., tuple[str, int, str, dict[str, Any]]]:
    """``(query, now, timeout, language=None) -> (raw answer, searches, finish reason, extra)``; raises
    ``GroundedError``. The address (``base_url`` or the variable ``base_url_env``) and the key are read per call."""
    def call(query: str, now: datetime, timeout: float, language: str | None = None):
        base = (os.environ.get(cfg["base_url_env"], "") if cfg.get("base_url_env") else cfg.get("base_url") or "").strip()
        if not base:
            raise GroundedError("no_base_url")
        key = os.environ.get(cfg.get("api_key_env") or "", "").strip()
        if not key:
            raise GroundedError("no_key")
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        return parse_openai_search((post or _default_post)(base.rstrip("/") + "/chat/completions",
                                                           openai_search_request(query, now, cfg, language), headers, timeout))

    return call


# ------------------------------------------------------------------------------------------------ lookup
def check_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """``web_search.grounded`` merged over the defaults; unknown keys (a literal ``api_key`` among them) and a
    provider / prompt that does not exist raise ``ValueError`` (at start-up, like ``search_api``)."""
    cfg = dict(cfg or {})
    unknown = set(cfg) - set(GROUNDED_DEFAULTS)
    if unknown:
        raise ValueError(f"web_search.grounded: unknown keys {sorted(unknown)} (allowed: {sorted(GROUNDED_DEFAULTS)}; "
                         "the key itself comes from the environment variable named by api_key_env)")
    out = {**GROUNDED_DEFAULTS, **cfg}
    if out["provider"] not in PROVIDERS:
        raise ValueError(f"web_search.grounded.provider: {out['provider']!r} (allowed: {list(PROVIDERS)})")
    if cfg.get("base_url_env") and cfg.get("base_url"):
        raise ValueError("web_search.grounded: set either base_url or base_url_env, not both")
    if out["provider"] == "openai_search":
        if not (cfg.get("base_url_env") or cfg.get("base_url")):
            raise ValueError("web_search.grounded.provider openai_search needs base_url_env (or base_url)")
        if cfg.get("base_url_env"):
            out["base_url"] = None                 # the address is the variable's, never the default (Google's)
        if out["thinking"] is not None:
            raise ValueError("web_search.grounded.thinking is the gemini provider's (generationConfig.thinkingConfig)")
    elif cfg.get("base_url_env"):
        out["base_url"] = None
    if out["prompt"] not in PROMPTS:
        raise ValueError(f"web_search.grounded.prompt: {out['prompt']!r} (allowed: {sorted(PROMPTS)})")
    if out["answer_language"] not in ANSWER_LANGUAGES:
        raise ValueError(f"web_search.grounded.answer_language: {out['answer_language']!r} (allowed: {list(ANSWER_LANGUAGES)})")
    if out["thinking"] is not None and not isinstance(out["thinking"], dict):
        raise ValueError("web_search.grounded.thinking: a mapping (generationConfig.thinkingConfig) or null")
    if out["hedge_s"] is not None and float(out["hedge_s"]) <= 0:
        raise ValueError("web_search.grounded.hedge_s: must be > 0 or null")
    for k in ("timeout_s", "max_chars", "min_fallback_s"):
        if float(out[k]) <= 0:
            raise ValueError(f"web_search.grounded.{k}: must be > 0")
    return out


def make_grounded_lookup(cfg: dict[str, Any] | None, fallback: Callable[..., LookupResult] | None,
                         call: Callable[[str, datetime, float], tuple[str, int, str]] | None = None,
                         wrap: Callable[[Callable[..., Any]], Callable[..., Any]] | None = None
) -> Callable[..., LookupResult]:
    """A lookup with ``web_lookup``'s call shape ``(question, now, timeout_s=...) -> LookupResult``.
    ``fallback`` (the classic lookup, same shape) runs on an empty answer / error / timeout with the time left;
    ``wrap`` wraps the model call (the foreground counting of ``harness/llm_gate.py``)."""
    cfg = check_config(cfg)
    call = call or (make_openai_search_call(cfg) if cfg["provider"] == "openai_search" else make_gemini_call(cfg))
    if wrap is not None:
        call = wrap(call)
    label = f"grounded:{cfg['model']}"

    def lookup(question: str, now: datetime, timeout_s: float = 8.0, reply_language: str | None = None,
               **_ignored: Any) -> LookupResult:
        t0 = time.monotonic()
        total = float(timeout_s)
        budget = min(float(cfg["timeout_s"]), total)
        hedge = cfg.get("hedge_s")
        g: dict[str, Any] = {"model": cfg["model"]}
        mode = cfg["answer_language"]
        lang = None if mode == "query" else ("ja" if mode == "ja" else (reply_language if reply_language in LANGUAGE_NAMES else "ja"))
        if lang is not None:
            g["answer_language"] = lang
        pool = ThreadPoolExecutor(2)
        gfut = pool.submit(call, question, now, budget) if lang is None else pool.submit(call, question, now, budget,
                                                                                          language=lang)
        ffut = None
        if fallback is not None and hedge is not None and float(hedge) < budget:
            try:                          # still running at hedge_s: start the classic lookup alongside
                gfut.result(timeout=float(hedge))
            except FutTimeout:
                left = total - (time.monotonic() - t0)
                if left >= float(cfg["min_fallback_s"]):
                    ffut = pool.submit(fallback, question, now, timeout_s=left)
                    g["hedged"] = True
            except Exception:  # noqa: BLE001  (judged below)
                pass
        raw, n, finish = "", 0, ""
        try:
            res = gfut.result(timeout=max(0.05, budget - (time.monotonic() - t0)))
            raw, n, finish = res[0], res[1], res[2]
            if len(res) > 3 and isinstance(res[3], dict) and res[3].get("cost") is not None:
                g["cost"] = res[3]["cost"]           # openai_search: usage.cost of this request (diagnostics only)
            body, basis = split_basis(raw)           # g5: [EXACT] / [GUIDE] in front of a conditioned price answer
            if basis:
                # "exact" needs a search: an answer from the model's memory is not a price confirmed for that day
                g["basis"] = "exact_unsearched" if (basis == "exact" and n == 0) else basis
            fact = tidy(body, int(cfg["max_chars"]))
            g["status"] = "ok" if fact else "empty"
        except FutTimeout:
            fact, g["status"] = "", "timeout"
        except GroundedError as e:
            fact, g["status"] = "", f"error {e.code}"
        except Exception as e:  # noqa: BLE001
            fact, g["status"] = "", f"error {type(e).__name__}"
        ms = (time.monotonic() - t0) * 1000
        g.update(searches=n, finish=finish, ms=round(ms), raw_chars=len(raw))
        if fact:
            pool.shutdown(wait=False, cancel_futures=True)     # a hedged classic lookup is left to finish unused
            return LookupResult("ok", fact=fact, as_of=now.isoformat(timespec="minutes"), backend=label, query=question,
                                latency_ms=ms, timing={"grounded_ms": ms}, detail={"grounded": g})
        left = total - (time.monotonic() - t0)
        if ffut is None and (fallback is None or left < float(cfg["min_fallback_s"])):
            pool.shutdown(wait=False, cancel_futures=True)
            g["fallback"] = "off" if fallback is None else "no_time"
            status = "timeout" if g["status"] == "timeout" else ("not_found" if g["status"] == "empty" else "error")
            return LookupResult(status, backend=label, query=question, latency_ms=(time.monotonic() - t0) * 1000,
                                timing={"grounded_ms": ms}, detail={"grounded": g})
        g["fallback"] = "classic"
        try:
            r = ffut.result() if ffut is not None else fallback(question, now, timeout_s=left)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        r.detail = {**(r.detail or {}), "grounded": g}
        r.timing = {"grounded_ms": ms, **(r.timing or {})}
        r.latency_ms = (time.monotonic() - t0) * 1000
        return r

    lookup.takes_reply_language = True      # run_search passes the conversation's reply language
    return lookup
