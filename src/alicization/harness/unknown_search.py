"""Configurable web-search sensitivity and silent unknown-reply fallback.

Layer 1 (``controller.harness.search_sensitivity``):
  ``conservative`` (default, byte-identical to frozen benchmark configs) | ``balanced`` | ``proactive``.
  Controls the system-prompt guidance and ``web_search`` tool description so the reply model actively calls
  ``web_search`` for unfamiliar external people, events, news, rumors, works, or facts instead of stopping at
  "I haven't heard of it".

Layer 2 (``controller.harness.auto_search_on_unknown``):
  Zero-latency silent fallback when a fast non-thinking reply model still answers with unfamiliarity
  ("没听过" / "わかんない" / "haven't heard") without invoking any tool. After the user turn settles, a fast
  local filter + optional DeepSeek Flash JSON gate checks whether the utterance asks about a verifiable external
  fact and, if so, silently triggers an async ``web_search``. When the search completes (whether found or not
  found), the result is announced naturally on the next free floor.
"""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable

from alicization.harness.llm import ChatClient, LLMConfig, LLMError

SEARCH_SENSITIVITY_MODES = ("conservative", "balanced", "proactive")

AUTO_SEARCH_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "sensitivity": None,          # None -> inherit controller.harness.search_sensitivity
    "announce_not_found": True,   # announce honestly even when web search finds nothing
    "use_llm_gate": True,         # verify searchability and extract a clean query via fast LLM
    "llm": None,                  # optional LLMConfig mapping / preset; None -> reuse web_search.llm
    "timeout_s": 3.0,
    "min_user_chars": 4,
    "cooldown_s": 15.0,
}

# Reply phrases indicating the model already promised or started a lookup (avoid duplicate fallback).
_ALREADY_SEARCHING_RE = re.compile(
    r"("
    r"帮你查|给你查|去查一下|查一下|上网查|搜一下|帮你搜|去搜一下|查查看|核实一下"
    r"|調べてみ|調べておく|調べておきます|検索してみ|チェックしてみ|確認してみ"
    r"|\b(?:let me|i'll|i will)\s+(?:check|look|search)\b"
    r"|\b(?:look(?:ing)?\s+(?:it|that)\s+up|search(?:ing)?\s+(?:online|for)|checking\s+online)\b"
    r")",
    re.IGNORECASE,
)

# Reply phrases expressing unfamiliarity / lack of knowledge across ZH / JA / EN.
_UNKNOWN_REPLY_RE = re.compile(
    r"("
    r"没听过|没听说|不太清楚|不是很清楚|不太了解|不是很了解|不太知道|真不知道|还真不知道|确实不知道"
    r"|我不知道|并不知道|并不清楚|并不了解|没印象|没有什么印象|没什么印象|没了解过|没接触过"
    r"|记不清|说不上来|不大清楚|不大了解|不清楚这|不了解这|不知道这|没听说过|不太确定|不确定这|没有听过|没有听说"
    r"|わかんない|わからない|分からない|知らな(?:い|かった)|聞いたこと(?:が)?な(?:い|く)"
    r"|存じ(?:ない|ません)|詳しくな(?:い|く)|記憶にな(?:い|く)|思い当たらな(?:い|く)|よく分から|よくわから"
    r"|\b(?:haven't|have not|never)\s+heard\b"
    r"|\b(?:don't|do not)\s+(?:know|recall|remember)\b"
    r"|\bnot\s+(?:sure|familiar)\b"
    r"|\bno\s+idea\b"
    r"|\bunfamiliar\b"
    r"|\bcan't\s+say\b"
    r")",
    re.IGNORECASE,
)

_PUNCT_SPACE_RE = re.compile(r"[\s\u3000、。，,.．！？!?「」『』\"'“”‘’（）()…：:；;~〜～\-—_]+")

# Utterances that are pure social filler / greetings / cancellations and never merit a web search.
_GREETING_ONLY_RE = re.compile(
    r"^("
    r"你好|您好|嗨|哈喽|早上好|早安|中午好|晚上好|晚安|谢谢|多谢|感谢|辛苦了|拜拜|再见|回见"
    r"|嗯+|哦+|啊+|好吧|好的|行吧|算了|没事|没什么|不用了|别查了|停+"
    r"|こんにちは|こんばんは|おはよう(?:ございます)?|ありがとう(?:ございます)?|おやすみ(?:なさい)?|またね|バイバイ"
    r"|うん+|ええ+|はい+|なるほど|へえ+|もういい(?:よ|や)?|ストップ|やめて"
    r"|hi|hello|hey|thanks?|thank you|good (?:morning|afternoon|evening|night)|bye|goodbye|ok(?:ay)?|never ?mind|stop"
    r")$",
    re.IGNORECASE,
)

# Meta / persona / prompt questions about the assistant itself.
_META_PERSONA_RE = re.compile(
    r"("
    r"你是谁开发|谁开发了你|谁做了你|你是哪个模型|什么底层模型|底层模型|系统提示词|提示词|你的设定|系统设定"
    r"|你叫什么名字|你的名字是什么|你的生日|你是人类吗|你是ai吗"
    r"|誰が作った|システムプロンプト|あなたの設定|あなたの名前|君の名前|きみの名前|AIなの|人間じゃない"
    r"|\bwho\s+(?:made|created|built)\s+you\b|\bsystem\s+prompt\b|\byour\s+(?:name|birthday|rules|instructions)\b"
    r")",
    re.IGNORECASE,
)

# Private user-only facts that web search cannot possibly know.
_PRIVATE_USER_RE = re.compile(
    r"("
    r"我(?:昨天|前天|今天|刚才|刚刚|上周|上个月|去年|上次).{0,8}(?:吃|喝|穿|去|买|说|干|做|看|睡|见)"
    r"|我的(?:鞋码|生日|密码|手机号|电话号码|地址|住址|体重|身高|银行卡|名字|真名|宠物)"
    r"|我穿几码|我多重|我多高|我叫什么"
    r"|私の(?:靴のサイズ|誕生日|住所|電話番号|名前|パスワード)|私が(?:昨日|さっき|今日).{0,6}(?:食べ|飲ん|買っ|行っ)"
    r"|\bmy\s+(?:birthday|shoe\s+size|password|address|phone\s+number|real\s+name|weight|height)\b"
    r"|\bwhat\s+did\s+i\s+(?:eat|drink|wear|buy|do|say)\b"
    r")",
    re.IGNORECASE,
)

_FILLER_PREFIX_RE = re.compile(
    r"^(?:(?:那个|对了|诶|哎|嗯|喂|你好|感觉还不错|顺便问一下|问一下|请问|你知道|你听说过|你了解)[，,、。.\s]*)+",
)
_FILLER_SUFFIX_RE = re.compile(r"[吗嘛呢吧呀啊？?。.\s]+$")

_GATE_SYSTEM_PROMPT = """\
You decide whether a voice assistant should silently run a background web search after telling the user she does not know / has not heard of something.

Return STRICT JSON only:
{"search": true or false, "query": "concise web search query or empty string", "reason": "short snake_case tag"}

When search=true:
- The user asked about or mentioned a verifiable external real-world entity, person, public event, news, rumor, controversy/scandal, company, product, place, work, release date, or factual claim that web search can verify or debunk.
- Include rumored/possibly-nonexistent public events (searching allows the assistant to report honestly that nothing was found).
- Build a clean, concise search query (2-30 words) in the best language for the topic (usually the user's language), resolving pronouns from recent context if needed and stripping conversational filler.

When search=false:
- Private/personal facts about the user or past private conversations.
- Pure chitchat, greetings, emotions, subjective opinions, advice, or roleplay.
- Meta questions about the assistant's identity, rules, or creators.
- Utterances too vague or incomplete to form a meaningful web search query even with recent context."""

_SENSITIVITY_HINTS = {
    "conservative": "Sensitivity=conservative: only set search=true for clear, explicit factual or news queries.",
    "balanced": "Sensitivity=balanced: set search=true whenever a concrete external entity, event, work, or verifiable topic is referenced.",
    "proactive": "Sensitivity=proactive: lean toward search=true whenever an external person, event, concept, or rumor could plausibly be verified online.",
}


def validate_search_sensitivity(value: Any) -> str:
    mode = "conservative" if value is None else value
    if not isinstance(mode, str) or mode not in SEARCH_SENSITIVITY_MODES:
        raise ValueError(
            f"unknown controller.harness.search_sensitivity {value!r} (one of {SEARCH_SENSITIVITY_MODES})"
)
    return mode


def auto_search_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and merge ``controller.harness.auto_search_on_unknown`` against defaults."""
    cfg = dict(AUTO_SEARCH_DEFAULTS)
    if raw is None:
        return cfg
    if not isinstance(raw, dict):
        raise ValueError(f"controller.harness.auto_search_on_unknown must be a mapping, got {raw!r}")
    unknown = sorted(set(raw) - set(AUTO_SEARCH_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown controller.harness.auto_search_on_unknown keys: {unknown}")
    cfg.update(raw)
    for k in ("enabled", "announce_not_found", "use_llm_gate"):
        if not isinstance(cfg[k], bool):
            raise ValueError(f"auto_search_on_unknown.{k} must be bool, got {cfg[k]!r}")
    if cfg["sensitivity"] is not None:
        validate_search_sensitivity(cfg["sensitivity"])
    if not isinstance(cfg["timeout_s"], (int, float)) or isinstance(cfg["timeout_s"], bool) or cfg["timeout_s"] <= 0:
        raise ValueError(f"auto_search_on_unknown.timeout_s must be > 0, got {cfg['timeout_s']!r}")
    if not isinstance(cfg["min_user_chars"], int) or isinstance(cfg["min_user_chars"], bool) or cfg["min_user_chars"] < 1:
        raise ValueError(f"auto_search_on_unknown.min_user_chars must be int >= 1, got {cfg['min_user_chars']!r}")
    if not isinstance(cfg["cooldown_s"], (int, float)) or isinstance(cfg["cooldown_s"], bool) or cfg["cooldown_s"] < 0:
        raise ValueError(f"auto_search_on_unknown.cooldown_s must be >= 0, got {cfg['cooldown_s']!r}")
    if cfg["llm"] is not None:
        LLMConfig.from_dict(cfg["llm"])
    return cfg


def looks_like_unknown_reply(reply_text: str) -> bool:
    """Fast local detector for assistant replies admitting unfamiliarity without promising a lookup."""
    text = (reply_text or "").strip()
    if not text:
        return False
    if _ALREADY_SEARCHING_RE.search(text):
        return False
    return bool(_UNKNOWN_REPLY_RE.search(text))


def is_non_searchable_user_turn(user_text: str, *, min_chars: int = 4) -> bool:
    """Fast local filter rejecting turns that clearly should never trigger background web search."""
    text = (user_text or "").strip()
    if not text:
        return True
    core = _PUNCT_SPACE_RE.sub("", text)
    if len(core) < min_chars:
        return True
    if _GREETING_ONLY_RE.match(core):
        return True
    if _META_PERSONA_RE.search(text):
        return True
    if _PRIVATE_USER_RE.search(text):
        return True
    return False


def _fallback_query(user_text: str) -> str:
    q = _FILLER_PREFIX_RE.sub("", (user_text or "").strip())
    q = _FILLER_SUFFIX_RE.sub("", q).strip()
    return (q or (user_text or "").strip())[:160]


async def decide_unknown_search(
    user_text: str,
    reply_text: str,
    *,
    history_snippet: str = "",
    reply_language: str = "zh",
    sensitivity: str = "balanced",
    llm_cfg: LLMConfig | dict[str, Any] | str | None = None,
    decider: Callable[..., Any] | None = None,
    timeout_s: float = 3.0,
    min_user_chars: int = 4,
    use_llm_gate: bool = True,
) -> tuple[bool, str, str]:
    """Return ``(should_search, query, reason)`` for an assistant reply that admitted unfamiliarity."""
    if not looks_like_unknown_reply(reply_text):
        return False, "", "reply_not_unknown"
    if is_non_searchable_user_turn(user_text, min_chars=min_user_chars):
        return False, "", "user_not_searchable"

    sens = validate_search_sensitivity(sensitivity)
    if decider is not None:
        out = decider(
            user_text=user_text,
            reply_text=reply_text,
            history_snippet=history_snippet,
            reply_language=reply_language,
            sensitivity=sens,
)
        if inspect.isawaitable(out):
            out = await out
        if isinstance(out, tuple) and len(out) >= 2:
            ok = bool(out[0])
            q = str(out[1] or "").strip()[:160]
            reason = str(out[2] if len(out) >= 3 else ("decider_yes" if ok else "decider_no"))
            return (ok and bool(q)), (q if ok else ""), reason
        return False, "", "decider_invalid"

    if not use_llm_gate:
        q = _fallback_query(user_text)
        return (bool(q), q, "local_rule")

    if llm_cfg is None:
        return False, "", "no_llm_cfg"

    user_parts = [_SENSITIVITY_HINTS[sens]]
    if history_snippet.strip():
        user_parts.append(f"Recent context:\n{history_snippet.strip()[:400]}")
    user_parts.append(f"User turn ({reply_language}): {user_text.strip()[:260]}")
    user_parts.append(f"Assistant reply: {reply_text.strip()[:260]}")
    messages = [
        {"role": "system", "content": _GATE_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(user_parts)},
    ]
    try:
        client = ChatClient(llm_cfg)
        res = await client.achat(
            messages,
            timeout_s=float(timeout_s),
            temperature=0.0,
            max_tokens=96,
            json_mode=True,
)
        data = res.json()
    except (LLMError, ValueError, TypeError, TimeoutError) as e:
        return False, "", f"gate_error:{type(e).__name__}"
    except Exception as e:  # noqa: BLE001
        return False, "", f"gate_error:{type(e).__name__}"

    if not isinstance(data, dict):
        return False, "", "gate_bad_json"
    want = data.get("search") is True
    query = str(data.get("query") or "").strip()[:160]
    reason = str(data.get("reason") or ("llm_yes" if want else "llm_no")).strip()[:64]
    if not want or not query:
        return False, "", reason or "llm_no"
    return True, query, reason
