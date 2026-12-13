"""DeepSeek as the upgrade tier of a correction (controller.repair.escalate, default off).

Only for a turn recognised as a correction whose deterministic resolution failed (and the gazetteer had nothing): the
earlier request and the user's correcting words - nothing else from the conversation - go to deepseek-flash with a
JSON answer. Errors / timeouts / an empty answer / "not sure" = no result (the brain then answers the turn as it is).

Three settings (internal architecture, "升级层的三种设置"; none is on by default):
  think              llm: {preset: deepseek-flash, extra_body: {thinking: {type: enabled}}, max_tokens: 2000}, timeout_s: 10
                     (about 170 tokens a second, nearly all of them thinking: 10 s is about 1,700 tokens, so a higher
                     limit changes nothing under this timeout)
  fast               llm: {preset: deepseek-flash, max_tokens: 200}, timeout_s: 4          (the preset has thinking off)
  fast, then think   the fast block plus  then: {llm: <the think llm>, timeout_s: 10}
Without ``llm`` it is deepseek-flash with thinking and an output limit of 800 tokens, as before."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from typing import Any

from alicization.harness.llm import ChatClient, LLMConfig, parse_json

from .config import DEFAULT_ESCALATE_LLM

# (2026-11-16, tuned on RepairHint dev only: asking for the wrong word and the right word - not the whole request -
# gave fewer wrong answers without thinking, no rewritten controls, and more answers within the limit with it)
SYSTEM = (
    "A speech recogniser misheard a word in a user's request to a voice assistant. The user then corrected it, often "
    "by spelling out the character (\"杉树的杉\", \"木へんの杉\") or by saying the word again; the correction itself may also "
    "be misheard as same-sounding characters. Find the word of the request that was wrong and what it should be. "
    "Prefer real place names, people and titles. Answer JSON only, nothing else: {\"old\": the wrong word exactly as "
    "written in the request, \"new\": the right word, \"sure\": true or false}.")


_CLIENTS: dict[str, ChatClient] = {}
_CLIENTS_MAX = 16


def _client(llm: LLMConfig, transport: Any) -> ChatClient:
    """One ChatClient per resolved LLM config (its canonical JSON) instead of one per escalation; connections are
    pooled by ``ChatClient.achat`` per event loop either way. A test ``transport`` gets a fresh client, as before."""
    if transport is not None:
        return ChatClient(llm, transport=transport)
    try:
        key = json.dumps(dataclasses.asdict(llm), sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return ChatClient(llm)
    client = _CLIENTS.get(key)
    if client is None:
        if len(_CLIENTS) >= _CLIENTS_MAX:
            _CLIENTS.clear()
        client = _CLIENTS[key] = ChatClient(llm)
    return client


def _usable(request: str, d: dict[str, Any]) -> tuple[str, str, str] | None:
    """(old, new, fixed) from the model's JSON, or None. ``fixed`` may be left out: ``old`` is then replaced by
    ``new`` in the request (it must be there as written)."""
    old, new, fixed = str(d.get("old") or "").strip(), str(d.get("new") or "").strip(), str(d.get("fixed") or "").strip()
    if not new:
        return None
    if not fixed and old and old in request:
        fixed = request.replace(old, new, 1)
    if not fixed or fixed == request:
        return None
    return old, new, fixed


async def _ask(request: str, text: str, llm_cfg: Any, timeout_s: float, transport: Any) -> dict[str, Any]:
    """One call. ``llm_cfg``: an LLMConfig mapping / preset name (None = deepseek-flash with thinking). Its
    ``max_tokens`` is the output limit when given (thinking tokens count: 800, the default here, ran out before the
    answer in about half of the RepairHint test calls)."""
    t0 = time.perf_counter()
    out: dict[str, Any] = {"ok": False}
    try:
        llm = LLMConfig.from_dict(llm_cfg or DEFAULT_ESCALATE_LLM)
        cap = llm.max_tokens if isinstance(llm_cfg, dict) and llm_cfg.get("max_tokens") else 800
        client = _client(llm, transport)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Request (as recognised): {request}\nCorrection: {text}"}]
        r = await asyncio.wait_for(client.achat(msgs, timeout_s=timeout_s, max_tokens=cap, json_mode=True),
                                   timeout=timeout_s)
        out["usage"] = r.usage
        if not (r.text or "").strip():
            out["reason"] = "empty answer" + (" (the output limit was used up)" if r.finish_reason == "length" else "")
        else:
            d = parse_json(r.text) or {}
            got = _usable(request, d) if isinstance(d, dict) else None
            if got and d.get("sure", True):
                out.update(ok=True, old=got[0], new=got[1], fixed=got[2], how="escalate")
            else:
                out["reason"] = "not sure" if got else "no change"
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"{type(e).__name__}: {e}"[:120]
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


async def escalate(request: str, text: str, cfg: dict[str, Any], transport: Any = None) -> dict[str, Any]:
    """``cfg``: controller.repair.escalate ({llm, timeout_s, then}). ``then`` ({llm, timeout_s}) is a second call made
    only when the first gave nothing usable (no answer, no change, "not sure", an error): e.g. first without
    thinking (about 1 s), then with it. ``ms`` is the whole wait; ``stage`` says which call answered."""
    out = await _ask(request, text, cfg.get("llm"), float(cfg.get("timeout_s") or 6.0), transport)
    out["stage"] = 1
    then = cfg.get("then")
    if not out["ok"] and then:
        first = out
        out = await _ask(request, text, then.get("llm"), float(then.get("timeout_s") or 10.0), transport)
        out["stage"] = 2
        out["first"] = {"reason": first.get("reason"), "ms": first["ms"], "usage": first.get("usage")}
        out["ms"] = round(first["ms"] + out["ms"], 1)
    return out
