"""Request -> OpenAI chat ``messages`` for the OpenAI-compatible brain worker.

Order of the conversation sent to the model::

    system      persona (request ``persona`` or the default) [+ the tool-use note when tools are given]
    ...         earlier turns: typed ``items`` if the request has them, else the plain ``history``
    reminder    the request's ``reminder`` (+ the stronger language instruction of a forced regeneration),
                as a system turn or folded into the current user turn (backend option ``reminder_role``)
    user        the current turn: the audio (audio mode) and/or its text (cascade mode / ``user_text``);
                absent for a notification or a tool continuation
    ...         legacy ``followup`` turns (prototype field: the hold line / raw tool call, then an ``input`` turn)
    assistant   only with the ``prefix`` language option: a continued assistant prefix (vLLM)

Typed items (plan 02 "接口约定")::

    {"type": "user", "text": ...}               {"type": "assistant", "text": ...}
    {"type": "tool_call", "id", "name", "arguments": {...} | "json"}
    {"type": "tool_result", "id" | "tool_call_id", "name", "content" | "result"}
    {"type": "notification", "envelope": "[NOTIFICATION] {...}"}  or  {"type": "notification", "kind", "task_id",
                                                                         "status", "payload"}

Tool calls must be answered by tool messages in the OpenAI format (DeepSeek and Ark reject the request
otherwise), so a ``tool_call`` item with no ``tool_result`` gets a synthetic ``{"status": "no_result"}`` result,
and a ``tool_result`` whose call is not in the history is sent as a user-side ``[TOOL RESULT]`` text turn.
"""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import numpy as np

DEFAULT_PERSONA = (
    "あなたは「アリス」という名前の明るく元気な女の子のキャラクターです。"
    "ユーザーの音声を聞いて、日本語で短く自然に、話し言葉で返事をしてください。"
    "一文か二文で答え、長い説明はしないでください。"
    "出力は話し言葉の日本語テキストだけにしてください。角括弧のタグ、絵文字、記号による演出、ト書きは書かないでください。"
)

# Strong per-call instructions for the controller's one forced regeneration (``sampling.first_script`` /
# ``ban_script``). Keyed by the script the reply must start with; ``ban_kana`` is added for ``ban_script: kana``.
FORCE_INSTRUCTIONS = {
    "kana": "【重要】この返事は必ず日本語だけで書くこと。中国語や英語の文は書かない。最初の文字はひらがなかカタカナにする。",
    "han": "【重要】这次回答必须只用简体中文。第一个字必须是汉字。",
    "latin": "IMPORTANT: write this reply in English only, and start it with an English word.",
    "ban_kana": "不要使用任何日文假名（平假名、片假名）。",
}
# Character classes for the vLLM ``structured_outputs`` regex option (whole-reply constraint, no tools).
_SCRIPT_CLASS = {
    "kana": "\\u3040-\\u309F\\u30A0-\\u30FF",
    "han": "\\u3400-\\u9FFF",
    "latin": "A-Za-z",
}

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def wav_b64(audio16k: np.ndarray, sr: int = 16000) -> str:
    """16-bit PCM WAV, base64 (the ``input_audio`` part of an OpenAI chat message)."""
    buf = io.BytesIO()
    try:
        import soundfile as sf

        sf.write(buf, np.clip(audio16k, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    except ImportError:
        import wave

        pcm16 = (np.clip(audio16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def audio_part(audio16k: np.ndarray, *, audio_format: str = "input_audio") -> dict[str, Any]:
    if audio_format == "audio_url":
        return {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{wav_b64(audio16k)}"}}
    return {"type": "input_audio", "input_audio": {"data": wav_b64(audio16k), "format": "wav"}}


def force_instruction(sampling: dict[str, Any] | None) -> str | None:
    s = sampling or {}
    first, ban = s.get("first_script"), s.get("ban_script")
    parts = []
    if first in FORCE_INSTRUCTIONS:
        parts.append(FORCE_INSTRUCTIONS[first])
    if ban == "kana":
        parts.append(FORCE_INSTRUCTIONS["ban_kana"])
    return "".join(parts) or None


def force_regex(sampling: dict[str, Any] | None) -> str | None:
    """Whole-reply regex for vLLM structured outputs: first character in ``first_script``, no character of
    ``ban_script`` anywhere. None when the request forces nothing."""
    s = sampling or {}
    first, ban = s.get("first_script"), s.get("ban_script")
    chars = "".join(c for c in str(s.get("ban_chars") or "") if c.strip())    # controller.language_rewrite
    if first not in _SCRIPT_CLASS and ban not in _SCRIPT_CLASS:
        return None
    banned = (_SCRIPT_CLASS[ban] if ban in _SCRIPT_CLASS else "") + "".join(f"\\u{ord(c):04X}" for c in chars)
    body = f"[^{banned}]*" if banned else "[\\s\\S]*"
    head = f"[{_SCRIPT_CLASS[first]}]" if first in _SCRIPT_CLASS else ""
    return head + body


def _text(item: dict[str, Any]) -> str:
    v = item.get("text", item.get("content", ""))
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _args_str(args: Any) -> str:
    if isinstance(args, str):
        return args
    return json.dumps(args if args is not None else {}, ensure_ascii=False)


def notification_text(item: dict[str, Any]) -> str:
    env = item.get("envelope") or item.get("text")
    if isinstance(env, str) and env.strip():
        return env if env.lstrip().startswith("[NOTIFICATION]") else "[NOTIFICATION] " + env
    body = {k: item[k] for k in ("kind", "task_id", "status", "payload") if k in item}
    return "[NOTIFICATION] " + json.dumps(body, ensure_ascii=False)


def items_to_messages(items: list[dict[str, Any]], *, include_reasoning: bool = False) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for it in items:
        kind = it.get("type") or it.get("role")
        if kind in ("user", "human"):
            msgs.append({"role": "user", "content": _text(it)})
        elif kind == "assistant":
            m: dict[str, Any] = {"role": "assistant", "content": _text(it)}
            if include_reasoning and it.get("reasoning_content"):
                m["reasoning_content"] = str(it["reasoning_content"])
            msgs.append(m)
        elif kind == "system":
            msgs.append({"role": "system", "content": _text(it)})
        elif kind == "notification":
            msgs.append({"role": "user", "content": notification_text(it)})
        elif kind == "tool_call":
            call = {"id": str(it.get("id") or f"call_{len(msgs)}"), "type": "function",
                    "function": {"name": it.get("name", ""), "arguments": _args_str(it.get("arguments"))}}
            rc = it.get("reasoning_content")
            last = msgs[-1] if msgs else None
            # text spoken before the call and consecutive calls belong to one assistant message
            if last and last["role"] == "assistant":
                last.setdefault("tool_calls", []).append(call)
                if include_reasoning and rc and "reasoning_content" not in last:
                    last["reasoning_content"] = str(rc)
            else:
                m = {"role": "assistant", "content": "", "tool_calls": [call]}
                if include_reasoning and rc is not None:
                    m["reasoning_content"] = str(rc)
                msgs.append(m)
        elif kind in ("tool_result", "tool", "input"):
            content = it.get("content", it.get("result", it.get("text", "")))
            content = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            cid = it.get("tool_call_id") or it.get("id")
            if cid and _pending_call(msgs, str(cid)):
                msgs.append({"role": "tool", "tool_call_id": str(cid), "content": content})
            else:
                name = it.get("name")
                label = f"[TOOL RESULT {name}]" if name else "[TOOL RESULT]"
                msgs.append({"role": "user", "content": f"{label}\n{content}"})
        else:
            raise ValueError(f"unknown item type {kind!r}")
    if include_reasoning:
        # DeepSeek thinking mode requires reasoning_content on assistant tool_calls messages within the
        # active turn (after the last user message), and recommends omitting it on earlier user turns.
        last_user_idx = -1
        for idx, m in enumerate(msgs):
            if m.get("role") == "user":
                last_user_idx = idx
        for idx, m in enumerate(msgs):
            if idx <= last_user_idx:
                m.pop("reasoning_content", None)
            elif m.get("role") == "assistant" and m.get("tool_calls") and "reasoning_content" not in m:
                m["reasoning_content"] = ""
    return msgs


def _pending_call(msgs: list[dict[str, Any]], cid: str) -> bool:
    """True when ``cid`` is a tool call of the latest assistant message that has no tool message yet."""
    for m in reversed(msgs):
        if m["role"] == "tool":
            if m.get("tool_call_id") == cid:
                return False
            continue
        if m["role"] == "assistant" and m.get("tool_calls"):
            return any(c["id"] == cid for c in m["tool_calls"])
        return False
    return False


def close_tool_calls(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every assistant tool call a tool message (synthetic ``no_result`` when missing), right after it."""
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        out.append(m)
        i += 1
        if m["role"] == "assistant" and m.get("tool_calls"):
            seen = set()
            while i < len(msgs) and msgs[i]["role"] == "tool":
                seen.add(msgs[i].get("tool_call_id"))
                out.append(msgs[i])
                i += 1
            for c in m["tool_calls"]:
                if c["id"] not in seen:
                    out.append({"role": "tool", "tool_call_id": c["id"],
                                "content": json.dumps({"status": "no_result"})})
    return out


def history_to_messages(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for h in history or []:
        role = h.get("role")
        text = _text(h)
        if role in ("user", "human"):
            out.append({"role": "user", "content": text})
        elif role == "assistant":
            out.append({"role": "assistant", "content": text})
        elif role == "system":
            out.append({"role": "system", "content": text})
        elif role == "input":   # prototype: injected tool / lookup result
            out.append({"role": "user", "content": "[TOOL RESULT]\n" + text})
    return out


def followup_to_messages(followup: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Legacy prototype field: turns after the current user turn. An ``assistant`` turn holding a raw
    ``<tool_call>{json}</tool_call>`` becomes a real tool call, and the next ``input`` turn its tool message; an
    ``input`` turn after plain assistant text (the hold line) is an injected fact -> user-side text turn."""
    items: list[dict[str, Any]] = []
    pending: str | None = None
    for n, f in enumerate(followup or []):
        role, text = f.get("role"), _text(f)
        if role == "assistant":
            call = parse_raw_tool_call(text)
            if call:
                before = text[: text.find("<tool_call>")].strip()
                if before:
                    items.append({"type": "assistant", "text": before})
                pending = f"call_followup_{n}"
                items.append({"type": "tool_call", "id": pending, **call})
            else:
                items.append({"type": "assistant", "text": text})
                pending = None
        elif role == "input":
            if pending:
                items.append({"type": "tool_result", "id": pending, "content": text})
                pending = None
            else:
                items.append({"type": "user", "text": "[INFO] " + text})
        elif role in ("user", "human", "system"):
            items.append({"type": "user" if role != "system" else "system", "text": text})
    return items_to_messages(items)


def parse_raw_tool_call(text: str) -> dict[str, Any] | None:
    """``<tool_call>{"name", "arguments"}</tool_call>`` (Hermes) or Step-Audio's ``function\\n<name>\\n<json>``."""
    m = TOOL_CALL_RE.search(text)
    if not m:
        return None
    body = m.group(1).strip()
    try:
        obj = json.loads(body)
        if isinstance(obj, dict) and "name" in obj:
            return {"name": obj["name"], "arguments": obj.get("arguments", {})}
    except json.JSONDecodeError:
        pass
    lines = body.split("\n", 2)
    if len(lines) == 3 and lines[0].strip() == "function":
        try:
            return {"name": lines[1].strip(), "arguments": json.loads(lines[2])}
        except json.JSONDecodeError:
            return {"name": lines[1].strip(), "arguments": lines[2]}
    return None


def build_messages(req: dict[str, Any], *, user_text: str | None, audio16k: np.ndarray | None,
                   reminder_role: str = "system", tool_note: str | None = None,
                   assistant_prefix: str | None = None,
                   include_reasoning: bool = False,
                   audio_format: str = "input_audio",
                   system_suffix: str = "") -> list[dict[str, Any]]:
    system = req.get("persona") or DEFAULT_PERSONA
    if req.get("tools") and tool_note:
        system = system.rstrip() + "\n" + tool_note
    if system_suffix and system_suffix not in system:
        system = system.rstrip() + "\n" + system_suffix
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
    if req.get("items"):
        msgs += items_to_messages(req["items"], include_reasoning=include_reasoning)
    else:
        msgs += history_to_messages(req.get("history") or [])

    reminder = (req.get("reminder") or "").strip()
    forced = force_instruction(req.get("sampling"))
    rtext = "\n".join(x for x in (reminder, forced) if x)

    user_parts: list[dict[str, Any]] = []
    if audio16k is not None and len(audio16k) > 0:
        user_parts.append(audio_part(audio16k, audio_format=audio_format))
    if user_text:
        user_parts.append({"type": "text", "text": user_text})

    # ``reminder_position: after_user`` (Step-Audio research-fork field) puts the rule after the user turn
    after = req.get("reminder_position") == "after_user"
    if rtext and reminder_role == "system" and not after:
        msgs.append({"role": "system", "content": rtext})
    if user_parts:
        if rtext and reminder_role == "user":
            user_parts.insert(0, {"type": "text", "text": f"（{rtext}）"})
        if all(p["type"] == "text" for p in user_parts):
            msgs.append({"role": "user", "content": "\n".join(p["text"] for p in user_parts)})
        else:
            msgs.append({"role": "user", "content": user_parts})
    elif rtext and reminder_role == "user":
        # no current user turn (notification / tool continuation): the rule goes into its own user-side turn
        msgs.append({"role": "user", "content": f"（{rtext}）"})
    if rtext and reminder_role == "system" and after:
        msgs.append({"role": "system", "content": rtext})
    msgs += followup_to_messages(req.get("followup") or [])
    msgs = close_tool_calls(msgs)
    if reminder_role == "user":
        # templates that allow a system message only first (Qwen3.5/3.6): later ones become user-side notes
        msgs = msgs[:1] + [{"role": "user", "content": f"（{m['content']}）"} if m["role"] == "system" else m
                           for m in msgs[1:]]
    if assistant_prefix:
        msgs.append({"role": "assistant", "content": assistant_prefix})
    return msgs
