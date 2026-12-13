"""Turn untrusted ACP wire data into bounded, redacted display facts.

Ported in spirit from Qwen-Live-Harness `src/adaptor/adaptor-utils.ts` and `public-activity.ts`
(Apache-2.0). Everything an agent sends is data: it is clamped, stripped of terminal control
sequences and scrubbed of credential-looking strings before it reaches a UI, a log or a model.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Any

from .types import BackendEvent, PermissionDetails, PermissionOption

MAX_SUMMARY_CHARS = 4_000
MAX_DETAIL_CHARS = 48_000
MAX_TEXT_CHARS = 8_192
MAX_INPUT_CHARS = 16_384
MAX_REDACT_INPUT_CHARS = 2 * 1024 * 1024  # 2 MiB hard pre-cap before regex scanning (ReDoS guard)

_SENSITIVE_KEY = re.compile(
    r"api[_-]?key|private[_-]?key|access[_-]?key|token|password|passwd|secret|authorization|cookie|credential",
    re.IGNORECASE,
)
_REDACTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(Bearer|Basic)\s+[^\s'\";]+", re.IGNORECASE), r"\1 [REDACTED]"),
    (
        re.compile(
            r"([?&](?:access_token|id_token|refresh_token|token|api_key|apikey|key|secret)=)[^&\s\"'<>]+",
            re.IGNORECASE,
),
        r"\1[REDACTED]",
),
    (
        re.compile(
            r"((?:--)?\b[\w-]{0,64}(?:api[_-]?key|private[_-]?key|access[_-]?key|token|password|passwd|secret"
            r"|authorization|cookie|credential)[\w-]{0,64}[\"']?\s*(?:=|:|\s)\s*)(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s;]+)",
            re.IGNORECASE,
),
        r"\1[REDACTED]",
),
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|hf_[A-Za-z0-9]{20,}|ya29\.[A-Za-z0-9._-]{20,}|AQ\.[A-Za-z0-9._-]{20,})\b"
),
        "[REDACTED]",
),
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----(?:(?!-----BEGIN )[\s\S]){0,32768}?-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----"
),
        "[REDACTED]",
),
    # Disallow ':' in username segment and lookahead for '@' so complexity is strictly O(n) and '@' is preserved.
    (re.compile(r"(https?://)[^\s/@:]+:[^\s/@]+(?=@)", re.IGNORECASE), r"\1[REDACTED]"),
]
# Strict O(n) OSC matcher: disallow ESC/BEL/newlines inside payload so repeated unterminated '\x1b]'
# sequences cannot trigger quadratic backtracking in Python's re engine.
_OSC = re.compile(r"\x1b\][^\x07\x1b\r\n]*(?:\x07|\x1b\\)")
_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SS = re.compile(r"\x1b[NOP]")
_CTRL_KEEP_NL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_CTRL_ALL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# Invisible / Bidi / zero-width / blank-filler characters that can spoof approval prompts (Hermes A-02).
_INVISIBLE_SPACES = frozenset({
    "\u180e", "\u2800", "\u3164", "\uffa0",
})
_LONG_WS_RUN = re.compile(r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]{6,}")


def redact(text: str) -> str:
    """Scrub credential-looking strings from untrusted text.

    Always runs on the full string (up to ``MAX_REDACT_INPUT_CHARS``) BEFORE any downstream truncation so
    tokens straddling a slice boundary are never partially leaked. Fails closed on unexpected errors.
    """
    if not isinstance(text, str):
        return "[REDACTED: unavailable]"
    try:
        truncated = False
        if len(text) > MAX_REDACT_INPUT_CHARS:
            text = text[:MAX_REDACT_INPUT_CHARS]
            truncated = True
        for pattern, repl in _REDACTIONS:
            text = pattern.sub(repl, text)
        if truncated:
            text += "… [TRUNCATED]"
        return text
    except Exception:  # noqa: BLE001
        return "[REDACTED: unavailable]"


def sanitize_command_for_display(text: str) -> str:
    """Make hidden Bidi/zero-width characters and long whitespace padding visible in approval prompts.

    Ported from Hermes ``sanitize_command_for_display`` so attacks like ``echo ok <200 spaces> && rm -rf /``
    or RTL-override (U+202E) spoofing cannot hide dangerous payloads in voice or panel confirmations.
    """
    if not isinstance(text, str) or not text:
        return ""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if ch in _INVISIBLE_SPACES or unicodedata.category(ch) == "Cf" or (0x200B <= cp <= 0x200F) or (0x202A <= cp <= 0x202E) or (0x2060 <= cp <= 0x206F):
            out.append(f"\\u{cp:04x}")
        else:
            out.append(ch)
    cleaned = "".join(out)
    return _LONG_WS_RUN.sub(lambda m: f" ⟨+{len(m.group(0))} spaces⟩ ", cleaned)


def strip_control(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if len(text) > MAX_REDACT_INPUT_CHARS:
        text = text[:MAX_REDACT_INPUT_CHARS]
    text = _OSC.sub("", text)
    text = _CSI.sub("", text)
    text = _SS.sub("", text)
    return _CTRL_KEEP_NL.sub(" ", text)


def one_line(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if len(text) > MAX_REDACT_INPUT_CHARS:
        text = text[:MAX_REDACT_INPUT_CHARS]
    first = re.split(r"\r?\n", text, maxsplit=1)[0]
    first = _SS.sub("", _CSI.sub("", _OSC.sub("", first)))
    return _CTRL_ALL.sub(" ", first).strip()


def clean_text(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    # Redact BEFORE truncating (bounded to limit + 4096 margin so secrets straddling `limit` are caught
    # while keeping synchronous event-loop latency strictly bounded on multi-MB payloads).
    if not isinstance(text, str):
        return "[REDACTED: unavailable]"
    window = text[: limit + 4096] if limit > 0 else text
    return strip_control(redact(window))[:limit]


def clamp_tail(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else "…" + text[-limit:]


def clamp_conclusion(text: str, limit: int) -> str:
    """Keep a bounded conclusion without chopping off its ending.

    For short text (<= limit), returns it verbatim. For long text, keeps a short opening
    context (~25%) plus the final tail (~75%) so the agent's final verdict is never lost.
    """
    text = text.strip()
    if len(text) <= limit:
        return text
    if limit <= 64:
        return "…" + text[-(limit - 1):] if limit > 1 else text[-limit:]
    head_len = max(32, min(limit // 4, 240))
    tail_len = max(32, limit - head_len - 3)
    return text[:head_len].rstrip() + " … " + text[-tail_len:].lstrip()


class _Budget:
    def __init__(self, n: int):
        self.left = n
        self.incomplete = False


def _snapshot(value: Any, budget: _Budget, depth: int = 0) -> Any:
    """Bounded, redacted copy of an arbitrary JSON value."""
    if budget.left <= 0 or depth > 6:
        budget.incomplete = True
        return "[OMITTED]"
    if isinstance(value, str):
        budget.left -= len(value)
        if budget.left < 0:
            budget.incomplete = True
            return "[OMITTED]"
        red = redact(value)
        if red != value:
            budget.incomplete = True
        return red
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, list):
        if len(value) > 64:
            budget.incomplete = True
        out = []
        for i, item in enumerate(value[:64]):
            prev = value[i - 1] if i else None
            if isinstance(prev, str) and re.fullmatch(r"--?[\w-]+", prev) and _SENSITIVE_KEY.search(prev):
                out.append("[REDACTED]")
                budget.incomplete = True
            else:
                out.append(_snapshot(item, budget, depth + 1))
        return out
    if isinstance(value, dict):
        if len(value) > 64:
            budget.incomplete = True
        out = {}
        for key, item in list(value.items())[:64]:
            key = str(key)
            budget.left -= len(key) + 4
            if budget.left <= 0:
                budget.incomplete = True
                break
            if _SENSITIVE_KEY.search(key):
                out[key] = "[REDACTED]"
                budget.incomplete = True
            else:
                out[key] = _snapshot(item, budget, depth + 1)
        return out
    budget.incomplete = True
    return "[OMITTED]"


def _short(value: Any, limit: int, budget: _Budget) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    if len(value) > limit:
        budget.incomplete = True
        return None
    red = redact(value)
    if red != value:
        budget.incomplete = True
    return red


def permission_details(tool_call: Any, session_cwd: str | None = None) -> PermissionDetails:
    """Structured facts of an ACP ToolCall / ToolCallUpdate (schema v1 `ToolCallUpdate`)."""
    if not isinstance(tool_call, dict):
        return PermissionDetails(incomplete=True)
    b = _Budget(MAX_INPUT_CHARS)
    raw = tool_call.get("rawInput")
    if raw is None:
        raw = tool_call.get("input", tool_call.get("arguments"))
    parsed = raw
    if isinstance(raw, str) and len(raw) <= MAX_INPUT_CHARS:
        try:
            parsed = json.loads(raw)
        except ValueError:
            pass
    record = parsed if isinstance(parsed, dict) else {}

    raw_cmd = tool_call.get("command", record.get("command", record.get("cmd")))
    command: str | None = None
    if isinstance(raw_cmd, list):
        if len(raw_cmd) <= 64 and all(isinstance(p, str) and len(p) <= MAX_TEXT_CHARS for p in raw_cmd):
            argv = []
            for i, part in enumerate(raw_cmd):
                prev = raw_cmd[i - 1] if i else None
                if isinstance(prev, str) and re.fullmatch(r"--?[\w-]+", prev) and _SENSITIVE_KEY.search(prev):
                    argv.append("[REDACTED]")
                    b.incomplete = True
                else:
                    argv.append(redact(part))
            command = json.dumps(argv, ensure_ascii=False)
        else:
            b.incomplete = True
    else:
        command = _short(raw_cmd, MAX_TEXT_CHARS, b)

    paths: list[str] = []
    for key in ("path", "file_path", "filePath", "notebook_path", "directory", "source", "destination"):
        p = _short(record.get(key), 4096, b)
        if p and p not in paths:
            paths.append(p)
    locations = tool_call.get("locations")
    if isinstance(locations, list):
        if len(locations) > 24:
            b.incomplete = True
        for loc in locations[:24]:
            if isinstance(loc, dict):
                p = _short(loc.get("path"), 4096, b)
                if p and p not in paths:
                    paths.append(p)

    reported_cwd = _short(record.get("cwd", record.get("workdir", record.get("working_directory"))), 4096, b)
    cwd = reported_cwd or session_cwd
    cwd_verified = False
    if session_cwd and os.path.isabs(session_cwd):
        try:
            trusted = os.path.realpath(session_cwd)
            cand = os.path.realpath(os.path.join(trusted, reported_cwd)) if reported_cwd else trusted
            if os.path.isdir(trusted) and cand == trusted:
                cwd, cwd_verified = trusted, True
        except OSError:
            pass

    raw_input = None
    if raw is not None:
        raw_input = _snapshot(parsed, b)
        if len(json.dumps(raw_input, ensure_ascii=False, default=str)) > MAX_INPUT_CHARS:
            raw_input = None
            b.incomplete = True
    elif command or paths:
        b.incomplete = True  # legacy fields without rawInput can hide inputs

    title = tool_call.get("title")
    kind = tool_call.get("kind")
    name = tool_call.get("name", tool_call.get("toolName"))
    return PermissionDetails(
        tool_call_id=_short(tool_call.get("toolCallId", tool_call.get("id")), 256, b),
        tool_name=one_line(name)[:256] if isinstance(name, str) and name else None,
        tool_kind=kind if isinstance(kind, str) and len(kind) <= 64 else None,
        title=one_line(sanitize_command_for_display(redact(title)))[:MAX_TEXT_CHARS] if isinstance(title, str) and title else None,
        command=sanitize_command_for_display(command) if isinstance(command, str) and command else command,
        paths=tuple(paths[:24]),
        cwd=cwd,
        cwd_verified=cwd_verified,
        raw_input=raw_input,
        incomplete=b.incomplete,
)


def describe_tool_call(details: PermissionDetails) -> str:
    """One display line: `name: command-or-title`."""
    name = details.tool_name or details.tool_kind or ""
    what = details.command or details.title or ""
    what = sanitize_command_for_display(strip_control(what))
    if name and what:
        return f"{name}: {what}"
    return name or what or "a tool call"


def parse_options(raw: Any) -> tuple[PermissionOption, ...]:
    """schema v1 `PermissionOption` {optionId, name, kind}; unknown kinds fail closed to 'other'."""
    out: list[PermissionOption] = []
    if not isinstance(raw, list):
        return ()
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("optionId"), str):
            continue
        kind = item.get("kind")
        if kind not in ("allow_once", "allow_always", "reject_once", "reject_always"):
            kind = "other"
        name = item.get("name") if isinstance(item.get("name"), str) else item["optionId"]
        out.append(PermissionOption(option_id=item["optionId"], label=one_line(redact(name))[:256], kind=kind))
    return tuple(out)


def activity_from_update(
    update: dict, backend: str, session_id: str, job_ref: str | None, session_cwd: str | None
) -> BackendEvent | None:
    """Public activity for the task panel: messages, plans and tool calls with status."""
    kind = update.get("sessionUpdate")
    details = None
    tool_status = None
    if kind == "agent_message_chunk":
        content = update.get("content")
        if not isinstance(content, dict) or not isinstance(content.get("text"), str):
            return None
        act, text = "message", content["text"]
    elif kind == "plan":
        entries = update.get("entries")
        if not isinstance(entries, list):
            return None
        lines = []
        for e in entries[:24]:
            if isinstance(e, dict) and isinstance(e.get("content"), str):
                st = e.get("status") if e.get("status") in ("pending", "in_progress", "completed") else "pending"
                lines.append(f"[{st}] {e['content'][:1024]}")
        act, text = "plan", "\n".join(lines)
    elif kind in ("tool_call", "tool_call_update"):
        act = "tool"
        details = permission_details(update, session_cwd)
        parts = []
        if details.command or details.tool_name or details.title:
            parts.append(describe_tool_call(details))
        if update.get("status") in ("pending", "in_progress", "completed", "failed"):
            tool_status = update["status"]
            parts.append(f"[{tool_status}]")
        content = update.get("content")
        if isinstance(content, list):
            for part in content[:24]:
                if isinstance(part, dict) and part.get("type") == "content":
                    inner = part.get("content")
                    if isinstance(inner, dict) and inner.get("type") == "text" and isinstance(inner.get("text"), str):
                        parts.append(inner["text"])
        text = "\n".join(parts)
    else:
        return None
    text = clean_text(text)
    if not text and not (details and details.tool_call_id) and not tool_status:
        return None
    return BackendEvent(
        type="activity",
        backend=backend,
        session_id=session_id,
        job_ref=job_ref,
        kind=act,
        text=text,
        tool_call_id=details.tool_call_id if details else None,
        tool_status=tool_status,
        details=details,
)
