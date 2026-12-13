"""``agent_sessions`` / ``agent_session_detail``: what the Claude Code / Codex sessions on this machine are doing.

Backed by an optional local session-index CLI wrapper configured via ``av``. The wrapper talks to a local daemon that it starts on demand and that exits after
30 idle minutes. Typical latency: a call with the daemon up takes 0.07-0.09 s; the first call
with the daemon down takes about 6.4 s (daemon start). Both tools are therefore ``sync`` (well inside
``sync_budget_s``), and the cold start is kept off the reply path:

* when a conversation's runtime is built inside the event loop, the daemon is started in the background
  (``warm_on_start``) and pinged every ``keepalive_s`` while the conversation lasts;
* a call that still finds it cold answers ``timeout`` with ``retry_after_s`` inside the budget, while the
  wrapper process keeps running in the background, so the next call is warm.

Everything taken from a session (titles, prompts, replies) is untrusted text and is quoted with
``office.untrusted``. Paths are reduced to the project name.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from alicization.harness.builtin.office import UNTRUSTED_NOTE, clean_text, untrusted
from alicization.harness.tools import Tool, ToolContext, ToolResult

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime

AGENT_LABEL = {"claude": "Claude Code", "codex": "Codex"}
_TAGS = re.compile(r"<([A-Za-z_][\w-]*)[^>]*>.*?(?:</\1>|$)", re.S)
_ANY_TAG = re.compile(r"</?[A-Za-z_][\w-]*[^>]*>")
_SKIP_USER = ("<", "# AGENTS", "Caveat:", "[Request interrupted")
LIST_FETCH = 60                      # sessions fetched for filtering before the top `limit` are shown


class Warming(Exception):
    """The AgentsView daemon is starting; the call keeps running in the background."""


class AvError(Exception):
    pass


class AvClient:
    """Runs the AgentsView wrapper. A call that outlives its deadline keeps running in the background (that is
    what starts the daemon), and the caller gets ``Warming`` in time."""

    def __init__(self, av: str):
        self.av = av
        self._inflight: set[asyncio.Task[Any]] = set()

    async def _exec(self, args: list[str]) -> Any:
        proc = await asyncio.create_subprocess_exec(self.av, *args, "--json", stdin=asyncio.subprocess.DEVNULL,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await proc.communicate()
        if proc.returncode != 0:
            raise AvError(clean_text(err.decode("utf-8", "replace"), 200) or f"exit {proc.returncode}")
        try:
            return json.loads(out.decode("utf-8", "replace") or "null")
        except ValueError as e:
            raise AvError(f"bad JSON from agentsview: {e}") from None

    async def call(self, args: list[str], deadline: float | None = None) -> Any:
        loop = asyncio.get_running_loop()
        t = loop.create_task(self._exec(args))
        self._inflight.add(t)
        t.add_done_callback(self._done)
        if deadline is None:
            return await asyncio.shield(t)
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise Warming()
        try:
            return await asyncio.wait_for(asyncio.shield(t), remaining)
        except asyncio.TimeoutError:
            raise Warming() from None

    def _done(self, t: asyncio.Task[Any]) -> None:
        self._inflight.discard(t)
        if not t.cancelled():
            t.exception()            # retrieved: a failed background warm-up is not an unhandled error


# ------------------------------------------------------------------ formatting
def parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def relative(ts: datetime | None, now: datetime, lang: str = "ja") -> str:
    """「3分前（15:27）」 in the user's time zone (``now.tzinfo``); the date is added when it is not today."""
    if ts is None:
        return "?"
    local = ts.astimezone(now.tzinfo) if now.tzinfo else ts
    sec = max(0.0, (now - local).total_seconds())
    m, h, d = int(sec // 60), int(sec // 3600), int(sec // 86400)
    if lang == "zh":
        rel = "刚刚" if sec < 60 else f"{m}分钟前" if m < 60 else f"{h}小时前" if h < 24 else f"{d}天前"
    elif lang == "en":
        rel = "just now" if sec < 60 else f"{m} min ago" if m < 60 else f"{h} h ago" if h < 24 else f"{d} days ago"
    else:
        rel = "たった今" if sec < 60 else f"{m}分前" if m < 60 else f"{h}時間前" if h < 24 else f"{d}日前"
    clock = f"{local:%H:%M}" if local.date() == now.date() else f"{local.month}/{local.day} {local:%H:%M}"
    return f"{rel}（{clock}）" if lang != "en" else f"{rel} ({clock})"


def state_of(last: datetime | None, now: datetime, active_window_s: float, lang: str = "ja") -> str:
    if last is not None and (now - last.astimezone(now.tzinfo)).total_seconds() <= active_window_s:
        return {"zh": "运行中", "en": "running"}.get(lang, "動作中")
    when = f"{last.astimezone(now.tzinfo):%H:%M}" if last is not None else "?"
    return {"zh": f"空闲（{when}起）", "en": f"idle since {when}"}.get(lang, f"止まっている（{when}から）")


def ref_of(session_id: str) -> str:
    return session_id.split(":", 1)[-1][:8]


def strip_tags(text: str) -> str:
    return _ANY_TAG.sub(" ", _TAGS.sub(" ", text or "")).strip()


def is_real_user(m: dict[str, Any]) -> bool:
    c = (m.get("content") or "").strip()
    return bool(c) and m.get("role") == "user" and not m.get("is_system") and not c.startswith(_SKIP_USER)


def assistant_text(m: dict[str, Any]) -> str:
    """The prose of an assistant message ('' for a pure tool call such as ``[Bash]\\n…``)."""
    c = (m.get("content") or "").strip()
    if m.get("role") != "assistant" or not c:
        return ""
    if m.get("has_tool_use") or m.get("tool_calls"):
        # tool-call messages carry the call rendering as content; keep only prose before the first [Tool] line
        c = re.split(r"(?m)^\[[A-Za-z_][\w ]*\]\s*$", c)[0].strip()
    return "" if re.match(r"^\[[A-Za-z_][\w ]*\]", c) else c


def tool_names(m: dict[str, Any]) -> list[str]:
    out = []
    for tc in m.get("tool_calls") or []:
        name = tc.get("category") or tc.get("tool_name")
        if name:
            out.append(str(name)[:24])
    return out


def title_of(s: dict[str, Any]) -> str:
    for k in ("display_name", "first_message"):
        t = strip_tags(s.get(k) or "")
        if t:
            return t
    return ""


def cap_json(build, max_chars: int, steps: list[int], n_total: int) -> dict[str, Any]:
    """``build(excerpt_chars, n_items)`` -> dict. Shrink the excerpts, then drop items from the end (``n_items``),
    until the JSON fits ``max_chars``; the last resort is a cut plain-text form."""
    for step in steps:
        d = build(step, None)
        if len(json.dumps(d, ensure_ascii=False)) <= max_chars:
            return d
    for n in range(n_total - 1, 0, -1):
        d = build(steps[-1], n)
        if len(json.dumps(d, ensure_ascii=False)) <= max_chars:
            return d
    d = build(40, 1)
    s = json.dumps(d, ensure_ascii=False)
    return d if len(s) <= max_chars else {"note": UNTRUSTED_NOTE, "text": s[: max(0, max_chars - len(UNTRUSTED_NOTE) - 40)]}


# ------------------------------------------------------------------ tools
class SessionTools:
    def __init__(self, rt: "HarnessRuntime", cfg: dict[str, Any]):
        self.rt = rt
        self.cfg = cfg
        self.client = AvClient(str(cfg["av"]))
        self.refs: dict[str, str] = {}          # ref -> full session id, from the last listing
        self._keeper: asyncio.Task[Any] | None = None

    # -- daemon warm-up / keepalive
    def ensure_keepalive(self) -> None:
        if self._keeper is not None and not self._keeper.done():
            return
        if self.rt.closed or not (self.cfg["warm_on_start"] or float(self.cfg["keepalive_s"] or 0) > 0):
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:                     # no running loop (runtime built outside the server)
            return
        self._keeper = self.rt.spawn(self._keep())

    async def _keep(self) -> None:
        if self.cfg["warm_on_start"]:
            await self._ping()
        every = float(self.cfg["keepalive_s"] or 0)
        while every > 0:
            await asyncio.sleep(every)
            await self._ping()

    async def _ping(self) -> None:
        try:
            await self.client.call(["session", "list", "--limit", "1"])
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the tool reports the problem when it is asked
            pass

    # -- helpers
    def _budget_deadline(self) -> float:
        # the registry cuts a sync tool at sync_budget_s; answer a little before that
        return asyncio.get_running_loop().time() + max(0.3, float(self.rt.cfg.sync_budget_s) - 0.2)

    def _tz(self, ctx: ToolContext) -> datetime:
        try:
            return ctx.now if ctx.now.tzinfo else ctx.now.replace(tzinfo=ZoneInfo(self.rt.cfg.timezone))
        except Exception:  # noqa: BLE001
            return ctx.now

    @staticmethod
    def _warming() -> ToolResult:
        return ToolResult("timeout", {"retry_after_s": 8},
                          error="セッション一覧の準備に数秒かかっている。少し待ってからもう一度聞いてもらう。")

    async def _list(self, agent: str | None, deadline: float, since: str | None = None, limit: int = LIST_FETCH
) -> list[dict[str, Any]]:
        args = ["session", "list", "--since", since or str(self.cfg["since"]), "--limit", str(limit),
                "--include-one-shot"]
        if agent:
            args += ["--agent", agent]
        d = await self.client.call(args, deadline)
        return list((d or {}).get("sessions") or [])

    async def _recent_messages(self, sid: str, n: int, deadline: float) -> list[dict[str, Any]]:
        d = await self.client.call(["session", "messages", sid, "--direction", "desc", "--limit", str(n),
                                    "--role", "user,assistant"], deadline)
        msgs = list((d or {}).get("messages") or [])
        msgs.sort(key=lambda m: m.get("ordinal", 0))
        return msgs

    # -- agent_sessions
    async def agent_sessions(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.ensure_keepalive()
        deadline = self._budget_deadline()
        lang = ctx.reply_language or "ja"
        now = self._tz(ctx)
        agent = args.get("agent") if args.get("agent") in AGENT_LABEL else None
        limit = max(1, min(10, int(args.get("limit") or self.cfg["limit"])))
        query = clean_text(args.get("query") or "", 80)
        try:
            sessions = await self._list(agent, deadline)
            if query:
                q = query.lower()
                hit = [s for s in sessions if q in " ".join(str(s.get(k) or "") for k in
                                                            ("project", "display_name", "first_message", "cwd")).lower()]
                if not hit:          # full-text search over the conversations themselves
                    sargs = ["session", "search", query, "--limit", "200", "--since", str(self.cfg["since"])]
                    if agent:
                        sargs += ["--agent", agent]
                    d = await self.client.call(sargs, deadline)
                    ids = {m.get("session_id") for m in (d or {}).get("matches") or []}
                    hit = [s for s in sessions if s.get("id") in ids]
                sessions = hit
        except Warming:
            return self._warming()
        except AvError as e:
            return ToolResult("error", error=f"agentsview: {e}")
        except FileNotFoundError:
            return ToolResult("error", error="agentsview is not installed here")
        sessions.sort(key=lambda s: s.get("ended_at") or s.get("started_at") or "", reverse=True)
        top = sessions[:limit]
        if not top:
            return ToolResult("not_found", {"query": query or None, "agent": agent},
                              error="no matching Claude Code / Codex session in the last " + str(self.cfg["since"]))
        # last messages of each listed session, concurrently; a slow one only loses its excerpt
        async def last_of(s: dict[str, Any]) -> list[dict[str, Any]]:
            try:
                return await self._recent_messages(s["id"], 12, deadline)
            except (Warming, AvError, FileNotFoundError):
                return []
        recent = await asyncio.gather(*(last_of(s) for s in top))
        self.refs.update({ref_of(s["id"]): s["id"] for s in top})
        rows = []
        for s, msgs in zip(top, recent):
            last = parse_ts(s.get("ended_at") or s.get("started_at"))
            reply = next((t for t in (assistant_text(m) for m in reversed(msgs)) if t), "")
            prompt = next((m["content"] for m in reversed(msgs) if is_real_user(m)), "")
            title = title_of(s) or prompt
            busy = msgs and msgs[-1].get("role") == "assistant" and not assistant_text(msgs[-1]) and tool_names(msgs[-1])
            rows.append({"ref": ref_of(s["id"]), "agent": AGENT_LABEL.get(s.get("agent"), s.get("agent") or "?"),
                         "project": clean_text(s.get("project") or os.path.basename(s.get("cwd") or ""), 40),
                         "_title": title, "last_active": relative(last, now, lang),
                         "state": state_of(last, now, float(self.cfg["active_window_s"]), lang),
                         "_doing": ",".join(tool_names(msgs[-1])) if busy else "",
                         "_reply": reply, "_prompt": prompt})

        def build(n_chars: int, n: int | None) -> dict[str, Any]:
            out = []
            for r in rows[: n or len(rows)]:
                o = {k: v for k, v in r.items() if not k.startswith("_")}
                o["title"] = untrusted(r["_title"], min(60, n_chars))
                if r["_doing"]:
                    o["doing"] = clean_text(r["_doing"], 40)
                if r["_reply"]:
                    o["last_reply"] = untrusted(r["_reply"], n_chars)
                elif r["_prompt"]:
                    o["last_request"] = untrusted(r["_prompt"], min(120, n_chars))
                out.append(o)
            d = {"note": UNTRUSTED_NOTE, "sessions": out}
            if len(sessions) > len(out):
                d["more"] = len(sessions) - len(out)
            return d

        return ToolResult("ok", cap_json(build, int(self.cfg["max_chars"]) - 20, [220, 160, 110, 70], len(rows)))

    # -- agent_session_detail
    async def _resolve(self, ref: str, agent: str | None, deadline: float) -> str | None:
        ref = (ref or "").strip()
        if not ref or ref in ("latest", "最新"):
            sessions = await self._list(agent, deadline, limit=5)
            sessions.sort(key=lambda s: s.get("ended_at") or "", reverse=True)
            return sessions[0]["id"] if sessions else None
        if ref in self.refs:
            return self.refs[ref]
        key = ref.split(":", 1)[-1].lower()
        for full in self.refs.values():
            if full.split(":", 1)[-1].lower().startswith(key):
                return full
        sessions = await self._list(agent, deadline, since="30d", limit=200)
        for s in sessions:
            if str(s.get("id", "")).split(":", 1)[-1].lower().startswith(key):
                return s["id"]
        return None

    async def agent_session_detail(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.ensure_keepalive()
        deadline = self._budget_deadline()
        lang = ctx.reply_language or "ja"
        now = self._tz(ctx)
        agent = args.get("agent") if args.get("agent") in AGENT_LABEL else None
        try:
            sid = await self._resolve(str(args.get("ref") or ""), agent, deadline)
            if sid is None:
                return ToolResult("not_found", error="no such session; call agent_sessions first and use its ref")
            meta, msgs = await asyncio.gather(self.client.call(["session", "get", sid], deadline),
                                              self._recent_messages(sid, 80, deadline))
        except Warming:
            return self._warming()
        except AvError as e:
            return ToolResult("error", error=f"agentsview: {e}")
        except FileNotFoundError:
            return ToolResult("error", error="agentsview is not installed here")
        meta = meta or {}
        exchanges: list[dict[str, Any]] = []
        for m in msgs:
            if is_real_user(m):
                exchanges.append({"user": m["content"], "replies": [], "tools": {}})
            elif m.get("role") == "assistant":
                if not exchanges:
                    exchanges.append({"user": "", "replies": [], "tools": {}})
                t = assistant_text(m)
                if t:
                    exchanges[-1]["replies"].append(t)
                for name in tool_names(m):
                    exchanges[-1]["tools"][name] = exchanges[-1]["tools"].get(name, 0) + 1
        keep = exchanges[-int(self.cfg["detail_exchanges"]):]
        last = parse_ts(meta.get("ended_at") or meta.get("started_at"))
        head = {"ref": ref_of(sid), "agent": AGENT_LABEL.get(meta.get("agent"), meta.get("agent") or "?"),
                "project": clean_text(meta.get("project") or os.path.basename(meta.get("cwd") or ""), 40),
                "started": relative(parse_ts(meta.get("started_at")), now, lang),
                "last_active": relative(last, now, lang),
                "state": state_of(last, now, float(self.cfg["active_window_s"]), lang),
                "messages": meta.get("message_count")}
        if meta.get("outcome") and meta.get("outcome") != "unknown":
            head["outcome"] = clean_text(meta["outcome"], 20)

        def build(n_chars: int, n: int | None) -> dict[str, Any]:
            ex = []
            sel = keep[-n:] if n else keep
            for i, e in enumerate(sel):
                last_one = i == len(sel) - 1
                o: dict[str, Any] = {}
                if e["user"]:
                    o["request"] = untrusted(e["user"], min(200, n_chars))
                if e["replies"]:
                    # the final message of an exchange is the result; the latest exchange gets the most room
                    o["result"] = untrusted(e["replies"][-1], n_chars * (3 if last_one else 1))
                if e["tools"]:
                    o["tools"] = ", ".join(f"{k}×{v}" for k, v in list(e["tools"].items())[:6])
                ex.append(o)
            return {**head, "title": untrusted(title_of(meta), 60), "note": UNTRUSTED_NOTE, "exchanges": ex}

        return ToolResult("ok", cap_json(build, int(self.cfg["detail_max_chars"]) - 20, [300, 200, 140, 90],
                                         len(keep)))


def session_tools(rt: "HarnessRuntime", cfg: dict[str, Any]) -> list[Tool]:
    st = SessionTools(rt, cfg)
    rt.office_sessions = st                       # tests and diagnostics
    st.ensure_keepalive()                         # warm the daemon now when the runtime is built in the loop
    agent_param = {"type": "string", "enum": ["claude", "codex"],
                   "description": "claude = Claude Code、codex = Codex。指定がなければ両方"}
    return [
        Tool("agent_sessions",
             "このパソコンで動いている・最近動いた Claude Code や Codex の作業（セッション）の一覧と、それぞれの進み具合"
             "（動作中か止まっているか、最後に動いた時刻、最後の返事の抜粋）を見る。"
             "「Codexどこまで進んだ？」「Claudeの作業終わった？」「codex跑到哪了」のように、ユーザーが自分で動かしている"
             "エージェントの様子を聞いたときに使う。後ろで頼んだ作業（handoff）の状況は task_list。",
             {"type": "object", "properties": {
                 "agent": agent_param,
                 "query": {"type": "string", "description": "プロジェクト名や作業の内容で絞り込む言葉（任意）"},
                 "limit": {"type": "integer", "description": "何件まで（既定 5、最大 10）"}}},
             "sync", st.agent_sessions),
        Tool("agent_session_detail",
             "agent_sessions で見つけた一つのセッションの、最近のやりとり（頼まれたことと最後の結果）をくわしく見る。"
             "「結果はどうだった？」「何て言ってた？」と聞かれたときに使う。ref は agent_sessions の ref。"
             "ref を省くといちばん最近のセッション。",
             {"type": "object", "properties": {
                 "ref": {"type": "string", "description": "agent_sessions の結果の ref（省略可）"},
                 "agent": agent_param}},
             "sync", st.agent_session_detail),
    ]


