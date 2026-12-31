"""Background-agent tools: ``handoff``, ``task_list``, ``task_stop``, ``respond_permission``.

``handoff`` creates a ledger task and returns a receipt at once; the agent session is created lazily in the
background (a real Claude Code session takes about 3.4 s) and the prompt is sent there. Results come back from
the runtime's event pump as ``task_result`` notifications; permission requests as ``permission`` notifications.
``respond_permission`` is valid only in a real user turn and must name a pending request id; it is single use
(the backend's broker resolves a request exactly once and only ever picks one-time options).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from alicization.harness.tools import Receipt, Tool, ToolContext, ToolResult

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime


TASK_STOP_DESCRIPTION = "ユーザーに頼まれたときだけ、後ろで動いている作業を一つ止める。"
# stale_results.explicit_cancel (measured with HARNESS_RULES' explicit-cancel line, see harness/notifications.py)
TASK_STOP_DESCRIPTION_EXPLICIT = ("ユーザーが頼みごとを取り消したとき（「もういい」「調べなくていい」「不用查了」など）に、"
                                  "その調べものや作業を止める。結果がもう出ていても、まだ伝えていなければ伝えるのをやめる。")


def agent_tools(rt: "HarnessRuntime") -> list[Tool]:
    host = getattr(rt, "agent_host", None)

    async def handoff(args: dict[str, Any], ctx: ToolContext) -> Receipt | ToolResult:
        if not ctx.real_user_turn:
            return ToolResult("rejected", error="only a real user request can start background work")
        deliverable = args.get("deliverable")
        if deliverable is not None:
            # harness/canvas: pages shown live. Never reached without controller.harness.canvas (no such argument)
            if not getattr(rt, "canvas_on", False):
                return ToolResult("rejected", error="the canvas is not enabled here")
            from alicization.harness.canvas.tools import asked_first, asked_first_result
            if asked_first(ctx, args):
                return asked_first_result()      # the reply just asked the user something: wait for the answer
        instruction = args["instruction"].strip()
        heard = (ctx.user_text or "").strip()
        # Optional overlay-only recent user utterance context (default 0 so desk.yaml stays byte-identical).
        bg_cfg = getattr(rt, "background_agents_cfg", None) or {}
        recent_n = int(bg_cfg.get("handoff_recent_turns") or 0)
        if recent_n > 0:
            prev_utts = [
                u.strip()
                for u in (getattr(rt, "_user_texts", None) or [])
                if isinstance(u, str) and u.strip() and u.strip() != heard
            ][-recent_n:]
            if prev_utts:
                from alicization.harness.backends import describe as _desc
                ctx_lines = "\n".join(f"- {_desc.one_line(_desc.redact(u))[:200]}" for u in prev_utts)
                instruction = f"（直近のユーザー発話の文脈：\n{ctx_lines}\n）\n\n{instruction}"
        if heard and heard not in instruction:
            # The reply model's summary can drop details (desk acceptance: 「…desk-20261111 の STATE.md」 became
            # 「state.md の最後の行」); the agent also gets what the user actually said (speech recognition).
            instruction += f"\n\n（ユーザーの発話そのまま・音声認識なので表記ゆれあり：{heard[:400]}）"
        # harness/canvas: the task list is on the user's screen, so a task without a title is named by the request
        # itself, not by what was put around it above for the agent
        named = args["instruction"].strip() if getattr(rt, "canvas_on", False) else instruction
        title = (args.get("title") or named).strip()[:60]
        if host is not None:
            batch_id = f"{ctx.session_id}:{ctx.turn_id}" if (ctx.session_id and ctx.turn_id) else ctx.turn_id
            r = host.submit_handoff(
                rt.user_id,
                instruction,
                title=title,
                backend_name=args.get("backend"),
                task_id=args.get("task_id"),
                replace=bool(args.get("replace", False)),
                origin_turn=ctx.turn_id,
                origin_session=ctx.session_id,
                batch_id=batch_id,
                **({"deliverable": deliverable} if deliverable is not None else {}),
                # harness/canvas: a change to a canvas takes along what the user was looking at when they asked,
                # and the request alone (the board shows that, not the earlier turns put in front of it above)
                **({"screen": rt.canvas_session.state, "asked": args["instruction"].strip()} if args.get("task_id")
                   and getattr(rt, "canvas_session", None) is not None else {}),
)
            st = r.get("status")
            if st in ("accepted", "queued"):
                if args.get("task_id") and r.get("canvas_id") and getattr(rt, "canvas_session", None) is not None:
                    rt.canvas_session.follow(str(r["canvas_id"]))     # the screen turns to the page this brings
                return Receipt(str(r["task_id"]), st, note=str(r.get("note") or ""),
                               **({"extra": {"canvas_id": str(r["canvas_id"])}} if r.get("canvas_id") else {}))
            return ToolResult(str(st or "error"), {k: v for k, v in r.items() if k not in ("status", "error")},
                              error=r.get("error"))
        if deliverable is not None:
            return ToolResult("rejected", error="a canvas needs the background agent host")
        task_id = rt.ledger.create("agent", title, status="queued", backend=getattr(rt.backend, "name", ""))
        rt.spawn(rt.run_handoff(task_id, instruction))
        return Receipt(task_id, "accepted", note="the result will arrive later as a notification")

    async def task_list(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if getattr(rt, "canvas_session", None) is not None:
            rt.canvas_session.progress_asked()       # harness/canvas: the answer to this is a progress report
        if host is not None:
            tid = args.get("task_id")
            inc = bool(args.get("include_finished"))
            det = bool(args.get("detail"))
            if tid:
                snap = host.task_snapshot(rt.user_id, task_id=str(tid), detail=det)
                if snap.get("status") == "ok":
                    return ToolResult("ok", snap)
                # Fall back to local ledger (e.g. web_search task)
                lt = rt.ledger.get(str(tid))
                if lt is not None:
                    return ToolResult("ok", {"task": lt.to_dict(detail=det)})
                return ToolResult("not_found", {"task_id": str(tid)}, error=f"unknown task_id {tid!r}")
            snap = host.task_snapshot(rt.user_id, include_finished=inc, detail=det)
            local_tasks = [
                {"task_id": t.task_id, "title": t.title, "status": t.status, "summary": t.summary[:160]}
                for t in rt.ledger.tasks(active_only=not inc)
                if t.kind != "agent"
            ][-5:]
            tasks = (snap.get("tasks") or []) + local_tasks
            return ToolResult("ok", {
                "backends": snap.get("backends") or [],
                "tasks": tasks[-10:],
                "pending_permissions": snap.get("pending_permissions") or [],
            })
        tasks = [{"task_id": t.task_id, "title": t.title, "status": t.status, "summary": t.summary[:160]}
                 for t in rt.ledger.tasks(active_only=not args.get("include_finished"))][-10:]
        perms = [{"request_id": p.request_id, "task_id": p.task_id, "action": p.title[:160]}
                 for p in rt.permissions.values()]
        return ToolResult("ok", {"tasks": tasks, "pending_permissions": perms})

    async def task_stop(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if not ctx.real_user_turn:
            return ToolResult("rejected", error="only a real user request can stop work")
        r = await rt.stop_task(args["task_id"], source="voice")
        status = r.pop("status")
        # stopping: the backend acknowledged; dismissed: finished, its unannounced result withdrawn (stale_results)
        return ToolResult(status if status not in ("stopping", "dismissed") else "ok", {"result": status, **r})

    async def respond_permission(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        r = await rt.resolve_permission(args["request_id"], args["decision"], source="voice", ctx=ctx)
        status = r.pop("status")
        return ToolResult("ok" if status == "delivered" else status, r, error=r.pop("error", None))

    task_list_props: dict[str, Any] = {"include_finished": {"type": "boolean"}}
    if host is not None:
        task_list_props.update({
            "task_id": {"type": "string", "description": "特定のタスクの詳しい進捗や結論を見るときに指定"},
            "detail": {"type": "boolean", "description": "完了したタスクの詳しい結論本文を取るとき true"},
        })

    tools = [
        Tool("task_list", "後ろで動いている調べものや作業と、許可待ちの操作の一覧を見る。",
             {"type": "object", "properties": task_list_props}, "sync", task_list),
        Tool("task_stop", (TASK_STOP_DESCRIPTION_EXPLICIT if (getattr(rt, "stale_cfg", None) or {}).get("explicit_cancel")
                          else TASK_STOP_DESCRIPTION),
             {"type": "object", "properties": {"task_id": {"type": "string", "minLength": 1}},
              "required": ["task_id"]}, "sync", task_stop),
    ]
    if rt.backend is not None or host is not None:
        handoff_props: dict[str, Any] = {
            "instruction": {"type": "string", "minLength": 1,
                            "description": "エージェントへの具体的な依頼文。ユーザーが言ったフォルダ名・ファイル名・条件は省かずに書く"},
            "title": {"type": "string", "description": "画面に出す短い題名"},
        }
        if host is not None:
            avail = host.available_backends(rt.user_id)
            bprop: dict[str, Any] = {"type": "string", "description": "使うエージェント（指定がなければ既定）"}
            if avail:
                bprop["enum"] = avail
            handoff_props["backend"] = bprop
            handoff_props["task_id"] = {"type": "string", "description": "既存タスクと同じセッションに追加・修正するとき指定"}
            handoff_props["replace"] = {"type": "boolean", "description": "動いている手順を止めて新しい条件に差し替えるとき true"}
            if getattr(rt, "canvas_on", False):
                handoff_props["deliverable"] = {"type": "string", "enum": ["canvas"],
                                                "description": "画面に出すページ（スライド・図解）を作るとき canvas"}
        tools[:0] = [Tool(
            "handoff",
            "コードを書く、ファイルを調べる、深く調べるなど時間のかかる作業を、後ろで動くエージェント（Claude Code など）に頼む。"
            "受付だけがすぐ返り、結果はあとで [NOTIFICATION] として届く。",
            {"type": "object", "properties": handoff_props, "required": ["instruction"]},
            "async", handoff)]
        tools.append(Tool(
            "respond_permission",
            "後ろの作業の許可リクエストに、ユーザー本人が今「いいよ」か「だめ」と答えたときだけ使う。"
            "request_id は許可の知らせか task_list にあるものを使う。知らせが来ただけでは呼ばない。",
            {"type": "object", "properties": {
                "request_id": {"type": "string", "minLength": 1},
                "decision": {"type": "string", "enum": ["allow", "deny"]}},
             "required": ["request_id", "decision"]},
            "sync", respond_permission))
    return tools
