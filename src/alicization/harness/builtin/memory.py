"""``memory_save`` / ``memory_search`` against the plan's ``MemoryStore`` (offered only when a store exists).

The store is the memory-and-persona package's; this file only needs ``save(fact, source)`` and
``search(query, k, budget_ms)`` (sync or async). Search hits may be strings, dicts with ``text`` / ``fact``, or
objects with such an attribute; they are reduced to short strings for the model.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from typing import TYPE_CHECKING, Any

from alicization.harness.tools import Tool, ToolContext, ToolResult

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime


def _hit_text(h: Any) -> str:
    if isinstance(h, str):
        return h
    if isinstance(h, dict):
        return str(h.get("text") or h.get("fact") or h.get("content") or "")
    return str(getattr(h, "text", None) or getattr(h, "fact", None) or h)


def memory_tools(rt: "HarnessRuntime") -> list[Tool]:
    if rt.memory is None:
        return []
    v2 = bool(getattr(rt.cfg, "memory_v2_tools", False))

    async def memory_save(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if not ctx.real_user_turn:
            return ToolResult("rejected", error="memory changes only from a real user turn")
        rt.note_memory_write()       # the conversation now belongs to this user id (no switching afterwards)
        if hasattr(rt, "notes_snapshot_ready"):
            await rt.notes_snapshot_ready(1.0)   # session notes: the memory as the conversation began is read first
        from alicization.harness.runtime import _accepts
        fn = rt.memory.save
        kw: dict[str, Any] = {"source": f"voice:{ctx.session_id}:{ctx.turn_id}"}
        if v2:
            from alicization.harness.memory import gate as G
            from alicization.harness.memory import text as T
            if args.get("key") and _accepts(fn, "key"):
                kw["key"] = str(args["key"]).strip()
            if args.get("kind") in ("fact", "near") and _accepts(fn, "kind"):
                kw["kind"] = args["kind"]
            elif args.get("date") and _accepts(fn, "kind"):
                kw["kind"] = "near"
            turn_txt = (ctx.turn_text or ctx.user_text or "").strip()
            # Distinguish explicit user "remember this" from unsolicited auto-saves so session-end consolidation
            # can refine sloppy auto-saves (e.g. relative dates) without self-blocking.
            origin = "explicit" if (not turn_txt or G.has_explicit_remember_intent(turn_txt)) else "auto"
            if _accepts(fn, "origin"):
                kw["origin"] = origin
            if _accepts(fn, "asserted_ts") and ctx.now is not None:
                kw["asserted_ts"] = ctx.now.timestamp()
            # Guard against LLM mental-math date errors ("下周六" computed as this Saturday): when the user turn
            # carries an unambiguous relative date gloss and no explicit M月D日/YYYY-MM-DD, use the deterministic date.
            raw_date = str(args.get("date") or "").strip() or None
            if turn_txt and ctx.now is not None:
                norm_t = T.normalize(turn_txt)
                has_explicit_date = bool(T._YMD.search(norm_t) or T._MD.search(norm_t))
                if not has_explicit_date:
                    glosses = T.date_glosses(turn_txt, ctx.now.date())
                    if len(glosses) == 1:
                        raw_date = glosses[0][1].isoformat()
                        if _accepts(fn, "kind") and kw.get("kind") is None and args.get("date"):
                            kw["kind"] = "near"
                    elif len(glosses) > 1 and origin == "auto":
                        raw_date = None   # let full-context consolidation resolve multi-date turns
            if raw_date and _accepts(fn, "event_date"):
                kw["event_date"] = raw_date
            if _accepts(fn, "session_id"):
                kw["session_id"] = ctx.session_id
            if getattr(rt, "persona_id", None) and _accepts(fn, "persona_id"):
                kw["persona_id"] = rt.persona_id
        # Check for external destructive memory changes BEFORE saving so sync_memory_fingerprint()
        # never masks a prior cross-store forget (keeping SessionNotes & retrieved caches consistent).
        if hasattr(rt, "_check_external_memory_change"):
            rt._check_external_memory_change()
        r = fn(args["fact"].strip()[:300], **kw)
        if inspect.isawaitable(r):
            r = await r
        if hasattr(rt, "sync_memory_fingerprint"):
            dest_unchanged = not (isinstance(r, dict) and r.get("superseded"))
            rt.sync_memory_fingerprint(expect_dest_unchanged=dest_unchanged)
        if v2:
            if isinstance(r, dict) and r.get("status") == "saved" and getattr(rt, "notes", None) is not None:
                rt.notes.apply_external("save", text=r.get("text") or args["fact"].strip()[:200],
                                        kind=r.get("kind") or kw.get("kind") or "fact",
                                        key=r.get("key") or kw.get("key") or "other",
                                        event_date=r.get("event_date") or kw.get("event_date"))
            # Refresh preload immediately so the very next turn sees the newly saved fact (no read-after-write lag).
            rt.refresh_memory()
            if isinstance(r, dict):
                if r.get("status") == "rejected":
                    return ToolResult("rejected", error=str(r.get("reason") or "rejected"))
                return ToolResult("ok", {"saved": r.get("status") == "saved", "status": r.get("status"),
                                         **({"id": r["id"]} if r.get("id") else {}),
                                         **({"superseded": True} if r.get("superseded") else {})})
        return ToolResult("ok", {"saved": True})

    async def memory_forget(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if not ctx.real_user_turn:
            return ToolResult("rejected", error="memory changes only from a real user turn")
        if not hasattr(rt.memory, "forget"):
            return ToolResult("rejected", error="memory store does not support forget")
        from alicization.harness.memory import gate as G
        turn_txt = (ctx.turn_text or ctx.user_text or "").strip()
        if turn_txt and not G.has_explicit_forget_intent(turn_txt):
            return ToolResult("needs_user_request", {"status": "needs_user_request", "forgotten": 0},
                              error="confirm with the user before deleting memories")
        rt.note_memory_write()
        from alicization.harness.runtime import _accepts
        fn = rt.memory.forget
        kw: dict[str, Any] = {}
        if _accepts(fn, "session_id"):
            kw["session_id"] = ctx.session_id
        if args.get("ids") and _accepts(fn, "ids"):
            kw["ids"] = list(args["ids"])
        if hasattr(rt, "_memory_persona_kw"):
            kw.update(rt._memory_persona_kw(fn, scoped=True))
        cancel_ev = threading.Event()
        if _accepts(fn, "cancel_event"):
            kw["cancel_event"] = cancel_ev
        try:
            r = fn(str(args.get("query") or "").strip()[:200], **kw)
            if inspect.isawaitable(r):
                r = await r
        except asyncio.CancelledError:
            cancel_ev.set()
            raise
        if isinstance(r, dict):
            st_str = str(r.get("status") or "not_found")
            if st_str == "forgotten":
                if getattr(rt, "notes", None) is not None:
                    rt.notes.apply_external("forget", refs=r.get("refs") or [],
                                            texts=r.get("texts") or r.get("forgotten") or [])
                if hasattr(rt, "sync_memory_fingerprint"):
                    rt.sync_memory_fingerprint()
                rt.refresh_memory()
                return ToolResult("ok", {"forgotten": int(r.get("count") or 0),
                                         "status": "forgotten",
                                         "items": list(r.get("forgotten") or [])[:5]})
            if st_str == "ambiguous":
                return ToolResult("ambiguous", {"forgotten": 0, "status": "ambiguous",
                                                "candidates": list(r.get("candidates") or [])[:5]})
            return ToolResult(st_str, {"forgotten": 0, "status": st_str, "items": []})
        rt.refresh_memory()
        return ToolResult("ok", {"forgotten": 1, "status": "forgotten"})

    async def memory_search(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        budget_ms = int(rt.cfg.sync_budget_s * 800)
        fn = rt.memory.search
        notes = getattr(rt, "notes", None)
        from alicization.harness.runtime import _accepts
        refs_on = notes is not None and _accepts(fn, "with_refs")
        kw: dict[str, Any] = {"with_refs": True} if refs_on else {}
        if _accepts(fn, "language") and getattr(ctx, "reply_language", None):
            kw["language"] = ctx.reply_language
        if v2 and _accepts(fn, "include_transient"):
            kw["include_transient"] = True
        if v2 and _accepts(fn, "include_archive"):
            kw["include_archive"] = True
        if hasattr(rt, "_memory_persona_kw"):
            kw.update(rt._memory_persona_kw(fn, scoped=True))
        r = fn(args["query"], k=int(args.get("k") or 3), budget_ms=budget_ms, **rt._memory_name_kw(fn), **kw)
        if inspect.isawaitable(r):
            r = await r
        if refs_on:
            bad = notes.invalid_refs()       # session notes: not what this conversation says no longer holds
            r = [t for k_, i_, t in (r or []) if (k_, i_) not in bad]
        hits = [t[:200] for t in (_hit_text(h) for h in (r or [])) if t][:5]
        if v2 and notes is not None and hasattr(notes, "related"):
            lang = getattr(ctx, "reply_language", None) or "zh"
            n_prefix = {"zh": "（本次对话）", "ja": "（この会話）", "en": "(this conversation) "}.get(lang, "（本次对话）")
            from alicization.harness.memory import text as T
            seen_norm = {T.normalize(x) for x in hits}
            note_hits: list[str] = []
            for nh in notes.related(args["query"], lang, limit=2):
                n_norm = T.normalize(nh)
                if n_norm and n_norm not in seen_norm:
                    seen_norm.add(n_norm)
                    note_hits.append(f"{n_prefix}{nh}"[:200])
            if note_hits:
                hits = (note_hits + hits)[:5]
        return ToolResult("ok", {"results": hits})

    desc = dict((getattr(rt.cfg, "memory_parts", None) or {}).get("tool_descriptions") or {})   # {} = the built-in text
    if v2:
        from alicization.harness.memory.consolidate import FACT_KEYS
        save_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "minLength": 1, "description": "覚える事実や予定を一文で"},
                "key": {"type": "string", "enum": list(FACT_KEYS),
                        "description": "プロフィールの分類（name/address/residence/occupation/likes等、任意）"},
                "kind": {"type": "string", "enum": ["fact", "near"],
                         "description": "長期プロフィール(fact)か近いうちの予定(near)か（任意）"},
                "date": {"type": "string", "description": "予定の日付 YYYY-MM-DD（任意）"},
            },
            "required": ["fact"],
        }
    else:
        save_schema = {
            "type": "object",
            "properties": {"fact": {"type": "string", "minLength": 1, "description": "覚える事実を一文で"}},
            "required": ["fact"],
        }
    default_save_desc = (
        "ユーザーが『覚えておいて』『メモして』と明示的に頼んだとき、または大事な予定・訂正を今すぐ残す必要があるときだけ呼ぶ"
        "（雑談のたびに呼ぶ必要はない）。"
        if v2 else "ユーザーが覚えておいてほしいと言ったこと、またはユーザー自身についての大事な事実を一つ覚える。"
)
    tools = [
        Tool("memory_save", desc.get("memory_save") or default_save_desc,
             save_schema, "sync", memory_save),
        Tool("memory_search", desc.get("memory_search") or "以前の会話でユーザーについて覚えたことを探す。",
             {"type": "object", "properties": {"query": {"type": "string", "minLength": 1},
                                               "k": {"type": "integer"}},
              "required": ["query"]}, "sync", memory_search),
    ]
    if v2 and hasattr(rt.memory, "forget"):
        tools.append(Tool(
            "memory_forget",
            desc.get("memory_forget") or "ユーザーが忘れてほしい・削除してほしいと言った記憶や、もう終わった予定を忘れる。",
            {"type": "object",
             "properties": {
                 "query": {"type": "string", "minLength": 1, "description": "忘れてほしい内容のキーワードや一文"},
                 "ids": {"type": "array", "items": {"type": "string"},
                         "description": "確認後の対象ID（例: [\"F3\"]、任意）"},
             },
             "required": ["query"]},
            "sync", memory_forget,
))
    return tools
