"""``web_search`` (async): search, extract one short dated fact, announce it later as a ``search_result``.

Wraps ``brain.delegate.web_lookup``. Only the extracted fact (already cleaned of URLs and brackets by the
delegate) reaches the model; raw snippets never do. The extraction model is chosen by config:

* ``web_search.llm: {base_url, model, api_key_env, extra_body, temperature, timeout_s}`` or ``{preset: ...}`` -
  any OpenAI-compatible endpoint (local vLLM Qwen3.8-27B or DeepSeek API), via the harness's utility
  LLM client ``harness.llm.PromptChat`` (the same client memory consolidation uses);
* ``web_search.chat: "module:callable"`` with ``PromptChat``'s ``(prompt, max_tokens=200, timeout=20)`` signature.

``web_search.extract_prompt`` (``v1`` default / ``v2``) and ``web_search.broaden`` (``off`` default / ``rule`` /
``llm``) are passed to ``web_lookup`` (see there). ``web_search.backends`` / ``web_search.fallback_backends`` pick the sources of the two tiers (defaults in
``brain.delegate``: DeepSeek Search API + Google News, then Yahoo! JAPAN + Bing; an empty ``fallback_backends``
list turns the fallback tier off); ``web_search.search_api: {base_url, api_key_env, count}`` configures the
DeepSeek Search API backend (the key itself only ever comes from the environment). Each finished lookup leaves
``lookup_diagnostics`` on its ledger row (``meta["lookup"]``), which ``harness.tasks`` carries into the session
event log; the notification payload the model sees does not include it.

``HarnessRuntime(web_lookup=...)`` replaces the whole lookup (tests). The quick path lives here; the deep path
(a background agent with its own search) is ``handoff``.
"""

from __future__ import annotations

import asyncio
import functools
from typing import TYPE_CHECKING, Any

from alicization.harness.tools import Receipt, Tool, ToolContext, ToolResult

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime


BACKENDS = ("classic", "grounded")
CURRENCY_MODES = ("off", "reply")


def _default_lookup(rt: "HarnessRuntime"):
    """The ``web_search`` lookup: ``web_search.backend`` ``classic`` (absent: V22 as it was) or ``grounded``
    (``brain.grounded``: a model that searches by itself, with the classic lookup as its fallback)."""
    ws = rt.cfg.web_search
    backend = ws.get("backend", "classic")
    if backend not in BACKENDS:
        raise ValueError(f"web_search.backend: {backend!r} (allowed: {list(BACKENDS)})")
    classic = _classic_lookup(rt)
    from alicization.brain.grounded import check_config, make_grounded_lookup
    if backend == "classic":
        if ws.get("grounded") is not None:
            check_config(ws.get("grounded"))     # kept ready for backend: grounded (one line to switch): still checked
        return classic
    cfg = check_config(ws.get("grounded"))
    # the host for the foreground counting (harness/llm_gate.py); with base_url_env the variable's value (read now:
    # counting only - the call itself reads it again), never logged
    import os
    host = cfg["base_url"] or os.environ.get(cfg.get("base_url_env") or "", "") or "grounded-search"
    return make_grounded_lookup(cfg, classic, wrap=lambda call: _foreground(call, host))


def _classic_lookup(rt: "HarnessRuntime"):
    from alicization.brain import delegate
    ws = rt.cfg.web_search
    kw: dict[str, Any] = {}
    if ws.get("llm") and ws.get("chat"):
        raise ValueError("web_search: set either llm or chat, not both")
    if ws.get("llm"):
        from alicization.harness.llm import PromptChat
        kw["chat"] = PromptChat(ws["llm"] if isinstance(ws["llm"], str) else dict(ws["llm"]))
    elif ws.get("chat"):
        from alicization.harness.runtime import load_factory
        kw["chat"] = load_factory(ws["chat"])
    if ws.get("backends"):
        kw["backends"] = tuple(ws["backends"])
    if ws.get("fallback_backends") is not None:      # an explicit empty list turns the fallback tier off
        kw["fallback_backends"] = tuple(ws["fallback_backends"])
    # searchfix (2026-11-19): extraction prompt variant and the broader second search; absent = v1 / off (as before)
    if ws.get("extract_prompt") is not None:
        if ws["extract_prompt"] not in delegate.EXTRACT_VARIANTS:
            raise ValueError(f"web_search.extract_prompt: {ws['extract_prompt']!r} (allowed: {sorted(delegate.EXTRACT_VARIANTS)})")
        kw["extract_prompt"] = ws["extract_prompt"]
    if ws.get("broaden") is not None:
        mode = "off" if ws["broaden"] is False else ws["broaden"]
        if mode not in delegate.BROADEN_MODES:
            raise ValueError(f"web_search.broaden: {ws['broaden']!r} (allowed: {list(delegate.BROADEN_MODES)})")
        kw["broaden"] = mode
    if ws.get("search_api"):
        api = dict(ws["search_api"])
        unknown = set(api) - set(delegate.SEARCH_API_DEFAULTS)
        if unknown:      # e.g. a literal api_key: keys come from the environment variable named by api_key_env
            raise ValueError(f"web_search.search_api: unknown keys {sorted(unknown)} (allowed: base_url, api_key_env, count)")
        kw["search_api"] = api
    # The DeepSeek Search API request counts as a foreground call of its host (harness/llm_gate.py: the memory's
    # background calls yield to it). Same backend as web_lookup would build; the counting changes no request.
    api = kw.get("search_api")   # kept in kw too (web_lookup ignores it when backend_fns has "deepseek")
    base = (delegate.make_deepseek_search(**{**delegate.SEARCH_API_DEFAULTS, **api}) if api is not None
            else delegate.BACKENDS["deepseek"])
    kw["backend_fns"] = {**delegate.BACKENDS, "deepseek": _foreground(base, (api or {}).get(
        "base_url", delegate.SEARCH_API_DEFAULTS["base_url"]))}
    # web_search.currency (2026-11-19): off (absent: as before) | reply - a price query without a currency word is
    # searched with the reply language's currency (brain/delegate.with_currency_word) and extraction v3 prefers it
    mode = ws.get("currency", "off")
    mode = "off" if mode in (None, False) else mode
    if mode not in CURRENCY_MODES:
        raise ValueError(f"web_search.currency: {ws.get('currency')!r} (allowed: {list(CURRENCY_MODES)})")
    if mode == "off":
        return functools.partial(delegate.web_lookup, **kw)
    inner = functools.partial(delegate.web_lookup, **kw)

    def lookup(question: str, now: Any, timeout_s: float = 8.0, reply_language: str | None = None, **k: Any) -> Any:
        return inner(question, now, timeout_s=timeout_s, currency=delegate.currency_for(reply_language), **k)
    lookup.takes_reply_language = True      # run_search passes the conversation's reply language
    return lookup


def _foreground(fn, url: str):
    from alicization.harness.llm_gate import host_of, safe_enter, safe_exit
    host = host_of(url)

    def search(*a, **k):
        tok = safe_enter(host)
        try:
            return fn(*a, **k)
        finally:
            safe_exit(tok)
    return search


def lookup_diagnostics(r: Any) -> dict[str, Any]:
    """What one lookup did, for the task ledger (and so the session event log): the query actually sent, each
    backend's count / timeout / error, the fallback tier's outcome, stage timings and the status. Never shown to
    the model."""
    detail = getattr(r, "detail", None) or {}
    d: dict[str, Any] = {"status": getattr(r, "status", "error"), "query": getattr(r, "query", ""),
                         "backend": getattr(r, "backend", ""), "backends": dict(detail.get("backends") or {}),
                         "fallback": detail.get("fallback", ""),
                         "timing_ms": {k: round(v) for k, v in (getattr(r, "timing", None) or {}).items()
                                       if isinstance(v, (int, float))},
                         "latency_ms": round(getattr(r, "latency_ms", 0.0) or 0.0)}
    if detail.get("extract_error"):
        d["extract_error"] = str(detail["extract_error"])[:120]
    if detail.get("currency_word"):               # web_search.currency: the query got this currency's word
        d["currency_word"] = str(detail["currency_word"])[:8]
    if detail.get("currency_dropped"):            # results priced in another region's dollars, left out of the extraction
        d["currency_dropped"] = int(detail["currency_dropped"])
    for k in ("broaden", "broadened_query"):      # web_search.broaden: only present when a second search was tried
        if detail.get(k):
            d[k] = str(detail[k])[:120]
    if isinstance(detail.get("grounded"), dict):   # web_search.backend: grounded (model, searches, status, fallback)
        d["grounded"] = {k: v for k, v in detail["grounded"].items() if isinstance(v, (str, int, float, bool))}
    return d


async def run_search(rt: "HarnessRuntime", task_id: str, query: str, now, lookup=None,
                     reply_language: str | None = None) -> None:
    lookup = lookup or rt.web_lookup or _default_lookup(rt)
    timeout = float(rt.cfg.web_search.get("timeout_s", 8.0))
    # grounded (web_search.grounded.answer_language): the answer comes back in the conversation's reply language.
    # Other lookups (classic, injected ones) are called exactly as before.
    kw = {"reply_language": reply_language} if getattr(lookup, "takes_reply_language", False) else {}
    try:
        r = await asyncio.get_running_loop().run_in_executor(None, lambda: lookup(query, now, timeout_s=timeout, **kw))
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        rt.ledger.update(task_id, "failed", summary=f"{type(e).__name__}",
                         lookup={"status": "exception", "query": query, "error": f"{type(e).__name__}: {e}"[:120]})
        rt.notify("search_result", task_id, "failed", {"query": query, "answer": "", "searchStatus": "unknown"})
        return
    t = rt.ledger.get(task_id)
    if t is None or t.done:            # stopped meanwhile
        return
    status = getattr(r, "status", "error")
    fact = getattr(r, "fact", "") if status == "ok" else ""
    diag = lookup_diagnostics(r)
    if status in ("ok", "not_found"):
        rt.ledger.update(task_id, "completed", summary=fact or "not found", lookup=diag)
        payload = {"query": query, "answer": fact, "found": bool(fact), "searchStatus": "performed",
                   "as_of": getattr(r, "as_of", "")}
        basis = ((getattr(r, "detail", None) or {}).get("grounded") or {}).get("basis") if fact else None
        if basis not in ("exact", "guide") and fact:
            basis = await _basis_judged(rt, task_id, query, fact)      # askback.basis_judge (else None)
        if basis in ("exact", "guide"):       # the judge's reading, or the search model's own mark (grounded g5)
            payload["basis"] = basis
        rt.notify("search_result", task_id, "completed", payload)
    else:
        rt.ledger.update(task_id, "failed", summary=status, lookup=diag)
        rt.notify("search_result", task_id, "failed",
                  {"query": query, "answer": "", "searchStatus": "not_performed" if status == "unavailable" else "unknown"})


async def _basis_judged(rt: "HarnessRuntime", task_id: str, query: str, fact: str) -> str | None:
    """``askback.basis_judge``: for a price query with a day, or a search run with a provisional condition, the judge
    reads the found answer: ``exact`` (that condition's own price) | ``guide`` (a going rate) | None (no judge, no
    price, error, timeout). The verdict goes to the ledger (``meta["basis"]``) and into the result's payload."""
    if not getattr(rt, "askback_on", False) or not rt.askback_cfg["basis_judge"]:
        return None
    t = rt.ledger.get(task_id)
    assumed = str(t.meta.get("assumed") or "") if t is not None else ""
    from alicization.harness.askback import conditioned_price_query
    if not assumed and not conditioned_price_query(query):
        return None
    judge = rt.askback_judge_get()
    if judge is None or not hasattr(judge, "basis"):
        return None
    try:
        basis, ms, err = await judge.basis(query=query, answer=fact, condition=assumed)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        basis, ms, err = None, 0.0, f"{type(e).__name__}"
    rt.ledger.update(task_id, basis={"basis": basis, "ms": ms, "error": err})
    return basis


def launch_search(rt: "HarnessRuntime", query: str, ctx: ToolContext, note: str,
                  extract_prompt: str | None = None, after: Any = None,
                  meta: dict[str, Any] | None = None,
                  use_default_backend: bool = False) -> Receipt | ToolResult:
    """Start a quick web search for another tool (get_weather's web_fallback, weatherfix 2026-11-19) or for
    the silent unknown-reply fallback (``auto_search_on_unknown``): the same ledger task (kind ``search``),
    de-duplication and ``search_result`` notification as ``web_search``; ``note`` is the receipt's note;
    ``extract_prompt`` (a ``brain.delegate.EXTRACT_VARIANTS`` key) replaces ``web_search.extract_prompt`` for
    this search; ``after(task_id)`` (optional) runs once the search has queued its notification; ``meta`` stamps
    extra fields onto the ledger task atomically before spawning. Only call it when ``web_search`` is offered."""
    same = rt.dedupe_search(query, ctx)
    if same is not None:
        return same
    from alicization.harness.runtime import normalize_query
    if use_default_backend and extract_prompt is None:
        lookup = rt.web_lookup or rt.__dict__.get("_default_search_lookup")
        if lookup is None:
            lookup = _default_lookup(rt)
            rt.__dict__["_default_search_lookup"] = lookup
    else:
        lookups = rt.__dict__.setdefault("_fallback_lookups", {})
        lookup = rt.web_lookup or lookups.get(extract_prompt)
        if lookup is None:
            lookup = _classic_lookup(rt)       # the weather fallback stays on the classic lookup whatever web_search.backend
            if extract_prompt is not None:      # another extraction prompt than web_search.extract_prompt
                lookup = functools.partial(lookup, extract_prompt=extract_prompt)
            lookups[extract_prompt] = lookup
    extra_meta = dict(meta or {})
    task_id = rt.ledger.create("search", query, status="running", dedupe_key=normalize_query(query),
                               started_at=rt.clock(), **extra_meta)
    reply_lang = getattr(ctx, "reply_language", None) if use_default_backend else None
    work = run_search(rt, task_id, query, ctx.now, lookup=lookup, reply_language=reply_lang)
    if after is not None:                   # weather.suggest (R2-E): look at the result notification once it is queued
        work = _then(work, after, task_id)
    rt.spawn(work, task_id=task_id)
    return Receipt(task_id, "accepted", note=note)


async def _then(work: Any, after: Any, task_id: str) -> None:
    await work
    after(task_id)


def search_tools(rt: "HarnessRuntime") -> list[Tool]:
    if rt.cfg.web_search.get("enabled") is False:
        return []
    lookup = rt.web_lookup or _default_lookup(rt)     # built now: a bad web_search config fails at start-up

    async def web_search(args: dict[str, Any], ctx: ToolContext) -> Receipt | ToolResult:
        query = args["query"].strip()
        same = rt.dedupe_search(query, ctx)          # web_search.dedupe_s: the same query again shortly after
        if same is not None:
            return same
        from alicization.harness.runtime import normalize_query
        task_id = rt.ledger.create("search", query, status="running", dedupe_key=normalize_query(query),
                                   started_at=rt.clock())
        judge = _askback_judge(rt, ctx)               # controller.harness.askback: the slot judge (harness/askback.py)
        if judge is not None:
            decided = asyncio.get_running_loop().create_future()
            rt.askback_slots[task_id] = decided
            work = _askback_search(rt, judge, task_id, query, ctx, rt.web_lookup or lookup, decided)
        else:
            work = run_search(rt, task_id, query, ctx.now, lookup=rt.web_lookup or lookup,
                              reply_language=getattr(ctx, "reply_language", None))
        rt.spawn(work, task_id=task_id)
        return Receipt(task_id, "accepted", note="the answer will arrive later as a notification")

    if rt.cfg.search_sensitivity in ("balanced", "proactive"):
        query_desc = "調べる内容（検索キーワード・検索文。日本語・中国語・英語いずれも可）"
        tool_desc = (
            "ウェブで最新の情報や知らない・不確かな外部の事実（ニュース、人物、出来事、噂、作品、企業、"
            "試合結果、発売日、営業時間など）を調べる。時間がかかるので受付だけがすぐ返り、"
            "答えはあとで [NOTIFICATION] として届く。"
)
    else:
        query_desc = "調べる内容（日本語の検索文）"
        tool_desc = (
            "ウェブで最新の情報（ニュース、試合結果、発売日、営業時間など）を調べる。時間がかかるので受付だけがすぐ返り、"
            "答えはあとで [NOTIFICATION] として届く。"
)
    params = {"type": "object", "properties": {"query": {"type": "string", "minLength": 1,
                                                         "description": query_desc}},
              "required": ["query"]}
    return [Tool("web_search", tool_desc, params, "async", web_search, side_effect="read_only")]


def _askback_judge(rt: "HarnessRuntime", ctx: ToolContext) -> Any:
    """The askback judge for this call, or None: askback off, not a real user turn, no endpoint, or a turn that
    answers a provisional search (the supply judge's turn: its condition was just given or it is about something
    else; either way no second question)."""
    if not getattr(rt, "askback_on", False) or not ctx.real_user_turn or ctx.turn_id in rt.askback_supply_turns:
        return None
    return rt.askback_judge_get()


def _user_words(rt: "HarnessRuntime", ctx: ToolContext) -> list[str]:
    n = int(rt.askback_cfg["judge"]["history_turns"])
    earlier = [str(i.get("text") or "") for i in (ctx.history or []) if i.get("type") == "user" and i.get("text")]
    now = (ctx.user_text or ctx.turn_text or "").strip()
    out = [w for w in earlier[-n:] if w and w not in now] if n > 0 else []
    return out + ([now] if now else [])


async def _askback_search(rt: "HarnessRuntime", judge: Any, task_id: str, query: str, ctx: ToolContext,
                          lookup: Any, decided: Any) -> None:
    """askback: the lookup of the brain's query starts at once while the slot judge decides (its result is held
    until the verdict). A missing condition -> that lookup's result is never used and the query with the default is
    searched; the row gets ``assumed``. An error / timeout / nothing missing -> the brain's lookup is the result (V22;
    ``run_search`` is given it as a ready answer). ``decided`` resolves to the verdict when it was applied, else
    None (the hooks say the verdict's ``ask`` only then)."""
    loop = asyncio.get_running_loop()
    timeout = float(rt.cfg.web_search.get("timeout_s", 8.0))
    # web_search.backend grounded answers in the conversation's reply language (as run_search passes it)
    reply_language = getattr(ctx, "reply_language", None)
    kw = {"reply_language": reply_language} if getattr(lookup, "takes_reply_language", False) else {}
    early = loop.run_in_executor(None, lambda: lookup(query, ctx.now, timeout_s=timeout, **kw))
    early.add_done_callback(lambda f: f.cancelled() or f.exception())     # never "exception was never retrieved"

    def decide(v: Any) -> None:
        if not decided.done():
            decided.set_result(v)
    try:
        v = await judge.slot(query=query, user_words=_user_words(rt, ctx), lang=ctx.reply_language, now=ctx.now)
        rt.ledger.update(task_id, askback=v.to_dict())
        t = rt.ledger.get(task_id)
        if t is None or t.done:
            decide(None)
            return
        missing = v.missing
        if missing and decided.cancelled():
            # askback.late_slot drop: the reply stopped waiting (ask_wait_ms) and did not ask - the brain's own
            # lookup is the result (V22), never a default the user was not told about
            rt.ledger.update(task_id, askback={**v.to_dict(), "dropped": "late"})
            missing = None
        if missing:
            q2 = v.query or query
            t.title = q2[:200]
            rt.ledger.update(task_id, assumed=v.assumed, askback_slot=v.missing, brain_query=query)
            decide(v)
            await run_search(rt, task_id, q2, ctx.now, lookup=lookup, reply_language=reply_language)
            return
        decide(None)
        try:
            r = await early
        except Exception as e:  # noqa: BLE001
            err = e

            def failed(*_a: Any, **_k: Any) -> Any:
                raise err
            await run_search(rt, task_id, query, ctx.now, lookup=failed)
            return
        await run_search(rt, task_id, query, ctx.now, lookup=lambda *_a, **_k: r)
    except asyncio.CancelledError:
        decide(None)
        raise
