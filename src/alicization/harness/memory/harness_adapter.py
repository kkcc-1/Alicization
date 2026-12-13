"""The store as the harness core calls it (``controller.harness.memory.factory``).

The core (``harness/runtime.py``, ``harness/builtin/memory.py``) builds one runtime per connection and calls

  preload(user_id, language=)                        at conversation start and when the reply language or the
                                                     user id changes (2 s timeout); returns a MemoryBlock that
                                                     the core renders in the reply language (once)
  bind(user_id)                                      session.update.user_id, before anything was written
  save(fact, source)                                 memory_save tool (no user argument)
  search(query, k, budget_ms, exclude_session=)      memory_search tool and the per-turn retrieval
  append_turn(session_id=, role=, text=, turn_id=)   every committed user / assistant history item, in order
  end_session(session_id)                            after the conversation closes
  consolidate(session_id)                            after the conversation closes
  consolidate_pending(min_age_s=)                    once at server start (catch-up after a crash / restart)

``harness_memory(**kwargs)`` returns a ``BoundMemory`` per connection over ONE process-wide ``MemoryStore`` per
configuration (the embedding model and the SQLite connections are loaded once, not per connection), or None
when ``enabled: false``. The user id is bound by ``bind`` / ``preload(user_id)`` (or the ``user_id`` kwarg);
``save`` / ``search`` / ``append_turn`` then use it. Every call is async and runs the blocking work in a worker
thread, so a 100 ms search never blocks the event loop that carries audio. Consolidation (seconds of LLM calls)
runs in a daemon thread: neither the audio loop nor server shutdown waits for it, and an interrupted run leaves
the watermark where it was (``consolidate_pending`` at the next start redoes it).

``search`` returns strings with the speaker made explicit (「（11月9日、ユーザーが言った）…」), because the core
reduces hits to text and would otherwise drop who said it.
"""

from __future__ import annotations

import asyncio
import atexit
import threading
from typing import Any

from alicization.brain.persona import MemoryBlock
from alicization.harness.memory.config import MemoryConfig
from alicization.harness.memory.store import MemoryStore

_STORES: dict[str, MemoryStore] = {}
_LOCK = threading.Lock()


def shared_store(cfg: MemoryConfig, **kw: Any) -> MemoryStore:
    """One store per distinct ``MemoryConfig`` in this process (never reuses incompatible policies)."""
    from dataclasses import asdict
    import json
    key = json.dumps(asdict(cfg), sort_keys=True, ensure_ascii=False, default=str)
    with _LOCK:
        st = _STORES.get(key)
        if st is None or st._closed:
            st = MemoryStore(cfg, **kw)
            _STORES[key] = st
        return st


def close_shared() -> None:
    with _LOCK:
        for st in _STORES.values():
            st.close()
        _STORES.clear()


atexit.register(close_shared)


def in_daemon_thread(fn: Any, *args: Any, **kw: Any) -> "asyncio.Future[Any]":
    """Run ``fn`` in a daemon thread and await its result. Unlike ``asyncio.to_thread`` (the loop's default
    executor, joined at interpreter exit and by ``asyncio.run`` for up to 5 minutes) a daemon thread does not hold
    server shutdown; its result is dropped if the loop is gone by then."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[Any] = loop.create_future()

    def run() -> None:
        try:
            res, err = fn(*args, **kw), None
        except BaseException as e:  # noqa: BLE001
            res, err = None, e

        def deliver() -> None:
            if fut.done():
                return
            if err is not None:
                fut.set_exception(err)
            else:
                fut.set_result(res)
        try:
            loop.call_soon_threadsafe(deliver)
        except RuntimeError:          # loop closed
            pass

    threading.Thread(target=run, name=f"memory-{getattr(fn, '__name__', 'job')}", daemon=True).start()
    return fut


class BoundMemory:
    def __init__(self, store: MemoryStore, user_id: str | None = None, language: str = "ja"):
        self.store = store
        self.user_id = user_id
        self.language = language

    @property
    def uid(self) -> str:
        return self.user_id or self.store.cfg.default_user

    def bind(self, user_id: str | None) -> None:
        self.user_id = user_id or None

    def content_rev(self, user_id: str | None = None) -> int:
        return self.store.content_rev(user_id or self.uid)

    def live_fingerprint(self, user_id: str | None = None) -> tuple[str, str]:
        return self.store.live_fingerprint(user_id or self.uid)

    async def preload(self, user_id: str | None = None, language: str | None = None, now: Any = None, *,
                      persona_id: str | None = None, persona_scoped: bool = False) -> MemoryBlock:
        if user_id:
            self.user_id = user_id
        kw: dict[str, Any] = {}
        if now is not None:
            kw["now"] = now
        if persona_id is not None:
            kw["persona_id"] = persona_id
        if persona_scoped:
            kw["persona_scoped"] = True
        return await asyncio.to_thread(self.store.preload, self.uid, language=language or self.language, **kw)

    async def save(self, fact: str, source: str = "tool", **kw: Any) -> dict[str, Any]:
        kw.setdefault("user_id", self.uid)
        return await asyncio.to_thread(self.store.save, fact, source, **kw)

    async def forget(self, query: str, **kw: Any) -> dict[str, Any]:
        kw.setdefault("user_id", self.uid)
        return await asyncio.to_thread(self.store.forget, query, **kw)

    async def search(self, query: str, k: int = 3, budget_ms: float | None = None, *,
                     character_name: str | None = None, **kw: Any) -> list[str]:
        """Hit lines in the reply language; the assistant's lines carry ``character_name`` (the conversation's
        current persona, passed by the harness) or the configured ``character_name``."""
        lang = kw.pop("language", None) or self.language      # labels of the hit lines (reply language)
        with_refs = kw.pop("with_refs", False)                # session notes: (kind, ref_id, line) per hit
        kw.setdefault("user_id", self.uid)
        hits = await asyncio.to_thread(self.store.search, query, k, budget_ms, **kw)
        name = character_name or self.store.cfg.character_name
        if with_refs:
            return [(h.kind, h.ref_id, h.line(lang, name, self.store.cfg.timezone)) for h in hits]
        return [h.line(lang, name, self.store.cfg.timezone) for h in hits]

    async def append_turn(self, session_id: str, role: str, text: str, turn_id: str | None = None,
                          ts: float | None = None, meta: dict[str, Any] | None = None, *,
                          character_name: str | None = None, persona_id: str | None = None) -> int | None:
        """``character_name`` / ``persona_id`` (the persona that said an assistant line) are kept in ``meta``;
        consolidation labels the character and isolates persona episodes / assistant turns using them."""
        if session_id not in self.store._sessions:
            await asyncio.to_thread(self.store.begin_session, session_id, self.uid, self.language)
        if character_name or persona_id:
            meta = dict(meta or {})
            if role == "assistant" and character_name:
                meta["character_name"] = character_name
            if persona_id:
                meta["persona_id"] = persona_id
        return await asyncio.to_thread(self.store.append_turn, session_id, role, text, ts, meta, turn_id=turn_id)

    async def retract_turn(self, session_id: str, turn_id: str, role: str | None = None) -> int:
        """``role``: only that speaker's rows of the turn (a corrected user line keeps her answer)."""
        return await asyncio.to_thread(self.store.retract_turn, session_id, turn_id, role)

    async def set_session_meta(self, session_id: str, patch: dict[str, Any]) -> None:
        await asyncio.to_thread(self.store.set_session_meta, session_id, patch)

    async def end_session(self, session_id: str) -> None:
        await asyncio.to_thread(self.store.end_session, session_id)

    async def consolidate(self, session_id: str, *, character_name: str | None = None,
                          keep_recent: int | None = None, now: Any = None,
                          persona_id: str | None = None, persona_entities: list[str] | None = None) -> dict[str, Any]:
        """``keep_recent``: a rolling pass (``session.rolling``); ``now``: the caller's clock (tests, evaluation)."""
        kw: dict[str, Any] = {"character_name": character_name}
        if keep_recent is not None:
            kw["keep_recent"] = keep_recent
        if now is not None:
            kw["now"] = now
        if persona_id is not None:
            kw["persona_id"] = persona_id
        if persona_entities:
            kw["persona_entities"] = list(persona_entities)
        return await in_daemon_thread(self.store.consolidate, session_id, **kw)

    async def selfcheck(self, session_id: str, *, character_name: str | None = None, now: Any = None,
                        language: str | None = None, persona_id: str | None = None,
                        persona_scoped: bool = False, persona_entities: list[str] | None = None) -> dict[str, Any] | None:
        """After the session's consolidation, in a daemon thread; None when ``selfcheck.enabled`` is off."""
        if not self.store.cfg.selfcheck.enabled:
            return None
        return await in_daemon_thread(
            self.store.selfcheck, session_id, now=now, character_name=character_name,
            language=language or self.language, persona_id=persona_id,
            persona_scoped=persona_scoped, persona_entities=persona_entities,
)

    async def dream(self, session_id: str, *, character_name: str | None = None, now: Any = None,
                    language: str | None = None) -> dict[str, Any] | None:
        """After session consolidation/selfcheck, in a daemon thread; None when ``dream.enabled`` is off."""
        if not self.store.cfg.dream.enabled:
            return None
        return await in_daemon_thread(
            self.store.dream, session_id, now=now, character_name=character_name,
            language=language or self.language,
)

    @property
    def session_cfg(self) -> Any:
        """``memory.session`` (rolling consolidation inside a conversation); the runtime reads it."""
        return self.store.cfg.session

    async def consolidate_pending(self, min_age_s: float = 0.0) -> dict[str, Any]:
        return await in_daemon_thread(self.store.consolidate_pending, min_age_s=min_age_s)


def harness_memory(**kwargs: Any) -> BoundMemory | None:
    """``memory.factory: alicization.harness.memory:harness_memory``; ``kwargs`` = the ``memory`` config of
    ``harness/memory/config.py`` plus optional ``user_id`` and ``language`` (headers of the preloaded block)."""
    kw = dict(kwargs)
    user_id = kw.pop("user_id", None)
    language = kw.pop("language", "ja")
    llm = kw.pop("llm", None)                  # tests: a fake utility LLM object
    embedder = kw.pop("embedder", "config")
    cfg = MemoryConfig.from_dict(kw)
    if not cfg.enabled:
        return None
    return BoundMemory(shared_store(cfg, llm=llm, embedder=embedder), user_id=user_id, language=language)
