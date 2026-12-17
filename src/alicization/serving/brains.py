"""Brain registry: several reply workers ("brains") behind one server, chosen per session (desk round).

Pipeline config, top-level ``brains`` (internal architecture)::

    brains:
      default: qwen38
      ping_ttl_s: 3            # optional: how long an availability answer is reused
      items:
        - {id: qwen38, arch: cascade, label: Qwen3.8-27B, note: ..., socket: .../brain.sock, brain_transcribes: true}
        - {id: moss8b, arch: audio, label: MOSS-Audio-8B, socket: ..., brain_transcribes: false, tools: true}

Optional per-item flags: ``gate_host`` (the API host of an API brain, e.g. api.deepseek.com: its replies count as
foreground calls of that host until their first output, harness/llm_gate.py), ``tools`` / ``office`` (default true), ``spoken_time`` (default false: the Japanese clock
line also gives the date/time in kanji numerals; on only for brains where it was measured to help).
Audio brains only (``arch: audio``; core/audio_brain.py, internal architecture): ``copilot``
({brain: <cascade brain id> | socket, mode: speculative | wait, ...}: a text co-pilot makes the tool decision),
``persona_profile`` (full | compact), ``identity_guard``, ``echo_guard``. All off by default.

Without the section nothing here is used and the server runs its single ``sockets.understand_main`` worker as
before. Every brain is a resident worker on a Unix socket; switching a session to another brain only changes where
that session's next ``respond`` goes (``BrainPool`` keeps one warm connection per brain per session, opened on first
use). ``available`` = the worker socket answers a ``ping`` (cached ``ping_ttl_s`` seconds, shared by the process).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from alicization.core.audio_brain import AudioBrainSettings, parse_settings
from alicization.harness.llm_gate import GATE, GatedStream, host_of, valid_host
from alicization.understand.client import UnderstandClient

log = logging.getLogger("serving.brains")

BRAIN_ID = re.compile(r"^[a-z0-9_-]{1,32}$")
ARCHS = frozenset({"cascade", "audio"})
ITEM_KEYS = frozenset({"id", "arch", "label", "note", "socket", "brain_transcribes", "tools", "office", "spoken_time",
                       "controller", "copilot", "persona_profile", "identity_guard", "echo_guard", "transcript_hint",
                       "gate_host", "reason_tool"})
# per-brain controller overrides (PLAN.md 3.1: only brain_transcribes for now)
CONTROLLER_KEYS = frozenset({"brain_transcribes"})
SECTION_KEYS = frozenset({"default", "items", "ping_ttl_s", "ping_timeout_s"})


@dataclass(frozen=True)
class BrainSpec:
    id: str
    arch: str
    label: str
    socket: str
    note: str = ""
    brain_transcribes: bool = False
    tools: bool = True            # offer the harness tools to this brain
    office: bool = True           # offer the office tools (session / mail excerpts) and send their earlier results
    reason_tool: bool = True      # offer the external harness think/triage tool (set False for native TWS brains)
    spoken_time: bool = False     # Japanese clock line also gives the spoken date/time (measured per brain)
    audio: AudioBrainSettings | None = None   # audio brains: co-pilot / persona profile / guards (None = none)
    # API host the worker sends this brain's replies to (e.g. api.deepseek.com for the flash brain): from the request
    # to its first output the reply counts as a foreground call of that host (harness/llm_gate.py), so the memory's
    # background calls yield to it. None = not counted.
    gate_host: str | None = None

    def public(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "arch": self.arch, "label": self.label}
        if self.note:
            d["note"] = self.note
        return d


def _spec(raw: Any) -> BrainSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"brains.items entries must be mappings, got {raw!r}")
    unknown = sorted(set(raw) - ITEM_KEYS)
    if unknown:
        raise ValueError(f"unknown brains.items keys: {unknown}")
    bid = str(raw.get("id") or "")
    if not BRAIN_ID.match(bid):
        raise ValueError(f"brain id {bid!r} must match [a-z0-9_-]{{1,32}}")
    arch = raw.get("arch")
    if arch not in ARCHS:
        raise ValueError(f"brain {bid}: arch must be cascade or audio, got {arch!r}")
    if not raw.get("socket"):
        raise ValueError(f"brain {bid}: socket is required")
    ctl = dict(raw.get("controller") or {})
    bad = sorted(set(ctl) - CONTROLLER_KEYS)
    if bad:
        raise ValueError(f"brain {bid}: controller overrides allowed: {sorted(CONTROLLER_KEYS)}, got {bad}")
    if "brain_transcribes" in ctl and "brain_transcribes" in raw:
        raise ValueError(f"brain {bid}: brain_transcribes given twice")
    bt = ctl.get("brain_transcribes", raw.get("brain_transcribes", arch == "cascade"))
    return BrainSpec(id=bid, arch=arch, label=str(raw.get("label") or bid), socket=str(raw["socket"]),
                     note=str(raw.get("note") or ""), brain_transcribes=bool(bt), tools=bool(raw.get("tools", True)),
                     office=bool(raw.get("office", True)), reason_tool=bool(raw.get("reason_tool", True)),
                     spoken_time=bool(raw.get("spoken_time", False)),
                     audio=parse_settings(raw, bid), gate_host=_gate_host(raw, bid))


def _gate_host(raw: dict[str, Any], bid: str) -> str | None:
    h = raw.get("gate_host")
    if h is None:
        return None
    if not valid_host(h):
        raise ValueError(f"brain {bid}: gate_host must be a bare host name such as api.deepseek.com, got {h!r}")
    GATE.enable()
    return host_of(h)                  # the same normalisation as the counting side (port kept)


@dataclass
class BrainRegistry:
    default: str
    items: dict[str, BrainSpec]
    ping_ttl_s: float = 3.0
    ping_timeout_s: float = 1.0
    _cache: dict[str, tuple[float, bool]] = field(default_factory=dict, repr=False)
    _inflight: dict[str, asyncio.Future[bool]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "BrainRegistry | None":
        """The ``brains`` section of a pipeline config, or None when there is none (single-brain server)."""
        sec = cfg.get("brains")
        if not sec:
            return None
        if not isinstance(sec, dict):
            raise ValueError("brains must be a mapping {default, items}")
        unknown = sorted(set(sec) - SECTION_KEYS)
        if unknown:
            raise ValueError(f"unknown brains keys: {unknown}")
        items: dict[str, BrainSpec] = {}
        for raw in sec.get("items") or []:
            s = _spec(raw)
            if s.id in items:
                raise ValueError(f"brain id {s.id} defined twice")
            items[s.id] = s
        if not items:
            raise ValueError("brains.items is empty")
        for s in items.values():
            cb = ((s.audio.copilot or {}).get("brain") if s.audio is not None else None)
            if cb is not None and (cb not in items or items[cb].arch != "cascade"):
                raise ValueError(f"brain {s.id}: copilot.brain {cb!r} must be a cascade brain of this list")
        default = sec.get("default")
        if default not in items:
            raise ValueError(f"brains.default {default!r} is not one of {sorted(items)}")
        return cls(default=default, items=items, ping_ttl_s=float(sec.get("ping_ttl_s", 3.0)),
                   ping_timeout_s=float(sec.get("ping_timeout_s", 1.0)))

    def __contains__(self, bid: object) -> bool:
        return bid in self.items

    def __getitem__(self, bid: str) -> BrainSpec:
        return self.items[bid]

    # ------------------------------------------------------------------ availability
    async def _ping(self, spec: BrainSpec) -> bool:
        c = UnderstandClient(spec.socket)
        try:
            await asyncio.wait_for(c.connect_once(), timeout=self.ping_timeout_s)
            return bool(await asyncio.wait_for(c.ping(), timeout=self.ping_timeout_s))
        except Exception:  # noqa: BLE001 - down, refused, timed out, garbage: all mean unavailable
            return False
        finally:
            with contextlib.suppress(Exception):
                c.close()

    async def available(self, bid: str, *, fresh: bool = False) -> bool:
        """Does the worker of ``bid`` answer a ping (cached ``ping_ttl_s``; concurrent callers share one ping)?"""
        now = time.monotonic()
        hit = self._cache.get(bid)
        if hit is not None and not fresh and now - hit[0] < self.ping_ttl_s:
            return hit[1]
        fut = self._inflight.get(bid)
        if fut is None:
            fut = asyncio.ensure_future(self._ping(self.items[bid]))
            self._inflight[bid] = fut
            try:
                ok = await fut
            finally:
                self._inflight.pop(bid, None)
            self._cache[bid] = (time.monotonic(), ok)
            return ok
        return await asyncio.shield(fut)

    def note_result(self, bid: str, ok: bool) -> None:
        """A session connected (or failed to) just now: as good as a ping."""
        self._cache[bid] = (time.monotonic(), ok)

    async def snapshot(self, current: str | None = None) -> dict[str, Any]:
        """``{default, current, items: [{id, arch, label, note, available}]}`` (session.created.brains and
        GET /api/brains)."""
        ids = list(self.items)
        oks = await asyncio.gather(*(self.available(b) for b in ids))
        items = [{**self.items[b].public(), "available": ok} for b, ok in zip(ids, oks)]
        return {"default": self.default, "current": current or self.default, "items": items}


class _GatedClient(UnderstandClient):
    """``UnderstandClient`` whose replies count as foreground calls of ``gate_host`` until their first output."""

    def __init__(self, socket_path: str, gate_host: str):
        super().__init__(socket_path)
        self.gate_host = gate_host

    def respond(self, *a: Any, **kw: Any) -> Any:
        return GatedStream(self.gate_host).wrap(super().respond(*a, **kw))


class BrainPool:
    """One session's connections to the brain workers: opened on first use, reused afterwards, closed together."""

    def __init__(self, registry: BrainRegistry, connect_retries: int = 3, connect_delay_s: float = 0.2):
        self.registry = registry
        self.clients: dict[str, UnderstandClient] = {}
        self.connect_retries = connect_retries
        self.connect_delay_s = connect_delay_s

    async def get(self, bid: str) -> UnderstandClient:
        """A connected client for ``bid``; raises ConnectionError when the worker is down (cached clients whose
        connection dropped, e.g. a restarted worker, are reconnected)."""
        spec = self.registry[bid]
        c = self.clients.get(bid)
        if c is not None and c.connected():
            return c
        if c is not None:
            with contextlib.suppress(Exception):
                c.close()
            self.clients.pop(bid, None)
        c = UnderstandClient(spec.socket) if not spec.gate_host else _GatedClient(spec.socket, spec.gate_host)
        try:
            await c.connect(retries=self.connect_retries, delay=self.connect_delay_s)
        except Exception:
            self.registry.note_result(bid, False)
            with contextlib.suppress(Exception):
                c.close()
            raise
        self.registry.note_result(bid, True)
        self.clients[bid] = c
        return c

    async def first_available(self, preferred: str) -> tuple[str, UnderstandClient]:
        """``preferred`` if its worker answers, else the first other brain that does (in config order)."""
        order = [preferred] + [b for b in self.registry.items if b != preferred]
        last: Exception | None = None
        for bid in order:
            try:
                return bid, await self.get(bid)
            except Exception as e:  # noqa: BLE001
                log.warning("brain %s unavailable: %s", bid, e)
                last = e
        raise ConnectionError(f"no brain worker answers: {last}")

    def close(self) -> None:
        for c in self.clients.values():
            with contextlib.suppress(Exception):
                c.close()
        self.clients.clear()
