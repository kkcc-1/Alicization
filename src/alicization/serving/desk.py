"""Per-session brain pool connection manager for the headless Realtime API server."""

from __future__ import annotations

import logging
from typing import Any

from alicization.serving.brains import BrainPool, BrainRegistry
from alicization.understand.client import UnderstandClient

log = logging.getLogger("serving.desk")


class DeskSession:
    def __init__(self, registry: BrainRegistry | None, catalog: Any = None):
        self.registry = registry
        self.catalog = catalog
        self.pool = BrainPool(registry) if registry is not None else None
        self.ctl: Any = None
        self.brain_id: str | None = None
        self._copilot_sockets: dict[str, UnderstandClient] = {}

    async def connect_default(self) -> UnderstandClient:
        """Connect to the default brain worker (or the first available worker)."""
        assert self.pool is not None and self.registry is not None
        bid, client = await self.pool.first_available(self.registry.default)
        if bid != self.registry.default:
            log.warning("default brain %s down; session starts on %s", self.registry.default, bid)
        self.brain_id = bid
        return client

    def attach(self, ctl: Any) -> None:
        """Bind the controller and apply the selected brain settings."""
        self.ctl = ctl
        if self.registry is not None and self.brain_id is not None:
            spec = self.registry[self.brain_id]
            ctl.set_brain(
                spec.id,
                ctl.understand,
                brain_transcribes=spec.brain_transcribes,
                tools=spec.tools,
                office=spec.office,
                spoken_time=spec.spoken_time,
                **self._audio_args(spec),
            )

    def _audio_args(self, spec: Any) -> dict[str, Any]:
        if getattr(spec, "audio", None) is None:
            return {}
        cop = spec.audio.copilot or {}
        if cop.get("brain"):
            cb = cop["brain"]

            async def connect() -> UnderstandClient:
                assert self.pool is not None
                return await self.pool.get(cb)

            return {"audio": spec.audio, "copilot": connect}
        if cop.get("socket"):
            path = cop["socket"]

            async def connect_socket() -> UnderstandClient:
                c = self._copilot_sockets.get(path)
                if c is None or not c.connected():
                    c = UnderstandClient(path)
                    await c.connect(retries=3, delay=0.2)
                    self._copilot_sockets[path] = c
                return c

            return {"audio": spec.audio, "copilot": connect_socket}
        return {"audio": spec.audio}

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
        for c in self._copilot_sockets.values():
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        self._copilot_sockets.clear()
