"""Per-session brain and persona selection of a desk server (internal architecture).

``DeskSession`` sits between the WebSocket handler (serving/app.py) and the controller: it opens the session's
brain connections (``BrainPool``), picks the default brain and persona at the start, answers the ``brains`` /
``personas`` blocks of ``session.created`` and applies ``session.update.{brain, persona_id, persona}``. A server
without a ``brains`` section has no registry and one without a catalog-form ``personas`` section has no catalog;
then the corresponding parts are inert and the handler behaves as before.
"""

from __future__ import annotations

import logging
from typing import Any

from alicization.harness.prompting import CUSTOM_ID, CustomPersonaProvider, PersonaCatalog, sanitize_persona_text
from alicization.serving.brains import BrainPool, BrainRegistry
from alicization.understand.client import UnderstandClient

log = logging.getLogger("serving.desk")


class DeskSession:
    def __init__(self, registry: BrainRegistry | None, catalog: PersonaCatalog | None,
                 voices: Any = None):
        self.registry = registry
        self.catalog = catalog
        self.voices = voices
        self.pool = BrainPool(registry) if registry is not None else None
        self.ctl: Any = None
        self.brain_id: str | None = None
        self.persona_id: str | None = catalog.default if catalog is not None else None
        self.custom: CustomPersonaProvider | None = None
        self._copilot_sockets: dict[str, UnderstandClient] = {}   # co-pilots given by socket (not a registry brain)

    # ------------------------------------------------------------------ start
    async def connect_default(self) -> UnderstandClient:
        """The default brain's client (another brain if the default's worker is down)."""
        assert self.pool is not None and self.registry is not None
        bid, client = await self.pool.first_available(self.registry.default)
        if bid != self.registry.default:
            log.warning("default brain %s down; session starts on %s", self.registry.default, bid)
        self.brain_id = bid
        return client

    def attach(self, ctl: Any) -> None:
        """Bind the controller and apply the initial brain, persona, and custom voice overrides."""
        self.ctl = ctl
        if self.registry is not None and self.brain_id is not None:
            spec = self.registry[self.brain_id]
            ctl.set_brain(spec.id, ctl.understand, brain_transcribes=spec.brain_transcribes, tools=spec.tools,
                         office=spec.office, spoken_time=spec.spoken_time, reason_tool=spec.reason_tool,
                         **self._audio_args(spec))
        if self.catalog is not None:
            self._apply_persona()
        if self.voices is not None and hasattr(ctl, "set_voice_overrides"):
            ctl.set_voice_overrides(self.voices.active_overrides())

    async def created_extra(self) -> dict[str, Any] | None:
        """Extra blocks of ``session.created`` (None when the server has neither registry, catalog, nor voices)."""
        extra: dict[str, Any] = {}
        if self.registry is not None:
            extra["brains"] = await self.registry.snapshot(current=self.brain_id)
        if self.catalog is not None:
            extra["personas"] = self.catalog.snapshot(current=self.persona_block())
        if self.voices is not None:
            extra["voices"] = self.voices.public_summary()
        return extra or None

    # ------------------------------------------------------------------ blocks
    def brain_block(self, status: str = "ok", requested: str | None = None) -> dict[str, Any] | None:
        if self.registry is None or self.brain_id is None:
            return None
        spec = self.registry[self.brain_id]
        d: dict[str, Any] = {"id": spec.id, "arch": spec.arch, "label": spec.label, "status": status}
        if requested is not None and requested != spec.id:
            d["requested"] = requested
        return d

    def persona_block(self) -> dict[str, str] | None:
        if self.catalog is None:
            return None
        if self.custom is not None:
            return {"id": CUSTOM_ID, "label": self.custom.label}
        assert self.persona_id is not None
        return {"id": self.persona_id, "label": self.catalog.label(self.persona_id)}

    def _apply_persona(self) -> None:
        if self.custom is not None:
            self.ctl.set_persona(self.custom, self.custom.persona_id)
        else:
            assert self.catalog is not None and self.persona_id is not None
            self.ctl.set_persona(self.catalog.provider(self.persona_id), self.persona_id)

    # ------------------------------------------------------------------ session.update
    async def apply_update(self, ev: Any) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """``session.update`` -> (fields to add to ``session.updated``, error events to send). Only handles
        ``brain`` / ``persona_id`` / ``persona`` and only when the server has the matching section."""
        out: dict[str, Any] = {}
        errors: list[dict[str, str]] = []
        if self.catalog is not None:
            if ev.persona_id is not None:
                if ev.persona_id in self.catalog:
                    self.persona_id = ev.persona_id
                else:
                    errors.append({"code": "unknown_persona", "message": f"unknown persona {ev.persona_id!r}"})
            if ev.persona is not None:
                lim = self.catalog.custom_max_chars
                text = sanitize_persona_text(ev.persona, lim)
                self.custom = CustomPersonaProvider(text, max_chars=lim) if text else None
            if ev.persona_id is not None or ev.persona is not None:
                self._apply_persona()
            out["persona"] = self.persona_block()
        if self.registry is not None:
            status, requested = "ok", None
            if ev.brain is not None:
                requested = ev.brain
                if ev.brain not in self.registry:
                    errors.append({"code": "unknown_brain", "message": f"unknown brain {ev.brain!r}"})
                    requested = None
                else:
                    status = await self.switch_brain(ev.brain)
            out["brain"] = self.brain_block(status, requested)
        return out, errors

    async def switch_brain(self, bid: str) -> str:
        """``ok`` (the next reply goes to ``bid``) or ``unavailable`` (its worker is down; nothing changes)."""
        assert self.pool is not None and self.registry is not None
        try:
            client = await self.pool.get(bid)
        except Exception as e:  # noqa: BLE001
            log.warning("brain %s unavailable: %s", bid, e)
            return "unavailable"
        spec = self.registry[bid]
        self.brain_id = bid
        self.ctl.set_brain(spec.id, client, brain_transcribes=spec.brain_transcribes, tools=spec.tools,
                         office=spec.office, spoken_time=spec.spoken_time, reason_tool=spec.reason_tool,
                         **self._audio_args(spec))
        return "ok"

    def _audio_args(self, spec: Any) -> dict[str, Any]:
        """``set_brain`` keyword arguments of an audio brain with co-pilot / persona profile / guards ({} = none, so
        the call is the one of a brain without them). The co-pilot's client comes from this session's pool on
        first use (``copilot.brain``) or a connection of its own (``copilot.socket``)."""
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

    # ------------------------------------------------------------------ owner edits (serving/admin.py)
    def persona_changed(self, pid: str) -> bool:
        """Card ``pid`` was saved or deleted on the admin API. If this session uses it, the next request renders
        the new version (the reply in progress keeps the prompt it was sent with); a deleted owner card falls back
        to the default. Under a custom card only the remembered id changes. True when the controller was updated."""
        if self.catalog is None or self.ctl is None or self.persona_id != pid:
            return False
        if pid not in self.catalog:
            self.persona_id = self.catalog.default
        if self.custom is not None:
            return False
        self._apply_persona()
        return True

    def voice_changed(self) -> bool:
        """Active custom reference voices changed on the admin API: apply to this session from the next clause on."""
        if self.voices is None or self.ctl is None or not hasattr(self.ctl, "set_voice_overrides"):
            return False
        self.ctl.set_voice_overrides(self.voices.active_overrides())
        return True

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
        for c in self._copilot_sockets.values():
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        self._copilot_sockets.clear()
