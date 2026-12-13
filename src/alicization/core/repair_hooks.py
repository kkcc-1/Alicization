"""No-op mixin preserving the optional repair hook surface for DuplexController."""

from __future__ import annotations

from typing import Any


class RepairHooks:
    _repair: Any = None
    _repair_last_gate: Any = None

    def _repair_init(self) -> None:
        self._repair = None
        m = getattr(self.cfg, "repair", None) or {}
        if m.get("enabled"):
            raise ValueError("controller.repair is not supported in the customer-service voice agent")

    async def _repair_close_session(self) -> None:
        return None

    def _repair_gate(self, *_a: Any, **_kw: Any) -> Any:
        return None

    def _repair_copied(self, *_a: Any, **_kw: Any) -> bool:
        return False

    def _repair_close(self, *_a: Any, **_kw: Any) -> None:
        return None

    def _repair_settle(self, *_a: Any, **_kw: Any) -> None:
        return None

    async def _repair_redo(self, *_a: Any, **_kw: Any) -> Any:
        return None
