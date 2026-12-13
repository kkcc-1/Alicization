"""Background coding agents driven over ACP (Agent Client Protocol). internal architecture."""

from .acp import AcpBackend, BackendError
from .registry import DEFAULT_CONFIG, BackendConfig, BackendRegistry
from .types import (
    BackendAdaptor,
    BackendCapabilities,
    BackendEvent,
    BackendSession,
    PermissionDetails,
    PermissionOption,
    PreflightReport,
    Receipt,
)

__all__ = [
    "DEFAULT_CONFIG",
    "AcpBackend",
    "BackendAdaptor",
    "BackendCapabilities",
    "BackendConfig",
    "BackendError",
    "BackendEvent",
    "BackendRegistry",
    "BackendSession",
    "PermissionDetails",
    "PermissionOption",
    "PreflightReport",
    "Receipt",
]
