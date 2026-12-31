"""Build background-agent backends from a config mapping.

Config shape (a dict, or a YAML/JSON file with the same content):

    default: claude                  # optional; else the entry with `default: true`, else the first
    log_dir: /abs/dir                # optional; stderr logs of the agent processes
    permission_timeout_s: 300        # optional
    backends:
      - name: claude
        argv: [/abs/node, /abs/claude-agent-acp/dist/index.js]
        env: {HOME: /home/user, CLAUDE_CODE_EXECUTABLE: /usr/local/bin/claude}   # the WHOLE child env
        cwd: /abs/sandbox            # default session cwd
        session_mode: null           # optional exact mode id; default picks the asking mode
        default: true

The child environment is exactly `env` plus PATH and a few locale variables (see `jsonrpc.build_child_env`).
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..permissions import DEFAULT_TIMEOUT_S, PermissionBroker
from .acp import DEFAULT_LOG_DIR, AcpBackend
from .jsonrpc import validate_no_secret_env


def _detect_workspace() -> str:
    ws = os.environ.get("WORKSPACE")
    if ws and os.path.isabs(ws) and os.path.isdir(ws):
        return ws
    here = os.path.abspath(__file__)
    parts = here.split(os.sep)
    if "codebase" in parts:
        idx = parts.index("codebase")
        if idx > 0:
            root = os.sep.join(parts[:idx]) or os.sep
            if os.path.isdir(root):
                return root
    return os.getcwd()


WORKSPACE = _detect_workspace()
NODE = shutil.which("node") or "/usr/bin/node"
ADAPTERS = os.environ.get("ALICIZATION_ACP_ADAPTERS_DIR") or os.path.join(WORKSPACE, "deploy", "acp", "node_modules", "@agentclientprotocol")
SANDBOX = os.environ.get("ALICIZATION_ACP_WORKSPACE") or os.path.join(WORKSPACE, "deploy", "workspace")
# Temp files of the agent processes stay inside the deploy directory (created on first start).
AGENT_TMP = os.path.join(WORKSPACE, "deploy", "tmp", "acp-agents")
USER_HOME = os.path.expanduser("~")
CLAUDE_BIN = shutil.which("claude") or os.path.join(USER_HOME, ".local", "bin", "claude")
CODEX_BIN = shutil.which("codex") or os.path.join(USER_HOME, ".local", "bin", "codex")
AGY_BIN = shutil.which("agy") or os.path.join(USER_HOME, ".local", "bin", "agy")

# Local ACP background agent adapters (Claude Code, Codex, AGY).
# HOME=USER_HOME because these CLIs keep their local subscription state under the user home directory.
# No API keys are passed: the CLIs strictly use their local subscription logins.
DEFAULT_CONFIG: dict[str, Any] = {
    "default": "claude",
    "log_dir": DEFAULT_LOG_DIR,
    "permission_timeout_s": DEFAULT_TIMEOUT_S,
    "backends": [
        {
            "name": "claude",
            "argv": [NODE, f"{ADAPTERS}/claude-agent-acp/dist/index.js"],
            "env": {"HOME": USER_HOME, "CLAUDE_CODE_EXECUTABLE": CLAUDE_BIN, "TMPDIR": AGENT_TMP},
            "cwd": SANDBOX,
            "session_mode": "default",
        },
        {
            "name": "codex",
            "argv": [NODE, f"{ADAPTERS}/codex-acp/dist/index.js"],
            "env": {"HOME": USER_HOME, "CODEX_PATH": CODEX_BIN, "INITIAL_AGENT_MODE": "read-only",
                    "NO_BROWSER": "1", "TMPDIR": AGENT_TMP},
            "cwd": SANDBOX,
            # codex-acp's own default "agent" mode auto-reviews and never asks.
            "session_mode": "read-only",
        },
        {
            "name": "agy",
            "argv": [AGY_BIN, "acp", "--stdio"],
            "env": {"HOME": USER_HOME, "TMPDIR": AGENT_TMP},
            "cwd": SANDBOX,
            "session_mode": "default",
        },
    ],
}


def config_options(raw: Any, name: str) -> dict[str, str]:
    """A backend's ``config_options`` as written in a config (None = none), in the order written."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or not all(isinstance(k, str) and k and isinstance(v, str) and v
                                               for k, v in raw.items()):
        raise ValueError(f"backend {name!r}: config_options must map option ids to values, both strings "
                         f"(e.g. {{model: ..., thought_level: ...}})")
    return dict(raw)


@dataclass(frozen=True)
class BackendConfig:
    name: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    session_mode: str | None = None
    default: bool = False
    strict_asking_mode: bool = False
    turn_timeout_s: float | None = None
    # session options the agent offers (its model, how hard it thinks), set on every session in this order
    config_options: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> BackendConfig:
        name = raw.get("name")
        if not isinstance(name, str) or not name or not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"backend name must be a simple identifier, got {name!r}")
        kind = raw.get("kind", "acp")
        if kind != "acp":
            raise ValueError(f"backend {name!r}: unsupported kind {kind!r} (only 'acp')")
        argv = raw.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
            raise ValueError(f"backend {name!r}: argv must be a non-empty list of strings")
        if not os.path.isabs(argv[0]):
            raise ValueError(f"backend {name!r}: argv[0] must be an absolute path (no PATH lookup, no npx)")
        env = raw.get("env") or {}
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise ValueError(f"backend {name!r}: env must map strings to strings")
        validate_no_secret_env(env)
        cwd = raw.get("cwd")
        if cwd is not None and (not isinstance(cwd, str) or not os.path.isabs(cwd)):
            raise ValueError(f"backend {name!r}: cwd must be an absolute path")
        mode = raw.get("session_mode")
        if mode is not None and not isinstance(mode, str):
            raise ValueError(f"backend {name!r}: session_mode must be a string")
        tmo = raw.get("turn_timeout_s")
        if tmo is not None:
            if isinstance(tmo, bool) or not isinstance(tmo, (int, float)) or tmo <= 0:
                raise ValueError(f"backend {name!r}: turn_timeout_s must be a positive number")
            tmo = float(tmo)
        return cls(name=name, argv=list(argv), env=dict(env), cwd=cwd, session_mode=mode,
                   default=bool(raw.get("default", False)),
                   strict_asking_mode=bool(raw.get("strict_asking_mode", False)),
                   turn_timeout_s=tmo, config_options=config_options(raw.get("config_options"), name))


class BackendRegistry:
    def __init__(self, configs: list[BackendConfig], default: str | None = None, log_dir: str = DEFAULT_LOG_DIR,
                 permission_timeout_s: float = DEFAULT_TIMEOUT_S):
        names = [c.name for c in configs]
        if len(set(names)) != len(names):
            raise ValueError("duplicate backend name")
        flagged = [c.name for c in configs if c.default]
        if len(flagged) > 1:
            raise ValueError(f"more than one default backend: {flagged}")
        if default is None:
            default = flagged[0] if flagged else (names[0] if names else None)
        if default is not None and default not in names:
            raise ValueError(f"default backend {default!r} is not configured")
        self.default_name = default
        self.configs = {c.name: c for c in configs}
        self.broker = PermissionBroker(timeout_s=permission_timeout_s)
        self._backends: dict[str, AcpBackend] = {
            c.name: AcpBackend(c.name, c.argv, env=c.env, default_cwd=c.cwd, session_mode=c.session_mode,
                               log_dir=log_dir, broker=self.broker, strict_asking_mode=c.strict_asking_mode,
                               turn_timeout_s=c.turn_timeout_s, config_options=c.config_options)
            for c in configs
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None = None) -> BackendRegistry:
        config = DEFAULT_CONFIG if config is None else config
        entries = config.get("backends")
        if not isinstance(entries, list):
            raise ValueError("config needs a 'backends' list")
        return cls([BackendConfig.from_mapping(e) for e in entries], default=config.get("default"),
                   log_dir=config.get("log_dir") or DEFAULT_LOG_DIR,
                   permission_timeout_s=float(config.get("permission_timeout_s") or DEFAULT_TIMEOUT_S))

    @classmethod
    def from_file(cls, path: str) -> BackendRegistry:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        if path.endswith((".yaml", ".yml")):
            import yaml

            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls.from_config(data)

    def register(self, backend: Any) -> None:
        """Add a backend that lives in this process (no agent process, no config entry), e.g. the canvas page
        builder. It is never the default."""
        name = getattr(backend, "name", None)
        if not isinstance(name, str) or not name or name in self._backends:
            raise ValueError(f"cannot register backend {name!r}: no name, or the name is taken")
        self._backends[name] = backend

    def names(self) -> list[str]:
        return list(self._backends)

    def get(self, name: str | None = None) -> AcpBackend:
        name = name or self.default_name
        if name is None or name not in self._backends:
            raise KeyError(f"unknown backend {name!r} (configured: {', '.join(self._backends) or 'none'})")
        return self._backends[name]

    @property
    def default(self) -> AcpBackend:
        return self.get(None)

    def snapshot(self) -> dict:
        """Everything a UI panel needs: backends, their sessions, and parked permission requests."""
        return {
            "default": self.default_name,
            "backends": [
                {"name": n, "argv0": os.path.basename(c.argv[0]), "cwd": c.cwd, "session_mode": c.session_mode,
                 "running": self._backends[n].pid is not None,
                 "capabilities": self._backends[n].capabilities().to_dict(),
                 "auth_status": self._backends[n].auth_status,
                 "sessions": self._backends[n].sessions()}
                for n, c in self.configs.items()
            ] + [
                {"name": n, "kind": "builtin", "running": True, "capabilities": b.capabilities().to_dict(),
                 "sessions": b.sessions()}
                for n, b in self._backends.items() if n not in self.configs
            ],
            "permissions": self.broker.snapshot(),
        }

    async def close(self) -> None:
        for backend in self._backends.values():
            await backend.close()
