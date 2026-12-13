"""Location of the browser client (``web/``) for mounting as static files.

No FastAPI import here; the server does e.g.::

    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=web_dir(), html=True), name="web")

``web/`` is not part of the wheel, so when the package is installed outside the checkout set
``ALICIZATION_WEB_DIR`` to point at a copy.
"""

from __future__ import annotations

import os
from pathlib import Path

_ENV = "ALICIZATION_WEB_DIR"

# src/alicization/serving/static.py -> parents[3] is the repository root.
_DEFAULT = Path(__file__).resolve().parents[3] / "web"


def web_dir() -> Path:
    """Absolute path of the directory holding ``index.html``; raises if it is missing."""
    override = os.environ.get(_ENV)
    path = Path(override).expanduser().resolve() if override else _DEFAULT
    if not (path / "index.html").is_file():
        raise FileNotFoundError(
            f"web client not found at {path} (no index.html); set {_ENV} to the web/ directory")
    return path


def web_dir_str() -> str:
    return str(web_dir())


def worklets_dir() -> Path:
    return web_dir() / "worklets"
