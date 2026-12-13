"""Shared-password access gate for the public deployment.

A single password (``access.password`` in the pipeline config, or ``ALICIZATION_ACCESS_PASSWORD``) unlocks a
long-lived cookie; every HTTP route except ``/health`` and ``/login`` and the WebSocket handshake require it.
The cookie value is an HMAC derived from the password, so it survives server restarts and never contains the
password itself. This is a demo gate, not an identity system: anyone with the password or the cookie is in.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import hmac
import html
from pathlib import Path

COOKIE_NAME = "alicization_access"
COOKIE_MAX_AGE = 30 * 24 * 3600
OPEN_PATHS = ("/health", "/login")


def token_for(password: str) -> str:
    key = hashlib.sha256(("alicization-access:" + password).encode("utf-8")).digest()
    return hmac.new(key, b"granted", hashlib.sha256).hexdigest()


def is_granted(password: str | None, cookie_value: str | None) -> bool:
    """True when no password is configured, or the cookie carries the token for it."""
    if not password:
        return True
    if not cookie_value:
        return False
    return hmac.compare_digest(cookie_value, token_for(password))


def safe_next(path: str | None) -> str:
    """Only same-site absolute paths are allowed as the post-login destination."""
    if not path or not path.startswith("/") or path.startswith("//") or path.startswith("/login"):
        return "/"
    return path


@functools.lru_cache(maxsize=1)
def _favicon_link() -> str:
    """The tab icon for the login page, inlined as a data URI: every static file sits behind this gate, so a
    linked icon would itself be redirected to /login. Empty when the asset is missing (the page still works)."""
    try:
        from alicization.serving.static import web_dir
        data = (Path(web_dir()) / "assets" / "brand" / "favicon-32.png").read_bytes()
    except Exception:  # noqa: BLE001
        return ""
    return f'<link rel="icon" type="image/png" href="data:image/png;base64,{base64.b64encode(data).decode("ascii")}">'


def login_page(next_path: str = "/", error: bool = False) -> str:
    nxt = html.escape(safe_next(next_path), quote=True)
    msg = '<p class="err">Incorrect password. / 密码不对。</p>' if error else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alicization · Sign In</title>{_favicon_link()}
<style>
body{{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#F3F7FC;color:#15243D;font-family:'Inter','Noto Sans SC','PingFang SC','Zen Kaku Gothic New','Hiragino Sans',system-ui,sans-serif}}
form{{width:min(360px,calc(100vw - 32px));padding:28px;border-radius:24px;background:#fff;border:1px solid #D8E2EF;display:flex;flex-direction:column;gap:14px}}
h1{{margin:0;font-size:20px}} p{{margin:0;font-size:13px;color:#4A5C78;line-height:1.6}} .err{{color:#8E2F18}}
input{{height:44px;border-radius:12px;border:1px solid #D8E2EF;padding:0 14px;font:inherit;font-size:16px}}
button{{height:44px;border-radius:999px;border:0;background:#2F6FD6;color:#fff;font:inherit;font-size:15px;font-weight:700;cursor:pointer}}
</style></head><body>
<form method="post" action="/login">
<h1>Alicization</h1>
<p>Full-Duplex Voice Companion Demo. Please enter the access password.</p>
{msg}
<input type="hidden" name="next" value="{nxt}">
<input id="password" type="password" name="password" placeholder="Password" autocomplete="current-password" autofocus required>
<button type="submit">Sign In</button>
</form></body></html>"""
