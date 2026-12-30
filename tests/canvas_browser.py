"""A headless Chrome driven over the DevTools protocol, for the canvas browser tests.

Real time, no virtual-time budget: frames, ``postMessage`` and navigations are raced against a clock the page
cannot see, which ``--dump-dom --virtual-time-budget`` does not do reliably. Needs a Chrome binary and the
``websockets`` package; ``find_chrome()`` returning None means "skip".
"""

from __future__ import annotations

import base64
import functools
import http.server
import itertools
import json
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any

CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")


def find_chrome() -> str | None:
    env = os.environ.get("CHROME_BIN")
    if env and os.path.exists(env):
        return env
    for name in CHROME_NAMES:
        path = shutil.which(name)
        if path:
            return path
    return None


class Browser:
    """One tab. ``profile_dir`` must be a fresh directory the caller owns (a pytest ``tmp_path``)."""

    def __init__(self, profile_dir: str, *, width: int = 1280, height: int = 900, chrome: str | None = None):
        from websockets.sync.client import connect

        chrome = chrome or find_chrome()
        if chrome is None:
            raise RuntimeError("no Chrome binary")
        self.proc = subprocess.Popen(
            [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--mute-audio",
             "--no-first-run", "--disable-background-networking", f"--user-data-dir={profile_dir}",
             f"--window-size={width},{height}", "--remote-debugging-port=0", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        url = None
        end = time.time() + 30
        assert self.proc.stderr is not None
        while time.time() < end:
            line = self.proc.stderr.readline()
            if not line:
                break
            m = re.search(r"DevTools listening on (ws://\S+)", line)
            if m:
                url = m.group(1)
                break
        if url is None:
            self.proc.kill()
            raise RuntimeError("Chrome did not open a DevTools port")
        threading.Thread(target=self._drain, daemon=True).start()
        self.ws = connect(url, max_size=None, open_timeout=30)
        self._ids = itertools.count(1)
        self.session: str | None = None
        target = self.call("Target.createTarget", url="about:blank")["targetId"]
        self.session = self.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    def _drain(self) -> None:
        assert self.proc.stderr is not None
        for _line in self.proc.stderr:      # keep the pipe from filling up
            pass

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        mid = next(self._ids)
        msg: dict[str, Any] = {"id": mid, "method": method, "params": params}
        if self.session and not method.startswith("Target."):
            msg["sessionId"] = self.session
        self.ws.send(json.dumps(msg))
        while True:
            got = json.loads(self.ws.recv(timeout=60))
            if got.get("id") == mid:
                if "error" in got:
                    raise RuntimeError(f"{method}: {got['error']}")
                return got.get("result", {})

    def resize(self, width: int, height: int) -> None:
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    def goto(self, url: str) -> None:
        self.call("Page.navigate", url=url)

    def eval(self, expression: str) -> Any:
        r = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"page script failed: {r['exceptionDetails'].get('text')} "
                               f"{r['exceptionDetails'].get('exception', {}).get('description', '')}")
        return r.get("result", {}).get("value")

    def wait(self, expression: str, timeout: float = 20.0, step: float = 0.1) -> Any:
        """Poll ``expression`` until it is truthy; returns its value."""
        end = time.time() + timeout
        last: Any = None
        while time.time() < end:
            try:
                last = self.eval(expression)
            except RuntimeError:
                last = None                              # the document is still loading
            if last:
                return last
            time.sleep(step)
        raise AssertionError(f"not reached within {timeout}s: {expression} (last: {last!r})")

    def screenshot(self, path: str) -> None:
        data = self.call("Page.captureScreenshot", format="png")["data"]
        with open(path, "wb") as f:
            f.write(base64.b64decode(data))

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass
        self.proc.kill()
        self.proc.wait(timeout=10)


class StaticServer:
    """Serves a directory on a loopback port, plus ``extra`` (path -> (content type, bytes)) and a request log."""

    def __init__(self, directory: str, extra: dict[str, tuple[str, bytes]] | None = None):
        self.seen: list[str] = []
        outer = self
        extra = dict(extra or {})

        class Handler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self) -> None:
                outer.seen.append(self.path)
                hit = extra.get(self.path.split("?", 1)[0])
                if hit is None:
                    super().do_GET()
                    return
                self.send_response(200)
                self.send_header("Content-Type", hit[0])
                self.send_header("Content-Length", str(len(hit[1])))
                self.end_headers()
                self.wfile.write(hit[1])

            do_POST = do_GET

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=directory))
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
