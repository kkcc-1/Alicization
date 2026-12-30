"""A stored page -> the document the browser loads into a sandboxed frame.

The page was written by a background agent, possibly from text it found on the web, so it is treated as untrusted:

* The browser puts the result into ``<iframe sandbox="allow-scripts" srcdoc=...>``: an opaque origin, so the page
  has no cookies, no storage and cannot call this server (``/api`` and ``/ws`` refuse ``Origin: null``).
* A Content-Security-Policy is the first thing in the document (before the page's own ``<html>``: the parser
  then sees it before any script the page carries), so nothing is fetched from the network. Inline script and
  style stay allowed - a page is self-contained by contract.
* ``<script data-alice-lib="NAME"></script>`` is replaced with the vendored library's source (``libs``); an
  unknown name becomes a comment.
* A small bridge script reports what is visible (headings, the user's text selection) to the parent and takes
  highlight requests. It carries no capability: the parent checks ``event.source`` and treats what it gets as data.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping

CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; "
       "font-src data:; media-src data: blob:; form-action 'none'; base-uri 'none'")

_DOCTYPE = re.compile(r"^\s*(?:<\?xml[^>]*\?>\s*)?<!doctype[^>]*>", re.I)
_LIB = re.compile(r"<script\b[^>]*\bdata-alice-lib\s*=\s*[\"']?([A-Za-z0-9._-]{1,40})[\"']?[^>]*>\s*</script\s*>", re.I)
_BODY_END = re.compile(r"</body\s*>", re.I)

# Runs inside the frame. Posts {type: "alice-canvas:state", ...} on load, on selection change and on scroll end;
# answers {type: "alice-canvas:highlight", text} by outlining the first heading that contains the text.
BRIDGE_JS = r"""
(function () {
  var MAX = 6, timer = 0, token = %(token)s;
  function txt(s, n) { return (s || "").replace(/\s+/g, " ").trim().slice(0, n); }
  function visible(el) {
    var r = el.getBoundingClientRect();
    return r.bottom > 0 && r.top < (window.innerHeight || 0) && r.width > 0 && r.height > 0;
  }
  function state() {
    var hs = [], els = document.querySelectorAll("h1,h2,h3,[data-alice-label]");
    for (var i = 0; i < els.length && hs.length < MAX; i++) {
      if (visible(els[i])) { var t = txt(els[i].getAttribute("data-alice-label") || els[i].textContent, 60); if (t) hs.push(t); }
    }
    var sel = "";
    try { sel = txt(String(window.getSelection ? window.getSelection() : ""), 160); } catch (e) {}
    parent.postMessage({ type: "alice-canvas:state", token: token, title: txt(document.title, 80),
                         headings: hs, selection: sel }, "*");
  }
  function soon() { clearTimeout(timer); timer = setTimeout(state, 200); }
  window.addEventListener("load", soon);
  document.addEventListener("selectionchange", soon);
  window.addEventListener("scroll", soon, { passive: true });
  window.addEventListener("resize", soon);
  window.addEventListener("message", function (ev) {
    var d = ev.data || {};
    if (ev.source !== parent || d.type !== "alice-canvas:highlight") return;
    var want = txt(d.text, 60).toLowerCase(), els = document.querySelectorAll("h1,h2,h3,[data-alice-label]");
    for (var i = 0; i < els.length; i++) {
      var on = want && txt(els[i].textContent, 200).toLowerCase().indexOf(want) >= 0;
      els[i].style.outline = on ? "3px solid #f5a524" : "";
      els[i].style.outlineOffset = on ? "4px" : "";
      if (on) { try { els[i].scrollIntoView({ block: "center", behavior: "smooth" }); } catch (e) {} want = ""; }
    }
  });
  soon();
})();
"""


def _lib_script(source: str) -> str:
    # a library's own "</script" would end the element early
    return "<script>" + re.sub(r"</(script)", r"<\\/\1", source, flags=re.I) + "</script>"


def render_page(raw: bytes | str, *, token: str = "", libs: Mapping[str, str] | None = None,
                bridge: bool = True) -> str:
    """The frame document for one stored page. ``token`` comes back in every bridge message (the parent uses it
    to tell which page revision a report belongs to). Never raises on odd input: bytes that are not UTF-8 are
    replaced, a document without ``<body>`` gets the bridge appended."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    text = _DOCTYPE.sub("", text, count=1)
    libs = libs or {}

    def put_lib(m: re.Match[str]) -> str:
        src = libs.get(m.group(1))
        return _lib_script(src) if src is not None else f"<!-- alice-lib {html.escape(m.group(1))}: not available -->"

    text = _LIB.sub(put_lib, text)
    if bridge:
        tag = "<script>" + (BRIDGE_JS % {"token": json.dumps(str(token))}) + "</script>"
        m = None
        for m in _BODY_END.finditer(text):
            pass                                     # the last </body>
        text = text[: m.start()] + tag + text[m.start():] if m is not None else text + tag
    head = ('<!doctype html><meta http-equiv="Content-Security-Policy" content="' + html.escape(CSP, quote=True)
            + '"><meta charset="utf-8">')
    return head + text


__all__ = ["BRIDGE_JS", "CSP", "render_page"]
