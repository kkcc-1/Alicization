"""A stored page -> the document the browser loads into a sandboxed frame.

The page was written by a background agent, possibly from text it found on the web, so it is treated as untrusted:

* The browser puts the result into ``<iframe sandbox="allow-scripts" srcdoc=...>``: an opaque origin, so the page
  has no cookies, no storage and cannot call this server (``/api`` and ``/ws`` refuse ``Origin: null``).
* A Content-Security-Policy is the first thing in the document (before the page's own ``<html>``: the parser
  then sees it before any script the page carries), so nothing is fetched from the network. Inline script and
  style stay allowed - a page is self-contained by contract.
* ``<script data-alice-lib="NAME"></script>`` is replaced with the vendored library's source (``libs``); an
  unknown name becomes a comment.
* A small bridge script reports what is visible (headings, the user's text selection, the element the user
  clicked) to the parent and marks the element a narration cue names. It carries no capability: it runs in the
  page's own realm, so the parent checks ``event.source`` and treats everything it gets as untrusted data.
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

# Runs inside the frame. Semantic hooks a page may carry (both optional):
#   data-step="N"       the N-th thing the narration talks about on this page (1-based)
#   data-alice-id="x"   an element the user may point at
# To the parent:  {type: "alice-canvas:state", token, title, headings, selection, steps, cue, focus}
#                 on load, on selection change, on scroll end and after a click; `focus` is what was clicked
#                 ({step, id, text}). {type: "alice-canvas:pong", token, n} answers a ping.
# From the parent: {type: "alice-canvas:cue", step | id | text} marks the matching element(s) and scrolls to them
#                 (and sets <html data-alice-step="N"> so a page can style its own reveal);
#                 {type: "alice-canvas:ping", n}.
BRIDGE_JS = r"""
(function () {
  var MAX = 6, timer = 0, token = %(token)s, cue = 0, focus = null;
  var MARKS = "h1,h2,h3,[data-alice-label],[data-step],[data-alice-id]";
  function txt(s, n) { return (s || "").replace(/\s+/g, " ").trim().slice(0, n); }
  function visible(el) {
    var r = el.getBoundingClientRect();
    return r.bottom > 0 && r.top < (window.innerHeight || 0) && r.width > 0 && r.height > 0;
  }
  function stepOf(el) { var n = parseInt(el.getAttribute("data-step"), 10); return n > 0 && n < 1000 ? n : 0; }
  function steps() {
    var els = document.querySelectorAll("[data-step]"), top = 0;
    for (var i = 0; i < els.length; i++) top = Math.max(top, stepOf(els[i]));
    return top;
  }
  function state() {
    var hs = [], els = document.querySelectorAll("h1,h2,h3,[data-alice-label]");
    for (var i = 0; i < els.length && hs.length < MAX; i++) {
      if (visible(els[i])) { var t = txt(els[i].getAttribute("data-alice-label") || els[i].textContent, 60); if (t) hs.push(t); }
    }
    var sel = "";
    try { sel = txt(String(window.getSelection ? window.getSelection() : ""), 160); } catch (e) {}
    parent.postMessage({ type: "alice-canvas:state", token: token, title: txt(document.title, 80), headings: hs,
                         selection: sel, steps: steps(), cue: cue, focus: focus }, "*");
  }
  function soon() { clearTimeout(timer); timer = setTimeout(state, 200); }
  function mark(pick) {
    var els = document.querySelectorAll(MARKS), first = null;
    for (var i = 0; i < els.length; i++) {
      var on = pick(els[i]);
      if (on) { els[i].setAttribute("data-alice-cue", ""); first = first || els[i]; } else els[i].removeAttribute("data-alice-cue");
    }
    if (first) { try { first.scrollIntoView({ block: "nearest", behavior: "smooth" }); } catch (e) {} }
  }
  var css = document.createElement("style");
  css.textContent = "[data-alice-cue]{outline:3px solid #f5a524;outline-offset:4px;border-radius:6px}";
  (document.head || document.documentElement).appendChild(css);
  window.addEventListener("load", soon);
  document.addEventListener("selectionchange", soon);
  window.addEventListener("scroll", soon, { passive: true });
  window.addEventListener("resize", soon);
  document.addEventListener("click", function (ev) {
    var el = ev.target && ev.target.closest ? ev.target.closest(MARKS) : null;
    focus = el ? { step: stepOf(el), id: txt(el.getAttribute("data-alice-id"), 40),
                   text: txt(el.getAttribute("data-alice-label") || el.textContent, 80) } : null;
    soon();
  }, true);
  window.addEventListener("message", function (ev) {
    var d = ev.data || {};
    if (ev.source !== parent) return;
    if (d.type === "alice-canvas:ping") { parent.postMessage({ type: "alice-canvas:pong", token: token, n: d.n }, "*"); return; }
    if (d.type !== "alice-canvas:cue") return;
    var step = parseInt(d.step, 10) || 0, id = txt(d.id, 40), want = txt(d.text, 60).toLowerCase();
    cue = step;
    if (step) document.documentElement.setAttribute("data-alice-step", String(step));
    else document.documentElement.removeAttribute("data-alice-step");
    mark(function (el) {
      if (step) return stepOf(el) === step;
      if (id) return el.getAttribute("data-alice-id") === id;
      if (want) { var hit = txt(el.textContent, 200).toLowerCase().indexOf(want) >= 0; if (hit) want = ""; return hit; }
      return false;
    });
    soon();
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
