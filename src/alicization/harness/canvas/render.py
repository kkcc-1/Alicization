"""A stored page -> the document the browser loads into a sandboxed frame.

The page was written by a background agent, possibly from text it found on the web, so it is treated as untrusted:

* The browser puts the result into ``<iframe sandbox="allow-scripts" srcdoc=...>``: an opaque origin, so the page
  has no cookies, no storage and cannot call this server (``/api`` and ``/ws`` refuse ``Origin: null``).
* A Content-Security-Policy is the first thing in the document (before the page's own ``<html>``: the parser
  then sees it before any script the page carries), so nothing is fetched from the network. Inline script and
  style stay allowed - a page is self-contained by contract.
* ``<script data-alice-lib="NAME"></script>`` is replaced with the vendored library's source (``libs``); an
  unknown name becomes a comment.
* With a theme (``theme.py``), its stylesheet comes right after the policy as ``<style data-alice-theme>``: before
  anything the page brings, so a rule of the page's own wins over it. The stylesheet is the deployment's own file,
  yet it is put in as text that cannot end its element early. The built-in theme takes its colours from
  variables, and the palette that sets them follows as ``<style data-alice-theme-vars>``: one block the browser
  can replace (in the document before it is loaded, or in a page that is shown, through the bridge) to show the
  same page in other colours.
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
THEME_VARS = "data-alice-theme-vars"     # the <style> that holds a palette's variables (web/js/canvas.js knows it too)
# a page that is still being written (``render_draft``): nothing runs and nothing is fetched
DRAFT_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; form-action 'none'; base-uri 'none'"
DRAFT_CHARS = 200_000
_OPEN = re.compile(r"<!doctype\s+html[^>]*>|<html[\s>]", re.I)
_SCRIPT = re.compile(r"<script\b.*?(?:</script\s*>|\Z)", re.I | re.S)
_BODY = re.compile(r"<body\b[^>]*>", re.I)

# Runs inside the frame. Semantic hooks a page may carry (both optional):
#   data-step="N"       the N-th thing the narration talks about on this page (1-based)
#   data-alice-id="x"   an element the user may point at
# To the parent:  {type: "alice-canvas:state", token, title, headings, selection, steps, cue, focus}
#                 on load, on selection change, on scroll end and after a click; `focus` is what was clicked
#                 ({step, id, text}). {type: "alice-canvas:pong", token, n} answers a ping.
# From the parent: {type: "alice-canvas:cue", step | id | text} marks the matching element(s) and scrolls to them
#                 (and sets <html data-alice-step="N"> so a page can style its own reveal);
#                 {type: "alice-canvas:theme", css, name} puts another palette's variables into the page (css is
#                 one :root{--name:#RRGGBB;...} block and nothing else; `palette` in the next report says which);
#                 {type: "alice-canvas:ping", n}.
#
# With a theme the bridge also keeps a page on its one sheet: a page whose blocks are higher than the sheet is
# laid out on a larger sheet and scaled down to fit (to 70 % at most), so nothing is cut off at the bottom.
# `fit` in the report is that scale (1: the page fits as written). A draft runs no script and is shown as it is.
# `unseen` in the report counts the narrated elements that have words and cannot be seen (0 on a sound page).
BRIDGE_JS = r"""
(function () {
  var MAX = 6, timer = 0, token = %(token)s, cue = 0, focus = null, palette = "";
  var VARS = /^:root\{(--[a-z0-9-]+:#[0-9A-Fa-f]{6};)+\}$/, scale = 1, MIN_FIT = 0.7, waits = 0, settled = false;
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
                         selection: sel, steps: steps(), cue: cue, focus: focus, palette: palette, fit: scale,
                         unseen: unseen() }, "*");
  }
  function sheet() {
    var kids = [], all = document.body ? document.body.children : [], i;
    for (i = 0; i < all.length; i++) if (!/^(SCRIPT|STYLE|LINK|TEMPLATE)$/.test(all[i].tagName)) kids.push(all[i]);
    return kids.length === 1 ? kids[0] : null;
  }
  // how many of the things the narration talks about have words and cannot be seen: no size, or off the sheet
  function unseen() {
    var els = document.querySelectorAll("[data-step]"), n = 0;
    var W = document.documentElement.clientWidth, H = document.documentElement.clientHeight;
    if (!(W > 0 && H > 0)) return 0;
    for (var i = 0; i < els.length; i++) {
      if (!txt(els[i].textContent, 4)) continue;
      var r = els[i].getBoundingClientRect();
      if (!(r.width > 1 && r.height > 1) || r.top >= H || r.bottom <= 0 || r.left >= W || r.right <= 0) n++;
    }
    return n;
  }
  // A background drawing that takes room in the flow pushes the words off the sheet (seen with a page whose own
  // rule put its full-size decoration back into the flow). A child of the sheet that is a drawing with no words
  // and nothing to point at, in the flow and tall, is laid behind the rest.
  function settle() {
    var p = sheet(), H = document.documentElement.clientHeight;
    if (settled || !p || !(H > 0)) return;
    settled = true;
    for (var i = 0; i < p.children.length; i++) {
      var c = p.children[i];
      if (c.tagName.toLowerCase() !== "svg" && c.getAttribute("aria-hidden") !== "true") continue;
      if (c.hasAttribute("data-step") || c.hasAttribute("data-alice-id")) continue;
      if (c.querySelector("[data-step],[data-alice-id],text") || txt(c.textContent, 4)) continue;
      var pos = getComputedStyle(c).position;
      if (pos === "absolute" || pos === "fixed" || c.getBoundingClientRect().height < H * 0.4) continue;
      c.style.setProperty("position", "absolute", "important");
      c.style.inset = "0"; c.style.zIndex = "-1"; c.style.pointerEvents = "none";
      p.style.isolation = "isolate";
      if (getComputedStyle(p).position === "static") p.style.position = "relative";
    }
  }
  function fit() {
    // only a page that builds on the theme, and only one that is a single sheet: its blocks are measured at
    // their own height (the ones that take what room is left, a drawing for one, count as nothing)
    if (scale !== 1 || !document.body || !document.querySelector("style[data-alice-theme]")) return;
    var p = sheet(), i;
    if (!p) return;
    var W = document.documentElement.clientWidth, H = document.documentElement.clientHeight;
    if (!(W > 0 && H > 0)) return later();
    var keep = p.style.cssText, was = [];
    p.style.height = "auto"; p.style.minHeight = "0"; p.style.overflow = "visible";
    for (i = 0; i < p.children.length; i++) { was.push(p.children[i].style.flex); p.children[i].style.flex = "none"; }
    var need = p.scrollHeight;
    for (i = 0; i < p.children.length; i++) p.children[i].style.flex = was[i];
    p.style.cssText = keep;
    if (!(need > 0)) return later();
    if (need <= H + 1) return;
    scale = Math.max(MIN_FIT, Math.round(H / need * 1000) / 1000);
    p.style.width = (W / scale) + "px"; p.style.height = (H / scale) + "px";
    p.style.transformOrigin = "0 0"; p.style.transform = "scale(" + scale + ")";
    soon();
  }
  function refit() { try { settle(); fit(); } catch (e) {} }
  // the frame has no size, or nothing in it has a height: it is not laid out yet (it is being put into the
  // panel, or it is not the page that is shown). It is looked at again shortly, and whenever its size changes.
  function later() { if (waits++ < 40) setTimeout(refit, 150); }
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
  window.addEventListener("load", function () { refit(); soon(); });
  document.addEventListener("selectionchange", soon);
  window.addEventListener("scroll", soon, { passive: true });
  window.addEventListener("resize", function () { refit(); soon(); });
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
    if (d.type === "alice-canvas:theme") {
      var st = document.querySelector("style[data-alice-theme-vars]");
      if (st && typeof d.css === "string" && d.css.length < 4000 && VARS.test(d.css)) {
        st.textContent = d.css; palette = txt(d.name, 60); soon();
      }
      return;
    }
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
  refit();
  soon();
})();
"""


def _theme_style(css: str | None, palette: str | None = None) -> str:
    # (a "</style" in a comment or a string of the stylesheet would end the element early)
    def element(attr: str, text: str) -> str:
        return f"<style {attr}>" + re.sub(r"</(style)", r"<\\/\1", text, flags=re.I) + "</style>"
    if not css:
        return ""
    return element("data-alice-theme", css) + (element(THEME_VARS, palette) if palette else "")


def _lib_script(source: str) -> str:
    # a library's own "</script" would end the element early
    return "<script>" + re.sub(r"</(script)", r"<\\/\1", source, flags=re.I) + "</script>"


def render_page(raw: bytes | str, *, token: str = "", libs: Mapping[str, str] | None = None,
                bridge: bool = True, theme: str | None = None, palette: str | None = None) -> str:
    """The frame document for one stored page. ``token`` comes back in every bridge message (the parent uses it
    to tell which page revision a report belongs to). ``theme``: the stylesheet every page gets, ``palette``: the
    ``:root{...}`` block of its colours. Never raises on odd input: bytes that are not UTF-8 are replaced, a
    document without ``<body>`` gets the bridge appended."""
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
    return head + _theme_style(theme, palette) + text


def render_draft(text: str, *, theme: str | None = None, palette: str | None = None) -> str | None:
    """The frame document for a page that is still being written: ``text`` is the model's answer as far as it has
    come (``theme``, ``palette``: as for ``render_page``). What comes back can do nothing: every ``<script>`` is
    taken out (one that is not closed yet, too, with all that follows it), its policy allows no script and no request, and the browser loads it into a frame that
    may run none (``sandbox=""``). A tag the text breaks off in is left out. None while there is nothing of the
    page's body to show, or when the text is no page."""
    if not isinstance(text, str) or len(text) > DRAFT_CHARS:
        return None
    start = _OPEN.search(text)
    if start is None:
        return None
    text = _SCRIPT.sub("", _DOCTYPE.sub("", text[start.start():], count=1))
    cut = text.rfind("<")
    if cut > text.rfind(">"):
        text = text[:cut]                            # (the tag that is being written right now)
    body = _BODY.search(text)
    if body is None or not text[body.end():].strip():
        return None
    return ('<!doctype html><meta http-equiv="Content-Security-Policy" content="' + html.escape(DRAFT_CSP, quote=True)
            + '"><meta charset="utf-8">' + _theme_style(theme, palette) + text)


__all__ = ["BRIDGE_JS", "CSP", "DRAFT_CSP", "THEME_VARS", "render_draft", "render_page"]
