"""Build the hosted copy of the web client (for external static hosts).

Differences from the server-served web/:
  * one classic script `js/app.bundle.js` instead of ES modules for app code, while dynamically importing the
    vendored `@livliv-dev/player` ES module bundle from `vendor/livliv/index.js` (Apache-2.0, zero external CDN
    dependencies; the static host must serve `.js` with a valid JS MIME type and CORS headers if cross-origin)
  * the page defaults to the viewer's own tunnel `ws://127.0.0.1:18800/ws` (main.js HOSTED mode)

usage: python scripts/build_hosted.py --out DIR     (writes the publish `files.json` map into DIR)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
MODULES = [
    "presets.js",
    "i18n.js",
    "engine.js",
    "live2d.js",
    "api.js",
    "persona-admin.js",
    "memory.js",
    "voice-admin.js",
    "live-room.js",
    "memory-id.js",
    "debug-export.js",
    "lang-switch.js",
    "settings-store.js",
    "canvas.js",
    "main.js",
]   # topological dependency order
EXPORT_RE = re.compile(r"^export (?:const|let|var|class|async function|function) ([A-Za-z_$][\w$]*)", re.M)
IMPORT_RE = re.compile(r"^import \{([^}]*)\} from '\./([\w-]+)\.js';\s*$", re.M)


def _mod_ident(mod: str) -> str:
    return re.sub(r"[^A-Za-z0-9_$]", "_", mod)


def bundle() -> str:
    parts = ["window.__ALICIZATION_HOSTED_BUILD = true;", "(() => {", "'use strict';",
             "const __BUNDLE_URL__ = (document.currentScript && document.currentScript.src) || location.href;"]
    seen: set[str] = set()
    for name in MODULES:
        src = open(os.path.join(WEB, "js", name), encoding="utf-8").read()
        mod = name[:-3]
        ident = _mod_ident(mod)
        exports = EXPORT_RE.findall(src)

        def _rewrite_import(m: re.Match[str]) -> str:
            dep = m.group(2)
            if dep not in seen:
                raise RuntimeError(f"build_hosted: {name} imports './{dep}.js' which is missing or ordered later in MODULES")
            bindings = re.sub(r"\b([A-Za-z_$][\w$]*)\s+as\s+([A-Za-z_$][\w$]*)\b", r"\1: \2", m.group(1).strip())
            return f"const {{{bindings}}} = __mod_{_mod_ident(dep)};"

        body = IMPORT_RE.sub(_rewrite_import, src)
        if re.search(r"^\s*import\s+", body, flags=re.M):
            raise RuntimeError(f"build_hosted: unresolved ES import remaining in {name}")
        body = re.sub(r"^export ", "", body, flags=re.M)
        body = body.replace("import.meta.url", "__BUNDLE_URL__")
        parts.append(f"// ---- {name}\nconst __mod_{ident} = (() => {{\n{body}\nreturn {{ {', '.join(exports)} }};\n}})();")
        seen.add(mod)
    parts.append("})();")
    return "\n".join(parts) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = os.path.abspath(args.out)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "js"))
    keep = ["css/main.css", "css/canvas.css", "js/boot.js", "worklets/capture.js", "worklets/playback.js"]
    for rel in keep:
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        shutil.copy2(os.path.join(WEB, rel), os.path.join(out, rel))
    shutil.copytree(os.path.join(WEB, "vendor/livliv"), os.path.join(out, "vendor/livliv"))
    shutil.copytree(os.path.join(WEB, "assets"), os.path.join(out, "assets"))
    with open(os.path.join(out, "js/app.bundle.js"), "w", encoding="utf-8") as f:
        f.write(bundle())
    html = open(os.path.join(WEB, "index.html"), encoding="utf-8").read()
    html = html.replace('<script type="module" src="js/main.js"></script>', '<script src="js/app.bundle.js"></script>')
    assert 'app.bundle.js' in html
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html)
    files = {}
    for dirpath, _, names in os.walk(out):
        for n in names:
            rel = os.path.relpath(os.path.join(dirpath, n), out).replace(os.sep, "/")
            if rel == "index.html":
                continue
            if rel.endswith(("LICENSE", "NOTICE", ".txt")):
                files[rel] = {"from": rel, "contentType": "text/plain"}
            elif rel.endswith(".md"):
                files[rel] = {"from": rel, "contentType": "text/markdown"}
            else:
                files[rel] = rel
    json.dump(files, open(os.path.join(out, "files.json"), "w"), ensure_ascii=False, indent=0)
    print(f"built {out}: {len(files) + 1} files")


if __name__ == "__main__":
    main()
