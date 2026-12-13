#!/usr/bin/env python3
"""Fetch optional LivLiv characters on demand into a local git-ignored directory.

Why this script exists:
  * Alicization bundles ONLY ``Kujira (p01)`` (CC BY-NC-SA 4.0) together with the Apache-2.0
    ``@livliv-dev/player`` engine.
  * LivLiv's other featured characters are governed by the LivLiv Featured Characters License 1.1
    ("You may — distribute unchanged as part of the LivLiv Player repository (or a fork)";
    "You may not — separately distribute"), so they must not be redistributed inside third-party
    repositories.
  * This helper lets end users download an upstream character on demand directly from
    ``livliv-dev/player`` while keeping the upstream LICENSE.md and CREDITS.md beside the model.

Usage:
  python scripts/fetch_livliv_character.py --list
  python scripts/fetch_livliv_character.py v05
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

UPSTREAM_REPO = "livliv-dev/player"
PINNED_COMMIT = "58a5a4fc6463347009382daf9aa320645f61aba2"
RAW_BASE = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{PINNED_COMMIT}"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "deploy" / "data" / "characters"

ALLOWED_ASSET_EXTS = frozenset({".webp", ".png", ".jpg", ".jpeg", ".json"})
LAYER_IMAGE_KEYS = ("texture", "mask", "talk", "brow_tex")

# Characters excluded from automatic download for licensing / mascot reasons:
BLOCKED_IDS = {
    "p03": "Pen (p03): LivLiv holds and grants no rights in this character (characters/CREDITS.md).",
}
MASCOT_IDS = {
    "d03": "Nana (d03) is LivLiv's official mascot and must not be used as another product/brand mascot.",
    "d03ft": "Nana (d03ft) is LivLiv's official mascot and must not be used as another product/brand mascot.",
}

# Verified featured characters at pinned commit 58a5a4fc6463347009382daf9aa320645f61aba2
AVAILABLE_CHARACTERS = {
    "char06": ("Aoi", "LivLiv Featured Characters License 1.1"),
    "char07": ("Sora", "LivLiv Featured Characters License 1.1"),
    "d01": ("Yui", "LivLiv Featured Characters License 1.1"),
    "d02": ("Leo", "LivLiv Featured Characters License 1.1"),
    "f05": ("Tsubaki", "LivLiv Featured Characters License 1.1"),
    "f06": ("Neve", "LivLiv Featured Characters License 1.1"),
    "f07": ("Juno", "LivLiv Featured Characters License 1.1"),
    "f08": ("Viola", "LivLiv Featured Characters License 1.1"),
    "k01": ("Sena", "LivLiv Featured Characters License 1.1"),
    "k02": ("Elio", "LivLiv Featured Characters License 1.1"),
    "p01": ("Kujira", "CC BY-NC-SA 4.0 (already bundled in web/assets/kujira/)"),
    "p02": ("Kujira Q", "CC BY-NC-SA 4.0"),
    "s01": ("Hana", "LivLiv Featured Characters License 1.1"),
    "v01": ("Aster", "LivLiv Featured Characters License 1.1"),
    "v03": ("Mira", "LivLiv Featured Characters License 1.1"),
    "v04": ("Kai", "LivLiv Featured Characters License 1.1"),
    "v05": ("Lilith", "LivLiv Featured Characters License 1.1"),
    "v06": ("Usa", "LivLiv Featured Characters License 1.1"),
    "v07": ("Stella", "LivLiv Featured Characters License 1.1"),
    "w01": ("Max", "LivLiv Featured Characters License 1.1"),
}


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "alicization-livliv-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def _safe_rel(raw: str) -> str | None:
    """Validate and normalize a relative asset path from an untrusted model.json."""
    if not raw or not isinstance(raw, str):
        return None
    if any(ch in raw for ch in ("\\", ":", "\x00", "\r", "\n")):
        return None
    if raw.startswith(("/", "http://", "https://")):
        return None
    p = PurePosixPath(raw)
    if p.is_absolute() or not p.parts:
        return None
    if any(part in ("", ".", "..") for part in p.parts):
        return None
    norm = p.as_posix()
    if norm == "model.json":
        return None
    if p.suffix.lower() not in ALLOWED_ASSET_EXTS:
        return None
    return norm


def _collect_asset_paths(model: dict) -> list[str]:
    """Extract every relative asset path required by @livliv-dev/player for a LivLiv v4 model.json.

    Explicitly covers layer textures, mouth/blink frame arrays (`layers[*].frames[]`), masks,
    talk/brow overlays, `files.*` entries, and `keyforms`. Rejects unsafe or non-allowlisted paths.
    """
    candidates: list[str] = []

    for layer in model.get("layers") or []:
        if not isinstance(layer, dict):
            continue
        for key in LAYER_IMAGE_KEYS:
            val = layer.get(key)
            if isinstance(val, str):
                candidates.append(val)
        frames = layer.get("frames")
        if isinstance(frames, list):
            for item in frames:
                if isinstance(item, str):
                    candidates.append(item)

    files = model.get("files")
    if isinstance(files, dict):
        for val in files.values():
            if isinstance(val, str):
                candidates.append(val)

    keyforms = model.get("keyforms")
    if isinstance(keyforms, str):
        candidates.append(keyforms)

    paths: set[str] = set()
    for raw in candidates:
        safe = _safe_rel(raw)
        if safe is not None:
            paths.add(safe)
    return sorted(paths)


def download_character(char_id: str, out_root: Path, *, allow_mascot: bool = False) -> Path:
    if char_id in BLOCKED_IDS:
        raise SystemExit(f"Refusing to download {char_id}: {BLOCKED_IDS[char_id]}")
    if char_id in MASCOT_IDS and not allow_mascot:
        raise SystemExit(
            f"Refusing to download {char_id} by default: {MASCOT_IDS[char_id]}\n"
            "Pass --allow-mascot only for personal non-mascot testing."
)
    if char_id not in AVAILABLE_CHARACTERS and char_id not in MASCOT_IDS:
        raise SystemExit(
            f"Unknown character id {char_id!r}. Run with --list to see verified ids at commit {PINNED_COMMIT[:7]}."
)

    out_root = out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    dest = out_root / char_id
    if dest.is_symlink():
        raise SystemExit(f"Refusing to write into symlinked destination: {dest}")

    stage = out_root / f".staging-{char_id}-{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    stage_root = stage.resolve()
    char_base = f"{RAW_BASE}/characters/{char_id}"

    try:
        # 1. Fetch & parse model.json into staging dir
        model_bytes = _fetch_bytes(f"{char_base}/model.json")
        model = json.loads(model_bytes.decode("utf-8"))
        if not isinstance(model, dict) or not isinstance(model.get("layers"), list):
            raise RuntimeError(f"Invalid LivLiv model.json returned for {char_id}")
        (stage / "model.json").write_bytes(model_bytes)

        # 2. Fetch all referenced textures, mouth frames, keyforms, and optional avatars
        rel_paths = _collect_asset_paths(model)
        optional_extras = {"avatar.webp", "cover.webp"}
        for extra in sorted(optional_extras):
            if extra not in rel_paths:
                rel_paths.append(extra)

        downloaded = 1
        for rel in rel_paths:
            target = (stage / rel).resolve()
            if not target.is_relative_to(stage_root):
                raise RuntimeError(f"Refusing unsafe asset path outside staging root: {rel!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.write_bytes(_fetch_bytes(f"{char_base}/{rel}"))
                downloaded += 1
            except urllib.error.HTTPError as e:
                if rel in optional_extras and e.code == 404:
                    continue
                raise

        # 3. Require upstream license & credits beside every fetched character
        for doc in ("LICENSE.md", "CREDITS.md"):
            doc_bytes = _fetch_bytes(f"{RAW_BASE}/characters/{doc}")
            (stage / f"UPSTREAM_{doc}").write_bytes(doc_bytes)

        # 4. Atomically publish only after every required file and notice succeeded
        backup = None
        if dest.exists():
            backup = out_root / f".backup-{char_id}-{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            dest.rename(backup)
        try:
            stage.rename(dest)
        except Exception:
            if backup is not None and backup.exists() and not dest.exists():
                backup.rename(dest)
            raise
        finally:
            if backup is not None and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    name = model.get("name", char_id)
    print(f"Downloaded {char_id} ({name}): {downloaded} files -> {dest}")
    print(f"Load in browser (standalone :18880 / direct serve :18800):")
    print(f"  http://127.0.0.1:18880/?character=/characters/{char_id}/model.json")
    print(f"  (or shorthand: http://127.0.0.1:18880/?character={char_id})")
    if char_id == "p01":
        print('Credit: "Kujira: 上善无形, ZipZipPipe (CC BY-NC-SA 4.0); model by LivLiv" (AI-assisted).')
    elif char_id == "p02":
        print('Credit: "Kujira Q: 上善无形, ZipZipPipe (CC BY-NC-SA 4.0); model by LivLiv" (AI-assisted).')
    else:
        print('Credit: "Characters: LivLiv (livliv.ai)" — LivLiv Featured Characters License 1.1 (AI-assisted).')
        print("Reminder: Do NOT commit or separately distribute LivLiv Featured Characters; no AI training;")
        print("          company commercial use requires prior permission from LivLiv.")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("char_id", nargs="?", help="Character ID to fetch (e.g., v05, k01, s01)")
    parser.add_argument("--list", action="store_true", help="List available character IDs and exit")
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT_DIR),
        help=f"Destination parent directory (default: {DEFAULT_OUT_DIR}, git-ignored)",
)
    parser.add_argument(
        "--allow-mascot",
        action="store_true",
        help="Allow downloading LivLiv mascot Nana (d03/d03ft) strictly for personal non-mascot use",
)
    args = parser.parse_args(argv)

    if args.list or not args.char_id:
        print(f"Upstream: https://github.com/{UPSTREAM_REPO} @ {PINNED_COMMIT}\n")
        for cid, (cname, lic) in sorted(AVAILABLE_CHARACTERS.items()):
            print(f"  {cid:8s}  {cname:10s}  {lic}")
        print("\nNote: On-demand characters download into a local git-ignored folder.")
        return 0

    download_character(args.char_id, Path(args.out), allow_mascot=args.allow_mascot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
