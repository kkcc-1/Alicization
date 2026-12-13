"""Release label of the running checkout, shown by the page header and returned by ``/info`` and ``/health``.

Releases are git tags ``desk-v<N>`` (./deploy). Only structural changes and
bug fixes get a new tag; wording / icon commits land on top of the current release without one. So the label is the
highest-numbered ``desk-v<N>`` tag merged into the checkout's HEAD: a text-only commit on V16 still reads ``V16``, a
commit tagged ``desk-v17`` (or a branch holding desk-v16 merged into the V17 line) reads ``V17``.

Computed once at server start, from the checkout this code runs from (not the working directory).
``DESK_VERSION`` overrides the label (deployments that are not git checkouts). Anything going wrong (no git, not a
checkout, no matching tag, git too slow) gives ``None`` and one log line; it never stops the server.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from datetime import datetime, timezone
from typing import Callable, Iterable, Sequence

log = logging.getLogger("serving.version")

# repository root of the checkout this module runs from (src/alicization/serving/ -> ../../..)
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ENV_VAR = "DESK_VERSION"
TAG_PATTERN = "desk-v*"
TAG_RE = re.compile(r"desk-v([0-9]+)")      # whole tag only: desk-live-*, desk-v16-foo do not count
GIT_TIMEOUT_S = 3.0

Runner = Callable[[Sequence[str], str, float], str]


def label_from_tags(tags: Iterable[str]) -> str | None:
    """``["desk-v9", "desk-v16", "desk-live-20261112l"]`` -> ``"V16"`` (numeric order); no release tag -> None."""
    best: int | None = None
    for tag in tags:
        m = TAG_RE.fullmatch(tag.strip())
        if m is not None:
            n = int(m.group(1))
            if best is None or n > best:
                best = n
    return None if best is None else f"V{best}"


def run_git(args: Sequence[str], cwd: str, timeout: float) -> str:
    """stdout of a read-only git command; raises on a missing binary, a non-zero exit or the timeout."""
    out = subprocess.run(["git", *args], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         timeout=timeout, check=True)
    return out.stdout


def _same_dir(a: str, b: str) -> bool:
    return os.path.realpath(a) == os.path.realpath(b)


def detect_version(repo: str = REPO, *, env: dict[str, str] | None = None, timeout: float = GIT_TIMEOUT_S,
                   runner: Runner = run_git) -> dict[str, str | None]:
    """``{"version": "V16" | None, "commit": "8003977" | None}``; never raises."""
    env = os.environ if env is None else env
    override = (env.get(ENV_VAR) or "").strip() or None
    version: str | None = override
    commit: str | None = None
    problem: str | None = None
    try:
        # one call: the checkout root (git must not climb into an enclosing repository) and the short HEAD
        lines = runner(["rev-parse", "--show-toplevel", "--short", "HEAD"], repo, timeout).splitlines()
        if len(lines) != 2 or not lines[1].strip() or not _same_dir(lines[0], repo):
            raise RuntimeError(f"{repo} is not the root of a git checkout")
        commit = lines[1].strip()
        if override is None:
            version = label_from_tags(runner(["tag", "--merged", "HEAD", "--list", TAG_PATTERN], repo, timeout).splitlines())
            if version is None:
                problem = f"no {TAG_PATTERN.replace('*', '<N>')} tag merged into HEAD"
    except subprocess.TimeoutExpired:
        problem = f"git timed out after {timeout:g} s"
    except subprocess.CalledProcessError as e:
        err = (e.stderr or "").strip().splitlines()
        problem = f"git exited {e.returncode}" + (f": {err[-1]}" if err else "")
    except Exception as e:  # noqa: BLE001 - a missing label must never stop the server
        problem = f"{type(e).__name__}: {e}"
    if override is not None:
        log.info("version %s (from %s), commit %s", version, ENV_VAR, commit or "unknown")
    elif version is not None:
        log.info("version %s, commit %s", version, commit)
    else:
        log.info("version unknown (%s), commit %s", problem, commit or "unknown")
    return {"version": version, "commit": commit}


# ------------------------------------------------------------------ when this release went live
UPDATED_ENV_VAR = "DESK_UPDATED_AT"
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")


def _iso_utc(t: datetime) -> str:
    return t.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_updated_at(*, env: dict[str, str] | None = None, now: Callable[[], datetime] | None = None) -> str | None:
    """``"2026-11-18T18:05:12Z"``: the moment this web server process started (every deploy restarts it, so it is when
    the running release went live), UTC to the second. ``DESK_UPDATED_AT`` (ISO 8601 with a zone, e.g.
    ``2026-11-19T03:05:00+09:00``) overrides it, normalised to UTC; a malformed value is ignored with one log line.
    Called once at server start; never raises (None if even the clock fails)."""
    env = os.environ if env is None else env
    try:
        raw = (env.get(UPDATED_ENV_VAR) or "").strip()
        if raw:
            parsed: datetime | None = None
            if _ISO_RE.fullmatch(raw):
                try:
                    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                except ValueError:
                    parsed = None
            if parsed is not None and parsed.tzinfo is not None:
                value = _iso_utc(parsed)
                log.info("updated_at %s (from %s)", value, UPDATED_ENV_VAR)
                return value
            log.warning("ignoring %s=%r (want ISO 8601 with a zone, e.g. 2026-11-19T03:05:00+09:00)",
                        UPDATED_ENV_VAR, raw[:64])
        value = _iso_utc((now or (lambda: datetime.now(timezone.utc)))())
        log.info("updated_at %s (server start)", value)
        return value
    except Exception as e:  # noqa: BLE001 - a missing timestamp must never stop the server
        log.info("updated_at unknown (%s: %s)", type(e).__name__, e)
        return None
