"""Process-wide CPU PyTorch thread floor helper.

Multiple in-process CPU PyTorch models (e.g. StyleTagger with threads=4 and E5Embedder with threads=2)
load in arbitrary order. Calling raw ``torch.set_num_threads(n)`` unconditionally lets a later lower-thread
module silently halve an earlier latency-sensitive model's CPU thread budget. ``configure_cpu_threads``
applies the first explicit request and only upgrades if a subsequent module asks for more threads.
"""

from __future__ import annotations

import threading

_LOCK = threading.Lock()
_CONFIGURED_MAX: int | None = None


def configure_cpu_threads(threads: int | None) -> int | None:
    """Set PyTorch intra-op CPU threads to ``max(prev_explicit, threads)``; returns active thread count."""
    if not threads or threads <= 0:
        return None
    import torch

    global _CONFIGURED_MAX
    with _LOCK:
        target = int(threads)
        if _CONFIGURED_MAX is None or target > _CONFIGURED_MAX:
            torch.set_num_threads(target)
            _CONFIGURED_MAX = target
        return torch.get_num_threads()


def _reset_for_tests() -> None:
    """Reset module state (unit tests only)."""
    global _CONFIGURED_MAX
    with _LOCK:
        _CONFIGURED_MAX = None
