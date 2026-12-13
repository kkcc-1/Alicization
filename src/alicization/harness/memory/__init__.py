"""Long-term memory for the harness (design: internal architecture).

    from alicization.harness.memory import open_store
    store = open_store(cfg.get("memory"))          # None when memory is not configured / disabled

The harness core uses ``harness_memory`` (``controller.harness.memory.factory``): see harness_adapter.py.
"""

from alicization.harness.memory.config import MemoryConfig
from alicization.harness.memory.store import MemoryHit, MemoryStore, hit_lines, open_store
from alicization.harness.memory.harness_adapter import BoundMemory, harness_memory

__all__ = ["BoundMemory", "MemoryConfig", "MemoryHit", "MemoryStore", "harness_memory", "hit_lines", "open_store"]
