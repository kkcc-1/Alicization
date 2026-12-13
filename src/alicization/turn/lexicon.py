"""Loaders for frozen calibration prompt templates and multilingual turn-taking lexicons.

All non-English calibration data required for exact parity with the evaluated
``tau2-bench`` ``voice-v1`` configuration is stored as SHA-256-pinned JSON data
files under ``src/alicization/turn/models/`` rather than inline in Python source.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

_MODELS_DIR = Path(__file__).resolve().parent / "models"


@functools.lru_cache(maxsize=4)
def load_turn_model_data(filename: str) -> dict[str, Any]:
    """Load a frozen JSON artifact from ``src/alicization/turn/models/<filename>``."""
    path = _MODELS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def calibrated_prompts(section: str) -> dict[str, Any]:
    """Return a section from ``calibrated_judge_prompts.json``."""
    return load_turn_model_data("calibrated_judge_prompts.json")[section]


def multilingual_lexicon(section: str) -> dict[str, Any]:
    """Return a section from ``multilingual_turn_lexicon.json``."""
    return load_turn_model_data("multilingual_turn_lexicon.json")[section]
