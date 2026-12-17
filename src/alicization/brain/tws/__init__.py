"""Training-Free Think-While-Speaking (TWS) dual-stream runtime for Alicization."""

from alicization.brain.tws.backends import (
    StreamPiece,
    TurnContext,
    TwsBackend,
    VllmCompletionBackend,
    VllmOmniAudioBackend,
    build_tws_backend,
    render_chatml_prompt,
)
from alicization.brain.tws.config import TwsConfig
from alicization.brain.tws.engine import PlaybackMonitor, TwsTurnEngine, TwsTurnResult
from alicization.brain.tws.pace import Pace, norm_lang, wants_thinking
from alicization.brain.tws.spoken import SpokenPipeline, SpokenText, last_segment_mark, speakable

__all__ = [
    "Pace",
    "PlaybackMonitor",
    "SpokenPipeline",
    "SpokenText",
    "StreamPiece",
    "TurnContext",
    "TwsBackend",
    "TwsConfig",
    "TwsTurnEngine",
    "TwsTurnResult",
    "VllmCompletionBackend",
    "VllmOmniAudioBackend",
    "build_tws_backend",
    "last_segment_mark",
    "norm_lang",
    "render_chatml_prompt",
    "speakable",
    "wants_thinking",
]
