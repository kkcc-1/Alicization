"""Async client for the Alice-TTS worker."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from alicization.ipc.framing import PcmFrame
from alicization.ipc.uds import WorkerClient


@dataclass
class TtsResult:
    frames: int = 0
    samples: int = 0
    audio_s: float = 0.0
    natural_eos: bool = False
    cancelled: bool = False
    timing: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    path: dict[str, Any] = field(default_factory=dict)   # which worker paths served the request


class TtsClient:
    def __init__(self, socket_path: str):
        self._c = WorkerClient(socket_path)

    async def connect(self, retries: int = 50) -> None:
        await self._c.connect(retries=retries)

    def close(self) -> None:
        self._c.close()

    def new_handle(self) -> int:
        return self._c.new_handle()

    async def info(self) -> dict[str, Any]:
        return await self._c.call("info")

    async def warm_ref(self, reference_audio: str, reference_text: str, *,
                       lang: str | None = None, modes: list[str] | None = None
) -> AsyncIterator[dict[str, Any]]:
        """Pre-encode reference audio and prefill AR prompt prefix caches; yields progress dicts then done dict."""
        extra: dict[str, Any] = {}
        if lang is not None:
            extra["lang"] = lang
        if modes is not None:
            extra["modes"] = list(modes)
        async for item in self._c.request("warm_ref", reference_audio=reference_audio,
                                          reference_text=reference_text, **extra):
            if isinstance(item, dict):
                yield item
                if item.get("done"):
                    return

    async def synthesize(self, text: str, *, audio_handle: int, epoch: int = 0,
                         emotion: str | None = None, reference_audio: str | None = None,
                         reference_text: str | None = None, seed: int = 0,
                         chunk_ramp: tuple[int, ...] = (5, 10, 20), guidance: float | None = None,
                         intensity: str | None = None, max_frames: int | None = None,
                         rid: str | None = None, fast: bool | None = None, codec_stream: bool | None = None,
                         segments: list[dict[str, Any]] | None = None, context: dict[str, Any] | None = None,
                         mode: str | None = None
) -> AsyncIterator[PcmFrame | dict[str, Any] | TtsResult]:
        """Yields PcmFrame (44.1 kHz int16 suffixes), chunk-event dicts, then TtsResult.
        Pass ``rid`` to be able to ``cancel(rid)`` mid-stream. ``fast`` / ``codec_stream`` = False force the
        reference frame loop / full-prefix decode on a worker started with the fast paths (A/B checks).
        ``segments`` / ``context``: several emotions in one sentence (tts/multi_emotion.py); sent only when given.
        ``mode``: optional voice LoRA mode (e.g. ``"ja"`` / ``"zh"`` / ``"en"`` / ``"base"``) for unified multi-LoRA workers."""
        extra: dict[str, Any] = {}
        if segments is not None:
            extra["segments"] = segments
        if context is not None:
            extra["context"] = context
        if fast is not None:
            extra["fast"] = fast
        if codec_stream is not None:
            extra["codec_stream"] = codec_stream
        if mode is not None:
            extra["mode"] = mode
        async for item in self._c.request("synthesize", audio_handle=audio_handle, rid=rid, text=text,
                                          epoch=epoch, emotion=emotion, reference_audio=reference_audio,
                                          reference_text=reference_text, seed=seed,
                                          chunk_ramp=list(chunk_ramp), guidance=guidance,
                                          intensity=intensity, max_frames=max_frames, **extra):
            if isinstance(item, PcmFrame):
                yield item
            elif item.get("done"):
                yield TtsResult(frames=item.get("frames", 0), samples=item.get("samples", 0),
                                audio_s=item.get("audio_s", 0.0), natural_eos=bool(item.get("natural_eos")),
                                cancelled=bool(item.get("cancelled")), timing=item.get("timing", {}),
                                error=item.get("error"), path=item.get("path", {}))
                return
            else:
                yield item

    async def cancel(self, request_id: str) -> None:
        await self._c.cancel(request_id)
