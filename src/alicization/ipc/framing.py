"""Length-prefixed framing over Unix-domain sockets.

Two frame kinds share one stream:
  * JSON control frames  : ``u32 length | u8 kind=0 | payload(utf-8 JSON)``
  * binary PCM frames    : ``u32 length | u8 kind=1 | header(28 bytes) | int16 PCM``

PCM header (little endian):
  ``u16 epoch | u32 audio_handle | u32 seq | u32 start_sample | u32 n_samples | u32 sample_rate | u8 flags | u8 reserved | u16 reserved``

``audio_handle`` identifies the response (internal architecture); ``flags`` bit0 marks the
final frame of a response, bit1 marks a clause boundary.
"""

from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass
from typing import Any

KIND_JSON = 0
KIND_PCM = 1

_LEN = struct.Struct("<I")
_PCM_HDR = struct.Struct("<HIIIIIBBH")
PCM_HEADER_SIZE = _PCM_HDR.size  # 28
MAX_FRAME = 64 * 1024 * 1024

FLAG_FINAL = 0x01
FLAG_CLAUSE_END = 0x02


@dataclass(slots=True)
class PcmFrame:
    epoch: int
    audio_handle: int
    seq: int
    start_sample: int
    n_samples: int
    sample_rate: int
    flags: int
    pcm: bytes  # int16 little-endian mono

    @property
    def final(self) -> bool:
        return bool(self.flags & FLAG_FINAL)

    def pack(self) -> bytes:
        hdr = _PCM_HDR.pack(self.epoch, self.audio_handle, self.seq, self.start_sample,
                            self.n_samples, self.sample_rate, self.flags, 0, 0)
        return hdr + self.pcm

    @classmethod
    def unpack(cls, body: bytes) -> "PcmFrame":
        (epoch, handle, seq, start, n, sr, flags, _r0, _r1) = _PCM_HDR.unpack_from(body, 0)
        return cls(epoch, handle, seq, start, n, sr, flags, body[PCM_HEADER_SIZE:])


def encode_json(obj: dict[str, Any]) -> bytes:
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return _LEN.pack(len(payload) + 1) + bytes([KIND_JSON]) + payload


def encode_pcm(frame: PcmFrame) -> bytes:
    body = frame.pack()
    return _LEN.pack(len(body) + 1) + bytes([KIND_PCM]) + body


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """Return ``(kind, body)``; raises ``asyncio.IncompleteReadError`` on EOF."""
    raw = await reader.readexactly(_LEN.size)
    (length,) = _LEN.unpack(raw)
    if length < 1 or length > MAX_FRAME:
        raise ValueError(f"bad frame length {length}")
    body = await reader.readexactly(length)
    return body[0], body[1:]


def decode_frame(kind: int, body: bytes) -> dict[str, Any] | PcmFrame:
    if kind == KIND_JSON:
        return json.loads(body.decode("utf-8"))
    if kind == KIND_PCM:
        return PcmFrame.unpack(body)
    raise ValueError(f"unknown frame kind {kind}")


class FrameWriter:
    """Serialises writes on one StreamWriter; control frames may be prioritised by the caller."""

    def __init__(self, writer: asyncio.StreamWriter):
        self._w = writer
        self._lock = asyncio.Lock()

    async def send_json(self, obj: dict[str, Any]) -> None:
        async with self._lock:
            self._w.write(encode_json(obj))
            await self._w.drain()

    async def send_pcm(self, frame: PcmFrame) -> None:
        async with self._lock:
            self._w.write(encode_pcm(frame))
            await self._w.drain()

    def close(self) -> None:
        self._w.close()
