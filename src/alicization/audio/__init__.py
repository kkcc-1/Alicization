"""Audio primitives: stateful resampling, re-framing, ring buffer, fades, PCM16 conversion.

All positions are expressed as cumulative sample counts at a stated sample rate
(internal architecture and the audio-alignment rules in the plan).
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

INT16_SCALE = 32767.0


def f32_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * INT16_SCALE).astype("<i2").tobytes()


def pcm16_to_f32(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / INT16_SCALE


def rms_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * math.log10(max(r, 1e-6))


def fade_out(x: np.ndarray, ms: float, sr: int) -> np.ndarray:
    """Linear fade-out applied in place over the last ``ms`` milliseconds."""
    n = min(len(x), int(sr * ms / 1000.0))
    if n > 0:
        x[-n:] = x[-n:] * np.linspace(1.0, 0.0, n, dtype=np.float32)
    return x


class Framer:
    """Re-frames arbitrary-length chunks into fixed-size frames, keeping the remainder."""

    def __init__(self, frame: int):
        self.frame = frame
        self._buf = np.zeros(0, dtype=np.float32)
        self.consumed = 0  # samples emitted so far

    def push(self, x: np.ndarray) -> list[np.ndarray]:
        if self._buf.size:
            x = np.concatenate([self._buf, x])
        n = (len(x) // self.frame) * self.frame
        frames = [x[i:i + self.frame] for i in range(0, n, self.frame)]
        self._buf = x[n:].copy()
        self.consumed += n
        return frames


class RingBuffer:
    """Float32 ring buffer indexed by absolute sample position."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._buf = np.zeros(capacity, dtype=np.float32)
        self.end = 0  # absolute position of the next sample to be written

    @property
    def start(self) -> int:
        return max(0, self.end - self.capacity)

    def write(self, x: np.ndarray) -> None:
        n = len(x)
        if n >= self.capacity:
            self._buf[:] = x[-self.capacity:]
            self.end += n
            return
        pos = self.end % self.capacity
        first = min(n, self.capacity - pos)
        self._buf[pos:pos + first] = x[:first]
        if n > first:
            self._buf[: n - first] = x[first:]
        self.end += n

    def read(self, start: int, end: int) -> np.ndarray:
        start = max(start, self.start)
        end = min(end, self.end)
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        idx = np.arange(start, end) % self.capacity
        return self._buf[idx].copy()


class StatefulResampler:
    """Anti-aliased streaming resampler that keeps fractional phase continuous across chunks.

    Uses ``soxr.ResampleStream`` when ``soxr`` is installed, otherwise falls back to the causal
    Kaiser-windowed polyphase FIR resampler (``scipy.signal.firwin`` via ``StreamingResampler``).
    Never uses aliased linear interpolation.
    """

    def __init__(self, src_rate: int, dst_rate: int):
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError(f"sample rates must be positive, got {src_rate} -> {dst_rate}")
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.ratio = self.dst_rate / self.src_rate
        self.src_consumed = 0
        self.dst_produced = 0
        self._soxr = None
        self._poly = None
        if self.src_rate != self.dst_rate:
            try:
                import soxr

                self._soxr = soxr.ResampleStream(
                    self.src_rate, self.dst_rate, 1, dtype="float32", quality="HQ"
                )
            except ImportError:
                from alicization.serving.telephony_audio import StreamingResampler

                self._poly = StreamingResampler(self.src_rate, self.dst_rate)

    def process(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self.src_rate == self.dst_rate:
            self.src_consumed += len(arr)
            self.dst_produced += len(arr)
            return arr
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float32)
        if self._soxr is not None:
            out = np.asarray(self._soxr.resample_chunk(arr, last=False), dtype=np.float32)
        else:
            assert self._poly is not None
            out = self._poly.push(arr)
        self.src_consumed += len(arr)
        self.dst_produced += len(out)
        return out


class SlidingWindow:
    """Keeps the last ``seconds`` of audio for models that need a fixed context (smart-turn)."""

    def __init__(self, sr: int, seconds: float):
        self.sr = sr
        self.max = int(sr * seconds)
        self._chunks: deque[np.ndarray] = deque()
        self._len = 0

    def push(self, x: np.ndarray) -> None:
        self._chunks.append(x)
        self._len += len(x)
        while self._len - len(self._chunks[0]) >= self.max and len(self._chunks) > 1:
            self._len -= len(self._chunks.popleft())

    def get(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        x = np.concatenate(list(self._chunks))
        return x[-self.max:]

    def clear(self) -> None:
        self._chunks.clear()
        self._len = 0
