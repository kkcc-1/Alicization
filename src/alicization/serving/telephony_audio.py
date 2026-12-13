"""Telephony & OpenAI Realtime audio codecs + stateful Kaiser-windowed polyphase FIR resampling.

Supports all standard OpenAI Realtime API (GA and Beta) audio formats:
  * ``audio/pcmu`` (Beta: ``g711_ulaw``): ITU-T G.711 mu-law, 8 kHz, 1 byte/sample
  * ``audio/pcma`` (Beta: ``g711_alaw``): ITU-T G.711 A-law, 8 kHz, 1 byte/sample
  * ``audio/pcm``  (Beta: ``pcm16``):     signed 16-bit little-endian linear PCM (default 24 kHz)

Why polyphase Kaiser-windowed FIR instead of linear interpolation (``audioop.ratecv``):
  Linear 8 kHz -> 16 kHz upsampling leaves a 4-8 kHz spectral mirror image only 5-13 dB below the
  0-4 kHz speech band, which degrades Silero VAD and neural ASR on telephony audio. A Kaiser-windowed
  low-pass polyphase FIR filter suppresses aliasing by >55 dB while staying strictly causal, streaming,
  and drift-free across arbitrary chunk boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

# --------------------------------------------------------------------------- ITU-T G.711 lookup tables (pure NumPy)
# Bit-exact ITU-T G.711 mu-law and A-law decoding/encoding tables (avoids deprecated Python 3.12 audioop).

def _build_ulaw_decode_table() -> np.ndarray:
    u = np.arange(256, dtype=np.int32)
    u = ~u & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    t = ((mantissa << 3) + 0x84) << exponent
    t -= 0x84
    out = np.where(sign != 0, -t, t)
    return out.astype(np.int16)


def _build_alaw_decode_table() -> np.ndarray:
    a = np.arange(256, dtype=np.int32) ^ 0x55
    sign = a & 0x80
    exponent = (a >> 4) & 0x07
    mantissa = a & 0x0F
    t = (mantissa << 4) + 8
    t = np.where(exponent != 0, t + 0x100, t)
    t = np.where(exponent > 1, t << np.maximum(exponent - 1, 0), t)
    out = np.where(sign != 0, t, -t)
    return out.astype(np.int16)


_ULAW_DECODE = _build_ulaw_decode_table()
_ALAW_DECODE = _build_alaw_decode_table()


def ulaw_to_pcm16(data: bytes) -> np.ndarray:
    """Decode G.711 mu-law bytes to int16 PCM samples."""
    if not data:
        return np.empty(0, dtype=np.int16)
    idx = np.frombuffer(data, dtype=np.uint8)
    return _ULAW_DECODE[idx]


def alaw_to_pcm16(data: bytes) -> np.ndarray:
    """Decode G.711 A-law bytes to int16 PCM samples."""
    if not data:
        return np.empty(0, dtype=np.int16)
    idx = np.frombuffer(data, dtype=np.uint8)
    return _ALAW_DECODE[idx]


def pcm16_to_ulaw(samples: np.ndarray) -> bytes:
    """Encode int16 PCM samples to G.711 mu-law bytes (ITU-T G.711)."""
    if samples.size == 0:
        return b""
    x = np.asarray(samples, dtype=np.int32)
    sign = np.where(x < 0, 0x80, 0x00)
    mag = np.where(x < 0, -x, x)
    # Clip at G.711 mu-law max magnitude (32635) and add bias (0x84 = 132)
    mag = np.minimum(mag, 32635) + 0x84
    # Segment index 0..7: highest set bit among bits 7..14
    exp = np.zeros_like(mag)
    for seg in range(1, 8):
        exp = np.where(mag >= (1 << (seg + 7)), seg, exp)
    mantissa = (mag >> (exp + 3)) & 0x0F
    ulaw = (~(sign | (exp << 4) | mantissa)) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


def pcm16_to_alaw(samples: np.ndarray) -> bytes:
    """Encode int16 PCM samples to G.711 A-law bytes (ITU-T G.711)."""
    if samples.size == 0:
        return b""
    x = np.asarray(samples, dtype=np.int32)
    # Positive values get bit 7 = 1 before XOR 0x55
    sign = np.where(x >= 0, 0x80, 0x00)
    mag = np.where(x >= 0, x, np.minimum(-x - 1, 32767))
    mag = np.clip(mag, 0, 32767)
    exp = np.zeros_like(mag)
    for seg in range(1, 8):
        exp = np.where(mag >= (1 << (seg + 7)), seg, exp)
    shift = np.where(exp == 0, 4, exp + 3)
    mantissa = (mag >> shift) & 0x0F
    alaw = ((sign | (exp << 4) | mantissa) ^ 0x55) & 0xFF
    return alaw.astype(np.uint8).tobytes()


# --------------------------------------------------------------------------- Stateful polyphase FIR resampler
_FILTER_CACHE: dict[tuple[int, int, int, float], tuple[np.ndarray, int, int, int]] = {}


def _polyphase_bank(src_rate: int, dst_rate: int, half_width: int = 10, beta: float = 5.0
                    ) -> tuple[np.ndarray, int, int, int]:
    key = (src_rate, dst_rate, half_width, beta)
    cached = _FILTER_CACHE.get(key)
    if cached is not None:
        return cached
    g = math.gcd(src_rate, dst_rate)
    up = dst_rate // g
    down = src_rate // g
    max_rate = max(up, down)
    n_taps = 2 * half_width * max_rate + 1
    h = signal.firwin(n_taps, 1.0 / max_rate, window=("kaiser", beta)) * up
    # Pad h to a multiple of `up` so each polyphase branch has equal length L.
    branch_len = math.ceil(len(h) / up)
    pad = branch_len * up - len(h)
    if pad:
        h = np.concatenate([h, np.zeros(pad, dtype=np.float64)])
    # H_poly[p, j] = h[(branch_len - 1 - j) * up + p] so dot(H_poly[p], buf[q : q + L]) computes
    # sum_{k=0}^{L-1} h[k * up + p] * x[q - k] directly over contiguous sliding windows.
    h_poly = np.empty((up, branch_len), dtype=np.float32)
    for p in range(up):
        branch = h[p::up]
        h_poly[p, :] = branch[::-1].astype(np.float32)
    res = (h_poly, up, down, branch_len)
    _FILTER_CACHE[key] = res
    return res


class StreamingResampler:
    """Stateful causal polyphase Kaiser-windowed FIR resampler (float32 in -> float32 out)."""

    def __init__(self, src_rate: int, dst_rate: int, half_width: int = 10, beta: float = 5.0):
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError(f"sample rates must be positive, got {src_rate} -> {dst_rate}")
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.passthrough = (self.src_rate == self.dst_rate)
        if not self.passthrough:
            self._h_poly, self._up, self._down, self._branch_len = _polyphase_bank(
                self.src_rate, self.dst_rate, half_width=half_width, beta=beta
            )
            self._hist = np.zeros(self._branch_len - 1, dtype=np.float32)
            self._m = 0  # next output phase offset in upsampled grid relative to current chunk start
        else:
            self._h_poly = np.empty((0, 0), dtype=np.float32)
            self._up = self._down = self._branch_len = 1
            self._hist = np.empty(0, dtype=np.float32)
            self._m = 0

    def reset(self) -> None:
        if not self.passthrough:
            self._hist.fill(0.0)
            self._m = 0

    def push(self, x: np.ndarray) -> np.ndarray:
        """Resample the next contiguous float32 chunk without boundary clicks or sample drift."""
        arr = np.asarray(x, dtype=np.float32)
        n = arr.size
        if n == 0 or self.passthrough:
            return arr.copy() if self.passthrough else np.empty(0, dtype=np.float32)
        buf = np.concatenate([self._hist, arr])
        max_m = n * self._up
        if self._m < max_m:
            ms = np.arange(self._m, max_m, self._down, dtype=np.int64)
            qs = ms // self._up
            ps = ms % self._up
            windows = np.lib.stride_tricks.sliding_window_view(buf, self._branch_len)[qs]
            out = np.einsum("ij,ij->i", windows, self._h_poly[ps], optimize=True).astype(np.float32, copy=False)
            self._m = int(ms[-1] + self._down) - max_m
        else:
            self._m -= max_m
            out = np.empty(0, dtype=np.float32)
        if self._branch_len > 1:
            self._hist = buf[-(self._branch_len - 1):].copy()
        return out


# --------------------------------------------------------------------------- Realtime audio format descriptor
@dataclass(frozen=True)
class RealtimeAudioFormat:
    """Normalized OpenAI Realtime audio format (GA & Beta compatible)."""

    codec: str  # "pcmu" | "pcma" | "pcm16"
    rate: int   # 8000 for G.711, 24000 (or custom) for pcm16

    @property
    def bytes_per_sample(self) -> int:
        return 1 if self.codec in ("pcmu", "pcma") else 2

    @property
    def ga_dict(self) -> dict[str, Any]:
        if self.codec == "pcmu":
            return {"type": "audio/pcmu"}
        if self.codec == "pcma":
            return {"type": "audio/pcma"}
        return {"type": "audio/pcm", "rate": self.rate}

    @property
    def beta_name(self) -> str:
        if self.codec == "pcmu":
            return "g711_ulaw"
        if self.codec == "pcma":
            return "g711_alaw"
        return "pcm16"


def parse_realtime_audio_format(raw: Any, *, default: RealtimeAudioFormat | None = None) -> RealtimeAudioFormat:
    """Parse either a GA format object ``{"type": "audio/pcmu"}`` / ``{"type": "audio/pcm", "rate": 24000}``
    or a Beta string ``"g711_ulaw"`` / ``"g711_alaw"`` / ``"pcm16"``."""
    if raw is None:
        return default or RealtimeAudioFormat("pcm16", 24000)
    if isinstance(raw, RealtimeAudioFormat):
        return raw
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("g711_ulaw", "audio/pcmu", "pcmu", "ulaw"):
            return RealtimeAudioFormat("pcmu", 8000)
        if s in ("g711_alaw", "audio/pcma", "pcma", "alaw"):
            return RealtimeAudioFormat("pcma", 8000)
        if s in ("pcm16", "audio/pcm", "pcm"):
            return RealtimeAudioFormat("pcm16", 24000)
        raise ValueError(f"unsupported audio format: {raw!r}")
    if isinstance(raw, dict):
        typ = str(raw.get("type") or "").strip().lower()
        if typ in ("audio/pcmu", "g711_ulaw", "pcmu"):
            return RealtimeAudioFormat("pcmu", int(raw.get("rate") or 8000))
        if typ in ("audio/pcma", "g711_alaw", "pcma"):
            return RealtimeAudioFormat("pcma", int(raw.get("rate") or 8000))
        if typ in ("audio/pcm", "pcm16", "pcm"):
            rate = int(raw.get("rate") or 24000)
            if rate <= 0:
                raise ValueError(f"invalid audio/pcm rate: {rate!r}")
            return RealtimeAudioFormat("pcm16", rate)
        raise ValueError(f"unsupported audio format object: {raw!r}")
    raise ValueError(f"unsupported audio format value: {raw!r}")


# --------------------------------------------------------------------------- Uplink & Downlink converters
class TelephonyUplinkConverter:
    """Convert client OpenAI Realtime uplink bytes (pcmu/pcma/pcm16) -> 16 kHz PCM16 bytes for DuplexController."""

    def __init__(self, fmt: RealtimeAudioFormat, target_rate: int = 16000):
        self.fmt = fmt
        self.target_rate = int(target_rate)
        self._resampler = StreamingResampler(fmt.rate, self.target_rate)
        self._odd_byte = b""

    def reset(self) -> None:
        self._resampler.reset()
        self._odd_byte = b""

    def convert(self, data: bytes) -> bytes:
        if not data:
            return b""
        if self.fmt.codec == "pcmu":
            pcm = ulaw_to_pcm16(data)
        elif self.fmt.codec == "pcma":
            pcm = alaw_to_pcm16(data)
        else:
            raw = self._odd_byte + data
            if len(raw) & 1:
                self._odd_byte = raw[-1:]
                raw = raw[:-1]
            else:
                self._odd_byte = b""
            if not raw:
                return b""
            pcm = np.frombuffer(raw, dtype="<i2")
        if self._resampler.passthrough:
            return pcm.astype("<i2", copy=False).tobytes()
        f32 = pcm.astype(np.float32) / 32768.0
        out_f32 = self._resampler.push(f32)
        if out_f32.size == 0:
            return b""
        out_i16 = np.clip(np.round(out_f32 * 32767.0), -32768, 32767).astype("<i2")
        return out_i16.tobytes()


class TelephonyDownlinkConverter:
    """Convert DuplexController downlink PCM16 bytes (44.1 kHz) -> client Realtime format (pcmu/pcma/pcm16)."""

    def __init__(self, fmt: RealtimeAudioFormat, source_rate: int = 44100):
        self.fmt = fmt
        self.source_rate = int(source_rate)
        self._resampler = StreamingResampler(self.source_rate, fmt.rate)
        self._odd_byte = b""

    def reset(self) -> None:
        self._resampler.reset()
        self._odd_byte = b""

    def convert(self, pcm16_bytes: bytes) -> tuple[bytes, int]:
        """Return ``(encoded_bytes, output_sample_count)``."""
        if not pcm16_bytes:
            return b"", 0
        raw = self._odd_byte + pcm16_bytes
        if len(raw) & 1:
            self._odd_byte = raw[-1:]
            raw = raw[:-1]
        else:
            self._odd_byte = b""
        if not raw:
            return b"", 0
        pcm = np.frombuffer(raw, dtype="<i2")
        if self._resampler.passthrough:
            out_i16 = pcm
        else:
            f32 = pcm.astype(np.float32) / 32768.0
            out_f32 = self._resampler.push(f32)
            if out_f32.size == 0:
                return b"", 0
            out_i16 = np.clip(np.round(out_f32 * 32767.0), -32768, 32767).astype("<i2")
        n_samples = int(out_i16.size)
        if self.fmt.codec == "pcmu":
            return pcm16_to_ulaw(out_i16), n_samples
        if self.fmt.codec == "pcma":
            return pcm16_to_alaw(out_i16), n_samples
        return out_i16.tobytes(), n_samples
