"""Self-hosted custom reference voice + transcript catalog for web upload.

Mirroring ``PersonaCatalog`` (``personas.user_dir``), custom voice upload is strictly opt-in for
self-hosted deployments: it is writable ONLY when ``tts.custom_dir`` (or
``ALICIZATION_CUSTOM_VOICES_DIR``) is configured AND none of ``ALICIZATION_DISABLE_VOICE_UPLOAD``,
``ALICIZATION_BENCH``, or ``controller.benchmark_mode`` is enabled.

Every uploaded audio clip is decoded with strict frame/channel/size caps (preventing compressed
audio OOM bombs), normalized to mono PCM16 WAV, and written atomically under an immutable
content-hashed filename ``<custom_dir>/<lang>/<id>_<sha12>.wav`` outside the catalog lock (only the
small ``state.json`` metadata commit runs under the lock), so TTS reference caches never serve stale audio.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("serving.voices")

VALID_LANGS: tuple[str, ...] = ("ja", "zh", "en")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024        # 10 MiB raw audio upload cap
MAX_MULTIPART_BYTES = MAX_UPLOAD_BYTES + 256 * 1024
MIN_DURATION_S = 1.0
MAX_DURATION_S = 30.0
MIN_AUDIO_RMS = 1e-4
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
MAX_CHANNELS = 8
CANONICAL_SAMPLE_RATE = 44100
MAX_TEXT_CHARS = 500
MAX_NAME_CHARS = 48
MAX_VOICES_PER_LANG = 12
MAX_VOICES_TOTAL = 30
STATE_FILE = "state.json"

FFMPEG_FORMAT_WHITELIST = "wav,mp3,flac,ogg,mov,mp4,m4a,matroska,webm,aac,aiff,caf"

VOICE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")
_REL_WAV_RE = re.compile(r"^(ja|zh|en)/[a-z0-9][a-z0-9_-]{1,47}_[0-9a-f]{12}\.wav$")
_REL_TXT_RE = re.compile(r"^(ja|zh|en)/[a-z0-9][a-z0-9_-]{1,47}_[0-9a-f]{12}\.txt$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BIDI_ZW_RE = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_WS_RE = re.compile(r"\s+")
_TRUTHY = {"1", "true", "yes", "on"}


class VoiceError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _is_env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _strip_unsafe_chars(raw: str, *, replace_ctrl_with: str = "") -> str:
    s = _BIDI_ZW_RE.sub("", raw)
    return _CTRL_RE.sub(replace_ctrl_with, s)


def sanitize_reference_text(raw: Any) -> str:
    if not isinstance(raw, str):
        raise VoiceError("invalid_text", "请填写参考音频对应的参考文本（1–500 字）", 400)
    cleaned = _WS_RE.sub(" ", _strip_unsafe_chars(raw, replace_ctrl_with=" ")).strip()
    if not cleaned:
        raise VoiceError("invalid_text", "参考文本不能为空，请填写与上传音频一致的文本", 400)
    if len(cleaned) > MAX_TEXT_CHARS:
        raise VoiceError("text_too_long", f"参考文本不能超过 {MAX_TEXT_CHARS} 个字符", 400)
    return cleaned


def sanitize_voice_name(raw: Any, fallback_filename: str = "") -> str:
    base = raw if isinstance(raw, str) else ""
    cleaned = _WS_RE.sub(" ", _strip_unsafe_chars(base)).strip()
    if not cleaned and fallback_filename:
        stem = Path(fallback_filename).stem
        cleaned = _WS_RE.sub(" ", _strip_unsafe_chars(stem)).strip()
    if not cleaned:
        cleaned = "自定义音色"
    return cleaned[:MAX_NAME_CHARS].strip() or "自定义音色"


def validate_lang(raw: Any) -> str:
    lang = raw.strip().lower() if isinstance(raw, str) else ""
    if lang not in VALID_LANGS:
        raise VoiceError("invalid_lang", f"语言必须是 {', '.join(VALID_LANGS)} 之一", 400)
    return lang


def validate_voice_id(raw: Any) -> str:
    if not isinstance(raw, str) or not VOICE_ID_RE.match(raw):
        raise VoiceError("invalid_voice_id", "无效的音色 ID", 400)
    return raw


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    _ensure_private_dir(target.parent)
    tmp = target.parent / f".tmp-{os.getpid()}-{uuid.uuid4().hex}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _resolve_within(root: Path, rel: str) -> Path | None:
    if not isinstance(rel, str) or not rel or os.path.isabs(rel):
        return None
    root_res = root.resolve()
    cand = (root_res / rel).resolve()
    try:
        if not cand.is_relative_to(root_res):
            return None
    except AttributeError:
        if os.path.commonpath([str(root_res), str(cand)]) != str(root_res):
            return None
    return cand


def _resample_audio(mono: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return mono
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    # Guard against prime/exotic sample rates (e.g. 8009 Hz) producing huge FIR filters in resample_poly,
    # while still giving 64 kHz (441/640) and 192 kHz (147/640) proper anti-aliased polyphase resampling.
    if up <= 2048 and down <= 2048:
        try:
            from scipy.signal import resample_poly

            return resample_poly(mono.astype(np.float64), up, down).astype(np.float32)
        except Exception:  # noqa: BLE001
            pass
    n_out = max(1, int(round(len(mono) * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def _read_soundfile_bounded(source: Any) -> tuple[np.ndarray, int]:
    """Read at most ``MAX_DURATION_S + 0.5`` seconds of audio so compressed bombs cannot OOM the process."""
    import soundfile as sf

    with sf.SoundFile(source) as f:
        sr = int(f.samplerate)
        ch = int(f.channels)
        if ch < 1 or ch > MAX_CHANNELS or sr < MIN_SAMPLE_RATE or sr > MAX_SAMPLE_RATE:
            raise VoiceError(
                "invalid_audio",
                f"音频声道数（{ch}）或采样率（{sr} Hz）超出允许范围（1–{MAX_CHANNELS} 声道，{MIN_SAMPLE_RATE}–{MAX_SAMPLE_RATE} Hz）",
                400,
)
        cap_frames = int(math.ceil((MAX_DURATION_S + 0.5) * sr))
        data = f.read(frames=cap_frames + 1, dtype="float32", always_2d=True)
        if len(data) > cap_frames:
            raise VoiceError(
                "audio_too_long",
                f"音频时长超过上限，请裁剪至 {MAX_DURATION_S:.0f} 秒以内（建议 5–12 秒）",
                400,
)
        return data, sr


def decode_and_normalize_audio(raw_bytes: bytes, *, tmp_dir: Path) -> tuple[bytes, int, float, str]:
    """Decode uploaded audio bytes with bounded frames, validate duration & energy, and return mono PCM16 WAV.

    Returns ``(wav_bytes, sample_rate, duration_s, sha256_hex)``.
    """
    if not raw_bytes:
        raise VoiceError("empty_audio", "上传的音频文件为空", 400)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise VoiceError("file_too_large", f"音频文件不能超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB", 413)

    import soundfile as sf

    data: np.ndarray | None = None
    sr: int = 0
    sf_err: Exception | None = None
    try:
        data, sr = _read_soundfile_bounded(io.BytesIO(raw_bytes))
    except VoiceError:
        raise
    except Exception as e:  # noqa: BLE001
        sf_err = e

    if data is None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise VoiceError(
                "unsupported_audio",
                f"无法解析音频格式（请上传 WAV / FLAC / OGG，或在服务器安装 ffmpeg）：{sf_err}",
                400,
)
        _ensure_private_dir(tmp_dir)
        tag = uuid.uuid4().hex
        in_path = tmp_dir / f"in-{tag}.bin"
        out_path = tmp_dir / f"out-{tag}.wav"
        try:
            fd = os.open(str(in_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                FFMPEG_FORMAT_WHITELIST,
                "-i",
                str(in_path),
                "-vn",
                "-sn",
                "-dn",
                "-map",
                "0:a:0",
                "-t",
                str(int(MAX_DURATION_S) + 2),
                "-ac",
                "1",
                "-ar",
                str(CANONICAL_SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                str(out_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    shell=False,
                    check=False,
                    timeout=10,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
)
            except subprocess.TimeoutExpired:
                raise VoiceError("audio_decode_timeout", "音频解码超时，请换用较短的 WAV / FLAC 文件", 400) from None
            if proc.returncode != 0 or not out_path.is_file():
                raise VoiceError("unsupported_audio", "无法解码该音频文件，请确认它是有效的音频（WAV / MP3 / M4A / FLAC / OGG）", 400)
            try:
                data, sr = _read_soundfile_bounded(str(out_path))
            except VoiceError:
                raise
            except Exception:  # noqa: BLE001
                raise VoiceError("unsupported_audio", "解码后的音频无效，请换一个音频文件重试", 400) from None
        finally:
            for p in (in_path, out_path):
                try:
                    p.unlink()
                except OSError:
                    pass

    if data is None or data.size == 0 or sr < MIN_SAMPLE_RATE or sr > MAX_SAMPLE_RATE:
        raise VoiceError("invalid_audio", "音频采样率或数据无效", 400)

    mono = np.mean(data, axis=1, dtype=np.float32) if data.ndim == 2 else data.astype(np.float32)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise VoiceError("invalid_audio", "音频包含损坏样本（NaN/Inf），请重新导出后上传", 400)

    dur = float(len(mono)) / float(sr)
    if dur < MIN_DURATION_S:
        raise VoiceError("audio_too_short", f"音频时长 {dur:.2f} 秒过短，请上传 {MIN_DURATION_S:.0f}–{MAX_DURATION_S:.0f} 秒的清晰人声", 400)
    if dur > MAX_DURATION_S:
        raise VoiceError("audio_too_long", f"音频时长 {dur:.2f} 秒超过上限，请裁剪至 {MAX_DURATION_S:.0f} 秒以内（建议 5–12 秒）", 400)

    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    if rms < MIN_AUDIO_RMS:
        raise VoiceError("audio_silent", "音频几乎静音，请上传包含清晰人声的参考音频", 400)

    if sr < 16000 or sr > 48000:
        mono = _resample_audio(mono, sr, CANONICAL_SAMPLE_RATE)
        sr = CANONICAL_SAMPLE_RATE
        dur = float(len(mono)) / float(sr)

    peak = float(np.max(np.abs(mono)))
    if peak > 1.0:
        mono = mono * (0.99 / peak)

    buf = io.BytesIO()
    sf.write(buf, mono, sr, subtype="PCM_16", format="WAV")
    wav_bytes = buf.getvalue()
    sha256_hex = hashlib.sha256(wav_bytes).hexdigest()
    return wav_bytes, int(sr), round(dur, 2), sha256_hex


class VoiceCatalog:
    """Thread-safe custom reference voice catalog backed by ``<custom_dir>/state.json``."""

    def __init__(
        self,
        custom_dir: str | None,
        *,
        default_voice_name: str | None = None,
        disabled_reason: str | None = None,
        multilingual_voice: bool = True,
):
        self._root: Path | None = Path(custom_dir).resolve() if custom_dir else None
        self._default_voice_name = (default_voice_name or "").strip() or "Default Voice"
        self._disabled_reason = disabled_reason
        self._multilingual_voice = bool(multilingual_voice)
        self._lock = threading.RLock()
        self._active: dict[str, str] = {}
        self._items: dict[str, dict[str, Any]] = {}
        if self._root is not None:
            self._load_state()
            self._cleanup_stale_temps()

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "VoiceCatalog":
        cfg = cfg if isinstance(cfg, dict) else {}
        tts = cfg.get("tts") if isinstance(cfg.get("tts"), dict) else {}
        ctrl = cfg.get("controller") if isinstance(cfg.get("controller"), dict) else {}
        socks = cfg.get("sockets") if isinstance(cfg.get("sockets"), dict) else {}
        default_name = tts.get("voice_name") or cfg.get("voice_name") or "Default Voice"
        multi = bool(socks.get("tts_multilingual"))
        if _is_env_truthy("ALICIZATION_BENCH") or bool(ctrl.get("benchmark_mode")):
            return cls(None, default_voice_name=str(default_name), disabled_reason="benchmark_mode",
                       multilingual_voice=multi)
        if _is_env_truthy("ALICIZATION_DISABLE_VOICE_UPLOAD"):
            return cls(None, default_voice_name=str(default_name), disabled_reason="disabled_by_env",
                       multilingual_voice=multi)
        # Explicit config opt-out (e.g., deploy_v28_benchmark.yaml setting tts.custom_upload: false or
        # tts.custom_dir: null without tts.custom_upload: true) takes precedence over ALICIZATION_CUSTOM_VOICES_DIR
        # in .env so benchmark runs sharing the repo's .env never silently pick up custom uploaded voices.
        custom_upload_flag = tts.get("custom_upload")
        if custom_upload_flag is False:
            return cls(None, default_voice_name=str(default_name), disabled_reason="disabled_by_config",
                       multilingual_voice=multi)
        if "custom_dir" in tts and custom_upload_flag is not True:
            cfg_val = tts.get("custom_dir")
            if cfg_val is None or (isinstance(cfg_val, str) and not cfg_val.strip()):
                return cls(None, default_voice_name=str(default_name), disabled_reason="disabled_by_config",
                           multilingual_voice=multi)
        raw_dir = os.environ.get("ALICIZATION_CUSTOM_VOICES_DIR", "").strip()
        if not raw_dir:
            cfg_dir = tts.get("custom_dir")
            raw_dir = cfg_dir.strip() if isinstance(cfg_dir, str) else ""
        if not raw_dir:
            return cls(None, default_voice_name=str(default_name), disabled_reason="not_configured",
                       multilingual_voice=multi)
        return cls(raw_dir, default_voice_name=str(default_name), disabled_reason=None,
                   multilingual_voice=multi)

    @property
    def writable(self) -> bool:
        return self._root is not None

    @property
    def root(self) -> Path | None:
        return self._root

    def _require_writable(self) -> Path:
        if self._root is None:
            raise VoiceError(
                "not_configured",
                "这台服务器未开启自定义声音上传（仅自部署并在 .env 设置 ALICIZATION_CUSTOM_VOICES_DIR 或配置 tts.custom_dir 后可用）",
                404,
)
        return self._root

    def _cleanup_stale_temps(self) -> None:
        """Remove leftover temp files from crashed uploads without touching valid state/audio."""
        if self._root is None or not self._root.is_dir():
            return
        for d in (self._root, self._root / ".tmp", *(self._root / lang for lang in VALID_LANGS)):
            if not d.is_dir():
                continue
            try:
                for p in d.iterdir():
                    if p.is_file() and (p.name.startswith(".tmp-") or (d.name == ".tmp" and p.name.startswith(("in-", "out-")))):
                        try:
                            p.unlink()
                        except OSError:
                            pass
            except OSError:
                pass

    def _load_state(self) -> None:
        assert self._root is not None
        state_path = self._root / STATE_FILE
        if not state_path.is_file():
            return
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            log.warning("voice catalog state unreadable (%s): %s", state_path, e)
            return
        if not isinstance(raw, dict):
            return
        loaded: dict[str, dict[str, Any]] = {}
        for entry in raw.get("items") or []:
            if not isinstance(entry, dict):
                continue
            try:
                vid = entry.get("id")
                lang = entry.get("lang")
                rel = entry.get("filename")
                rel_txt = entry.get("text_filename") or ""
                text = entry.get("text")
                if not (isinstance(vid, str) and VOICE_ID_RE.match(vid) and lang in VALID_LANGS):
                    continue
                if not isinstance(rel, str) or not _REL_WAV_RE.match(rel) or not rel.startswith(f"{lang}/{vid}_"):
                    continue
                if rel_txt and (not isinstance(rel_txt, str) or not _REL_TXT_RE.match(rel_txt) or not rel_txt.startswith(f"{lang}/{vid}_")):
                    rel_txt = ""
                if not isinstance(text, str) or not text.strip():
                    continue
                resolved = _resolve_within(self._root, rel)
                if resolved is None or not resolved.is_file():
                    continue
                dur = float(entry.get("duration_s") or 0.0)
                sr = int(entry.get("sample_rate") or 0)
                size_b = int(entry.get("size_bytes") or resolved.stat().st_size)
                if not math.isfinite(dur) or dur < 0:
                    dur = 0.0
                loaded[vid] = {
                    "id": vid,
                    "lang": lang,
                    "name": sanitize_voice_name(entry.get("name")),
                    "text": sanitize_reference_text(text),
                    "filename": rel,
                    "text_filename": rel_txt,
                    "sha256": str(entry.get("sha256") or ""),
                    "duration_s": dur,
                    "sample_rate": max(0, sr),
                    "size_bytes": max(0, size_b),
                    "created_at": str(entry.get("created_at") or ""),
                }
            except Exception as e:  # noqa: BLE001
                log.warning("skipping malformed voice catalog entry: %s", e)
                continue
        active: dict[str, str] = {}
        raw_active = raw.get("active") if isinstance(raw.get("active"), dict) else {}
        for lang in VALID_LANGS:
            vid = raw_active.get(lang)
            if isinstance(vid, str) and vid in loaded and loaded[vid]["lang"] == lang:
                active[lang] = vid
        self._items = loaded
        self._active = active

    def _save_state_locked(self) -> None:
        root = self._require_writable()
        payload = {
            "version": 1,
            "active": dict(self._active),
            "items": list(self._items.values()),
        }
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        _atomic_write_bytes(root / STATE_FILE, raw)

    def _public_item(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": item["id"],
            "lang": item["lang"],
            "name": item["name"],
            "text": item["text"],
            "duration_s": item["duration_s"],
            "sample_rate": item["sample_rate"],
            "size_bytes": item["size_bytes"],
            "created_at": item["created_at"],
            "active": self._active.get(item["lang"]) == item["id"],
            "audio_url": f"/api/voices/{item['id']}/audio",
        }

    def display_name(self) -> str:
        with self._lock:
            ja_id = self._active.get("ja")
            if ja_id and ja_id in self._items:
                return f"{self._items[ja_id]['name']}（自定义）"
            if self._active:
                return f"{self._default_voice_name}（含自定义音色）"
            return self._default_voice_name

    def active_overrides(self) -> dict[str, dict[str, str]]:
        """Return active custom voice overrides keyed by language (``ja`` / ``zh`` / ``en``)."""
        with self._lock:
            if self._root is None:
                return {}
            out: dict[str, dict[str, str]] = {}
            for lang, vid in self._active.items():
                item = self._items.get(vid)
                if item is None:
                    continue
                resolved = _resolve_within(self._root, item["filename"])
                if resolved is None or not resolved.is_file():
                    continue
                out[lang] = {
                    "id": item["id"],
                    "name": item["name"],
                    "reference_audio": str(resolved),
                    "reference_text": item["text"],
                }
            return out

    def public_summary(self) -> dict[str, Any]:
        with self._lock:
            active_map: dict[str, dict[str, str]] = {}
            for lang, vid in self._active.items():
                item = self._items.get(vid)
                if item is not None:
                    active_map[lang] = {"id": item["id"], "name": item["name"]}
            return {
                "writable": self.writable,
                "multilingual_voice": self._multilingual_voice,
                "default_voice_name": self._default_voice_name,
                "display_name": self.display_name(),
                "active": active_map,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = sorted(
                (self._public_item(it) for it in self._items.values()),
                key=lambda x: (x["created_at"], x["id"]),
                reverse=True,
)
            return {
                "writable": self.writable,
                "disabled_reason": self._disabled_reason,
                "multilingual_voice": self._multilingual_voice,
                "default_voice_name": self._default_voice_name,
                "display_name": self.display_name(),
                "languages": list(VALID_LANGS),
                "active": dict(self._active),
                "items": items,
                "limits": {
                    "max_upload_bytes": MAX_UPLOAD_BYTES,
                    "min_duration_s": MIN_DURATION_S,
                    "max_duration_s": MAX_DURATION_S,
                    "max_text_chars": MAX_TEXT_CHARS,
                    "max_name_chars": MAX_NAME_CHARS,
                    "max_per_lang": MAX_VOICES_PER_LANG,
                    "max_total": MAX_VOICES_TOTAL,
                },
            }

    def upload(
        self,
        *,
        lang: Any,
        audio_bytes: bytes,
        filename: str = "",
        text: Any,
        name: Any = None,
        activate: bool = True,
) -> dict[str, Any]:
        root = self._require_writable()
        lang_clean = validate_lang(lang)
        text_clean = sanitize_reference_text(text)
        name_clean = sanitize_voice_name(name, fallback_filename=filename)

        # Fast quota pre-check before heavy decode (re-checked atomically under lock below).
        with self._lock:
            if len(self._items) >= MAX_VOICES_TOTAL:
                raise VoiceError("voice_limit_reached", f"自定义音色总数已达上限（{MAX_VOICES_TOTAL} 个），请先删除不需要的音色", 409)
            if sum(1 for it in self._items.values() if it["lang"] == lang_clean) >= MAX_VOICES_PER_LANG:
                raise VoiceError("voice_limit_reached", f"{lang_clean} 语言下的自定义音色已达上限（{MAX_VOICES_PER_LANG} 个），请先删除旧音色", 409)

        # Decode and write immutable content-hashed files OUTSIDE the catalog lock so event-loop readers never stall on fsync.
        wav_bytes, sr, dur, sha256_hex = decode_and_normalize_audio(audio_bytes, tmp_dir=root / ".tmp")

        vid = f"v-{uuid.uuid4().hex[:12]}"
        rel_wav = f"{lang_clean}/{vid}_{sha256_hex[:12]}.wav"
        rel_txt = f"{lang_clean}/{vid}_{sha256_hex[:12]}.txt"
        wav_path = _resolve_within(root, rel_wav)
        txt_path = _resolve_within(root, rel_txt)
        assert wav_path is not None and txt_path is not None

        _atomic_write_bytes(wav_path, wav_bytes)
        try:
            _atomic_write_bytes(txt_path, (text_clean + "\n").encode("utf-8"))
        except BaseException:
            try:
                wav_path.unlink()
            except OSError:
                pass
            raise

        with self._lock:
            if len(self._items) >= MAX_VOICES_TOTAL:
                for p in (wav_path, txt_path):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                raise VoiceError("voice_limit_reached", f"自定义音色总数已达上限（{MAX_VOICES_TOTAL} 个），请先删除不需要的音色", 409)
            lang_count = sum(1 for it in self._items.values() if it["lang"] == lang_clean)
            if lang_count >= MAX_VOICES_PER_LANG:
                for p in (wav_path, txt_path):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                raise VoiceError("voice_limit_reached", f"{lang_clean} 语言下的自定义音色已达上限（{MAX_VOICES_PER_LANG} 个），请先删除旧音色", 409)

            created_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            item = {
                "id": vid,
                "lang": lang_clean,
                "name": name_clean,
                "text": text_clean,
                "filename": rel_wav,
                "text_filename": rel_txt,
                "sha256": sha256_hex,
                "duration_s": dur,
                "sample_rate": sr,
                "size_bytes": len(wav_bytes),
                "created_at": created_at,
            }
            prev_active = self._active.get(lang_clean)
            self._items[vid] = item
            if activate:
                self._active[lang_clean] = vid
            try:
                self._save_state_locked()
            except BaseException:
                self._items.pop(vid, None)
                if activate:
                    if prev_active is not None:
                        self._active[lang_clean] = prev_active
                    else:
                        self._active.pop(lang_clean, None)
                for p in (wav_path, txt_path):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                raise
            return {"item": self._public_item(item), "snapshot": self.snapshot()}

    def set_active(self, *, lang: Any, voice_id: Any) -> dict[str, Any]:
        self._require_writable()
        lang_clean = validate_lang(lang)
        with self._lock:
            prev_active = self._active.get(lang_clean)
            if voice_id is None or (isinstance(voice_id, str) and not voice_id.strip()):
                self._active.pop(lang_clean, None)
            else:
                vid = validate_voice_id(voice_id)
                item = self._items.get(vid)
                if item is None:
                    raise VoiceError("unknown_voice", f"找不到音色 {vid}", 404)
                if item["lang"] != lang_clean:
                    raise VoiceError("lang_mismatch", f"音色 {vid} 属于 {item['lang']}，不能绑定到 {lang_clean}", 400)
                self._active[lang_clean] = vid
            try:
                self._save_state_locked()
            except BaseException:
                if prev_active is not None:
                    self._active[lang_clean] = prev_active
                else:
                    self._active.pop(lang_clean, None)
                raise
            return self.snapshot()

    def delete(self, voice_id: Any) -> dict[str, Any]:
        root = self._require_writable()
        vid = validate_voice_id(voice_id)
        with self._lock:
            item = self._items.get(vid)
            if item is None:
                raise VoiceError("unknown_voice", f"找不到音色 {vid}", 404)
            lang_clean = item["lang"]
            was_active = self._active.get(lang_clean) == vid
            self._items.pop(vid, None)
            if was_active:
                self._active.pop(lang_clean, None)
            try:
                self._save_state_locked()
            except BaseException:
                self._items[vid] = item
                if was_active:
                    self._active[lang_clean] = vid
                raise
            rel_wav = item.get("filename") or ""
            rel_txt = item.get("text_filename") or ""
            snap = self.snapshot()
        # Unlink files outside lock after state is committed.
        if _REL_WAV_RE.match(rel_wav):
            p = _resolve_within(root, rel_wav)
            if p is not None:
                try:
                    p.unlink()
                except OSError:
                    pass
        if _REL_TXT_RE.match(rel_txt):
            p = _resolve_within(root, rel_txt)
            if p is not None:
                try:
                    p.unlink()
                except OSError:
                    pass
        return {"ok": True, "id": vid, "was_active": was_active, "snapshot": snap}

    def audio_path(self, voice_id: Any) -> Path:
        root = self._require_writable()
        vid = validate_voice_id(voice_id)
        with self._lock:
            item = self._items.get(vid)
            if item is None:
                raise VoiceError("unknown_voice", f"找不到音色 {vid}", 404)
            rel = item.get("filename") or ""
            if not _REL_WAV_RE.match(rel):
                raise VoiceError("audio_missing", "参考音频路径无效", 404)
            resolved = _resolve_within(root, rel)
            if resolved is None or not resolved.is_file():
                raise VoiceError("audio_missing", "参考音频文件不存在", 404)
            return resolved

    def voice_reference(self, voice_id: Any) -> dict[str, Any]:
        """Return validated ``{id, lang, name, reference_audio, reference_text}`` for TTS warmup/activation."""
        root = self._require_writable()
        vid = validate_voice_id(voice_id)
        with self._lock:
            item = self._items.get(vid)
            if item is None:
                raise VoiceError("unknown_voice", f"找不到音色 {vid}", 404)
            rel = item.get("filename") or ""
            if not _REL_WAV_RE.match(rel):
                raise VoiceError("audio_missing", "参考音频路径无效", 404)
            resolved = _resolve_within(root, rel)
            if resolved is None or not resolved.is_file():
                raise VoiceError("audio_missing", "参考音频文件不存在", 404)
            return {
                "id": vid,
                "lang": item["lang"],
                "name": item["name"],
                "reference_audio": str(resolved),
                "reference_text": item["text"],
            }
