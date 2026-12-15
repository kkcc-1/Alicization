"""Alice-TTS worker (main venv). Streams 44.1 kHz PCM16 over UDS with per-chunk timing.

Imports the first-party ``emotts`` package (``src/emotts``) together with the minimal
Fish Audio ``fish_speech`` inference subset under ``third_party/fish_speech`` (overrideable via
``--code-dir`` / ``ALICE_TTS_CODE_DIR``) and loads the Alice-TTS V1 weights (``--model-dir`` /
``ALICE_TTS_MODEL_DIR``, or Hugging Face ``kkcc-x/Alice-Live:tts-ja``) on top of the Fish S2-Pro base
(``--base-dir`` / ``FISH_S2PRO_DIR``, or Hugging Face ``fishaudio/s2-pro``). The generation loop re-implements
``EmotionTTS.synthesize_stream`` so we can:
  * use a chunk *ramp* (e.g. 5, 10, 20, 20... codec frames) for a fast first chunk,
  * crop the cumulative waveform with a source-sample cursor and emit only the new suffix,
  * cancel promptly (closing the frame generator restores the KV caches, see engine.py),
  * report TTFA / per-chunk timings / RTF for the D1 gate.

By default decoding is the *full-prefix* codec decode and the frame loop is the released
``generate_frames`` (optionally torch.compile'd, ``--compile``): today's behaviour. Two opt-in paths
(2026-11-10, see ``fast_ar.py`` / ``stream_codec.py`` and the tts_speed report):
  * ``--fast-ar``      our own frame loop (CUDA graphs, KV window, semantic-only logits, prompt-prefix reuse);
                       float32 gives the same codes as the reference loop; ``--ar-dtype bf16`` is faster and
                       samples from a slightly different distribution.
  * ``--codec-stream`` incremental codec decode (KV-cached transformer + 12 frames of conv context).
Requests can force today's path with ``fast: false`` / ``codec_stream: false`` (A/B checks).

Request: op=synthesize {text, emotion?, reference_audio?, reference_text?, seed, chunk_ramp?,
                        guidance?, intensity?, max_frames?, fast?, codec_stream?, segments?, context?}
         segments = [{text, emotion}, ...]: one generation of the clauses joined with in-line emotion tags;
         context = {id, style: turn|line, reset}: continue the sentence so far (tts/multi_emotion.py); with
                   controller.resume also seq (clause position), keep (keep the context on cancel) and resume_seq
                        -> PCM frames + {event:"chunk"...} + {done, timing, frames, natural_eos}
         op=info -> model/config summary
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from alicization.audio import f32_to_pcm16
from alicization.ipc.framing import FLAG_CLAUSE_END, FLAG_FINAL, PcmFrame
from alicization.ipc.uds import RequestContext, UdsServer

log = logging.getLogger("alicization_tts_worker")
SR = 44100
SAMPLES_PER_FRAME = 2048
DEFAULT_RAMP = (5, 10, 20)
DEFAULT_ALICE_TTS_REPO = "kkcc-x/Alice-Live:tts-ja"
DEFAULT_ALICIZATION_TTS_REPO = DEFAULT_ALICE_TTS_REPO  # backward-compatible alias
DEFAULT_FISH_S2PRO_REPO = "fishaudio/s2-pro"
# free-form tag of the base-only voice: lowercase English words (``[excited]``, ``[laughing tone]``)
FREE_TAG_RE = re.compile(r"\[([a-z][a-z ,'-]{0,40})\]")


def _env_first(*names: str) -> str:
    for name in names:
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    return ""


def default_emotts_code_dir() -> Path:
    """Return the first-party ``src/`` directory containing the ``emotts`` package."""
    return Path(__file__).resolve().parents[3] / "src"


def default_fish_speech_dir() -> Path:
    """Return the vendored ``third_party/fish_speech`` directory containing upstream ``fish_speech``."""
    return Path(__file__).resolve().parents[3] / "third_party" / "fish_speech"


def _is_hf_offline() -> bool:
    raw = os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE") or ""
    return raw.strip().lower() in ("1", "on", "yes", "true")


def _looks_like_hf_repo_id(value: str) -> bool:
    s = value.strip()
    if not s or s.startswith(("/", ".", "~")) or "\\" in s:
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(part) for part in parts)


def _parse_hf_spec(value: str) -> tuple[str, str | None] | None:
    """Parse ``org/repo`` or ``org/repo:subfolder`` into ``(repo_id, subfolder)``."""
    s = value.strip()
    if not s or s.startswith(("/", ".", "~")) or "\\" in s:
        return None
    if ":" in s:
        repo, sub = s.split(":", 1)
        sub = sub.strip().strip("/")
        if _looks_like_hf_repo_id(repo) and sub:
            return repo.strip(), sub
        return None
    if _looks_like_hf_repo_id(s):
        return s, None
    return None


def _pick_local_model_dir(path: Path, preferred_sub: str | None = None) -> Path | None:
    if preferred_sub:
        cand = path / preferred_sub
        if (cand / "config.json").is_file():
            return cand
    # Support unified kkcc-x/Alice-Live root (tts-ja/config.json), legacy model/config.json, and flat config.json.
    for sub in ("tts-ja", "model"):
        if (path / sub / "config.json").is_file():
            return path / sub
    if (path / "config.json").is_file():
        return path
    return None


def resolve_code_dir(code_dir: str | os.PathLike[str] | None = None) -> str:
    """Resolve the ``emotts`` source root.

    Order: explicit ``code_dir`` -> existing ``ALICE_TTS_CODE_DIR`` (or legacy ``ALICIZATION_TTS_CODE_DIR``)
    -> first-party ``src/`` (bundled in this repository)
    -> already-importable ``emotts`` package.
    """
    if code_dir is not None and str(code_dir).strip() != "":
        p = Path(str(code_dir).strip())
        if not (p / "emotts").is_dir():
            raise FileNotFoundError(f"emotts package not found under code_dir={p}")
        return str(p)
    env_dir = _env_first("ALICE_TTS_CODE_DIR", "ALICIZATION_TTS_CODE_DIR")
    if env_dir:
        p = Path(env_dir)
        if (p / "emotts").is_dir():
            return str(p)
        log.warning("ALICE_TTS_CODE_DIR=%s has no emotts/ directory; falling back to built-in src/emotts", p)
    for candidate in (
        default_emotts_code_dir(),
        Path.cwd() / "src",
        Path(__file__).resolve().parents[3] / "third_party" / "emotts",
        Path.cwd() / "third_party" / "emotts",
):
        if (candidate / "emotts").is_dir():
            return str(candidate)
    spec = importlib.util.find_spec("emotts")
    if spec is not None and spec.submodule_search_locations:
        return str(Path(next(iter(spec.submodule_search_locations))).resolve().parent)
    raise FileNotFoundError(
        f"emotts package not found under {default_emotts_code_dir()}; pass --code-dir or set ALICE_TTS_CODE_DIR"
)


def _download_hf_tts(repo_spec: str, *, revision: str | None = None, default_sub: str | None = None) -> Path:
    from huggingface_hub import snapshot_download

    parsed = _parse_hf_spec(repo_spec)
    if parsed is None:
        raise FileNotFoundError(f"Invalid Hugging Face TTS repo spec: {repo_spec}")
    repo_id, sub = parsed
    target_sub = sub or default_sub
    if target_sub:
        patterns = [f"{target_sub}/*", "model/*", "config.json", "LICENSE*", "NOTICE"]
    else:
        patterns = ["tts-ja/*", "model/*", "*.json", "*.safetensors", "LICENSE*", "NOTICE"]
    snap = Path(snapshot_download(repo_id, revision=revision, allow_patterns=patterns, local_files_only=_is_hf_offline()))
    picked = _pick_local_model_dir(snap, preferred_sub=target_sub)
    if picked is None:
        raise FileNotFoundError(f"Alice-TTS config.json not found in downloaded snapshot {snap} (spec={repo_spec})")
    return picked


def resolve_model_dir(model_dir: str | os.PathLike[str] | None = None) -> str:
    """Resolve the Alice-TTS model directory (containing ``config.json`` and LoRA/adapter weights).

    Accepts a local directory (flat, ``tts-ja/config.json``, or ``model/config.json``), a Hugging Face repo
    spec (e.g. ``kkcc-x/Alice-Live:tts-ja`` or ``kkcc-x/Alice-Live``), or ``None`` (checks
    ``ALICE_TTS_MODEL_DIR`` / ``ALICIZATION_TTS_MODEL_DIR`` and otherwise fetches ``DEFAULT_ALICE_TTS_REPO``
    via ``huggingface_hub.snapshot_download``).
    """
    explicit = model_dir is not None and str(model_dir).strip() != ""
    raw = str(model_dir).strip() if explicit else _env_first("ALICE_TTS_MODEL_DIR", "ALICIZATION_TTS_MODEL_DIR")
    if raw:
        p = Path(raw)
        picked = _pick_local_model_dir(p)
        if picked is not None:
            return str(picked)
        if p.exists():
            raise FileNotFoundError(f"Alice-TTS config.json not found under {p}")
        if _parse_hf_spec(raw) is not None:
            rev = _env_first("ALICE_TTS_REVISION", "ALICIZATION_TTS_REVISION") or None
            log.info("fetching Alice-TTS weights from Hugging Face: %s", raw)
            return str(_download_hf_tts(raw, revision=rev, default_sub="tts-ja"))
        if explicit:
            raise FileNotFoundError(f"Alice-TTS model directory not found at {p}")
        log.warning("ALICE_TTS_MODEL_DIR=%s not found; falling back to Hugging Face %s", p, DEFAULT_ALICE_TTS_REPO)

    repo_spec = _env_first("ALICE_TTS_REPO", "ALICIZATION_TTS_REPO") or DEFAULT_ALICE_TTS_REPO
    rev = _env_first("ALICE_TTS_REVISION", "ALICIZATION_TTS_REVISION") or None
    log.info("fetching Alice-TTS weights from Hugging Face: %s (set ALICE_TTS_MODEL_DIR or --model-dir for a local copy)",
             repo_spec)
    return str(_download_hf_tts(repo_spec, revision=rev, default_sub="tts-ja"))


def resolve_base_dir(base_dir: str | os.PathLike[str] | None = None,
                     model_dir: str | os.PathLike[str] | None = None) -> str:
    """Resolve the Fish S2-Pro base model directory.

    Accepts a local directory, a Hugging Face repo ID, or ``None`` (checks ``FISH_S2PRO_DIR`` if present on disk,
    otherwise reads ``base_model`` / ``base_revision`` from ``<model_dir>/config.json`` and downloads/reuses it from
    the Hugging Face cache).
    """
    explicit = base_dir is not None and str(base_dir).strip() != ""
    if explicit:
        raw = str(base_dir).strip()
        p = Path(raw)
        if (p / "config.json").is_file():
            return str(p)
        if not p.exists() and _looks_like_hf_repo_id(raw):
            from huggingface_hub import snapshot_download

            log.info("fetching Fish S2-Pro base model from Hugging Face: %s", raw)
            return str(Path(snapshot_download(
                raw, allow_patterns=["*.json", "*.safetensors", "*.jinja", "codec.pth"],
)))
        raise FileNotFoundError(f"Fish S2-Pro base model not found at {p}")

    env_base = (os.environ.get("FISH_S2PRO_DIR") or "").strip()
    if env_base:
        p = Path(env_base)
        if (p / "config.json").is_file():
            return str(p)
        log.warning("FISH_S2PRO_DIR=%s does not contain config.json; falling back to Hugging Face", p)

    base_repo = DEFAULT_FISH_S2PRO_REPO
    base_rev: str | None = None
    if model_dir:
        cfg_path = Path(model_dir) / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            base_repo = cfg.get("base_model") or base_repo
            base_rev = cfg.get("base_revision") or None

    from huggingface_hub import snapshot_download

    log.info("fetching %s@%s from Hugging Face (first run downloads ~11 GB)",
             base_repo, (base_rev or "main")[:8])
    return str(Path(snapshot_download(
        base_repo,
        revision=base_rev,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "codec.pth"],
)))


EXTRA_LORA_ENV_BY_LANG: dict[str, tuple[str, ...]] = {
    "zh": ("ALICE_TTS_ZH_MODEL_DIR", "ALICIZATION_TTS_ZH_MODEL_DIR"),
    "en": ("ALICE_TTS_EN_MODEL_DIR", "ALICIZATION_TTS_EN_MODEL_DIR"),
}


def _extra_loras_disabled() -> bool:
    val = _env_first("ALICE_TTS_EXTRA_LORAS", "ALICIZATION_TTS_EXTRA_LORAS")
    return val.lower() in ("0", "false", "no", "off")


def _resolve_optional_model_spec(raw: str, lang: str, *, explicit: bool) -> str | None:
    p = Path(raw)
    picked = _pick_local_model_dir(p, preferred_sub=f"tts-{lang}")
    if picked is not None:
        return str(picked)
    if p.exists():
        raise FileNotFoundError(f"Alice-TTS ({lang}) config.json not found under {p}")
    if _parse_hf_spec(raw) is not None:
        log.info("fetching Alice-TTS (%s) weights from Hugging Face: %s", lang, raw)
        return str(_download_hf_tts(raw, default_sub=f"tts-{lang}"))
    if explicit:
        raise FileNotFoundError(f"Alice-TTS ({lang}) model directory not found at {p}")
    log.warning("Alice-TTS (%s) model directory not found at %s; skipping", lang, p)
    return None


def resolve_extra_model_dirs(
    extra_model_dirs: dict[str, str | os.PathLike[str] | None] | None = None,
    *,
    primary_model_dir: str | os.PathLike[str] | None = None,
    allow_env_and_siblings: bool = True,
) -> dict[str, str]:
    """Resolve optional extra language LoRA directories (e.g. ``zh``, ``en``) sharing the Fish S2-Pro base.

    Resolution order per language:
      1. Explicit entries in ``extra_model_dirs`` (e.g. ``--model-dir-zh``, ``--model-dir-en``, ``--extra-model-dir``).
      2. Environment variables ``ALICE_TTS_{ZH,EN}_MODEL_DIR`` (or ``ALICIZATION_TTS_{ZH,EN}_MODEL_DIR``),
         unless ``allow_env_and_siblings`` is False or ``ALICE_TTS_EXTRA_LORAS=0``.
      3. Local sibling directories next to ``primary_model_dir`` (``model_<lang>``, ``alice-tts-<lang>``)
         if present on disk.
    """
    out: dict[str, str] = {}
    if extra_model_dirs:
        for raw_lang, raw_spec in extra_model_dirs.items():
            lang = str(raw_lang).strip().lower()
            if not lang or lang in ("ja", "base", "default"):
                continue
            if raw_spec is None or not str(raw_spec).strip():
                continue
            resolved = _resolve_optional_model_spec(str(raw_spec).strip(), lang, explicit=True)
            if resolved is not None:
                out[lang] = resolved

    if not allow_env_and_siblings or _extra_loras_disabled():
        return out

    primary_p = Path(primary_model_dir).resolve() if primary_model_dir else None
    parents = []
    if primary_p is not None:
        parents.append(primary_p.parent)
        if primary_p.parent.parent != primary_p.parent:
            parents.append(primary_p.parent.parent)

    for lang, env_names in EXTRA_LORA_ENV_BY_LANG.items():
        if lang in out:
            continue
        env_raw = _env_first(*env_names)
        if env_raw:
            resolved = _resolve_optional_model_spec(env_raw, lang, explicit=False)
            if resolved is not None:
                out[lang] = resolved
            continue
        for par in parents:
            for cand_name in (f"tts-{lang}", f"model_{lang}", f"alice-tts-{lang}"):
                picked = _pick_local_model_dir(par / cand_name)
                if picked is not None and (primary_p is None or picked.resolve() != primary_p):
                    out[lang] = str(picked)
                    break
            if lang in out:
                break
    return out


class AlicizationTTS:
    def __init__(self, code_dir: str | None = None, model_dir: str | None = None,
                 base_dir: str | None = None, device: str = "cuda:0", base_only: bool = False,
                 *, direct_load: bool = True, slow_dtype: str = "fp32", fast_dtype: str | None = None,
                 unified: bool = False, unified_fast_ja_dtype: str | None = None,
                 unmerged_slow_lora: bool | None = None, max_seq_len: int | None = None,
                 codec_noinit: bool = False,
                 extra_model_dirs: dict[str, str | os.PathLike[str] | None] | None = None,
                 auto_extra_loras: bool = True):
        resolved_code_dir = resolve_code_dir(code_dir)
        is_pure_base = bool(base_only and not unified and not extra_model_dirs)
        resolved_model_dir = (
            resolve_model_dir(model_dir)
            if (not is_pure_base or (model_dir is not None and str(model_dir).strip() != ""))
            else None
)
        resolved_base_dir = resolve_base_dir(base_dir, resolved_model_dir)
        resolved_extra = (
            {} if base_only
            else resolve_extra_model_dirs(
                extra_model_dirs,
                primary_model_dir=resolved_model_dir,
                allow_env_and_siblings=bool(auto_extra_loras),
)
)
        if not sys.path or sys.path[0] != resolved_code_dir:
            sys.path.insert(0, resolved_code_dir)
        if not (Path(resolved_code_dir) / "fish_speech").is_dir():
            fs_dir = default_fish_speech_dir()
            if (fs_dir / "fish_speech").is_dir() and str(fs_dir) not in sys.path:
                sys.path.insert(1, str(fs_dir))

        self.extra_model_dirs = resolved_extra
        self.unified = bool(unified or resolved_extra)
        self.base_only = bool(base_only and not self.unified)
        self.direct_load = bool(direct_load or self.unified or max_seq_len is not None or unmerged_slow_lora is not None)
        self._loaded_precision = (slow_dtype, fast_dtype or slow_dtype)

        t0 = time.time()
        if self.direct_load:
            from alicization.tts.fast_loader import load_fast_emotion_tts

            self.engine = load_fast_emotion_tts(
                resolved_model_dir, resolved_base_dir, device=device,
                slow_dtype=slow_dtype, fast_dtype=fast_dtype, base_only=self.base_only,
                unified=self.unified, unified_fast_ja_dtype=unified_fast_ja_dtype,
                unmerged_slow_lora=unmerged_slow_lora, max_seq_len=max_seq_len,
                extra_model_dirs=resolved_extra or None,
                **({"codec_noinit": True} if codec_noinit else {}),
)
        else:
            if codec_noinit:
                log.warning("--codec-noinit only applies to the direct loader (--direct-load); ignored")
            from emotts.engine import EmotionTTS  # type: ignore

            self.engine = EmotionTTS(
                resolved_model_dir, base_model=resolved_base_dir, device=device, base_only=self.base_only,
)

        self.lora_modes: tuple[str, ...] = tuple(
            getattr(self.engine, "lora_modes", () if self.base_only else ("ja",))
)
        self.available_modes: tuple[str, ...] = tuple(
            getattr(
                self.engine,
                "available_modes",
                ((*self.lora_modes, "base") if self.unified else (("base",) if self.base_only else ("default",))),
)
)
        self.device = device
        self.base_dir = resolved_base_dir
        log.info("Alice-TTS loaded in %.1fs (direct=%s unified=%s lora_modes=%s max_seq=%d peak=%.2f GiB alloc=%.2f GiB)",
                 time.time() - t0, self.direct_load, self.unified, list(self.lora_modes),
                 self.engine.model.config.max_seq_len,
                 torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0,
                 torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0)
        from emotts.prompt import encode_prompt  # type: ignore
        from emotts.sampling import generate_frames  # type: ignore
        from fish_speech.models.text2semantic.inference import decode_to_audio  # type: ignore

        self._encode_prompt = encode_prompt
        self._generate_frames = generate_frames
        self._decode = decode_to_audio
        self._lock = threading.Lock()
        self.fast = None            # FastAR, see enable_fast_ar
        self.sc = None              # StreamCodec, see enable_codec_stream
        self.last: dict = {}        # facts about the last request (which path ran, prefix reuse ...)
        from alicization.tts.multi_emotion import ContextStore

        self.contexts = ContextStore()  # sentence contexts of continue-mode requests (multi_emotion.py)

    def offload_codec_encoder(self) -> int:
        fn = getattr(self.engine, "offload_codec_encoder", None)
        if callable(fn):
            return int(fn())
        return 0

    def memory_stats(self) -> dict[str, float]:
        if not torch.cuda.is_available():
            return {}
        dev = torch.device(self.device)
        mib = 1024.0 * 1024.0
        return {
            "allocated_mib": round(torch.cuda.memory_allocated(dev) / mib, 1),
            "reserved_mib": round(torch.cuda.memory_reserved(dev) / mib, 1),
            "max_allocated_mib": round(torch.cuda.max_memory_allocated(dev) / mib, 1),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved(dev) / mib, 1),
        }

    def set_precision(self, slow: str, fast: str) -> None:
        """bf16 / fp32 for the slow and the residual transformer (call before enable_fast_ar / compile)."""
        if self.direct_load and self._loaded_precision == (slow, fast):
            log.info("AR precision already loaded directly: slow %s, fast %s", slow, fast)
            return
        from alicization.tts.fast_ar import set_precision

        set_precision(self.engine, slow, fast)
        torch.cuda.empty_cache()
        self._loaded_precision = (slow, fast)
        log.info("AR precision: slow %s, fast %s", slow, fast)

    def enable_fast_ar(self, prefix_reuse: bool = True, steered: bool = False, prefix_slots: int = 0) -> None:
        """``steered``: also capture the emotion-intensity variants now (otherwise ~0.1 s each on first use).
        ``prefix_slots``: keep the prompt-prefix K/V of that many reference voices (fast_ar.PrefixSlots)."""
        from alicization.tts.fast_ar import FastAR

        self.fast = FastAR(self.engine, prefix_reuse=prefix_reuse, prefix_slots=prefix_slots)
        secs = self.fast.capture(steered=steered)
        log.info("fast AR: %d slow-step graphs captured in %.1fs (slow %s, fast %s, prefix reuse %s); self-check %s",
                 len(self.fast.g_slow), secs, self.fast.ds, self.fast.df, prefix_reuse, self.fast.self_check())

    def enable_codec_stream(self, context: int = 12, chunk: int = 10, dtype: str = "bf16") -> None:
        from alicization.tts.stream_codec import StreamCodec

        codec = self.engine.codec
        if dtype == "fp32":         # a second, float32 copy of the codec just for decoding
            from pathlib import Path

            from fish_speech.models.text2semantic.inference import load_codec_model  # type: ignore

            codec = load_codec_model(Path(self.base_dir) / "codec.pth", torch.device(self.device),
                                     torch.float32).requires_grad_(False)
        self.sc = StreamCodec(codec, context=context, chunk=chunk)
        secs = self.sc.capture()
        log.info("codec stream: context %d + chunk %d frames, %s, %d weight norms folded, captured in %.1fs",
                 context, chunk, dtype, self.sc.folded, secs)

    def recover(self) -> None:
        """After a failed synthesis (before a retry): wait for the GPU, forget the reusable prompt prefix (the failed
        request may have rewritten part of the KV cache) and clear the steering hook."""
        try:
            torch.cuda.synchronize(self.device)
        except Exception as e:  # noqa: BLE001 - a sticky error shows up again in the retry and is reported then
            log.error("synchronize after a failed synthesis: %s: %s", type(e).__name__, e)
        if self.fast is not None:
            self.fast.invalidate_prefix()
        if self.engine._steer is not None:
            self.engine._steer.clear()

    def warm_voice(self, ref_audio: str, ref_text: str, steered: bool = False, mode: str | None = None) -> None:
        """Pre-capture the prefill graphs for this reference voice's prompt length."""
        if self.fast is None:
            return
        eng = self.engine
        eff_mode = mode or ("ja" if self.unified else "default")
        if hasattr(eng, "set_mode"):
            eng.set_mode(eff_mode)
        line, emo = self._base_line("Hello.") if (self.base_only or eff_mode == "base") else eng.build_text("はい。", None)
        prompt = self._encode_prompt(eng.model, line, emo, ref_text, eng.reference_codes(ref_audio))
        with torch.no_grad():
            self.fast.warm_prefill(prompt.shape[-1], mode=eff_mode)
            if steered and eff_mode != "base":
                self.fast.warm_prefill(prompt.shape[-1], steered=True, mode=eff_mode)

    def encode_reference(self, ref_audio: str) -> tuple[torch.Tensor, float]:
        """Encode and cache reference audio codec codes on the CUDA thread; returns ``(codes, encode_ms)``."""
        t0 = time.perf_counter()
        codes = self.engine.reference_codes(ref_audio)
        return codes, (time.perf_counter() - t0) * 1000.0

    def warm_modes_for(self, lang: str | None = None, modes: list[str] | None = None) -> list[str]:
        """Resolve which worker modes to pre-warm for a custom reference voice."""
        avail = tuple(getattr(self, "available_modes", ())) or (
            ("base",) if self.base_only else ("default",)
)
        if modes:
            out: list[str] = []
            for raw in modes:
                m = str(raw).strip().lower()
                if m in avail and m not in out:
                    out.append(m)
            return out or [avail[0]]
        if self.unified:
            out = []
            req = (lang or "").strip().lower()
            if req in avail:
                out.append(req)
            elif "ja" in avail:
                out.append("ja")
            if "base" in avail and "base" not in out:
                out.append("base")
            return out or [avail[0]]
        return ["base" if self.base_only else "default"]

    def warm_reference_prefix(self, ref_audio: str, ref_text: str, codes: torch.Tensor,
                              mode: str | None = None) -> dict[str, Any]:
        """Pre-capture prefill graphs and run one AR prefix prefill so ``PrefixSlots`` holds this voice warm."""
        eng = self.engine
        eff_mode = mode or ("ja" if self.unified else ("base" if self.base_only else "default"))
        if self.fast is None:
            return {"mode": eff_mode, "prefill_ms": 0.0, "skipped": True}
        t0 = time.perf_counter()
        if self.unified and hasattr(eng, "set_mode"):
            eng.set_mode(eff_mode)
        is_base = self.base_only or (self.unified and eff_mode == "base")
        if is_base:
            dummy = "Hello." if eff_mode in ("base", "en") else "はい。"
            line, emo = self._base_line(dummy)
        elif eff_mode == "zh":
            line, emo = eng.build_text("好。", None)
        elif eff_mode == "en":
            line, emo = eng.build_text("Hello.", None)
        else:
            line, emo = eng.build_text("はい。", None)
        prompt = self._encode_prompt(eng.model, line, emo, ref_text, codes)
        if prompt.shape[-1] + 16 > eng.model.config.max_seq_len:
            raise ValueError("reference prompt exceeds model context")
        f_mode = eff_mode if self.unified else None
        with torch.no_grad():
            self.fast.warm_prefill(prompt.shape[-1], mode=f_mode)
            reused = self.fast.prefill(prompt, steered=False, mode=f_mode)
        return {
            "mode": eff_mode,
            "prompt_len": int(prompt.shape[-1]),
            "prefix_reused": int(reused),
            "prefill_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def enable_cuda_graphs(self) -> None:
        """E3: compile the per-frame slow/fast steps with CUDA graphs (torch.compile reduce-overhead).

        Graph outputs are overwritten by the next replay, so every output is cloned before the
        sampling code touches it. Measured on B300: 41.5 -> 26 ms per codec frame (AR RTF 0.91 -> 0.58
        in fp32); transcripts of the outputs unchanged."""
        import dataclasses

        m = self.engine.model
        eager_fg = m.forward_generate
        eager_ff = m.forward_generate_fast
        cf = torch.compile(eager_fg, mode="reduce-overhead", dynamic=False)
        ff = torch.compile(eager_ff, mode="reduce-overhead", dynamic=False)

        def _clone(o):
            if torch.is_tensor(o):
                return o.clone()
            if dataclasses.is_dataclass(o):
                return type(o)(**{f.name: _clone(getattr(o, f.name)) for f in dataclasses.fields(o)})
            return o

        def fg(x, input_pos=None):
            # The prompt prefill has a different length every request; with dynamic=False that
            # would recompile (~40 s) each time. Only the fixed-shape 1-token decode step is graphed.
            if x.shape[-1] != 1:
                return eager_fg(x, input_pos)
            return _clone(cf(x, input_pos))

        def ffast(x, input_pos=None):
            if x.shape[1] != 1:
                return eager_ff(x, input_pos)
            return _clone(ff(x, input_pos))

        m.forward_generate = fg
        m.forward_generate_fast = ffast
        log.info("CUDA-graph compile enabled for the 1-token slow/fast AR steps (prefill stays eager)")

    def _base_line(self, text: str) -> tuple[str, None]:
        """Control line for the base-only voice: Fish S2-Pro reads free-form ``[tag]`` descriptions (its model card:
        ``[excited]``, ``[laughing]``, ...), so tags made of lowercase English words are accepted besides the release's
        tag list. Everything else is checked as ``build_text`` checks it (an unknown tag such as ``[1]`` still fails)."""
        eng = self.engine
        extra = {t for t in FREE_TAG_RE.findall(text) if t not in eng.tags}
        if not extra:
            return eng.build_text(text, None)
        tags = eng.tags
        eng.tags = tags + tuple(sorted(extra))     # one request at a time per worker (the serve loop's lock)
        try:
            return eng.build_text(text, None)
        finally:
            eng.tags = tags

    def stream(self, text: str, emotion: str | None, ref_audio: str | None, ref_text: str | None,
               seed: int, ramp: tuple[int, ...], guidance: float | None, intensity: str | None,
               max_frames: int | None, cancel: asyncio.Event, fast: bool | None = None,
               codec_stream: bool | None = None, segments: list[dict] | None = None,
               context: dict | None = None, mode: str | None = None):
        """Generator yielding (cumulative_wave, n_frames, complete, natural_eos).

        ``fast`` / ``codec_stream``: None = whatever the worker was started with; False forces today's path.
        ``segments`` / ``context``: several emotions in one sentence (multi_emotion.py); None = today's request.
        ``mode``: unified-worker voice mode (e.g. ``"ja"`` | ``"zh"`` | ``"en"`` | ``"base"``; ignored unless ``--unified``)."""
        eng = self.engine
        t_enter = time.perf_counter()
        if (ref_audio is None) != (ref_text is None):
            raise ValueError("reference_audio and reference_text go together")
        eff_mode = (mode or "ja") if self.unified else ("base" if self.base_only else "default")
        if self.unified:
            if eff_mode not in self.available_modes:
                raise ValueError(f"unified TTS mode must be one of {self.available_modes}, got {eff_mode!r}")
            eng.set_mode(eff_mode)
            if context is not None and context.get("id"):
                context = {**context, "id": f"{eff_mode}:{context['id']}"}
        is_base = self.base_only or (self.unified and eff_mode == "base")
        if is_base:
            emotion = intensity = None
            if segments is not None:            # the base voice has no emotion tags: plain joined text
                text, segments = "".join(str(s.get("text", "")) for s in segments), None
        plan = None
        codes = eng.reference_codes(ref_audio) if ref_audio else None
        if segments is None and context is None:
            line, emo = self._base_line(text) if is_base else eng.build_text(text, emotion)
            alpha = 0.0 if is_base else eng.intensity_alpha(line, emo, intensity)
            prompt = self._encode_prompt(eng.model, line, emo, ref_text, codes)
        else:
            from alicization.tts.multi_emotion import plan_request

            plan = plan_request(eng, self._encode_prompt, self.contexts, text, emotion, segments, context, ref_text, codes)
            line, emo, prompt = plan.line, plan.emotion, plan.prompt
            alpha = (0.0 if is_base else eng.intensity_alpha(line, emo, intensity)) if plan.context_id is not None else 0.0
            if plan.context_id is not None and (alpha != 0.0 or (not is_base and eng.guidance_for(line, guidance)[0] > 0)):
                # intensity steering / [whisper] guidance are single-line features: this clause is generated
                # as a plain request and the sentence context starts over after it
                self.contexts.drop(plan.context_id)
                line, emo = self._base_line(text) if is_base else eng.build_text(text, emotion)
                prompt = self._encode_prompt(eng.model, line, emo, ref_text, codes)
                plan = None
        max_frames = max_frames or eng.cfg["max_frames"]
        if prompt.shape[-1] + max_frames > eng.model.config.max_seq_len:
            raise ValueError("prompt + max_frames exceeds model context")
        w, uncond_line = (0.0, None) if is_base else eng.guidance_for(line, guidance)
        use_fast = self.fast is not None and fast is not False and not w > 0      # no guidance in the fast loop
        use_sc = self.sc is not None and codec_stream is not False and self.sc.fits(max_frames)
        self.last = {"fast_ar": use_fast, "codec_stream": use_sc, "prompt_len": int(prompt.shape[-1]),
                     "mode": eff_mode, "prep_ms": (time.perf_counter() - t_enter) * 1000}
        if plan is not None:
            self.last["sentence"] = plan.info
        torch.manual_seed(seed)
        tokens: list[torch.Tensor] = []
        frames = None
        ramp_iter = list(ramp)
        next_cut = ramp_iter[0] if ramp_iter else 20
        step_idx = 0
        if use_sc:
            self.sc.reset()
            hop = self.sc.hop
            buf = np.empty(max_frames * hop, dtype=np.float32)      # only [: decoded * hop] is ever read
        decoded = 0             # frames already decoded (incremental path)

        def decode():
            nonlocal decoded
            if use_sc:
                if len(tokens) > decoded:
                    new = self.sc.push(torch.cat(tokens[decoded:], dim=1)).cpu().numpy()
                    if not np.isfinite(new).all():
                        raise FloatingPointError("codec produced non-finite audio")
                    buf[decoded * hop: len(tokens) * hop] = new
                    decoded = len(tokens)
                return buf[: decoded * hop]
            c = torch.cat(tokens, dim=1).clone()
            wave = self._decode(c.to(self.device), eng.codec).float().cpu().numpy()
            if not np.isfinite(wave).all():
                raise FloatingPointError("codec produced non-finite audio")
            return wave

        if alpha != 0.0 and not use_fast:
            eng._steer.set(emo, alpha)
        natural_eos = False
        try:
            if use_fast:
                steer = (eng._steer.vectors[emo], alpha) if alpha != 0.0 else None
                f_mode = eff_mode if self.unified else None
                if plan is not None and plan.keep_kv:
                    frames = self.fast.frames(prompt, max_frames, steer, keep_generated=True, mode=f_mode)
                else:
                    frames = self.fast.frames(prompt, max_frames, steer, mode=f_mode)
            else:
                if self.fast is not None:
                    self.fast.invalidate_prefix()          # the reference loop rewrites the shared KV cache
                if w > 0:
                    uncond = self._encode_prompt(eng.model, uncond_line, emo, ref_text, codes)
                    frames = self._generate_frames(eng.model, prompt, max_frames, True, uncond, w, eng._uncond_kv())
                else:
                    frames = self._generate_frames(eng.model, prompt, max_frames, True)
            while True:
                if cancel.is_set():
                    break
                try:
                    tokens.append(next(frames))
                except StopIteration as end:
                    natural_eos = bool(end.value)
                    break
                if len(tokens) >= next_cut:
                    yield decode(), len(tokens), False, False
                    step_idx = min(step_idx + 1, len(ramp_iter) - 1)
                    next_cut = len(tokens) + (ramp_iter[step_idx] if ramp_iter else 20)
        finally:
            if frames is not None:
                frames.close()
            if eng._steer is not None:
                eng._steer.clear()
            if use_fast:
                self.last.update(self.fast.stats)
        if cancel.is_set():
            # controller.resume (context.keep): the clauses before the cut stay, a resumed reply continues the sentence
            if plan is not None and not (context or {}).get("keep"):
                self.contexts.drop(plan.context_id)
            return
        if plan is not None:
            if tokens:
                self.contexts.commit(plan, torch.cat(tokens, dim=1).cpu())
            else:
                self.contexts.drop(plan.context_id)
        wave = decode() if tokens else np.zeros(int(SR * 0.2), dtype=np.float32)
        yield wave, len(tokens), True, natural_eos


class CudaThread:
    """Every piece of the worker's CUDA work after start-up runs on this one thread, in submission order.

    The request steps used to run on the event loop's default executor (any of its threads). A CUDA-graph capture in
    the default (global) capture mode is invalidated by an unsafe CUDA call (a ``.tolist()``, a synchronize) from any
    other thread of the process, and a step could outlive its request: when a client connection dropped, the handler
    task was cancelled while its step kept running in the executor, the ``busy`` lock was released and the next request
    (possibly capturing a new prefill graph) ran next to it (2026-11-19, ``cudaErrorStreamCaptureInvalidated``)."""

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-cuda")

    async def run(self, fn, *args):
        """``fn(*args)`` on the CUDA thread. A cancellation of the awaiting task is held back until the call has
        returned (then re-raised): nothing the caller does next may overlap a call that is still running."""
        fut = asyncio.get_running_loop().run_in_executor(self.pool, fn, *args)
        cancelled = False
        while not fut.done():
            try:
                await asyncio.wait({fut})
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            if not fut.cancelled() and fut.exception() is not None:
                log.warning("step finished with %s after its request was cancelled", type(fut.exception()).__name__)
            raise asyncio.CancelledError()
        return fut.result()


def is_cuda_error(e: BaseException) -> bool:
    """CUDA / accelerator runtime errors (torch.AcceleratorError, older torch: RuntimeError("CUDA error: ..."))."""
    if type(e).__name__ in ("AcceleratorError", "OutOfMemoryError"):
        return True
    return isinstance(e, RuntimeError) and "CUDA error" in str(e)


def is_oom_error(e: BaseException) -> bool:
    """A caching-allocator out-of-memory error (``torch.OutOfMemoryError``; older torch: RuntimeError("CUDA out of
    memory. ...")). Unlike other CUDA errors it leaves the CUDA context usable."""
    if type(e).__name__ == "OutOfMemoryError":
        return True
    return isinstance(e, RuntimeError) and "CUDA out of memory" in str(e)


def _req_summary(req: dict) -> str:
    text = str(req.get("text", ""))
    ref = req.get("reference_audio")
    return (f"id={req.get('id')} text[{len(text)}]={text[:60]!r} emotion={req.get('emotion')} "
            f"ref={os.path.basename(os.path.dirname(ref)) + '/' + os.path.basename(ref) if ref else None} "
            f"seed={req.get('seed', 0)} max_frames={req.get('max_frames')} segments={req.get('segments') is not None} "
            f"context={req.get('context') is not None}")


def make_handler(tts, info: dict, cuda: CudaThread, retry: bool = True, *,
                 default_mode: str | None = None, busy: asyncio.Lock | None = None):
    """The UDS request handler. ``tts`` needs ``stream(...)`` / ``recover()`` / ``last`` (AlicizationTTS); ``info`` is the
    ``op: info`` payload. ``retry``: a synthesis that fails with a CUDA error before any audio was sent is logged and
    run once more (same request, same seed) after ``tts.recover()``; a second failure goes back to the caller."""
    busy = busy if busy is not None else asyncio.Lock()  # one synthesis at a time per process (shared across dual UDS)

    async def handler(ctx: RequestContext) -> None:
        req = ctx.req
        op = req.get("op")
        if op == "info":
            mem = tts.memory_stats() if hasattr(tts, "memory_stats") else {}
            payload = {**info, "ready": True, "default_mode": default_mode, "memory_stats": mem}
            if default_mode == "base" and len(info.get("lora_modes") or ()) <= 1:
                payload["base_only"] = True
            await ctx.done(**payload)
            return
        if op == "warm_ref":
            ref_audio = req.get("reference_audio")
            ref_text = req.get("reference_text")
            if not (isinstance(ref_audio, str) and ref_audio.strip() and isinstance(ref_text, str) and ref_text.strip()):
                await ctx.fail("warm_ref requires non-empty reference_audio and reference_text")
                return
            if not os.path.isfile(ref_audio):
                await ctx.fail(f"reference_audio not found: {os.path.basename(ref_audio)}")
                return
            t_req = time.monotonic()
            async with busy:
                t_start = time.monotonic()
                if ctx.cancelled.is_set():
                    await ctx.done(ok=False, cancelled=True)
                    return
                await ctx.emit(event="progress", stage="encoding", progress=0.35)
                codes, encode_ms = await cuda.run(tts.encode_reference, ref_audio)
                req_lang = req.get("lang")
                req_modes = req.get("modes")
                target_modes = (
                    tts.warm_modes_for(lang=req_lang, modes=req_modes)
                    if hasattr(tts, "warm_modes_for")
                    else [default_mode or "default"]
)
                prefill_results: list[dict[str, Any]] = []
                n_modes = max(1, len(target_modes))
                for idx, mode_name in enumerate(target_modes):
                    if ctx.cancelled.is_set():
                        await ctx.done(ok=False, cancelled=True)
                        return
                    prog = round(0.55 + 0.35 * (idx / n_modes), 3)
                    await ctx.emit(event="progress", stage="prefill", mode=mode_name, progress=prog)
                    if hasattr(tts, "warm_reference_prefix"):
                        res = await cuda.run(tts.warm_reference_prefix, ref_audio, ref_text, codes, mode_name)
                        prefill_results.append(res)
                total_ms = (time.monotonic() - t_start) * 1000.0
                log.info(
                    "warm_ref %s (lang=%s modes=%s): codes=%s encode=%.0fms total=%.0fms",
                    os.path.basename(ref_audio), req_lang, target_modes, tuple(codes.shape), encode_ms, total_ms,
)
                await ctx.done(
                    ok=True,
                    codec_frames=int(codes.shape[1]),
                    encode_ms=round(encode_ms, 1),
                    prefill=prefill_results,
                    modes=target_modes,
                    queued_ms=round((t_start - t_req) * 1000.0, 1),
                    total_ms=round(total_ms, 1),
)
            return
        if op != "synthesize":
            await ctx.fail(f"unknown op {op}")
            return
        t_req = time.monotonic()
        async with busy:
            t_start = time.monotonic()
            if ctx.cancelled.is_set():
                await ctx.done(cancelled=True, timing={"queued_ms": (t_start - t_req) * 1000})
                return
            ramp = tuple(int(x) for x in req.get("chunk_ramp", DEFAULT_RAMP))
            epoch = int(req.get("epoch", 0))
            req_mode = req.get("mode") or default_mode
            emitted = 0
            seq = 0
            first_ms: float | None = None
            chunk_times: list[float] = []
            n_frames = 0
            natural_eos = False
            complete = False
            retried: dict | None = None
            for attempt in (1, 2) if retry else (1,):
                stream_kw: dict = {"fast": req.get("fast"), "codec_stream": req.get("codec_stream"),
                                   "segments": req.get("segments"), "context": req.get("context")}
                if req_mode is not None:
                    stream_kw["mode"] = req_mode
                gen = tts.stream(req["text"], req.get("emotion"), req.get("reference_audio"),
                                 req.get("reference_text"), int(req.get("seed", 0)), ramp,
                                 req.get("guidance"), req.get("intensity"), req.get("max_frames"),
                                 ctx.cancelled, **stream_kw)

                def next_item(gen=gen):
                    try:
                        return next(gen)
                    except StopIteration:
                        return None

                try:
                    while True:
                        item = await cuda.run(next_item)
                        if item is None:
                            break
                        wave, n_frames, complete, natural_eos = item
                        now = time.monotonic()
                        new = wave[emitted:]
                        if first_ms is None and len(new) > 0:
                            first_ms = (now - t_start) * 1000
                        chunk_times.append((now - t_start) * 1000)
                        if len(new) > 0 or complete:
                            flags = (FLAG_FINAL | FLAG_CLAUSE_END) if complete else 0
                            frame = PcmFrame(epoch=epoch, audio_handle=ctx.audio_handle, seq=seq,
                                             start_sample=emitted, n_samples=len(new), sample_rate=SR,
                                             flags=flags, pcm=f32_to_pcm16(new))
                            await ctx.emit_pcm(frame)
                            seq += 1
                        emitted = len(wave)
                        await ctx.emit(event="chunk", seq=seq - 1, frames=n_frames, samples=emitted,
                                       ms=chunk_times[-1], complete=complete)
                        if complete:
                            break
                    break
                except Exception as e:  # noqa: BLE001 - logged here, reported to the caller by the UDS server
                    if attempt == 1 and retry and seq == 0 and is_cuda_error(e) and not ctx.cancelled.is_set():
                        log.error("synthesize failed before any audio, retrying once: %s: %s | %s",
                                  type(e).__name__, str(e).splitlines()[0] if str(e) else "", _req_summary(req),
                                  exc_info=True)
                        retried = {"error": f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"}
                        await cuda.run(gen.close)      # before recover(): the failed generator's cleanup first
                        await cuda.run(tts.recover)
                        chunk_times.clear()
                        continue
                    log.error("synthesize failed (attempt %d, %d chunk(s) sent): %s: %s | %s", attempt, seq,
                              type(e).__name__, str(e).splitlines()[0] if str(e) else "", _req_summary(req),
                              exc_info=True)
                    raise
                finally:
                    await cuda.run(gen.close)
            total_ms = (time.monotonic() - t_start) * 1000
            audio_s = emitted / SR
            path = dict(tts.last)
            if retried is not None:
                path["retried"] = retried
                log.warning("synthesize %s: retry succeeded (%.2f s audio)", req.get("id"), audio_s)
            await ctx.done(cancelled=ctx.cancelled.is_set() and not complete, frames=n_frames,
                           natural_eos=natural_eos, samples=emitted, audio_s=audio_s,
                           timing={"queued_ms": (t_start - t_req) * 1000, "first_chunk_ms": first_ms,
                                   "chunk_ms": chunk_times, "total_ms": total_ms,
                                   "rtf": (total_ms / 1000) / audio_s if audio_s > 0 else None},
                           path=path)

    return handler


def config_reference_wavs(config_path: str) -> list[str]:
    """Every reference clip a pipeline config can send to the TTS workers: ``tts.voice_dir`` (the Japanese voice) and
    ``tts.voices.<lang>.voice_dir`` / ``tts.voices.<lang>.emotions.<emo>.voice_dir`` (the multilingual voice), resolved
    as ``config.controller_config_from`` resolves them. Entries whose files are missing are skipped with a WARNING; a
    config that does not load gives no clips (WARNING): pre-encoding only moves a first request's encode into the
    warm-up, so it must not stop the worker."""
    try:
        from alicization.config import load_pipeline_config, resolve_voice_dir

        cfg = load_pipeline_config(config_path)
    except Exception as e:  # noqa: BLE001 - pre-encoding is an optimisation (see the docstring)
        log.warning("--warm-refs-from-config %s: config not loaded (%s: %s); no reference clips taken from it",
                    config_path, type(e).__name__, e)
        return []
    tts = cfg.get("tts") or {}
    if not isinstance(tts, dict):
        log.warning("--warm-refs-from-config %s: tts is a %s, not a mapping; no reference clips taken from it",
                    config_path, type(tts).__name__)
        return []
    wavs: list[str] = [str(tts["reference_audio"])] if tts.get("reference_audio") else []

    def entry_dict(where: str, entry: Any) -> dict | None:
        # dict(...) as controller_config_from does; a malformed entry (a bare string, a number) is skipped here
        try:
            return dict(entry or {})
        except (TypeError, ValueError) as e:
            log.warning("--warm-refs-from-config: %s skipped (not a mapping: %s: %s)", where, type(e).__name__, e)
            return None

    def add(where: str, entry: dict) -> None:
        try:
            wav = resolve_voice_dir(entry).get("reference_audio")
        except (OSError, TypeError, ValueError) as e:      # FileNotFoundError: no ref.wav / ref.txt in voice_dir
            log.warning("--warm-refs-from-config: %s skipped (%s)", where, e)
            return
        if wav:
            wavs.append(str(wav))

    voices = tts.get("voices") or {}
    if not isinstance(voices, dict):
        log.warning("--warm-refs-from-config: tts.voices skipped (a %s, not a mapping)", type(voices).__name__)
        voices = {}
    for lang, v in voices.items():
        v = entry_dict(f"tts.voices.{lang}", v)
        if v is None:
            continue
        emotions = v.pop("emotions", None) or {}
        add(f"tts.voices.{lang}", v)
        if not isinstance(emotions, dict):
            log.warning("--warm-refs-from-config: tts.voices.%s.emotions skipped (a %s, not a mapping)", lang,
                        type(emotions).__name__)
            continue
        for emo, ev in emotions.items():
            where = f"tts.voices.{lang}.emotions.{emo}"
            ev = entry_dict(where, ev)
            if ev is not None:
                add(where, ev)
    return wavs


WARM_EXTRA_REFS_ENV = "ALICE_TTS_WARM_EXTRA_REFS"
LEGACY_WARM_EXTRA_REFS_ENV = "ALICIZATION_TTS_WARM_EXTRA_REFS"
WARM_REFS_FROM_CONFIG_ENV = "ALICE_TTS_WARM_REFS_FROM_CONFIG"
LEGACY_WARM_REFS_FROM_CONFIG_ENV = "ALICIZATION_TTS_WARM_REFS_FROM_CONFIG"


def warm_reference_wavs(args: argparse.Namespace) -> list[str]:
    """The ``--warm-extra-ref`` clips, then the ``ALICE_TTS_WARM_EXTRA_REFS`` (or legacy ``ALICIZATION_TTS_WARM_EXTRA_REFS``)
    ones (``os.pathsep``-separated), then the ``--warm-refs-from-config`` ones (default: ``ALICE_TTS_WARM_REFS_FROM_CONFIG``),
    de-duplicated by resolved path (the reference cache's key); clips whose file is missing are skipped with a WARNING. The environment
    variables let a harness that builds fixed worker command lines (and passes its environment through) pre-encode
    extra clips too; unset, they change nothing."""
    cands = [str(w) for w in (getattr(args, "warm_extra_ref", None) or [])]
    extra_env = _env_first(WARM_EXTRA_REFS_ENV, LEGACY_WARM_EXTRA_REFS_ENV)
    cands += [w.strip() for w in extra_env.split(os.pathsep) if w.strip()]
    cfg_path = getattr(args, "warm_refs_from_config", None) or _env_first(
        WARM_REFS_FROM_CONFIG_ENV, LEGACY_WARM_REFS_FROM_CONFIG_ENV
)
    if cfg_path:
        cands += config_reference_wavs(cfg_path)
    out: list[str] = []
    seen: set[str] = set()
    for wav in cands:
        key = str(Path(wav).resolve())
        if key in seen:
            continue
        seen.add(key)
        if not os.path.isfile(key):
            log.warning("warm ref %s not found; skipped", wav)
            continue
        out.append(wav)
    return out


def pre_encode_references(tts, wavs: list[str]) -> None:
    """Fill the engine's reference-codes cache with ``wavs``. Call it before ``offload_codec_encoder``: after the
    offload, a cache miss reloads the ~2.5 GiB encoder from CPU while the worker (with ``--unified`` both sockets)
    waits. One engine serves every mode (with ``--unified`` the ja and base modes share its codec and its reference
    cache), so each clip is encoded once. A clip that fails to encode is skipped with a WARNING and is encoded lazily
    by its first request, as without the pre-encode. That includes an out-of-memory error (the context stays usable;
    the extra clips are encoded after the graph precapture, at a higher memory watermark than the warm-up's own
    clips); any other CUDA error is raised (the worker must not open its sockets on a broken context)."""
    eng = tts.engine
    for wav in wavs:
        t0 = time.perf_counter()
        oom = None
        try:
            codes = eng.reference_codes(wav)
        except Exception as e:  # pre-encoding is an optimisation (see the docstring)
            if is_oom_error(e):
                oom = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
            elif is_cuda_error(e):
                raise
            else:
                log.warning("warm ref %s: encoding failed (%s: %s); skipped", wav, type(e).__name__, e)
                continue
        if oom is not None:
            # outside the except clause, so the failed encode's tensors (held by the traceback) are released first
            torch.cuda.empty_cache()
            log.warning("warm ref %s: out of memory while pre-encoding (%s); skipped, will encode lazily on first "
                        "use", wav, oom)
            continue
        log.info("warm ref %s: codes %s in %.1f ms", wav, tuple(codes.shape), (time.perf_counter() - t0) * 1000)


def config_language_refs(config_path: str) -> dict[str, tuple[str, str]]:
    """Per-language ``(reference_audio, reference_text)`` from ``tts.voices.<lang>`` for multi-LoRA warm-up."""
    try:
        from alicization.config import load_pipeline_config, resolve_voice_dir

        cfg = load_pipeline_config(config_path)
    except Exception:  # noqa: BLE001 - best-effort warm-up helper
        return {}
    tts_cfg = cfg.get("tts") if isinstance(cfg, dict) else None
    if not isinstance(tts_cfg, dict):
        return {}
    voices = tts_cfg.get("voices")
    if not isinstance(voices, dict):
        return {}
    out: dict[str, tuple[str, str]] = {}
    for lang, v in voices.items():
        if not isinstance(v, dict):
            continue
        try:
            resolved = resolve_voice_dir(dict(v))
        except (OSError, TypeError, ValueError):
            continue
        wav = resolved.get("reference_audio")
        txt = resolved.get("reference_text")
        if wav and txt and os.path.isfile(str(wav)):
            out[str(lang)] = (str(wav), str(txt).strip())
    return out


_WARM_TEXT_BY_MODE: dict[str, tuple[str, str]] = {
    "ja": ("ウォームアップです。", "えっ、本当？"),
    "zh": ("你好，今天过得怎么样？", "诶，真的吗？"),
    "en": ("Hello, warm up.", "Wait, really?"),
    "base": ("Hello, warm up.", "Hello, warm up."),
}


def warm_up(tts, args: argparse.Namespace, t_boot: float) -> None:
    """Warm-up + reference pre-encoding + graph precapture + optional codec encoder offload (on the CUDA thread,
    before the UDS sockets open)."""
    t0 = time.time()
    ref = args.warm_ref
    ref_text = open(args.warm_ref_text, encoding="utf-8").read().strip() if args.warm_ref_text else None
    mref = getattr(args, "warm_multi_ref", None)
    mref_text = open(args.warm_multi_ref_text, encoding="utf-8").read().strip() if getattr(args, "warm_multi_ref_text", None) else None
    cfg_path = getattr(args, "warm_refs_from_config", None) or _env_first(
        WARM_REFS_FROM_CONFIG_ENV, LEGACY_WARM_REFS_FROM_CONFIG_ENV
)
    lang_refs = config_language_refs(cfg_path) if cfg_path else {}
    if ref and ref_text:
        tts.warm_voice(ref, ref_text, steered=args.warm_intensity, mode="ja" if tts.unified else None)
        for _ in tts.stream(args.warm_text or "ウォームアップです。", None, ref, ref_text, 0, (5, 10), None, None, 60,
                            asyncio.Event(), mode="ja" if tts.unified else None):
            pass
        if not tts.base_only:
            for _ in tts.stream(args.warm_text or "えっ、本当？", "surprise", ref, ref_text, 0, (5, 10), None, None, 60,
                                asyncio.Event(), mode="ja" if tts.unified else None):
                pass
        if args.compile and args.fast_ar:
            for _ in tts.stream("ウォームアップです。", None, ref, ref_text, 0, (5, 10), None, None, 60,
                                asyncio.Event(), fast=False, codec_stream=False, mode="ja" if tts.unified else None):
                pass
    else:
        for _ in tts.stream("ウォームアップです。", None, None, None, 0, (10,), None, None, 60,
                            asyncio.Event(), mode="ja" if tts.unified else None):
            pass
    if tts.unified:
        modes = getattr(tts, "available_modes", ("ja", "base"))
        for extra_mode in modes:
            if extra_mode == "ja":
                continue
            plain_txt, emo_txt = _WARM_TEXT_BY_MODE.get(extra_mode, ("Hello, warm up.", "Wait, really?"))
            if extra_mode in lang_refs:
                b_ref, b_text = lang_refs[extra_mode]
            elif mref and mref_text:
                b_ref, b_text = mref, mref_text
            else:
                b_ref, b_text = ref, ref_text
            is_lora = extra_mode != "base"
            if b_ref and b_text:
                tts.warm_voice(b_ref, b_text, steered=bool(is_lora and args.warm_intensity), mode=extra_mode)
                for _ in tts.stream(plain_txt, None, b_ref, b_text, 0, (5, 10), None, None, 60,
                                    asyncio.Event(), mode=extra_mode):
                    pass
                if is_lora:
                    for _ in tts.stream(emo_txt, "surprise", b_ref, b_text, 0, (5, 10), None, None, 60,
                                        asyncio.Event(), mode=extra_mode):
                        pass
            else:
                for _ in tts.stream(plain_txt, None, None, None, 0, (10,), None, None, 60,
                                    asyncio.Event(), mode=extra_mode):
                    pass
    if args.precapture and tts.fast is not None:
        t1 = time.time()
        cap_steered = bool(not tts.base_only and args.precapture_steered)
        n = tts.fast.precapture_prefill(steered=cap_steered)
        log.info("prefill graphs pre-captured for every window: %d new in %.1fs (%d in all, steered=%s)", n,
                 time.time() - t1, len(tts.fast.g_prefill), cap_steered)
    extra = warm_reference_wavs(args)
    if extra:
        t1 = time.time()
        pre_encode_references(tts, extra)      # before the offload below (see pre_encode_references)
        log.info("%d extra reference clip(s) pre-encoded in %.2fs", len(extra), time.time() - t1)
    if args.offload_codec_encoder:
        tts.offload_codec_encoder()
    log.info("warm-up done in %.1fs (total startup %.1fs)", time.time() - t0, time.time() - t_boot)


def _parse_extra_model_args(args: argparse.Namespace) -> dict[str, str]:
    out: dict[str, str] = {}
    if getattr(args, "model_dir_zh", None):
        out["zh"] = str(args.model_dir_zh)
    if getattr(args, "model_dir_en", None):
        out["en"] = str(args.model_dir_en)
    for spec in (getattr(args, "extra_model_dir", None) or []):
        if "=" not in str(spec):
            raise ValueError(f"--extra-model-dir must be LANG=PATH, got {spec!r}")
        lang, path = str(spec).split("=", 1)
        lang = lang.strip().lower()
        path = path.strip()
        if not lang or not path:
            raise ValueError(f"--extra-model-dir must be LANG=PATH, got {spec!r}")
        out[lang] = path
    return out


async def serve(args: argparse.Namespace) -> None:
    cuda = CudaThread()
    loop = asyncio.get_running_loop()
    t_boot = time.time()

    def build() -> AlicizationTTS:
        fast_dt = args.ar_fast_dtype or args.ar_dtype
        extra_dirs = _parse_extra_model_args(args)
        tts = AlicizationTTS(
            args.code_dir, args.model_dir, args.base_dir, device=args.device, base_only=args.base_only,
            direct_load=args.direct_load, slow_dtype=args.ar_dtype, fast_dtype=fast_dt,
            unified=args.unified, unified_fast_ja_dtype=args.unified_fast_ja_dtype,
            unmerged_slow_lora=args.unmerged_slow_lora, max_seq_len=args.max_seq_len,
            codec_noinit=bool(getattr(args, "codec_noinit", False)),
            extra_model_dirs=extra_dirs or None,
            auto_extra_loras=not bool(getattr(args, "no_extra_loras", False)),
)
        if not tts.direct_load and (args.ar_dtype != "fp32" or args.ar_fast_dtype not in (None, "fp32")):
            tts.set_precision(args.ar_dtype, fast_dt)
        if args.compile:
            tts.enable_cuda_graphs()
        if args.fast_ar:
            tts.enable_fast_ar(prefix_reuse=not args.no_prefix_reuse, steered=args.warm_intensity,
                               prefix_slots=args.prefix_slots)
        if args.codec_stream:
            tts.enable_codec_stream(args.codec_context, args.codec_chunk, args.codec_dtype)
        return tts

    # model load and graph captures on the CUDA thread too (torch.compile's cudagraph trees keep per-thread state)
    tts = await loop.run_in_executor(cuda.pool, build)

    # Run warm-up + reference pre-encoding + graph precapture + optional codec encoder offload BEFORE opening UDS
    # sockets so readiness probes never race warmup (propagate failures instead of silently serving broken sockets).
    await cuda.run(warm_up, tts, args, t_boot)

    lora_modes = tuple(getattr(tts, "lora_modes", () if tts.base_only else ("ja",)))
    available_modes = tuple(getattr(
        tts,
        "available_modes",
        ((*lora_modes, "base") if tts.unified else (("base",) if tts.base_only else ("default",))),
))
    info = dict(
        sample_rate=SR, samples_per_frame=SAMPLES_PER_FRAME, cfg=tts.engine.cfg,
        base_only=tts.base_only, unified=tts.unified,
        modes=list(available_modes), lora_modes=list(lora_modes),
        max_seq_len=int(tts.engine.model.config.max_seq_len),
        codec_encoder_offloaded=bool(getattr(tts.engine, "_codec_encoder_offloaded", False)),
        startup_s=round(time.time() - t_boot, 2),
        paths={"fast_ar": tts.fast is not None, "codec_stream": tts.sc is not None,
               "compile": bool(args.compile), "ar_dtype": args.ar_dtype,
               "ar_fast_dtype": args.ar_fast_dtype or args.ar_dtype,
               "unified_fast_ja_dtype": args.unified_fast_ja_dtype if tts.unified else None,
               "unmerged_slow_lora": bool(getattr(tts.engine, "unmerged_slow_lora", False)),
               "direct_load": tts.direct_load,
               "precapture_steered": bool(args.precapture_steered),
               "codec_dtype": args.codec_dtype if tts.sc is not None else "bf16"},
)
    shared_busy = asyncio.Lock()
    primary_mode = "ja" if tts.unified else None
    handler = make_handler(tts, info, cuda, retry=not args.no_retry, default_mode=primary_mode, busy=shared_busy)
    server = UdsServer(args.socket, handler)
    await server.start()
    log.info("listening on %s (device %s, unified=%s, mode=%s, lora_modes=%s)",
             args.socket, args.device, tts.unified, primary_mode, list(lora_modes))

    if args.multilingual_socket:
        if not tts.unified:
            raise ValueError("--multilingual-socket requires --unified")
        multi_handler = make_handler(tts, info, cuda, retry=not args.no_retry, default_mode="base", busy=shared_busy)
        multi_server = UdsServer(args.multilingual_socket, multi_handler)
        await multi_server.start()
        log.info("listening multilingual socket on %s (shared lock + CUDA thread, lora_modes=%s)",
                 args.multilingual_socket, list(lora_modes))
        await asyncio.gather(server.serve_forever(), multi_server.serve_forever())
    else:
        await server.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--code-dir", default=None,
                   help="emotts source root (default: ALICE_TTS_CODE_DIR or built-in src/)")
    p.add_argument("--model-dir", default=None,
                   help="Alice-TTS model directory or Hugging Face repo spec "
                        "(default: ALICE_TTS_MODEL_DIR or Hugging Face kkcc-x/Alice-Live:tts-ja)")
    p.add_argument("--model-dir-zh", default=None,
                   help="Optional Chinese Alice-TTS LoRA directory or HF repo spec (e.g. kkcc-x/Alice-Live:tts-zh; "
                        "default: ALICE_TTS_ZH_MODEL_DIR or auto-discovered sibling)")
    p.add_argument("--model-dir-en", default=None,
                   help="Optional English Alice-TTS LoRA directory or HF repo spec (e.g. kkcc-x/Alice-Live:tts-en; "
                        "default: ALICE_TTS_EN_MODEL_DIR or auto-discovered sibling)")
    p.add_argument("--extra-model-dir", action="append", default=None, metavar="LANG=PATH",
                   help="Additional language LoRA directory sharing the Fish S2-Pro base (repeatable)")
    p.add_argument("--no-extra-loras", action="store_true",
                   help="disable auto-loading extra language LoRAs (ZH/EN) from env vars or sibling directories")
    p.add_argument("--base-dir", default=None,
                   help="Fish S2-Pro base directory or Hugging Face repo id "
                        "(default: FISH_S2PRO_DIR or Hugging Face fishaudio/s2-pro)")
    p.add_argument("--socket", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=8, help="CPU threads for torch (the AR loop is CPU-bound; avoid oversubscription)")
    p.add_argument("--compile", action="store_true", help="torch.compile(reduce-overhead) the AR steps (E3)")
    p.add_argument("--base-only", action="store_true",
                   help="load the Fish S2-Pro base without the Japanese LoRA / adapter (multilingual voice for zh / en replies)")
    p.add_argument("--warm-text", default=None, help="warm-up sentence (default: a Japanese one)")
    p.add_argument("--fast-ar", action="store_true",
                   help="our own frame loop: CUDA graphs, KV window, semantic-only logits, prompt-prefix reuse (fast_ar.py)")
    p.add_argument("--ar-dtype", default="fp32", choices=["fp32", "bf16"],
                   help="slow transformer precision (fp32 = as released; bf16 changes the sampling distribution slightly)")
    p.add_argument("--ar-fast-dtype", default=None, choices=["fp32", "bf16"],
                   help="residual transformer precision (default: same as --ar-dtype)")
    p.add_argument("--no-prefix-reuse", action="store_true", help="fast AR: always prefill the whole prompt")
    p.add_argument("--prefix-slots", type=int, default=0,
                   help="fast AR: also keep the prompt-prefix K/V of this many reference voices (per-emotion references "
                        "of the multilingual voice); 0 = only the last prompt (as before)")
    p.add_argument("--warm-intensity", action="store_true",
                   help="fast AR: capture the emotion-intensity (steering) graph variants at start-up")
    p.add_argument("--codec-stream", action="store_true",
                   help="incremental codec decode instead of re-decoding the whole prefix per chunk (stream_codec.py)")
    p.add_argument("--codec-context", type=int, default=12, help="codec stream: frames of left context for the conv stack")
    p.add_argument("--codec-chunk", type=int, default=10, help="codec stream: frames per graph replay")
    p.add_argument("--codec-dtype", default="bf16", choices=["bf16", "fp32"],
                   help="codec stream: bf16 = the engine's codec (today's numerics); fp32 loads a float32 copy")
    p.add_argument("--warm-ref", default=None, help="reference wav to pre-encode during warm-up")
    p.add_argument("--warm-ref-text", default=None, help="text file with the reference transcript")
    p.add_argument("--no-retry", action="store_true",
                   help="do not retry a synthesis that failed with a CUDA error before any audio was sent")
    p.add_argument("--precapture", action=argparse.BooleanOptionalAction, default=True,
                   help="fast AR: capture the prefill graphs of every attention window at start-up, so no request has "
                        "to capture one (default on; --no-precapture = capture on first use, as before)")
    p.add_argument("--precapture-steered", action=argparse.BooleanOptionalAction, default=True,
                   help="fast AR: also precapture emotion-intensity steered graphs at start-up (--no-precapture-steered saves VRAM/startup)")
    p.add_argument("--direct-load", action=argparse.BooleanOptionalAction, default=True,
                   help="load weights directly into target slow/fast dtype without a 22 GiB FP32 GPU peak spike")
    p.add_argument("--unmerged-slow-lora", action=argparse.BooleanOptionalAction, default=None,
                   help="keep slow LoRA + rsLoRA as FP32 bypasses on BF16 base weights (default True for BF16/unified)")
    p.add_argument("--max-seq-len", type=int, default=None,
                   help="override Fish S2-Pro max_seq_len before KV-cache allocation (default 4096; e.g. 2048 on 32 GB GPUs)")
    p.add_argument("--offload-codec-encoder", action=argparse.BooleanOptionalAction, default=False,
                   help="offload encoder-only DAC codec submodules to CPU after warmup (transparent reload on cache miss)")
    p.add_argument("--unified", action="store_true",
                   help="single-process trilingual worker serving both JA emotional (ja) and multilingual base (base) modes")
    p.add_argument("--multilingual-socket", default=None,
                   help="optional second UDS socket for --unified mode (defaults requests to mode='base', sharing GPU lock)")
    p.add_argument("--unified-fast-ja-dtype", default=None, choices=["bf16", "fp32"],
                   help="fast residual-codebook precision for JA mode under --unified (default: same as --ar-fast-dtype/--ar-dtype)")
    p.add_argument("--warm-multi-ref", default=None, help="optional multilingual reference wav to pre-encode during warm-up")
    p.add_argument("--warm-multi-ref-text", default=None, help="transcript text file for --warm-multi-ref")
    p.add_argument("--warm-extra-ref", action="append", default=None, metavar="WAV",
                   help="extra reference wav to pre-encode during warm-up, before --offload-codec-encoder (repeatable; "
                        "e.g. the en / emotion clips of the multilingual voice); no transcript needed. "
                        f"{WARM_EXTRA_REFS_ENV} (os.pathsep-separated) adds more")
    p.add_argument("--warm-refs-from-config", default=None, metavar="CONFIG",
                   help="pipeline config whose tts.voice_dir and tts.voices.<lang>[.emotions.<emo>].voice_dir "
                        "reference clips are all pre-encoded during warm-up, before --offload-codec-encoder "
                        f"(missing ones are skipped; default: {WARM_REFS_FROM_CONFIG_ENV})")
    p.add_argument("--codec-noinit", action="store_true",
                   help="build the DAC codec with its random init skipped; kept only when the checkpoint has no "
                        "missing keys (default off). The base model always skips it unless ALICE_TTS_NOINIT=0")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(args.threads)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
