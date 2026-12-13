"""Direct target-dtype loader and single-process unified trilingual wrapper for Alice-TTS (Fish S2-Pro).

Strictly lives under ``src/alicization/tts/`` without modifying any file under ``third_party/fish_speech/``.

Capabilities:
* **Direct target-dtype loading**: loads Fish S2-Pro on CPU and moves weights straight into the requested
  slow/fast dtype (eliminating the ~22.2 GiB FP32 peak spike that ``EmotionTTS.__init__`` triggers before
  ``set_precision("bf16")``).
* **Configurable ``max_seq_len``**: overrides ``model_context`` (4096 -> e.g. 2048) before KV-cache allocation.
* **Unmerged FP32 LoRA/rsLoRA bypass** (``SwitchableLoraLinear``): preserves full FP32 accuracy of
  ``lora.safetensors`` (r32, scale 0.5) and ``adapter.safetensors`` (r16, rsLoRA scale 16.0) on top of BF16
  base weights by fusing slow MLP ``lora + adapter`` into one FP32 rank-48 bypass and slow attention into one
  FP32 rank-32 bypass (exact mathematical identity; both scales 0.5 and 16.0 are powers of two).
* **Unified single-process trilingual serving** (``unified=True``): one BF16 slow base + one codec serves
  both Japanese emotional mode (``"ja"``, bypass enabled) and Fish S2-Pro multilingual base mode (``"base"``,
  bypass disabled -> bit-identical to standalone ``--base-only``). Supports shared BF16 fast stream (with
  switchable FP32 LoRA bypass) or mixed-precision dual fast streams (``unified_fast_ja_dtype="fp32"``).
* **Post-warmup codec encoder offload**: moves encoder-only DAC submodules (``codec.encoder``,
  ``codec.quantizer.downsample``, ``codec.quantizer.pre_module``) to CPU after reference-voice pre-encoding,
  keeping shared VQ quantizers and decoder on GPU, with transparent reload on any cache miss (logged once per
  reference as a WARNING, since that reload stalls the worker).
* **No random init** (``no_random_init``): the Fish S2-Pro base is built with the random weight initialisers
  skipped, because the checkpoint load right after it overwrites every parameter (and refuses a checkpoint with
  missing keys); saves 30-100 s of CPU per worker start. ``ALICE_TTS_NOINIT=0`` restores the old build.
"""

from __future__ import annotations

import copy
import gc
import json
import logging
import math
import os
import threading
import time
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

log = logging.getLogger("alicization_tts_fast_loader")

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}

# Random initialisers skipped by no_random_init(). zeros_ / ones_ / constant_ stay real: they are cheap and some
# modules may rely on them for values the checkpoint does not carry.
_NOINIT_NN_INIT = ("uniform_", "normal_", "trunc_normal_", "kaiming_uniform_", "kaiming_normal_",
                   "xavier_uniform_", "xavier_normal_")
_NOINIT_TENSOR = ("normal_", "uniform_")
_NOINIT_LOCK = threading.RLock()
_MISSING = object()


def _keep_tensor(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Stand-in for a random initialiser: returns the tensor with its (uninitialised) storage untouched."""
    return tensor


def noinit_enabled() -> bool:
    """``ALICE_TTS_NOINIT`` (or legacy ``ALICIZATION_TTS_NOINIT``, default on): ``0`` / ``false`` / ``no`` / ``off`` builds the base model as before."""
    val = os.environ.get("ALICE_TTS_NOINIT")
    if val is None or not val.strip():
        val = os.environ.get("ALICIZATION_TTS_NOINIT")
    return (val or "1").strip().lower() not in ("0", "false", "no", "off")


@contextmanager
def no_random_init() -> Iterator[None]:
    """Skip the random weight initialisers while a module is built whose every parameter is overwritten next.

    Patches ``torch.nn.init.{uniform_, normal_, trunc_normal_, kaiming_*, xavier_*}`` and
    ``torch.Tensor.{normal_, uniform_}`` with identity functions and restores the originals on exit (also on an
    exception). Only use it around a build that is followed by a checkpoint load that is checked for missing keys:
    a parameter missing from the checkpoint would keep uninitialised memory. Buffers computed in ``__init__``
    (``freqs_cis``, ``causal_mask``, ...) are unaffected.

    The patch is process-global while active: any other thread that calls one of these initialisers meanwhile gets
    an identity no-op without noticing. The lock only keeps two ``no_random_init`` users from interleaving their
    patch/restore, so callers must not build concurrently with other torch work in the same process (the TTS worker
    builds on its CUDA thread while the event loop only awaits the build)."""
    with _NOINIT_LOCK:
        if threading.active_count() > 2:
            log.debug("no_random_init: %d threads alive; torch random initialisers are identity no-ops "
                      "process-wide until this build finishes", threading.active_count())
        saved_init = {n: getattr(nn.init, n) for n in _NOINIT_NN_INIT}
        saved_tensor = {n: torch.Tensor.__dict__.get(n, _MISSING) for n in _NOINIT_TENSOR}
        try:
            for n in _NOINIT_NN_INIT:
                setattr(nn.init, n, _keep_tensor)
            for n in _NOINIT_TENSOR:
                setattr(torch.Tensor, n, _keep_tensor)
            yield
        finally:
            for n, fn in saved_init.items():
                setattr(nn.init, n, fn)
            for n, fn in saved_tensor.items():
                if fn is _MISSING:
                    # the method lives on torch._C.TensorBase: drop our shadowing attribute again
                    if n in torch.Tensor.__dict__:
                        delattr(torch.Tensor, n)
                else:
                    setattr(torch.Tensor, n, fn)


def load_base_transformer(base: str | Path, max_length: int, *, noinit: bool | None = None) -> nn.Module:
    """``BaseTransformer.from_pretrained(base, load_weights=True, max_length=...)``, built under
    ``no_random_init()`` unless ``noinit`` is False (default: ``ALICE_TTS_NOINIT``).

    Lossless: ``from_pretrained`` loads with ``assign=True`` and raises on any missing or unexpected key, so every
    parameter comes from the checkpoint; the non-persistent buffers are computed in ``__init__`` as before.

    Not thread-safe with other torch work: while the base is built (~4 s), ``torch.Tensor.normal_`` / ``uniform_``
    and ``torch.nn.init.*`` random initialisers are identity no-ops for the whole process (``no_random_init``)."""
    from fish_speech.models.text2semantic.llama import BaseTransformer  # type: ignore

    skip = noinit_enabled() if noinit is None else bool(noinit)
    t0 = time.perf_counter()
    if skip:
        with no_random_init():
            model = BaseTransformer.from_pretrained(str(base), load_weights=True, max_length=max_length)
    else:
        model = BaseTransformer.from_pretrained(str(base), load_weights=True, max_length=max_length)
    log.info("Fish S2-Pro base built and loaded in %.1fs (random init skipped: %s)", time.perf_counter() - t0, skip)
    return model


@torch.inference_mode()
def _load_codec_model_noinit(codec_checkpoint_path: str | Path, device: torch.device | str,
                             precision: torch.dtype) -> tuple[nn.Module, list[str]]:
    """``fish_speech...inference.load_codec_model`` with the codec instantiated under ``no_random_init()``.

    Returns ``(codec, missing_keys)``; with missing keys the codec is returned unmoved and must not be used (some
    of its parameters were never initialised)."""
    from fish_speech.models.text2semantic import inference as fs_inference  # type: ignore
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config_path = Path(fs_inference.__file__).parent.parent.parent / "configs" / "modded_dac_vq.yaml"
    cfg = OmegaConf.load(str(config_path))
    with no_random_init():
        codec = instantiate(cfg)

    state_dict = torch.load(codec_checkpoint_path, map_location="cpu")
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if any("generator" in k for k in state_dict):
        state_dict = {
            k.replace("generator.", ""): v
            for k, v in state_dict.items()
            if "generator." in k
        }
    err = codec.load_state_dict(state_dict, strict=False)
    if err.missing_keys:
        return codec, list(err.missing_keys)
    codec.eval()
    codec.to(device=device, dtype=precision)
    return codec, []


def load_codec(codec_checkpoint_path: str | Path, device: torch.device | str,
               precision: torch.dtype = torch.bfloat16, *, noinit: bool = False) -> nn.Module:
    """The DAC codec as ``load_codec_model`` builds it. ``noinit`` (opt-in, ``--codec-noinit``) skips the random
    init of the instantiate, but only keeps that codec when the checkpoint load reported no missing keys;
    otherwise it is rebuilt the default way (WARNING)."""
    from fish_speech.models.text2semantic.inference import load_codec_model  # type: ignore

    if not noinit:
        return load_codec_model(codec_checkpoint_path, device, precision)
    t0 = time.perf_counter()
    codec, missing = _load_codec_model_noinit(codec_checkpoint_path, device, precision)
    if missing:
        log.warning("codec no-init: %d key(s) missing from %s (e.g. %s); rebuilding the codec with the default "
                    "random init", len(missing), codec_checkpoint_path, missing[:3])
        del codec
        gc.collect()
        return load_codec_model(codec_checkpoint_path, device, precision)
    log.info("codec built and loaded in %.1fs (random init skipped)", time.perf_counter() - t0)
    return codec


def fuse_lora_pair(a1: torch.Tensor, b1: torch.Tensor, s1: float,
                   a2: torch.Tensor | None = None, b2: torch.Tensor | None = None,
                   s2: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fold exact scalar multipliers into B and optionally fuse two parallel FP32 low-rank branches into one."""
    a1f = a1.detach().float().contiguous()
    b1f = (b1.detach().float() * float(s1)).contiguous()
    if a2 is None or b2 is None:
        return a1f, b1f, 1.0
    a2f = a2.detach().float().contiguous()
    b2f = (b2.detach().float() * float(s2)).contiguous()
    return torch.cat((a1f, a2f), dim=0).contiguous(), torch.cat((b1f, b2f), dim=1).contiguous(), 1.0


class SwitchableLoraLinear(nn.Module):
    """Linear layer with one or more optional FP32 low-rank bypasses toggled by a shared ``mode_ref`` list.

    Supports both single-branch construction ``SwitchableLoraLinear(base, lora_a, lora_b, scale, mode_ref)``
    (legacy ``"ja"`` / ``"base"``) and multi-branch construction
    ``SwitchableLoraLinear(base, branches={"ja": (a, b, s), "zh": ..., "en": ...}, mode_ref=mode_ref)``.

    When the active mode is present in ``branches``, computes ``base(x) + (lora_b @ (lora_a @ x.float())) * scale``.
    Otherwise (e.g. ``"base"``), executes only ``base(x)`` with zero bypass overhead.
    """

    def __init__(self, base: nn.Linear, lora_a: torch.Tensor | None = None, lora_b: torch.Tensor | None = None,
                 scale: float = 1.0, mode_ref: list[str] | None = None, *,
                 branches: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
                 default_branch: str = "ja"):
        super().__init__()
        self.base = base.requires_grad_(False)
        dev = base.weight.device
        if branches is None:
            if lora_a is None or lora_b is None:
                raise ValueError("SwitchableLoraLinear requires either (lora_a, lora_b) or branches")
            branches = {default_branch: (lora_a, lora_b, float(scale))}
        if not branches:
            raise ValueError("SwitchableLoraLinear requires at least one LoRA branch")
        self._default_branch = default_branch if default_branch in branches else next(iter(branches))
        self._lora_a = nn.ParameterDict()
        self._lora_b = nn.ParameterDict()
        self._scales: dict[str, float] = {}
        for name, (a, b, sc) in branches.items():
            self._lora_a[name] = nn.Parameter(a.to(device=dev, dtype=torch.float32).contiguous(), requires_grad=False)
            self._lora_b[name] = nn.Parameter(b.to(device=dev, dtype=torch.float32).contiguous(), requires_grad=False)
            self._scales[name] = float(sc)
        self._mode_ref = mode_ref

    def _active_branch_name(self) -> str:
        return self._mode_ref[0] if self._mode_ref is not None else self._default_branch

    def branch_for(self, mode: str | None = None) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        key = self._default_branch if mode is None else mode
        if key not in self._scales:
            return None
        return self._lora_a[key], self._lora_b[key], self._scales[key]

    @property
    def lora_a(self) -> torch.Tensor:
        cur = self._active_branch_name()
        key = cur if cur in self._scales else self._default_branch
        return self._lora_a[key]

    @property
    def lora_b(self) -> torch.Tensor:
        cur = self._active_branch_name()
        key = cur if cur in self._scales else self._default_branch
        return self._lora_b[key]

    @property
    def scale(self) -> float:
        cur = self._active_branch_name()
        key = cur if cur in self._scales else self._default_branch
        return self._scales[key]

    @property
    def bypass_active(self) -> bool:
        return self._active_branch_name() in self._scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        br = self.branch_for(self._active_branch_name())
        if br is None:
            return y
        a, b, sc = br
        d = F.linear(F.linear(x.float(), a), b)
        if sc != 1.0:
            d = d * sc
        return y + d.to(y.dtype)


def _is_lora_param_name(name: str) -> bool:
    parts = name.split(".")
    return any(p in ("lora_a", "lora_b", "_lora_a", "_lora_b") for p in parts)


def _cast_module_inplace(mod: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    """Move ``mod`` to ``device`` and cast non-LoRA floating parameters and buffers to ``dtype``."""
    mod.to(device=device)
    for name, p in mod.named_parameters():
        if not _is_lora_param_name(name) and p.is_floating_point():
            p.data = p.data.to(device=device, dtype=dtype)
    for sub in mod.modules():
        for name, buf in list(sub._buffers.items()):
            if buf is not None:
                if buf.is_floating_point():
                    sub._buffers[name] = buf.to(device=device, dtype=dtype)
                else:
                    sub._buffers[name] = buf.to(device=device)


@torch.no_grad()
def _merge_lora_on_cpu(model: nn.Module, state: dict[str, torch.Tensor], rank: int, alpha: float,
                       *, prefix_filter: str | None = None) -> int:
    """Merge ``lora.safetensors`` in FP32 on CPU into matching Linear weights (keeping target dtype intact)."""
    modules = dict(model.named_modules())
    scale = float(alpha) / float(rank)
    merged = 0
    for name, a in state.items():
        if not name.endswith(".lora_a"):
            continue
        key = name.removesuffix(".lora_a")
        if prefix_filter is not None and not key.startswith(prefix_filter):
            continue
        b = state[key + ".lora_b"]
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"{key}: LoRA rank mismatch ({tuple(a.shape)}, {tuple(b.shape)}, expected {rank})")
        w = modules[key].weight
        delta = (b.float() @ a.float()) * scale
        if w.shape != delta.shape:
            raise ValueError(f"{key}: LoRA shape {tuple(delta.shape)} != weight {tuple(w.shape)}")
        w.data = (w.data.float() + delta).to(w.dtype)
        merged += 1
    if merged == 0:
        raise ValueError(f"no LoRA weights matched prefix_filter={prefix_filter!r}")
    return merged


@torch.no_grad()
def _merge_lora_into_fast_pack(fast_pack: dict[str, nn.Module], state: dict[str, torch.Tensor],
                               rank: int, alpha: float) -> int:
    """Merge ``fast_layers.*`` LoRA weights into a standalone ``fast_pack`` dict on CPU."""
    modules = {f"fast_layers.{k}": m for k, m in fast_pack["fast_layers"].named_modules() if k}
    scale = float(alpha) / float(rank)
    merged = 0
    for name, a in state.items():
        if not name.endswith(".lora_a"):
            continue
        key = name.removesuffix(".lora_a")
        if not key.startswith("fast_layers."):
            continue
        b = state[key + ".lora_b"]
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"{key}: LoRA rank mismatch ({tuple(a.shape)}, {tuple(b.shape)}, expected {rank})")
        w = modules[key].weight
        delta = (b.float() @ a.float()) * scale
        if w.shape != delta.shape:
            raise ValueError(f"{key}: LoRA shape {tuple(delta.shape)} != weight {tuple(w.shape)}")
        w.data = (w.data.float() + delta).to(w.dtype)
        merged += 1
    if merged == 0:
        raise ValueError("no LoRA weights matched prefix_filter='fast_layers.'")
    return merged


def _install_switchable_lora_multi(
    model: nn.Module,
    mode_specs: dict[str, tuple[dict[str, torch.Tensor], int, float, dict[str, torch.Tensor] | None, int, float]],
    mode_ref: list[str] | None,
    *,
    include_fast: bool = True,
) -> int:
    """Wrap attention + MLP projections with multi-branch FP32 ``SwitchableLoraLinear`` (fusing slow MLP lora+adapter)."""
    if not mode_specs:
        raise ValueError("mode_specs must not be empty")
    default_branch = "ja" if "ja" in mode_specs else next(iter(mode_specs))
    wrapped = 0
    used_lora: dict[str, set[str]] = {m: set() for m in mode_specs}
    used_adapter: dict[str, set[str]] = {m: set() for m in mode_specs}
    scales: dict[str, tuple[float, float]] = {
        m: (
            float(la) / float(lr),
            (float(aa) / math.sqrt(float(ar)) if a_st is not None else 1.0),
)
        for m, (_, lr, la, a_st, ar, aa) in mode_specs.items()
    }

    def _wrap_stream(stream_name: str, with_adapter: bool) -> None:
        nonlocal wrapped
        layers = getattr(model, stream_name)
        for i, layer in enumerate(layers):
            for parent, keys, allow_rs in (
                (layer.attention, ("wqkv", "wo"), False),
                (layer.feed_forward, ("w1", "w2", "w3"), with_adapter),
):
                sub_name = "attention" if parent is layer.attention else "feed_forward"
                for key in keys:
                    full = f"{stream_name}.{i}.{sub_name}.{key}"
                    branches: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
                    for m, (l_st, l_rank, _, a_st, _, _) in mode_specs.items():
                        lora_scale, rs_scale = scales[m]
                        la = l_st.get(full + ".lora_a")
                        lb = l_st.get(full + ".lora_b")
                        ra = a_st.get(full + ".lora_a") if (allow_rs and a_st is not None) else None
                        rb = a_st.get(full + ".lora_b") if (allow_rs and a_st is not None) else None
                        if la is None and ra is None:
                            continue
                        if la is not None:
                            if la.shape[0] != l_rank or lb.shape[1] != l_rank:
                                raise ValueError(f"{m}:{full}: lora rank mismatch")
                            used_lora[m].add(full + ".lora_a")
                            branches[m] = fuse_lora_pair(la, lb, lora_scale, ra, rb, rs_scale)
                        else:
                            branches[m] = fuse_lora_pair(ra, rb, rs_scale)
                        if ra is not None:
                            used_adapter[m].add(full + ".lora_a")
                    if not branches:
                        continue
                    base_lin = getattr(parent, key)
                    assert isinstance(base_lin, nn.Linear), f"expected nn.Linear at {full}, got {type(base_lin)}"
                    setattr(
                        parent,
                        key,
                        SwitchableLoraLinear(base_lin, branches=branches, mode_ref=mode_ref,
                                             default_branch=default_branch),
)
                    wrapped += 1

    _wrap_stream("layers", with_adapter=True)
    if include_fast:
        _wrap_stream("fast_layers", with_adapter=False)
    allowed_prefixes = ("layers.", "fast_layers.") if include_fast else ("layers.",)
    for m, (l_st, _, _, a_st, _, _) in mode_specs.items():
        expected_lora = {k for k in l_st if k.endswith(".lora_a") and k.startswith(allowed_prefixes)}
        if expected_lora - used_lora[m]:
            raise ValueError(f"{m}: unconsumed lora_state keys: {sorted(expected_lora - used_lora[m])[:5]}")
        if a_st is not None:
            expected_rs = {k for k in a_st if k.endswith(".lora_a")}
            if expected_rs - used_adapter[m]:
                raise ValueError(f"{m}: unconsumed adapter_state keys: {sorted(expected_rs - used_adapter[m])[:5]}")
    if wrapped == 0:
        raise ValueError("no SwitchableLoraLinear modules were wrapped")
    return wrapped


def _install_switchable_lora(model: nn.Module, lora_state: dict[str, torch.Tensor], lora_rank: int, lora_alpha: float,
                             adapter_state: dict[str, torch.Tensor] | None, adapter_rank: int, adapter_alpha: float,
                             mode_ref: list[str] | None, *, include_fast: bool = True) -> int:
    """Wrap attention + MLP projections with single-branch FP32 ``SwitchableLoraLinear`` (fusing slow MLP lora+adapter -> r48)."""
    return _install_switchable_lora_multi(
        model,
        {"ja": (lora_state, lora_rank, lora_alpha, adapter_state, adapter_rank, adapter_alpha)},
        mode_ref,
        include_fast=include_fast,
)


def _codec_encoder_modules(codec: nn.Module) -> tuple[nn.Module, ...]:
    """Submodules used strictly for reference-audio encoding (never by decoding / ``StreamCodec``)."""
    mods: list[nn.Module] = []
    if hasattr(codec, "encoder") and codec.encoder is not None:
        mods.append(codec.encoder)
    q = getattr(codec, "quantizer", None)
    if q is not None:
        for attr in ("downsample", "pre_module"):
            sub = getattr(q, attr, None)
            if sub is not None and not isinstance(sub, nn.Identity):
                mods.append(sub)
    return tuple(mods)


def load_fast_emotion_tts(
    model_dir: str | Path | None,
    base_model: str | Path,
    device: str = "cuda:0",
    *,
    slow_dtype: str = "fp32",
    fast_dtype: str | None = None,
    base_only: bool = False,
    unified: bool = False,
    unified_fast_ja_dtype: str | None = None,
    unmerged_slow_lora: bool | None = None,
    max_seq_len: int | None = None,
    codec_noinit: bool = False,
    extra_model_dirs: dict[str, str | Path] | None = None,
) -> Any:
    """Build an ``EmotionTTS``-compatible engine using direct target-dtype loading without touching ``third_party/``.

    ``extra_model_dirs``: optional mapping of additional language mode names (e.g. ``{"zh": ..., "en": ...}``) to
    Alice-TTS LoRA release directories sharing the same Fish S2-Pro base model. When non-empty (and
    ``base_only`` is False), loads all language LoRAs + rsLoRA adapters + Layer 22/20 intensity steering vectors on
    one shared base model (enabling unified multi-LoRA switching across ``(*lora_modes, "base")``).

    ``codec_noinit``: build the DAC codec with its random init skipped (``load_codec``; opt-in).

    Must not run concurrently with other torch work in the same process: the base model (and, with
    ``codec_noinit``, the codec) is built under ``no_random_init``, which turns the random initialisers into
    process-wide identity no-ops for the duration of that build."""
    from emotts.engine import CONTROL_TAGS, EMOTION_TAGS, EmotionTTS, rewrite_ruby  # type: ignore
    from emotts.lora import install_adapter, load_adapter  # type: ignore
    from emotts.steer import Steering, load_vectors, validate_levels  # type: ignore
    from fish_speech.models.text2semantic.inference import encode_audio  # type: ignore
    from fish_speech.models.text2semantic.llama import DualARTransformer  # type: ignore
    from safetensors.torch import load_file

    def _parse_release_dir(dir_path: Path, mode_name: str) -> dict[str, Any]:
        cfg = json.loads((dir_path / "config.json").read_text(encoding="utf-8"))
        tags = tuple(cfg["tags"])
        guidance = {str(t): float(w) for t, w in (cfg.get("guidance") or {}).items()}
        bad = [t for t, w in guidance.items() if t not in CONTROL_TAGS or not w >= 0]
        if bad:
            raise ValueError(f"{mode_name} config.json guidance: {bad} are not control tags {list(CONTROL_TAGS)} with a weight >= 0")
        ruby = cfg.get("ruby")
        rewrite_ruby("", ruby)
        intensity = cfg.get("intensity")
        validate_levels(intensity, EMOTION_TAGS)
        return {"dir": dir_path, "cfg": cfg, "tags": tags, "guidance": guidance, "ruby": ruby, "intensity": intensity}

    class FastEmotionTTS(EmotionTTS):
        def __init__(self) -> None:
            self.device = torch.device(device)
            base = Path(base_model)
            if not (base / "config.json").exists():
                raise FileNotFoundError(f"Fish S2-Pro base model not found at {base}")
            if base_only and not unified and not extra_model_dirs and model_dir is None:
                primary_meta = {
                    "dir": base,
                    "cfg": {
                        "base_model": "fishaudio/s2-pro",
                        "model_context": 4096,
                        "residual_codebook_size": 1024,
                        "max_frames": 400,
                        "tags": [],
                        "guidance": {},
                    },
                    "tags": (),
                    "guidance": {},
                    "ruby": None,
                    "intensity": None,
                }
            else:
                if model_dir is None:
                    raise ValueError("model_dir is required unless base_only=True")
                primary_meta = _parse_release_dir(Path(model_dir), "ja")
            self._meta_by_mode: dict[str, dict[str, Any]] = {"ja": primary_meta}
            clean_extra: dict[str, Path] = {}
            if not base_only and extra_model_dirs:
                for raw_lang, raw_dir in extra_model_dirs.items():
                    lang = str(raw_lang).strip().lower()
                    if not lang or lang in ("base", "default"):
                        raise ValueError(f"invalid extra TTS LoRA mode name: {raw_lang!r}")
                    if lang == "ja":
                        continue
                    mdir = Path(raw_dir)
                    meta = _parse_release_dir(mdir, lang)
                    if meta["cfg"].get("residual_codebook_size") != primary_meta["cfg"].get("residual_codebook_size"):
                        raise ValueError(
                            f"extra TTS LoRA {lang!r} residual_codebook_size mismatch: "
                            f"{meta['cfg'].get('residual_codebook_size')} != {primary_meta['cfg'].get('residual_codebook_size')}"
)
                    if meta["cfg"].get("base_model") != primary_meta["cfg"].get("base_model"):
                        raise ValueError(
                            f"extra TTS LoRA {lang!r} base_model mismatch: "
                            f"{meta['cfg'].get('base_model')} != {primary_meta['cfg'].get('base_model')}"
)
                    self._meta_by_mode[lang] = meta
                    clean_extra[lang] = mdir

            self.dir = primary_meta["dir"]
            self.cfg = primary_meta["cfg"]
            self.tags = primary_meta["tags"]
            self.guidance = primary_meta["guidance"]
            self.ruby = primary_meta["ruby"]
            self.intensity = primary_meta["intensity"]

            self.unified = bool(unified or clean_extra)
            self.base_only = bool(base_only and not self.unified)
            self.lora_modes: tuple[str, ...] = () if self.base_only else tuple(self._meta_by_mode.keys())
            self.available_modes: tuple[str, ...] = (
                (*self.lora_modes, "base") if self.unified else (("base",) if self.base_only else ("default",))
)
            ds = DTYPES[slow_dtype]
            df_base = DTYPES[fast_dtype or slow_dtype]
            df_ja = DTYPES[unified_fast_ja_dtype or fast_dtype or slow_dtype] if self.unified else df_base
            self.slow_dtype = ds
            self.fast_dtype_by_mode: dict[str, torch.dtype] = (
                {**{m: df_ja for m in self.lora_modes}, "base": df_base} if self.unified else {"default": df_base}
)
            self._mode_ref = ["base" if self.base_only else "ja"]
            self.active_mode = self._mode_ref[0] if self.unified else "default"
            self._fast_packs: dict[str, dict[str, Any]] | None = None
            self._codec_encoder_offloaded = False

            eff_max_len = int(max_seq_len) if max_seq_len is not None else int(self.cfg["model_context"])
            if eff_max_len < 256:
                raise ValueError(f"max_seq_len must be >= 256, got {eff_max_len}")

            # Load base weights on CPU (BF16 in Fish S2-Pro checkpoint) — never materialize a 17 GiB FP32 GPU copy
            # when targeting BF16. Built without the random init that the checkpoint load overwrites anyway.
            self.model = load_base_transformer(base, eff_max_len)
            self.model.residual_codebook_size = self.cfg["residual_codebook_size"]
            self.model.eval().requires_grad_(False)

            use_unmerged = (
                True if self.unified
                else (False if self.base_only else (
                    bool(unmerged_slow_lora) if unmerged_slow_lora is not None else (slow_dtype == "bf16")
))
)
            self.unmerged_slow_lora = use_unmerged

            fast_names = ("fast_embeddings", "fast_layers", "fast_norm", "fast_output")

            if self.base_only:
                for name, mod in self.model.named_children():
                    _cast_module_inplace(mod, self.device, df_base if name in fast_names else ds)
            elif not use_unmerged:
                # Standalone FP32 (lossless bit-exact) or standalone BF16-merged ablation.
                lora = self.cfg["lora"]
                lora_state = load_file(str(self.dir / lora["file"]))
                # Cast on CPU to target dtype first (for FP32) or merge in FP32 on CPU then cast to BF16.
                for name, mod in self.model.named_children():
                    target = df_base if name in fast_names else ds
                    if target == torch.float32:
                        mod.float()
                _merge_lora_on_cpu(self.model, lora_state, lora["rank"], lora["alpha"])
                del lora_state
                for name, mod in self.model.named_children():
                    _cast_module_inplace(mod, self.device, df_base if name in fast_names else ds)
                adapter = self.cfg["adapter"]
                install_adapter(self.model, adapter["rank"], adapter["alpha"], tuple(adapter["streams"]))
                load_adapter(self.model, load_file(str(self.dir / adapter["file"])))
            else:
                # Unmerged FP32 LoRA + rsLoRA bypass on slow weights (standalone BF16 or unified multi-LoRA trilingual).
                loaded_states: dict[str, tuple[dict[str, torch.Tensor], int, float, dict[str, torch.Tensor], int, float]] = {}
                for m, meta in self._meta_by_mode.items():
                    mcfg = meta["cfg"]
                    mdir = meta["dir"]
                    lora = mcfg["lora"]
                    adapter = mcfg["adapter"]
                    loaded_states[m] = (
                        load_file(str(mdir / lora["file"])),
                        int(lora["rank"]),
                        float(lora["alpha"]),
                        load_file(str(mdir / adapter["file"])),
                        int(adapter["rank"]),
                        float(adapter["alpha"]),
)

                # Move slow children straight to GPU in target slow dtype (no FP32 GPU spike!).
                for name, mod in self.model.named_children():
                    if name not in fast_names:
                        _cast_module_inplace(mod, self.device, ds)

                need_dual_fast_packs = self.unified and (df_ja != df_base or df_ja == torch.float32)
                if need_dual_fast_packs:
                    # Keep clean base fast stream and per-mode lossless-merged fast streams (FP32 / mixed precision).
                    base_pack = {
                        n: copy.deepcopy(getattr(self.model, n)) for n in fast_names
                    }
                    fast_packs: dict[str, dict[str, Any]] = {}
                    for idx_m, m in enumerate(self.lora_modes):
                        l_state, l_rank, l_alpha, _, _, _ = loaded_states[m]
                        m_pack = (
                            {n: getattr(self.model, n) for n in fast_names}
                            if idx_m == 0
                            else {n: copy.deepcopy(base_pack[n]) for n in fast_names}
)
                        for n in fast_names:
                            if df_ja == torch.float32:
                                m_pack[n].float()
                        _merge_lora_into_fast_pack(m_pack, l_state, l_rank, l_alpha)
                        for n in fast_names:
                            _cast_module_inplace(m_pack[n], self.device, df_ja)
                        fast_packs[m] = m_pack
                    for n in fast_names:
                        _cast_module_inplace(base_pack[n], self.device, df_base)
                    fast_packs["base"] = base_pack
                    self._fast_packs = fast_packs
                    _install_switchable_lora_multi(
                        self.model,
                        loaded_states,
                        mode_ref=self._mode_ref if self.unified else None,
                        include_fast=False,
)
                elif not self.unified and df_ja == torch.float32:
                    # Standalone Slow-BF16 + Fast-FP32: merge fast LoRA losslessly in FP32.
                    l_state, l_rank, l_alpha, a_state, a_rank, a_alpha = loaded_states["ja"]
                    for n in fast_names:
                        getattr(self.model, n).float()
                    _merge_lora_on_cpu(self.model, l_state, l_rank, l_alpha, prefix_filter="fast_layers.")
                    for n in fast_names:
                        _cast_module_inplace(getattr(self.model, n), self.device, torch.float32)
                    _install_switchable_lora(
                        self.model, l_state, l_rank, l_alpha,
                        a_state, a_rank, a_alpha,
                        mode_ref=None, include_fast=False,
)
                else:
                    # Shared BF16 fast stream with FP32 multi-branch switchable LoRA bypass (~30 MB/lang; zero BF16 LoRA loss).
                    for n in fast_names:
                        _cast_module_inplace(getattr(self.model, n), self.device, df_base)
                    _install_switchable_lora_multi(
                        self.model,
                        loaded_states,
                        mode_ref=self._mode_ref if self.unified else None,
                        include_fast=True,
)
                del loaded_states

            # Move any remaining top-level buffers (freqs_cis, fast_freqs_cis, causal_mask) to device.
            for bname, buf in list(self.model._buffers.items()):
                if buf is not None:
                    self.model._buffers[bname] = buf.to(device=self.device)

            with torch.device(self.device):
                self.model.setup_caches(1, self.model.config.max_seq_len, dtype=ds)
            # Ensure fast-layer KV caches match their own fast dtype (and exist for every pack when multi-pack).
            if self._fast_packs is not None:
                from fish_speech.models.text2semantic.llama import KVCache  # type: ignore

                cfg = self.model.config
                for mkey, pack in self._fast_packs.items():
                    fdt = self.fast_dtype_by_mode[mkey]
                    for fl in pack["fast_layers"]:
                        fl.attention.kv_cache = KVCache(
                            1, cfg.num_codebooks, cfg.fast_n_local_heads, cfg.fast_head_dim, dtype=fdt,
).to(self.device)
            else:
                for fl in self.model.fast_layers:
                    if hasattr(fl.attention, "kv_cache") and fl.attention.kv_cache is not None:
                        fl.attention.kv_cache.k_cache = fl.attention.kv_cache.k_cache.to(df_base)
                        fl.attention.kv_cache.v_cache = fl.attention.kv_cache.v_cache.to(df_base)

            self._install_fast_generate_hook()
            self.model._cache_setup_done = True

            self.codec = load_codec(base / "codec.pth", self.device, torch.bfloat16,
                                    noinit=codec_noinit).requires_grad_(False)
            self.sample_rate = self.codec.sample_rate
            self._reference_cache: dict[str, torch.Tensor] = {}
            self._reference_cache_sig: dict[str, tuple[int, int]] = {}
            self._pinned_reference_keys: set[str] = set()
            self._reference_cache_max = 32
            self._uncond_caches = None
            self._steers_by_mode: dict[str, Any] = {}
            if not self.base_only:
                for m, meta in self._meta_by_mode.items():
                    inten = meta["intensity"]
                    if inten is not None:
                        vectors = load_vectors(
                            meta["dir"] / inten["file"],
                            inten["layers"],
                            inten["act_norm"],
                            list(inten["levels"]),
)
                        self._steers_by_mode[m] = Steering(self.model, vectors, inten["layers"])
            self._steer = self._steers_by_mode.get(self._mode_ref[0])

            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        def _install_fast_generate_hook(self) -> None:
            engine_self = self

            def fast_generate(model, x, input_pos=None):
                fdt = engine_self.active_fast_dtype()
                return DualARTransformer.forward_generate_fast(model, x.to(fdt), input_pos)

            self.model.forward_generate_fast = types.MethodType(fast_generate, self.model)

        def active_fast_dtype(self) -> torch.dtype:
            if self.unified:
                return self.fast_dtype_by_mode[self._mode_ref[0]]
            return self.fast_dtype_by_mode["default"]

        def set_mode(self, mode: str) -> None:
            """Switch active mode (e.g. ``"ja"`` | ``"zh"`` | ``"en"`` | ``"base"``) for unified serving."""
            if not self.unified:
                return
            if mode not in self.available_modes:
                raise ValueError(f"unified TTS mode must be one of {self.available_modes}, got {mode!r}")
            if self._mode_ref[0] == mode:
                return
            self._mode_ref[0] = mode
            self.active_mode = mode
            if self._fast_packs is not None:
                pack = self._fast_packs[mode]
                for attr, mod in pack.items():
                    setattr(self.model, attr, mod)
            if mode in self._meta_by_mode:
                meta = self._meta_by_mode[mode]
                self.dir = meta["dir"]
                self.cfg = meta["cfg"]
                self.tags = meta["tags"]
                self.guidance = meta["guidance"]
                self.ruby = meta["ruby"]
                self.intensity = meta["intensity"]
                self._steer = self._steers_by_mode.get(mode)
            else:
                primary = self._meta_by_mode["ja"]
                self.dir = primary["dir"]
                self.cfg = primary["cfg"]
                self.tags = primary["tags"]
                self.guidance = {}
                self.ruby = None
                self.intensity = None
                self._steer = None
            self._uncond_caches = None

        def offload_codec_encoder(self) -> int:
            """Move encoder-only codec submodules to CPU after warmup (returns bytes moved)."""
            if self._codec_encoder_offloaded:
                return 0
            moved = 0
            # load_codec_model() is decorated with @torch.inference_mode(), so codec weights are born as
            # inference tensors. Moving them via .to() MUST happen inside torch.inference_mode(True) so
            # Module._apply updates inference tensors cleanly without breaking version-counter tracking.
            with torch.inference_mode():
                for mod in _codec_encoder_modules(self.codec):
                    for p in mod.parameters():
                        moved += p.numel() * p.element_size()
                    for b in mod.buffers():
                        moved += b.numel() * b.element_size()
                    mod.to("cpu")
            self._codec_encoder_offloaded = True
            pinned = getattr(self, "_pinned_reference_keys", None)
            if pinned is not None:
                pinned.update(self._reference_cache.keys())
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            log.info("codec encoder offloaded to CPU (%.1f MiB freed)", moved / (1024 * 1024))
            return moved

        def reference_codes(self, audio_path):
            resolved_path = Path(audio_path).resolve()
            key = str(resolved_path)
            try:
                st = resolved_path.stat()
                sig: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = None
            sigs = getattr(self, "_reference_cache_sig", None)
            if sigs is None:
                sigs = {}
                self._reference_cache_sig = sigs
            if key in self._reference_cache and (sig is None or sigs.get(key) == sig):
                # True LRU: refresh recency on cache hit.
                codes = self._reference_cache.pop(key)
                self._reference_cache[key] = codes
                return codes
            reloaded = False
            cached = False
            enc_mods = _codec_encoder_modules(self.codec) if self._codec_encoder_offloaded else ()
            t0 = time.perf_counter()
            with torch.inference_mode():
                if enc_mods:
                    for mod in enc_mods:
                        mod.to(self.device)
                    reloaded = True
                try:
                    codes = encode_audio(key, self.codec, self.device).detach().cpu()
                    if codes.ndim != 2 or codes.shape[0] != self.model.config.num_codebooks:
                        raise ValueError(f"Unexpected codec output for {audio_path}: {tuple(codes.shape)}")
                    self._reference_cache.pop(key, None)
                    self._reference_cache[key] = codes
                    if sig is not None:
                        sigs[key] = sig
                    else:
                        sigs.pop(key, None)
                    pinned = getattr(self, "_pinned_reference_keys", set())
                    max_entries = int(getattr(self, "_reference_cache_max", 32) or 32)
                    # Evict only non-pinned (dynamically uploaded) entries so pre-warmed refs never cause encoder stalls.
                    unpinned_count = sum(1 for k in self._reference_cache if k not in pinned)
                    if unpinned_count > max_entries:
                        for k in list(self._reference_cache.keys()):
                            if k in pinned or k == key:
                                continue
                            self._reference_cache.pop(k, None)
                            sigs.pop(k, None)
                            unpinned_count -= 1
                            if unpinned_count <= max_entries:
                                break
                    cached = True
                    return codes
                finally:
                    if reloaded:
                        for mod in enc_mods:
                            mod.to("cpu")
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        # Every reload stalled this request (and every request queued behind it). A cached path
                        # never misses again, so a success is logged once per path; a failed encode is not cached
                        # and each retry's reload is logged as its own stall.
                        stall_ms = (time.perf_counter() - t0) * 1000
                        if cached:
                            log.warning("codec encoder reloaded from CPU for an uncached reference %s (%.0f ms "
                                        "stall); pre-encode it with --warm-extra-ref / --warm-refs-from-config",
                                        key, stall_ms)
                        else:
                            log.warning("codec encoder reloaded from CPU for an uncached reference %s (%.0f ms "
                                        "stall) and the encode failed; it is reloaded again on the next try",
                                        key, stall_ms)

    return FastEmotionTTS()
