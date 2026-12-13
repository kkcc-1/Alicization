"""Our own frame loop for the Alice-TTS model (Fish S2-Pro dual-AR + LoRA + rsLoRA adapter).

The released code (``emotts.sampling.generate_frames`` on ``DualARTransformer.forward_generate*``) is
the reference; this module re-implements the *same arithmetic* from the model's weights with the
structure changed so that one codec frame costs two CUDA-graph replays:

* **KV window.** The reference attends over the whole static KV cache (``max_seq_len`` = 4096
  positions, expanded 8 -> 32 heads with ``repeat_interleave``) and masks what is not there yet; the
  ``attention @ V`` product is then a 4096-term serial sum per output element and ~75 % of the slow step
  on a B300. Here attention reads a ``[:K]`` slice (K = the next multiple of 256 above the current
  position; masked positions contribute exact zeros, so the result does not change) and keeps the
  grouped-query structure (8 KV heads, 4 query heads each as rows of the query matrix) instead of
  expanding the cache.
* **Semantic logits only.** The sampler only looks at the 4096 semantic tokens + EOS, so the output
  head is that 4097 x 2560 slice of the tied embedding instead of all 155,776 rows.
* **Fused frame.** ``g_fast`` = sample the semantic token + the 10 residual-codebook steps;
  ``g_slow`` = embed the new frame + one slow-transformer step. Both are plain ``torch.cuda.CUDAGraph``
  captures of eager ops (no torch.compile: a capture takes ~0.1 s, nothing recompiles when the request
  changes, and emotion-intensity steering is just another captured variant).
* **Prompt prefix reuse.** Every clause of a reply has the same system prompt (reference transcript +
  reference codes); only the user line differs. The KV entries of the common prefix are still in the
  cache from the previous request, so the prefill only runs the last 16 / 32 / 64 / 128 prompt tokens
  (also as a captured graph). The cache holds one prompt; with ``prefix_slots`` > 0 the K/V of the last few
  *different* prompt prefixes (one per reference voice, e.g. the per-emotion references of the multilingual voice)
  are also kept as copies and copied back when a request switches to one of them (``PrefixSlots``).

Sampling is the reference's ``sampling_distribution`` / exponential-race draw with the same RNG
consumption (one ``exponential_`` of 4097 per frame). In float32 every operation that feeds the
sampler is either the reference's own or an exact rewrite, and the generated codes are bit-identical
to the reference loop (checked on the benchmark clauses, see ``TTS benchmark scripts``).

Classifier-free guidance ([whisper]) is not implemented here: the worker falls back to the reference
loop for those requests.
"""

from __future__ import annotations

import gc
import logging
import math
import time
import types
from typing import NamedTuple

import torch
import torch.nn.functional as F

log = logging.getLogger("alicization_tts_fast_ar")

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
WINDOW_STEP = 256
PREFILL_BUCKETS = (16, 32, 64, 128)


def set_precision(engine, slow: str = "fp32", fast: str = "fp32") -> None:
    """Switch the slow / fast transformer precision of an ``EmotionTTS`` engine in place.

    The engine loads everything in float32 and pins the fast stream to float32 with a hook
    (``_float32_fast_stream``); here both the weights and that hook follow the requested dtypes, so the
    reference loop (used for guidance fallbacks) keeps working in the new precision as well. The
    rsLoRA adapter branch stays float32 (it always computes on ``x.float()``).
    """
    from fish_speech.models.text2semantic.llama import DualARTransformer  # type: ignore

    m = engine.model
    ds, df = DTYPES[slow], DTYPES[fast]

    def cast(mod, dtype):
        for name, p in mod.named_parameters():
            parts = name.split(".")
            if not any(part in ("lora_a", "lora_b", "_lora_a", "_lora_b") for part in parts):
                p.data = p.data.to(dtype)
        for sub in mod.modules():
            for name, buf in list(sub._buffers.items()):
                if buf is not None and buf.is_floating_point():
                    sub._buffers[name] = buf.to(dtype)        # KV caches

    for name, mod in m.named_children():
        cast(mod, df if name.startswith("fast") else ds)

    def fast_generate(model, x, input_pos=None):
        return DualARTransformer.forward_generate_fast(model, x.to(df), input_pos)

    m.forward_generate_fast = types.MethodType(fast_generate, m)
    engine._uncond_caches = None


def window_for(n_positions: int, max_len: int, step: int = WINDOW_STEP) -> int:
    """Smallest attention window (a multiple of ``step``, capped at ``max_len``) holding positions [0, n)."""
    if n_positions > max_len:
        raise ValueError("prompt + max_frames exceeds the model context")
    return min(max_len, step * max(1, -(-n_positions // step)))


def common_prefix(a: torch.Tensor, b: torch.Tensor, limit: int) -> int:
    """Number of leading columns (at most ``limit``) in which two (rows, L) token matrices agree."""
    n = max(0, min(limit, a.shape[-1], b.shape[-1]))
    if n == 0:
        return 0
    return int((a[:, :n] == b[:, :n]).all(dim=0).long().cumprod(0).sum())


class _Slot(NamedTuple):
    tokens: torch.Tensor            # CPU (rows, n) prompt columns whose K/V are saved
    k: list[torch.Tensor]           # per slow layer, (1, G, n, hd)
    v: list[torch.Tensor]
    mode: str = "default"           # unified-TTS mode tag ("ja" | "base" | "default")


class PrefixSlots:
    """K/V copies of the last ``size`` distinct prompt prefixes (least recently used goes first).

    A prompt replaces the slot it shares at least ``same`` of that slot's columns with (the same reference voice
    and mode with another user line); otherwise it takes a new slot. Memory per slot: 2 x layers x G x n x hd x
    dtype bytes (Fish S2-Pro fp32, n = 250: about 74 MB; bf16: ~37 MB)."""

    def __init__(self, size: int, same: float = 0.5):
        self.size, self.same = int(size), float(same)
        self.slots: list[_Slot] = []        # most recently used last

    def best(self, prompt: torch.Tensor, limit: int, mode: str = "default") -> tuple[int, int]:
        """(index of the slot with the longest common prefix with ``prompt`` in ``mode`` or -1, that length)."""
        best, n = -1, 0
        for i, s in enumerate(self.slots):
            if s.mode != mode:
                continue
            c = common_prefix(prompt, s.tokens, min(limit, s.tokens.shape[-1]))
            if c > n:
                best, n = i, c
        return best, n

    def touch(self, i: int) -> _Slot:
        s = self.slots.pop(i)
        self.slots.append(s)
        return s

    def save(self, prompt: torch.Tensor, n: int, layers, mode: str = "default") -> None:
        tokens = prompt[:, :n].clone()
        for i, s in enumerate(self.slots):
            if s.mode == mode and common_prefix(tokens, s.tokens, min(n, s.tokens.shape[-1])) >= self.same * s.tokens.shape[-1]:
                self.slots.pop(i)
                break
        self.slots.append(_Slot(tokens, [P.kc[:, :, :n].clone() for P in layers],
                                [P.vc[:, :, :n].clone() for P in layers], mode))
        while len(self.slots) > self.size:
            self.slots.pop(0)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for s in self.slots for t in (*s.k, *s.v))


class _Lin(NamedTuple):
    w: torch.Tensor
    a: torch.Tensor | None
    b: torch.Tensor | None
    scale: float


class _Layer(NamedTuple):
    an_w: torch.Tensor
    fn_w: torch.Tensor
    wqkv: _Lin
    wo: _Lin
    w1: _Lin
    w2: _Lin
    w3: _Lin
    qn: torch.nn.Module | None
    kn: torch.nn.Module | None
    kc: torch.Tensor
    vc: torch.Tensor


def _lin(mod, *, bypass_enabled: bool = True, mode: str | None = None) -> _Lin:
    if hasattr(mod, "branch_for"):    # fast_loader.SwitchableLoraLinear (single- or multi-LoRA)
        assert mod.base.bias is None
        if not bypass_enabled:
            return _Lin(mod.base.weight, None, None, 1.0)
        br = mod.branch_for(mode)
        if br is None:
            return _Lin(mod.base.weight, None, None, 1.0)
        a, b, scale = br
        scale = float(scale)
        if scale == 1.0:
            return _Lin(mod.base.weight, a, b, 1.0)
        if math.frexp(scale)[0] == 0.5:                   # power of two: folding it into B is exact
            return _Lin(mod.base.weight, a, (b * scale).detach(), 1.0)
        return _Lin(mod.base.weight, a, b, scale)
    if hasattr(mod, "lora_a"):        # emotts.lora.RsLinear or duck-typed mock
        assert mod.base.bias is None
        if not bypass_enabled:
            return _Lin(mod.base.weight, None, None, 1.0)
        scale = float(mod.scale)
        if scale == 1.0:
            return _Lin(mod.base.weight, mod.lora_a, mod.lora_b, 1.0)
        if math.frexp(scale)[0] == 0.5:                   # power of two: folding it into B is exact
            return _Lin(mod.base.weight, mod.lora_a, (mod.lora_b * scale).detach(), 1.0)
        return _Lin(mod.base.weight, mod.lora_a, mod.lora_b, scale)
    assert mod.bias is None
    return _Lin(mod.weight, None, None, 1.0)


def _apply(x: torch.Tensor, p: _Lin) -> torch.Tensor:
    y = F.linear(x, p.w)
    if p.a is not None:
        d = F.linear(F.linear(x.float(), p.a), p.b)
        if p.scale != 1.0:
            d = d * p.scale
        y = y + d.to(y.dtype)
    return y


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """fish_speech RMSNorm: ``(x.float() * rsqrt(mean(x.float()^2) + eps)).type_as(x) * w``.

    ``F.rms_norm`` (one fused kernel) returns the same bits as the reference's six-kernel sequence in
    float32 (checked at start-up by ``FastAR.self_check``)."""
    if x.dtype == torch.float32:
        return F.rms_norm(x, (x.shape[-1],), w, eps)
    return F.rms_norm(x.float(), (x.shape[-1],), None, eps).type_as(x) * w


def _rms_reference(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).type_as(x) * w


def _renorm(h_new: torch.Tensor, h_ref: torch.Tensor) -> torch.Tensor:
    n_new = h_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return h_new * (h_ref.norm(dim=-1, keepdim=True) / n_new)


def _rot_tables(freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, signed sin) tables for the exact rewrite of ``apply_rotary_emb``:
    out = x * [c, c] + swap_pairs(x) * [-s, s]  (same products and the same single add per element)."""
    c, s = freqs_cis[..., 0].float(), freqs_cis[..., 1].float()
    n = freqs_cis.shape[0]
    return torch.stack((c, c), -1).reshape(n, -1).contiguous(), torch.stack((-s, s), -1).reshape(n, -1).contiguous()


def _rot(x: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """x (1, S, heads, hd); c2 / s2 (S, hd) rows of the tables for the positions of x."""
    xf = x.float()
    swapped = xf.reshape(*xf.shape[:-1], -1, 2).flip(-1).reshape(xf.shape)
    return (xf * c2[None, :, None] + swapped * s2[None, :, None]).type_as(x)


class FastAR:
    """Frame generator bound to one ``EmotionTTS`` engine (one request at a time)."""

    unified: bool = False
    default_mode: str = "default"
    _prefix_mode: str | None = "default"

    def __init__(self, engine, prefix_reuse: bool = True, prefix_slots: int = 0):
        from emotts.sampling import repetition_mask, sampling_distribution  # type: ignore

        self._repetition_mask, self._sampling_distribution = repetition_mask, sampling_distribution
        self.engine = engine
        m = self.m = engine.model
        cfg = self.cfg = m.config
        self.dev = m.embeddings.weight.device
        self.ds = m.embeddings.weight.dtype
        self.df = m.fast_embeddings.weight.dtype
        self.eps = cfg.norm_eps
        self.H, self.G, self.hd = cfg.n_head, cfg.n_local_heads, cfg.head_dim
        self.rep = self.H // self.G
        self.ncb = cfg.num_codebooks
        self.residual = getattr(m, "residual_codebook_size", cfg.codebook_size)
        self.sf = math.sqrt(1.0 / math.sqrt(self.hd))          # SDPA scales q and k by sqrt(scale) each
        self.fast_scale = 1.0 / math.sqrt(cfg.fast_head_dim)
        assert isinstance(m.fast_project_in, torch.nn.Identity), "fast_project_in is expected to be the identity"
        assert getattr(cfg, "norm_fastlayer_input", False) and cfg.tie_word_embeddings and cfg.scale_codebook_embeddings
        self.max_len = m.layers[0].attention.kv_cache.k_cache.shape[2]
        self.windows = tuple(range(WINDOW_STEP, self.max_len, WINDOW_STEP)) + (self.max_len,)
        self.prefix_reuse = prefix_reuse
        self.slots = PrefixSlots(prefix_slots) if prefix_slots > 0 else None
        self.slot_restored = 0

        self.unified = bool(getattr(engine, "unified", False))
        engine_modes = getattr(engine, "available_modes", None)
        if self.unified:
            self.modes: tuple[str, ...] = tuple(engine_modes) if engine_modes else ("ja", "base")
            self.default_mode = "ja" if "ja" in self.modes else self.modes[0]
        else:
            self.modes = ("default",)
            self.default_mode = "default"

        self.slow_by_mode: dict[str, list[_Layer]] = {}
        for mode in self.modes:
            bypass_on = (mode != "base")
            lin_mode = None if mode == "default" else mode
            self.slow_by_mode[mode] = [
                self._layer(layer, layer.attention.kv_cache.k_cache, layer.attention.kv_cache.v_cache,
                            bypass_enabled=bypass_on, mode=lin_mode)
                for layer in m.layers
            ]
        self.slow = self.slow_by_mode[self.default_mode]

        fG, fhd = cfg.fast_n_local_heads, cfg.fast_head_dim
        self.fH, self.fG, self.fhd, self.frep = cfg.fast_n_head, fG, fhd, cfg.fast_n_head // fG
        fast_packs = getattr(engine, "_fast_packs", None)
        self.fast_by_mode: dict[str, list[_Layer]] = {}
        self.fast_meta_by_mode: dict[str, tuple[torch.dtype, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        with torch.device(self.dev):
            for mode in self.modes:
                lin_mode = None if mode == "default" else mode
                if fast_packs is not None and mode in fast_packs:
                    pack = fast_packs[mode]
                    fls = pack["fast_layers"]
                    f_emb_w = pack["fast_embeddings"].weight
                    f_norm_w = pack["fast_norm"].weight
                    f_out_w = pack["fast_output"].weight[: self.residual].contiguous()
                    fdt = f_emb_w.dtype
                    bypass_on = False
                else:
                    fls = m.fast_layers
                    f_emb_w = m.fast_embeddings.weight
                    f_norm_w = m.fast_norm.weight
                    f_out_w = m.fast_output.weight[: self.residual].contiguous()
                    fdt = self.df
                    bypass_on = (mode != "base")
                self.fast_meta_by_mode[mode] = (fdt, f_emb_w, f_norm_w, f_out_w)
                self.fast_by_mode[mode] = [
                    self._layer(layer, torch.zeros(1, fG, self.ncb, fhd, dtype=fdt),
                                torch.zeros(1, fG, self.ncb, fhd, dtype=fdt),
                                bypass_enabled=bypass_on, mode=lin_mode)
                    for layer in fls
                ]
            self.fast = self.fast_by_mode[self.default_mode]
            eos = m.tokenizer.get_token_id("<|im_end|>")
            self.eos = int(eos)
            self.support = torch.cat((torch.arange(cfg.semantic_begin_id, cfg.semantic_end_id + 1),
                                      torch.tensor([eos]))).to(self.dev)
            self.n_support = len(self.support)
            self.w_support = m.embeddings.weight[self.support].contiguous()       # output head, semantic rows + EOS
            self.w_fast_out = self.fast_meta_by_mode[self.default_mode][3]
            self.cb_offsets = torch.arange(self.ncb) * cfg.codebook_size
            self.c2, self.s2 = _rot_tables(m.freqs_cis)
            self.fc2, self.fs2 = _rot_tables(m.fast_freqs_cis)
            # static state read / written by the graphs
            self.logits = torch.zeros(1, self.n_support, dtype=torch.float32)
            self.hidden = torch.zeros(1, 1, cfg.dim, dtype=self.ds)
            self.noise = torch.ones(1, self.n_support, dtype=torch.float32)
            self.history = torch.full((1, 16), -1, dtype=torch.long)
            self.tok = torch.zeros(self.ncb + 1, dtype=torch.long)
            self.pos = torch.zeros(1, dtype=torch.long)
            self.pstart = torch.zeros(1, dtype=torch.long)
            self.ptok = {S: torch.zeros(1, self.ncb + 1, S, dtype=torch.long) for S in PREFILL_BUCKETS}
            self.steer_alpha = torch.zeros((), dtype=torch.float32)
            steers_by_mode = getattr(engine, "_steers_by_mode", None) or {}
            if steers_by_mode:
                seen_layers: list[int] = []
                for st_obj in steers_by_mode.values():
                    for lid in getattr(st_obj, "layers", ()):
                        if lid not in seen_layers:
                            seen_layers.append(lid)
                self.steer_layers = tuple(seen_layers)
            else:
                self.steer_layers = tuple(engine._steer.layers) if engine._steer is not None else ()
            self.steer_vec = {i: torch.zeros(cfg.dim, dtype=self.ds) for i in self.steer_layers}
            self.arange = torch.arange(self.max_len)
        self._prefix_tokens: torch.Tensor | None = None      # prompt whose K/V are in the cache (CPU, 11 x L)
        self._prefix_valid = 0
        self._prefix_mode: str | None = None
        self._cap_stream = torch.cuda.Stream(device=self.dev)
        # Single shared memory pool across g_fast / g_slow / g_prefill (strictly non-overlapping, static outputs).
        self._graph_pool = torch.cuda.graph_pool_handle() if self.dev.type == "cuda" else None
        self._prefill_pool = self._graph_pool
        self.g_fast_by_mode: dict[str, torch.cuda.CUDAGraph] = {}
        self.g_fast: torch.cuda.CUDAGraph | None = None
        self.g_slow: dict[tuple, torch.cuda.CUDAGraph] = {}
        self.g_prefill: dict[tuple, torch.cuda.CUDAGraph] = {}
        self.lazy_captures = 0
        self.stats: dict[str, float] = {}

    # ------------------------------------------------------------------------------------------------
    def _layer(self, layer, kc, vc, *, bypass_enabled: bool = True, mode: str | None = None) -> _Layer:
        a, f = layer.attention, layer.feed_forward
        wqkv_lin = _lin(a.wqkv, bypass_enabled=bypass_enabled, mode=mode)
        wo_lin = _lin(a.wo, bypass_enabled=bypass_enabled, mode=mode)
        qn = a.q_norm if getattr(a, "attention_qk_norm", False) else None
        kn = a.k_norm if getattr(a, "attention_qk_norm", False) else None
        return _Layer(layer.attention_norm.weight, layer.ffn_norm.weight, wqkv_lin, wo_lin,
                      _lin(f.w1, bypass_enabled=bypass_enabled, mode=mode),
                      _lin(f.w2, bypass_enabled=bypass_enabled, mode=mode),
                      _lin(f.w3, bypass_enabled=bypass_enabled, mode=mode), qn, kn, kc, vc)

    def _qkv(self, P: _Layer, x: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor, H: int, G: int, hd: int):
        S = x.shape[1]
        q, k, v = _apply(_rms(x, P.an_w, self.eps), P.wqkv).split([H * hd, G * hd, G * hd], dim=-1)
        q, k, v = q.view(1, S, H, hd), k.view(1, S, G, hd), v.view(1, S, G, hd)
        if P.qn is not None:
            q, k = P.qn(q), P.kn(k)
        qk = _rot(torch.cat((q, k), dim=2), c2, s2)           # rotary is per head: one call for q and k
        return qk[:, :, :H].transpose(1, 2), qk[:, :, H:].transpose(1, 2), v.transpose(1, 2)   # (1, H|G, S, hd)

    def _ffn(self, P: _Layer, h: torch.Tensor) -> torch.Tensor:
        hn = _rms(h, P.fn_w, self.eps)
        return h + _apply(F.silu(_apply(hn, P.w1)) * _apply(hn, P.w3), P.w2)

    def _slow_layer(self, P: _Layer, x: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor, pos: torch.Tensor,
                    K: int, bias: torch.Tensor) -> torch.Tensor:
        """x (1, S, D) at positions ``pos`` (S,); attention over cache[:K] with additive mask ``bias`` (S, K).

        Grouped-query attention without expanding K / V: the ``rep`` query heads of a KV head become
        extra rows of the query matrix, (1, G, rep * S, hd) @ (1, G, hd, K)."""
        S, G, rep, hd = x.shape[1], self.G, self.rep, self.hd
        q, k, v = self._qkv(P, x, c2, s2, self.H, G, hd)
        P.kc.index_copy_(2, pos, k)
        P.vc.index_copy_(2, pos, v)
        kw, vw = P.kc[:, :, :K], P.vc[:, :, :K]
        att = torch.matmul(q.reshape(1, G, rep * S, hd) * self.sf, (kw * self.sf).transpose(-2, -1))
        att = torch.softmax(att.view(1, G, rep, S, K) + bias, dim=-1).view(1, G, rep * S, K)
        y = torch.matmul(att, vw).view(1, G, rep, S, hd).permute(0, 3, 1, 2, 4).reshape(1, S, self.H * hd)
        return self._ffn(P, x + _apply(y, P.wo))

    def _fast_layer(self, P: _Layer, x: torch.Tensor, k_pos: int) -> torch.Tensor:
        """One token of the residual transformer at codebook position ``k_pos`` (static)."""
        G, rep, hd = self.fG, self.frep, self.fhd
        q, k, v = self._qkv(P, x, self.fc2[k_pos:k_pos + 1], self.fs2[k_pos:k_pos + 1], self.fH, G, hd)
        P.kc[:, :, k_pos:k_pos + 1] = k
        P.vc[:, :, k_pos:k_pos + 1] = v
        kw, vw = P.kc[:, :, :k_pos + 1], P.vc[:, :, :k_pos + 1]
        att = torch.softmax(torch.matmul(q.reshape(1, G, rep, hd), kw.transpose(-2, -1)) * self.fast_scale, dim=-1)
        y = torch.matmul(att, vw).reshape(1, 1, self.fH * hd)
        return self._ffn(P, x + _apply(y, P.wo))

    def _steer(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """emotts.steer.Steering hook on the last position: h <- renorm(h + alpha v)."""
        h = x[:, -1:]
        steered = _renorm(h + self.steer_alpha.to(x.dtype) * self.steer_vec[i], h)
        return steered if x.shape[1] == 1 else torch.cat((x[:, :-1], steered), dim=1)

    def _head(self, x_last: torch.Tensor) -> None:
        slow_out = _rms(x_last, self.m.norm.weight, self.eps)
        self.logits.copy_(F.linear(slow_out, self.w_support).float().view(1, -1))
        self.hidden.copy_(slow_out)

    def _bias(self, pos: torch.Tensor, K: int) -> torch.Tensor:
        """Additive causal mask (S, K): 0 where the key position <= the query position, -inf elsewhere."""
        return torch.zeros(pos.shape[0], K, dtype=self.ds, device=self.dev).masked_fill_(
            self.arange[None, :K] > pos[:, None], float("-inf"))

    # ---- graph bodies ----------------------------------------------------------------------------------
    def _fast_body(self, mode: str | None = None) -> None:
        """Sample the semantic token from ``logits`` (reference sampler), then the residual codebooks."""
        eff_mode = mode or self.default_mode
        df, fast_emb_w, fast_norm_w, w_fast_out = self.fast_meta_by_mode[eff_mode]
        fast_layers = self.fast_by_mode[eff_mode]
        rep = self._repetition_mask(self.history, self.n_support)
        ras = self._repetition_mask(self.history[:, -10:], self.n_support)
        logp = self._sampling_distribution(self.logits, rep, ras)
        slow = (logp.exp() / self.noise).argmax(-1, keepdim=True)                 # (1, 1) index into support
        x = self.hidden.to(df)
        for P in fast_layers:
            x = self._fast_layer(P, x, 0)
        q = slow.clamp_max(self.cfg.codebook_size - 1)
        codes = [self.support[slow], q]
        for kk in range(1, self.ncb):
            x = F.embedding(q, fast_emb_w)
            for P in fast_layers:
                x = self._fast_layer(P, x, kk)
            fl = F.linear(_rms(x, fast_norm_w, self.eps), w_fast_out)
            q = fl[:, -1].argmax(-1, keepdim=True)
            codes.append(q)
        self.tok.copy_(torch.cat(codes, dim=1).view(-1))
        self.history.copy_(torch.cat((self.history[:, 1:], codes[1]), dim=1))

    def _slow_body(self, K: int, steered: bool, mode: str | None = None) -> None:
        """Embed the frame in ``tok`` and run one slow step at ``pos``; leaves logits / hidden; pos += 1."""
        m, cfg = self.m, self.cfg
        vq = F.embedding(self.tok[1:] + self.cb_offsets, m.codebook_embeddings.weight).sum(dim=0)
        x = (F.embedding(self.tok[:1], m.embeddings.weight) + vq) / math.sqrt(cfg.num_codebooks + 1)
        self._slow_stack(x.view(1, 1, -1), self.pos, K, steered, mode=mode)
        self.pos.add_(1)

    def _prefill_body(self, S: int, K: int, steered: bool, mode: str | None = None) -> None:
        """The last ``S`` prompt tokens (``ptok[S]``, starting at ``pstart``) through the slow transformer."""
        self._slow_stack(self._embed_prompt(self.ptok[S]), self.pstart + self.arange[:S], K, steered, mode=mode)

    def _slow_stack(self, x: torch.Tensor, pos: torch.Tensor, K: int, steered: bool,
                    mode: str | None = None) -> None:
        eff_mode = mode or self.default_mode
        c2, s2 = self.c2.index_select(0, pos), self.s2.index_select(0, pos)
        bias = self._bias(pos, K)
        for i, P in enumerate(self.slow_by_mode[eff_mode]):
            x = self._slow_layer(P, x, c2, s2, pos, K, bias)
            if steered and eff_mode != "base" and i in self.steer_layers:
                x = self._steer(i, x)
        self._head(x[:, -1:])

    def _embed_prompt(self, inp: torch.Tensor) -> torch.Tensor:
        """``BaseTransformer.forward_generate`` embedding for a (1, 1 + codebooks, S) prompt slice."""
        m, cfg = self.m, self.cfg
        embeds = [m.codebook_embeddings(inp[:, i + 1] + i * cfg.codebook_size) for i in range(cfg.num_codebooks)]
        is_sem = ((inp[:, 0] >= cfg.semantic_begin_id) & (inp[:, 0] <= cfg.semantic_end_id)).unsqueeze(-1)
        vq = torch.where(is_sem, torch.stack(embeds, dim=1).sum(dim=1), 0.0)     # reference: vq[~is_sem] = 0
        x = m.embeddings(inp[:, 0]) + vq
        return torch.where(is_sem, x / math.sqrt(cfg.num_codebooks + 1), x)

    # ---- capture -------------------------------------------------------------------------------------
    def _capture(self, fn, pre=None, warm: int = 0, pool=None) -> torch.cuda.CUDAGraph:
        """Capture ``fn`` (kernels are recorded, not run). ``warm`` eager runs first (start-up only). ``pool``: a
        memory pool shared with other graphs (only for graphs whose results all land in the static buffers)."""
        for _ in range(warm):
            if pre:
                pre()
            fn()
        if pre:
            pre()
        torch.cuda.synchronize(self.dev)
        g = torch.cuda.CUDAGraph()
        # No garbage collection while capturing: a finalizer run by the collector in the middle of the capture (it does
        # run there, ~10 times per start-up capture) must not make a CUDA call that would invalidate it.
        gc_on = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.stream(self._cap_stream):
                g.capture_begin(pool=pool)
                try:
                    fn()
                finally:
                    g.capture_end()
        finally:
            if gc_on:
                gc.enable()
        torch.cuda.synchronize(self.dev)
        return g

    def _slow_key(self, mode: str, K: int, steered: bool) -> tuple:
        return (mode, K, steered) if self.unified else (K, steered)

    def _prefill_key(self, mode: str, S: int, K: int, steered: bool) -> tuple:
        return (mode, S, K, steered) if self.unified else (S, K, steered)

    def _slow_graph(self, K: int, steered: bool, mode: str | None = None) -> torch.cuda.CUDAGraph:
        eff_mode = mode or self.default_mode
        if eff_mode == "base":
            steered = False
        key = self._slow_key(eff_mode, K, steered)
        g = self.g_slow.get(key)
        if g is None:
            g = self.g_slow[key] = self._capture(
                lambda K=K, st=steered, md=eff_mode: self._slow_body(K, st, mode=md),
                pool=self._graph_pool,
)
            self.lazy_captures += 1
        return g

    def _prefill_graph(self, S: int, K: int, steered: bool, mode: str | None = None) -> torch.cuda.CUDAGraph:
        eff_mode = mode or self.default_mode
        if eff_mode == "base":
            steered = False
        key = self._prefill_key(eff_mode, S, K, steered)
        g = self.g_prefill.get(key)
        if g is None:
            g = self.g_prefill[key] = self._capture(
                lambda S=S, K=K, st=steered, md=eff_mode: self._prefill_body(S, K, st, mode=md),
                pool=self._graph_pool,
)
            self.lazy_captures += 1
        return g

    @torch.no_grad()
    def capture(self, steered: bool = False) -> float:
        """Capture the frame graphs for every window (call once at start-up; the warm-up runs execute
        dummy steps, so the prefix state is cleared). Steered variants and prefill graphs are captured
        on first use unless requested here / through ``warm_prefill``."""
        t0 = time.time()
        self.invalidate_prefix()
        self.tok.copy_(torch.cat((self.support[:1], torch.zeros(self.ncb, dtype=torch.long, device=self.dev))))
        self.noise.fill_(1.0)
        self.history.fill_(-1)
        for mode in self.modes:
            self.g_fast_by_mode[mode] = self._capture(
                lambda md=mode: self._fast_body(md), warm=2, pool=self._graph_pool,
)
            allow_st = bool(steered and self.steer_layers and mode != "base")
            for K in self.windows:
                for st in ((False, True) if allow_st else (False,)):
                    key = self._slow_key(mode, K, st)
                    self.g_slow[key] = self._capture(
                        lambda K=K, st=st, md=mode: self._slow_body(K, st, mode=md),
                        pre=lambda K=K: self.pos.fill_(K - 1),
                        warm=1 if K == self.windows[0] else 0,
                        pool=self._graph_pool,
)
        self.g_fast = self.g_fast_by_mode[self.default_mode]
        self.history.fill_(-1)
        self.lazy_captures = 0
        return time.time() - t0

    @torch.no_grad()
    def precapture_prefill(self, steered: bool | None = None) -> int:
        """Capture the prefill graph of every (suffix bucket, window) at start-up, so that no request ever captures
        one (a capture in the middle of serving is the one CUDA operation that a stray call can invalidate, see
        ``_capture``). ``steered``: also the intensity variants (None = when the slow steered graphs exist).
        Returns the number of prefill graphs captured now (the steered slow graphs are completed too)."""
        if steered is None:
            steered = any(bool(k[-1]) for k in self.g_slow)
        n = len(self.g_prefill)

        def get(make, *key):
            for attempt in (1, 2):          # a failed capture stores nothing; try once more, else leave it lazy
                try:
                    return make(*key)
                except Exception as e:  # noqa: BLE001
                    log.warning("pre-capture %s%s attempt %d failed: %s: %s", make.__name__, key, attempt,
                                type(e).__name__, str(e).splitlines()[0] if str(e) else "")
                    torch.cuda.synchronize(self.dev)

        for mode in self.modes:
            allow_st = bool(steered and self.steer_layers and mode != "base")
            if allow_st:
                for K in self.windows:
                    get(self._slow_graph, K, True, mode)
            for K in self.windows:
                for S in PREFILL_BUCKETS:
                    if S <= K:
                        for st in ((False, True) if allow_st else (False,)):
                            get(self._prefill_graph, S, K, st, mode)
        self.lazy_captures = 0
        self.invalidate_prefix()
        return len(self.g_prefill) - n

    @torch.no_grad()
    def warm_prefill(self, prompt_len: int, steered: bool = False, mode: str | None = None) -> None:
        """Capture the prefill graphs a prompt of about this length will need (all suffix buckets)."""
        eff_mode = mode or self.default_mode
        if eff_mode == "base":
            steered = False
        for K in {self.window_for(prompt_len), self.window_for(min(prompt_len + 64, self.max_len))}:
            for S in PREFILL_BUCKETS:
                if S <= prompt_len:
                    self._prefill_graph(S, K, steered, mode=eff_mode)

    def self_check(self) -> dict:
        """Start-up check of the exact rewrites on random data (float32 only): fused RMS norm and rotary."""
        from fish_speech.models.text2semantic.llama import apply_rotary_emb  # type: ignore

        gen = torch.Generator(device="cpu").manual_seed(0)
        x = (torch.randn(64, 1, self.cfg.dim, generator=gen) * 50).to(self.dev)
        w = self.slow[0].an_w.float()
        rms_same = bool((_rms(x, w, self.eps) == _rms_reference(x, w, self.eps)).all())
        qk = torch.randn(1, 8, self.H + self.G, self.hd, generator=gen).to(self.dev)
        pos = torch.arange(300, 308, device=self.dev)
        rot_same = bool((_rot(qk, self.c2[pos], self.s2[pos]) == apply_rotary_emb(qk, self.m.freqs_cis[pos])).all())
        return {"rms_bitwise": rms_same, "rotary_bitwise": rot_same}

    # ---- request path ------------------------------------------------------------------------------
    def window_for(self, n_positions: int) -> int:
        """Smallest window that holds positions [0, n_positions)."""
        return window_for(n_positions, self.max_len)

    def invalidate_prefix(self) -> None:
        """Call when something else (the reference loop) has written the slow KV caches."""
        self._prefix_tokens, self._prefix_valid, self._prefix_mode = None, 0, None

    @torch.no_grad()
    def prefill(self, prompt: torch.Tensor, steered: bool = False, mode: str | None = None) -> int:
        """Run the prompt (CPU, 11 x L) through the slow transformer, reusing the cached common prefix.
        Leaves logits / hidden of the last position in the static buffers; returns the reused length."""
        eff_mode = mode or self.default_mode
        if eff_mode == "base":
            steered = False
        layers = self.slow_by_mode[eff_mode]
        L = prompt.shape[-1]
        common = 0
        if self.prefix_reuse and self._prefix_tokens is not None and self._prefix_mode == eff_mode:
            common = common_prefix(prompt, self._prefix_tokens, min(L - 1, self._prefix_valid))
        self.slot_restored = 0
        if self.prefix_reuse and self.slots is not None:
            i, n = self.slots.best(prompt, L - 1, mode=eff_mode)
            if n > common:                  # another reference voice's prefix (same mode): copy its K/V back
                slot = self.slots.touch(i)
                for P, k, v in zip(layers, slot.k, slot.v):
                    P.kc[:, :, :n].copy_(k[:, :, :n])
                    P.vc[:, :, :n].copy_(v[:, :, :n])
                common = self.slot_restored = n
        self.invalidate_prefix()                                  # not valid while the cache is being rewritten
        K = self.window_for(L)
        S = next((b for b in PREFILL_BUCKETS if L - common <= b <= L), None)
        if S is not None and common > 0:
            # graph path: recompute the last S tokens (S >= the new suffix; the extra ones rewrite the same K/V)
            self.ptok[S].copy_(prompt[None, :, L - S:])
            self.pstart.fill_(L - S)
            self._prefill_graph(S, K, steered, mode=eff_mode).replay()
            start = L - S
        else:
            start = common
            pos = torch.arange(start, L, device=self.dev)
            x = self._embed_prompt(prompt[None, :, start:].to(self.dev))
            self._slow_stack(x, pos, L, steered, mode=eff_mode)
        # positions [0, L - 1) hold plain prompt K/V; the last one may be steered and frames follow it
        self._prefix_tokens, self._prefix_valid, self._prefix_mode = prompt.clone(), L - 1, eff_mode
        if self.slots is not None:
            self.slots.save(self._prefix_tokens, L - 1, layers, mode=eff_mode)
        return start

    @torch.no_grad()
    def frames(self, prompt: torch.Tensor, max_frames: int, steer: tuple[dict, float] | None = None,
               keep_generated: bool = False, mode: str | None = None):
        """Yield (codebooks, 1) code tensors frame by frame; returns True on a natural EOS.

        Same contract as ``emotts.sampling.generate_frames(model, prompt, max_frames, fast_argmax=True)``;
        the caller seeds the global RNG first. ``steer`` = (vectors {layer: v}, alpha) for intensity.
        ``keep_generated`` (unsteered only): afterwards the reusable prefix is the prompt *plus* the frames
        whose K/V were written, so a follow-up prompt that continues with these codes (multi_emotion.py,
        style ``turn``) only prefills what comes after them. Off = today's bookkeeping."""
        eff_mode = mode or self.default_mode
        kw = {"mode": eff_mode} if mode is not None else {}
        if not keep_generated or (steer is not None and steer[1] != 0.0):
            return (yield from self._frames(prompt, max_frames, steer, **kw))
        cols: list[torch.Tensor] = []
        try:
            return (yield from self._frames(prompt, max_frames, steer, cols, **kw))
        finally:
            # frames whose slow step ran (each yielded frame except one at the max_frames limit)
            n = len(cols) if (len(cols) < max_frames) else len(cols) - 1
            pmode = getattr(self, "_prefix_mode", eff_mode)
            if (n > 0 and self._prefix_tokens is not None and (pmode is None or pmode == eff_mode)
                    and self._prefix_valid == prompt.shape[-1] - 1):
                gen = torch.stack(cols[:n], dim=1).cpu()
                self._prefix_tokens = torch.cat((prompt.cpu(), gen), dim=1)
                self._prefix_valid = prompt.shape[-1] + n

    def _frames(self, prompt: torch.Tensor, max_frames: int, steer: tuple[dict, float] | None = None,
                cols: list[torch.Tensor] | None = None, mode: str | None = None):
        eff_mode = mode or self.default_mode
        g_fast = self.g_fast_by_mode.get(eff_mode)
        if g_fast is None:
            raise RuntimeError("FastAR.capture() has not been called")
        L = prompt.shape[-1]
        if L + max_frames > self.max_len:
            raise ValueError("prompt + max_frames exceeds the model context")
        steered = steer is not None and steer[1] != 0.0 and eff_mode != "base"
        if steered:
            vectors, alpha = steer
            self.steer_alpha.fill_(float(alpha))
            for i in self.steer_layers:
                if i in vectors:
                    self.steer_vec[i].copy_(vectors[i].to(self.dev, self.ds))
                else:
                    self.steer_vec[i].zero_()
        t0 = time.perf_counter()
        reused = self.prefill(prompt, steered, mode=eff_mode)
        self.pos.fill_(L)
        self.history.fill_(-1)
        self.stats = {"prompt_len": L, "prefix_reused": reused, "prefill_launch_ms": (time.perf_counter() - t0) * 1000,
                      "lazy_captures": self.lazy_captures, "mode": eff_mode}
        if self.slots is not None:
            self.stats.update(slot_restored=self.slot_restored, slots=len(self.slots.slots))
        K = self.window_for(L + 1)
        g_slow = self._slow_graph(K, steered, mode=eff_mode)
        for i in range(max_frames):
            self.noise.exponential_()
            g_fast.replay()
            tok = self.tok.tolist()
            if tok[0] == self.eos:
                return True
            codes = self.tok[1:].clone().unsqueeze(1)
            if cols is not None:
                cols.append(self.tok.clone())         # (1 + codebooks,) prompt column: semantic id + codes
            if i + 1 < max_frames:
                if L + i + 1 > K:             # the step at position L + i needs the window to hold [0, L + i]
                    K = self.window_for(L + i + 1)
                    g_slow = self._slow_graph(K, steered, mode=eff_mode)
                g_slow.replay()               # queued now, so the GPU works while the caller handles the frame
            yield codes
        return False
