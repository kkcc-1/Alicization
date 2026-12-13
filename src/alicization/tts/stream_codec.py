"""Incremental decoding for the Fish S2 codec (DAC-style, fully causal decoder).

Today's worker re-decodes the whole code prefix for every chunk and keeps the new suffix. The decoder
is causal end to end (quantizer look-up -> 8-layer causal transformer with a 128-frame attention
window -> causal transposed / dilated convolutions), so the samples of a frame never depend on later
frames and a chunk can be decoded on its own given the right left context:

* transformer: exact incremental evaluation with a KV cache (new frames attend to the cached keys /
  values of earlier frames through the same causal + window mask);
* convolution stack: its receptive field is 9.2 frames (3 + 1.5 for the two up-sampling ConvNeXt
  blocks, 1.5 for the first decoder conv, 2.7 + 0.34 + 0.08 + 0.04 for the four decoder blocks), so it
  is run on a window of the last ``W = context + chunk`` frames of transformer output (``context`` =
  12 by default) and only the samples of the new frames are kept. A window that starts at frame 0 is
  left-aligned, which reproduces the true zero padding at the start of the utterance.

Both parts have static shapes (shorter inputs are right-padded: by causality the padding cannot
change the kept samples) and are captured as one CUDA graph, so a chunk costs one replay instead of
~600 eagerly launched kernels.

Numerics: the snake activation is evaluated in float32 (the same formula as descript-audio-codec's
TorchScript ``snake``, whose first calls in a process differ from later ones in bf16); weight-norm
parametrisations are folded into plain weights once (same values, computed once instead of per call).
Everything else calls the codec's own modules in the codec's own dtype.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch import nn

HOP_PER_LATENT = 4      # quantizer.upsample: 2 x 2


def snake_fp32(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    y = x.float()
    a = alpha.float()
    return (y + (a + 1e-9).reciprocal() * torch.sin(a * y).pow(2)).to(x.dtype)


def fold_weight_norm(module: nn.Module) -> int:
    """Replace weight-norm (both the parametrisation and the legacy hook form) by the weights it computes."""
    from torch.nn.utils import parametrize

    n = 0
    for sub in module.modules():
        if parametrize.is_parametrized(sub, "weight"):
            parametrize.remove_parametrizations(sub, "weight", leave_parametrized=True)
            n += 1
        elif hasattr(sub, "weight_g") and hasattr(sub, "weight_v"):
            torch.nn.utils.remove_weight_norm(sub)
            n += 1
    return n


def window_bounds(done: int, n_new: int, width: int) -> tuple[int, int]:
    """Conv-stack window for a push of ``n_new`` frames after ``done`` frames: (first frame of the window,
    index of the first new frame inside it). The window is the last ``width`` frames, or [0, width) near the
    start of the utterance (left-aligned, so the true zero padding at frame 0 is reproduced)."""
    end = done + n_new
    start = max(0, end - width)
    return start, end - start - n_new


class StreamCodec:
    """``push(codes)`` -> the samples of exactly those frames. One utterance at a time; ``reset()`` between."""

    def __init__(self, codec, context: int = 12, chunk: int = 10, capacity: int = 512, snake: str = "fp32",
                 fold: bool = True):
        from dac.nn.layers import Snake1d  # type: ignore
        from fish_speech.models.dac.modded_dac import ResidualUnit  # type: ignore

        self._Snake1d, self._ResidualUnit = Snake1d, ResidualUnit
        self.codec = codec
        self.q = q = codec.quantizer
        self.tr = tr = q.post_module
        self.dev = next(codec.decoder.parameters()).device
        self.dtype = next(codec.decoder.parameters()).dtype
        self.context, self.chunk, self.W, self.capacity = context, chunk, context + chunk, capacity
        self.snake = snake
        assert snake in ("fp32", "jit")
        self.folded = (fold_weight_norm(q) + fold_weight_norm(codec.decoder)) if fold else 0
        cfg = tr.config
        assert tr.causal and cfg.pos_embed_type == "rope" and cfg.channels_first
        assert isinstance(tr.input_proj, nn.Identity) and isinstance(tr.look_ahead_conv, nn.Identity)
        self.n_head, self.hd, self.dim = cfg.n_head, cfg.head_dim, cfg.dim
        assert cfg.n_local_heads == cfg.n_head
        self.window = tr.window_size or capacity
        self.sf = math.sqrt(1.0 / math.sqrt(self.hd))
        self.ncb = 1 + len(q.quantizer.quantizers)
        self.sem_max = q.semantic_quantizer.codebook_size - 1
        self.res_max = q.quantizer.codebook_size - 1
        with torch.device(self.dev):
            self.codes = torch.zeros(1, self.ncb, chunk, dtype=torch.long)
            self.t0 = torch.zeros(1, dtype=torch.long)                 # frames already pushed
            self.win_start = torch.zeros(1, dtype=torch.long)
            self.kc = [torch.zeros(1, self.n_head, capacity, self.hd, dtype=self.dtype) for _ in tr.layers]
            self.vc = [torch.zeros(1, self.n_head, capacity, self.hd, dtype=self.dtype) for _ in tr.layers]
            self.latents = torch.zeros(1, self.dim, capacity, dtype=self.dtype)     # transformer output, all frames
            self.arange_c = torch.arange(chunk)
            self.arange_w = torch.arange(self.W)
            self.arange_k = torch.arange(capacity)
            self.out = torch.zeros(self.W * self.hop, dtype=torch.float32)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.n = 0                                                    # python mirror of t0

    @property
    def hop(self) -> int:
        return int(self.codec.hop_length) * HOP_PER_LATENT

    # ---- pieces ------------------------------------------------------------------------------------
    def _rms(self, norm, x):
        return (F.rms_norm(x.float(), (x.shape[-1],), None, norm.eps)).type_as(x) * norm.weight

    def _rot(self, x, fc):
        """modded_dac.apply_rotary_emb"""
        xs = x.float().reshape(*x.shape[:-1], -1, 2)
        fc = fc.view(1, xs.size(1), 1, xs.size(3), 2)
        out = torch.stack([xs[..., 0] * fc[..., 0] - xs[..., 1] * fc[..., 1],
                           xs[..., 1] * fc[..., 0] + xs[..., 0] * fc[..., 1]], -1)
        return out.flatten(3).type_as(x)

    def _transformer(self, z: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """z (1, D, n) new frames at positions ``pos`` (n,) -> transformer output (1, D, n); updates the KV cache."""
        tr, n, H, hd, K = self.tr, z.shape[-1], self.n_head, self.hd, self.capacity
        x = z.transpose(1, 2)
        fc = tr.freqs_cis.index_select(0, pos)
        kpos = self.arange_k[None]
        allowed = (kpos <= pos[:, None]) & (kpos > pos[:, None] - self.window)
        bias = torch.zeros(n, K, dtype=x.dtype, device=x.device).masked_fill_(~allowed, float("-inf"))
        for i, layer in enumerate(tr.layers):
            a = layer.attention
            q, k, v = a.wqkv(self._rms(layer.attention_norm, x)).split([H * hd] * 3, dim=-1)
            q, k, v = (t.view(1, n, H, hd) for t in (q, k, v))
            q, k = self._rot(q, fc), self._rot(k, fc)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            self.kc[i].index_copy_(2, pos, k)
            self.vc[i].index_copy_(2, pos, v)
            att = torch.matmul(q * self.sf, (self.kc[i] * self.sf).transpose(-2, -1)) + bias
            y = torch.matmul(torch.softmax(att, dim=-1), self.vc[i])
            y = a.wo(y.transpose(1, 2).contiguous().view(1, n, H * hd))
            h = x + y * layer.attention_layer_scale.gamma
            f = layer.feed_forward
            hn = self._rms(layer.ffn_norm, h)
            x = h + f.w2(F.silu(f.w1(hn)) * f.w3(hn)) * layer.ffn_layer_scale.gamma
        x = self._rms(tr.norm, x)
        assert isinstance(tr.output_proj, nn.Identity)
        return x.transpose(1, 2)

    def _run(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """The conv stack with our snake; every other module is the codec's own."""
        if isinstance(mod, self._Snake1d):
            return snake_fp32(x, mod.alpha) if self.snake == "fp32" else mod(x)
        if isinstance(mod, self._ResidualUnit):
            y = self._run(mod.block, x)
            pad = x.shape[-1] - y.shape[-1]
            if pad > 0:
                x = x[..., :-pad] if mod.causal else x[..., pad // 2: -pad // 2]
            return x + y
        if isinstance(mod, nn.Sequential):
            for child in mod:
                x = self._run(child, x)
            return x
        if hasattr(mod, "block") and isinstance(mod.block, nn.Sequential):       # DecoderBlock
            return self._run(mod.block, x)
        return mod(x)

    def _lookup(self, codes: torch.Tensor) -> torch.Tensor:
        """DownsampleResidualVectorQuantize.decode up to (not including) post_module; codes (1, ncb, n)."""
        sem = codes[:, :1].clamp(max=self.sem_max)
        res = codes[:, 1:].clamp(max=self.res_max)
        return self.q.semantic_quantizer.from_codes(sem)[0] + self.q.quantizer.from_codes(res)[0]

    def _body(self) -> None:
        pos = self.t0 + self.arange_c
        h = self._transformer(self._lookup(self.codes), pos)
        self.latents.index_copy_(2, pos, h)
        win = self.latents.index_select(2, self.win_start + self.arange_w)
        wav = self._run(self.codec.decoder.model, self.q.upsample(win))
        self.out.copy_(wav.view(-1).float())

    # ---- public ------------------------------------------------------------------------------------
    @torch.no_grad()
    def capture(self) -> float:
        t0 = time.time()
        self.reset()
        for _ in range(3):
            self._body()
        torch.cuda.synchronize(self.dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._body()
        self.graph = g
        self.reset()
        return time.time() - t0

    def reset(self) -> None:
        self.n = 0

    def fits(self, max_frames: int) -> bool:
        """Whether an utterance of up to ``max_frames`` frames stays inside the static buffers."""
        return max_frames + self.chunk <= self.capacity

    @torch.no_grad()
    def push(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (ncb, n) long on the codec device -> float32 samples (n * hop,) of those frames."""
        if self.graph is None:
            raise RuntimeError("StreamCodec.capture() has not been called")
        outs = []
        for a in range(0, codes.shape[1], self.chunk):
            part = codes[:, a:a + self.chunk]
            n = part.shape[1]
            if self.n + self.chunk > self.capacity:
                raise ValueError("StreamCodec capacity exceeded")
            if n == self.chunk:
                self.codes[0].copy_(part)
            else:
                self.codes.zero_()
                self.codes[0, :, :n].copy_(part)
            start, first = window_bounds(self.n, n, self.W)
            self.t0.fill_(self.n)
            self.win_start.fill_(start)
            self.graph.replay()
            outs.append(self.out[first * self.hop: (first + n) * self.hop].clone())
            self.n += n
        return outs[0] if len(outs) == 1 else torch.cat(outs)

    @torch.no_grad()
    def decode_full(self, codes: torch.Tensor) -> torch.Tensor:
        """Reference: the codec's own one-shot decode (``codec.from_indices``), float32 samples."""
        return self.codec.from_indices(codes.clone()[None])[0, 0].float()
