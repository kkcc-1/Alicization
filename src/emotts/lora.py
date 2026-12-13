"""LoRA weights of the release on top of Fish S2-Pro.

  base Fish S2-Pro (bf16 weights, run in float32)
    + lora.safetensors: LoRA (r32 / alpha 16, attention + MLP of both streams), merged into the weights at load time
    + adapter.safetensors: rsLoRA (r16 / alpha 64, MLP w1 / w2 / w3 of the slow stream), kept as a separate branch
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class RsLinear(nn.Module):
    """Linear layer plus a rank-stabilised LoRA branch: y = W x + (B A x) * alpha / sqrt(rank)."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.zeros(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        self.scale = alpha / math.sqrt(rank)

    def forward(self, x):
        result = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return result + delta.to(result.dtype)


def install_adapter(model, rank, alpha, streams=("layers",)):
    """Wrap the MLP projections of the given transformer streams with RsLinear; returns the wrapped module names."""
    model.requires_grad_(False)
    names = []
    for stream in streams:
        for i, layer in enumerate(getattr(model, stream)):
            for key in ("w1", "w2", "w3"):
                setattr(layer.feed_forward, key, RsLinear(getattr(layer.feed_forward, key), rank, alpha))
                names.append(f"{stream}.{i}.feed_forward.{key}")
    return names


@torch.no_grad()
def load_adapter(model, state):
    """Copy the adapter tensors (names `<module>.lora_a` / `.lora_b`) into the installed RsLinear branches."""
    expected = {n: p for n, p in model.named_parameters() if n.endswith((".lora_a", ".lora_b"))}
    if set(expected) != set(state):
        missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
        raise ValueError(f"Adapter tensors do not match the model: missing {missing[:3]}, unexpected {unexpected[:3]}")
    for n, p in expected.items():
        p.copy_(state[n])


@torch.no_grad()
def merge_lora(model, state, rank, alpha):
    """Add B A * alpha / rank of every `<module>.lora_a` / `.lora_b` pair into that module's weight (in place).
    The product is computed on the CPU in float32, then cast to the weight's device and dtype."""
    modules, scale, merged = dict(model.named_modules()), alpha / rank, 0
    for name, a in state.items():
        if not name.endswith(".lora_a"):
            continue
        key = name.removesuffix(".lora_a")
        b = state[key + ".lora_b"]
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"{key}: LoRA rank differs from config ({tuple(a.shape)}, {tuple(b.shape)}, rank {rank})")
        weight = modules[key].weight
        delta = b.float() @ a.float() * scale
        if weight.shape != delta.shape:
            raise ValueError(f"{key}: LoRA shape {tuple(delta.shape)} does not match the weight {tuple(weight.shape)}")
        weight.add_(delta.to(weight))
        merged += 1
    if not merged:
        raise ValueError("No LoRA pairs found to merge")
    return merged
