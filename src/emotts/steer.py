"""Emotion intensity: direction vectors added to the slow transformer's residual stream while generating.

For each emotion the package ships one vector per steered layer (model/intensity.safetensors, keys "joy.22"): the mean
difference between the residual activation of the last prompt token with and without the emotion tag over training
prompts. At every generated frame the hooked layers replace the activation of the last position by
    h <- renorm(h + alpha * ||h||_mean * v / ||v||)
(renorm = rescaled to the original norm), so alpha is in units of the layer's mean activation norm: 0 is the plain
tagged line, alpha < 0 weakens the emotion, alpha > 0 strengthens it. config.json "intensity" maps the level names
(weakest / weak / default / strong) to an alpha per emotion. Numeric inputs use the inclusive weakest-to-strong range.
"""
import math
from numbers import Real

import torch

LEVELS = ("weakest", "weak", "default", "strong")


def parse_intensity(intensity):
    """Resolve a preset name or a finite numeric input without quantizing it to a preset."""
    if intensity is None:
        return None
    if isinstance(intensity, str):
        intensity = intensity.strip()
        if intensity in LEVELS:
            return intensity
    if isinstance(intensity, bool) or not isinstance(intensity, (str, Real)):
        raise ValueError(f"intensity must be one of {LEVELS} or a finite number, not {intensity!r}")
    try:
        alpha = float(intensity)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"intensity must be one of {LEVELS} or a finite number, not {intensity!r}") from None
    if not math.isfinite(alpha):
        raise ValueError("intensity must be finite (NaN and infinity are not allowed)")
    return alpha


def validate_levels(cfg, emotions):
    """Validate configurable presets before loading weights; endpoints also define numeric bounds."""
    if cfg is None:
        return
    levels = cfg.get("levels") if isinstance(cfg, dict) else None
    if not isinstance(levels, dict) or not levels:
        raise ValueError("config.json intensity.levels must be a nonempty emotion-to-presets object")
    for emotion, table in levels.items():
        if emotion not in emotions or not isinstance(table, dict) or set(table) != set(LEVELS):
            raise ValueError(f"config.json intensity.levels[{emotion!r}] must define exactly {LEVELS} for a supported emotion")
        values = [parse_intensity(table[name]) for name in LEVELS]
        if any(not isinstance(table[name], Real) or isinstance(table[name], bool) for name in LEVELS):
            raise ValueError(f"config.json intensity.levels[{emotion!r}] must contain finite numbers")
        if values[2] != 0.0 or not all(a < b for a, b in zip(values, values[1:])):
            raise ValueError(f"config.json intensity.levels[{emotion!r}] requires weakest < weak < default=0 < strong")


def renorm(h_new, h_ref):
    n_new = h_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return h_new * (h_ref.norm(dim=-1, keepdim=True) / n_new)


def load_vectors(path, layers, act_norm, emotions):
    """{emotion: {layer: v / ||v|| * act_norm[layer]}} from the safetensors file (keys "<emotion>.<layer>")."""
    from safetensors.torch import load_file
    raw = load_file(str(path))
    out = {}
    for e in emotions:
        out[e] = {}
        for i in layers:
            key = f"{e}.{i}"
            if key not in raw:
                raise ValueError(f"intensity vectors: missing {key}")
            v = raw[key].float()
            out[e][int(i)] = v / (v.norm() + 1e-6) * float(act_norm[str(i)])
    return out


def level_alpha(cfg, emotion, intensity):
    """Resolve a preset or use an in-range float directly; zero also works without an intensity configuration."""
    intensity = parse_intensity(intensity)
    if intensity is None or intensity == "default" or intensity == 0.0:
        return 0.0
    if cfg is None:
        raise ValueError("this model has no intensity control")
    levels = cfg["levels"].get(emotion)
    if not levels:
        raise ValueError(f"intensity needs a whole-line emotion with levels ({sorted(cfg['levels'])})")
    alpha = float(levels[intensity]) if isinstance(intensity, str) else intensity
    lower, upper = float(levels["weakest"]), float(levels["strong"])
    if not lower <= alpha <= upper:
        raise ValueError(f"intensity alpha {alpha:g} is outside [{lower:g}, {upper:g}] for {emotion}")
    return alpha


class Steering:
    """Forward hooks on model.layers[i]; inactive until set(), clear() after the line."""

    def __init__(self, model, vectors, layers):
        self.vectors, self.layers = vectors, [int(i) for i in layers]
        self.current, self.alpha = None, 0.0
        self.hooks = [model.layers[i].register_forward_hook(self._hook(i)) for i in self.layers]

    def _hook(self, idx):
        def fn(module, args, out):
            if self.current is None or self.alpha == 0.0 or idx not in self.current:
                return None
            h = out[:, -1:]
            v = self.current[idx].to(out.device, out.dtype)
            return torch.cat((out[:, :-1], renorm(h + self.alpha * v, h)), dim=1)
        return fn

    def set(self, emotion, alpha):
        self.current, self.alpha = self.vectors[emotion], float(alpha)

    def clear(self):
        self.current, self.alpha = None, 0.0

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []
