"""Multi-head text classifier: one encoder (XLM-R by default), three heads (emotion / intensity / events)."""

from __future__ import annotations

import json
import os

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

DEFAULT_STYLE_TAGGER_REPO = "kkcc-x/Alice-Live:style-tagger"

EMOTIONS = ("neutral", "joy", "anger", "sadness", "surprise")
INTENSITIES = ("none", "low", "medium", "high")
EVENTS = ("laugh", "sigh", "cry")


def _is_hf_offline() -> bool:
    raw = os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE") or ""
    return raw.strip().lower() in ("1", "on", "yes", "true")


def _parse_hf_spec(ref: str) -> tuple[str, str | None] | None:
    s = ref.strip()
    if not s or s.startswith(("/", ".", "~")) or "\\" in s:
        return None
    if ":" in s:
        repo, sub = s.split(":", 1)
        sub = sub.strip().strip("/")
        parts = repo.strip().split("/")
        if len(parts) == 2 and all(parts) and sub:
            return repo.strip(), sub
        return None
    parts = s.split("/")
    if len(parts) == 2 and all(parts):
        return s, None
    return None


def _pick_tagger_dir(root: str, preferred_sub: str | None = None) -> str | None:
    if preferred_sub:
        cand = os.path.join(root, preferred_sub)
        if os.path.isfile(os.path.join(cand, "tagger_config.json")):
            return cand
    if os.path.isfile(os.path.join(root, "style-tagger", "tagger_config.json")):
        return os.path.join(root, "style-tagger")
    if os.path.isfile(os.path.join(root, "tagger_config.json")):
        return root
    return None


def resolve_tagger_dir(run_dir: str | None) -> str:
    """Resolve a local checkpoint directory or download a Hugging Face repo spec (default: kkcc-x/Alice-Live:style-tagger)."""
    ref = (run_dir or "").strip() or DEFAULT_STYLE_TAGGER_REPO
    expanded = os.path.expanduser(ref)
    if os.path.isdir(expanded):
        picked = _pick_tagger_dir(expanded)
        if picked is not None:
            return picked
        raise FileNotFoundError(f"tagger_config.json not found under local directory: {ref}")
    parsed = _parse_hf_spec(ref)
    if parsed is None:
        raise FileNotFoundError(f"Style tagger directory not found: {ref}")
    repo_id, sub = parsed
    from huggingface_hub import snapshot_download

    target_sub = sub or "style-tagger"
    patterns = [f"{target_sub}/*", "config.json", "LICENSE*", "NOTICE"] if sub else [f"{target_sub}/*", "*.json", "*.safetensors", "LICENSE*", "NOTICE"]
    snap = snapshot_download(repo_id=repo_id, allow_patterns=patterns, local_files_only=_is_hf_offline())
    picked = _pick_tagger_dir(snap, preferred_sub=target_sub)
    if picked is None:
        raise FileNotFoundError(f"tagger_config.json not found in snapshot {snap} (ref={ref})")
    return picked


class StyleTaggerModel(nn.Module):
    def __init__(self, base: str | None = None, dropout: float = 0.1, encoder_config_path: str | None = None):
        super().__init__()
        if encoder_config_path and os.path.isfile(encoder_config_path):
            enc_cfg = AutoConfig.from_pretrained(encoder_config_path, local_files_only=True)
            self.encoder = AutoModel.from_config(enc_cfg)
        else:
            if not base:
                raise ValueError("StyleTaggerModel requires either `encoder_config_path` or `base`")
            self.encoder = AutoModel.from_pretrained(base, local_files_only=_is_hf_offline())
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.emotion = nn.Linear(h, len(EMOTIONS))
        self.intensity = nn.Linear(h, len(INTENSITIES))
        self.events = nn.Linear(h, len(EVENTS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # mean pooling over real tokens is more robust than <s> alone for short Japanese lines
        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        pooled = self.drop(pooled)
        return {"emotion": self.emotion(pooled), "intensity": self.intensity(pooled), "events": self.events(pooled)}


def save(model: StyleTaggerModel, tokenizer, out_dir: str, meta: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    enc_cfg_file = "encoder_config.json"
    model.encoder.config.to_json_file(os.path.join(out_dir, enc_cfg_file))
    try:
        from safetensors.torch import save_file

        weights_file = "model.safetensors"
        clean_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(clean_sd, os.path.join(out_dir, weights_file), metadata={"format": "pt"})
    except ImportError:
        weights_file = "model.pt"
        torch.save(model.state_dict(), os.path.join(out_dir, weights_file))
    tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "tagger_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "emotions": EMOTIONS,
                "intensities": INTENSITIES,
                "events": EVENTS,
                "encoder_config": enc_cfg_file,
                "weights_file": weights_file,
                **meta,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def _load_state_dict(resolved_dir: str, cfg: dict) -> dict[str, torch.Tensor]:
    candidates = []
    if cfg.get("weights_file"):
        candidates.append(cfg["weights_file"])
    candidates.extend(("model.safetensors", "model.pt"))
    seen: set[str] = set()
    for fname in candidates:
        if fname in seen:
            continue
        seen.add(fname)
        path = os.path.join(resolved_dir, fname)
        if not os.path.isfile(path):
            continue
        if fname.endswith(".safetensors"):
            from safetensors.torch import load_file

            return load_file(path, device="cpu")
        return torch.load(path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No model.safetensors or model.pt found in {resolved_dir}")


def load(run_dir: str | None = None, device: str = "cpu") -> tuple[StyleTaggerModel, object, dict]:
    resolved = resolve_tagger_dir(run_dir)
    with open(os.path.join(resolved, "tagger_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    enc_cfg_name = cfg.get("encoder_config") or "encoder_config.json"
    enc_cfg_path = os.path.join(resolved, enc_cfg_name)
    model = StyleTaggerModel(
        base=cfg.get("base"),
        encoder_config_path=enc_cfg_path if os.path.isfile(enc_cfg_path) else None,
    )
    model.load_state_dict(_load_state_dict(resolved, cfg), strict=True)
    model.to(device).eval()
    return model, tok, cfg
