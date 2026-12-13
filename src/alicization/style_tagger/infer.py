"""Inference wrapper used by the model-based Style Director."""

from __future__ import annotations

import torch

from alicization.style_tagger.model import EMOTIONS, EVENTS, INTENSITIES, load


class StyleTagger:
    def __init__(self, run_dir: str, device: str = "cpu", threads: int | None = None):
        if threads and device == "cpu":
            from alicization.torch_threads import configure_cpu_threads
            configure_cpu_threads(threads)
        self.model, self.tok, self.cfg = load(run_dir, device)
        self.device = device
        self.max_len = int(self.cfg.get("max_len", 64))

    @torch.no_grad()
    def predict(self, texts: list[str], event_threshold: float = 0.5) -> list[dict]:
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
        out = self.model(enc["input_ids"], enc["attention_mask"])
        pe = torch.softmax(out["emotion"].float(), -1).cpu()
        pi = torch.softmax(out["intensity"].float(), -1).cpu()
        pv = torch.sigmoid(out["events"].float()).cpu()
        res = []
        for k in range(len(texts)):
            emo_i = int(pe[k].argmax()); int_i = int(pi[k].argmax())
            res.append({
                "emotion": EMOTIONS[emo_i], "emotion_prob": float(pe[k][emo_i]),
                "intensity": INTENSITIES[int_i], "intensity_prob": float(pi[k][int_i]),
                "events": [EVENTS[j] for j in range(len(EVENTS)) if float(pv[k][j]) > event_threshold],
                "event_probs": {EVENTS[j]: round(float(pv[k][j]), 3) for j in range(len(EVENTS))},
            })
        return res
