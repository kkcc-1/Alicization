"""Acoustic end-of-utterance evidence fused with the text classifier (W10, internal architecture).

Model (JSON, trained by ``train/pause_models.py export-acoustic``): standardised features -> logistic regression
``p_ac``; then ``p = sigmoid(a*logit(p_text) + b*logit(p_ac) + c*logit(p_text)*logit(p_ac) + d)``.
Features: ``turn/prosody.py`` (24) and, for featset ``pros+pool``, the attention-pooled encoder state of smart-turn
v3.2 (384-d; needs the ONNX copy with the extra output, ``train/pause_feats.py export-smart-turn``).

Runtime cost on CPU: prosody ~3 ms, smart-turn embedding ~25-40 ms (2 threads); run it in a thread next to the ASR
probe request. Any failure -> ``None`` and the controller keeps the text probability.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np

from alicization.turn import prosody


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class AcousticEOU:
    def __init__(self, model: dict[str, Any], onnx_path: str | None = None, threads: int = 2):
        self.m = model
        self.featset = model["featset"]
        self.mean = np.asarray(model["mean"], np.float64)
        self.scale = np.asarray(model["scale"], np.float64)
        self.coef = np.asarray(model["coef"], np.float64)
        self.intercept = float(model["intercept"])
        self.fuse = model["fuse"]
        self._sess = None
        self._fe = None
        if "pool" in self.featset:
            path = onnx_path or model.get("onnx")
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"smart-turn embedding model not found: {path}")
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            self._in = self._sess.get_inputs()[0].name

    @classmethod
    def load(cls, path: str, onnx_path: str | None = None, threads: int = 2) -> "AcousticEOU":
        from alicization.turn.textclf import resolve_model_path
        with open(resolve_model_path(path), encoding="utf-8") as f:
            return cls(json.load(f), onnx_path, threads)

    def _segment(self, audio: np.ndarray) -> np.ndarray:
        # identical to training (train/pause_feats.segment): speech up to the last voiced frame + 0.2 s of zeros
        y = np.asarray(audio, np.float32)
        y = y[: prosody.last_voiced_index(y)]
        return np.concatenate([y, np.zeros(3200, np.float32)])

    def _pool(self, seg: np.ndarray) -> np.ndarray:
        from alicization.turn.smart_turn import whisper_features
        f = whisper_features(seg)
        outs = self._sess.run(["sum_1"], {self._in: f})
        return np.ravel(outs[0]).astype(np.float64)

    def p_acoustic(self, audio: np.ndarray) -> float:
        seg = self._segment(audio)
        parts = []
        for f in self.featset.split("+"):
            if f == "pros":
                parts.append(prosody.features(seg).astype(np.float64))
            elif f == "pool":
                parts.append(self._pool(seg))
            else:
                raise ValueError(f"featset part {f!r} not supported at runtime")
        x = (np.concatenate(parts) - self.mean) / self.scale
        z = float(x @ self.coef + self.intercept)
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def fused(self, p_text: float, p_ac: float) -> float:
        a, b, c = self.fuse["coef"]
        lt, la = _logit(p_text), _logit(p_ac)
        z = a * lt + b * la + c * lt * la + self.fuse["bias"]
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
