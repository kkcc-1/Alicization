"""pipecat smart-turn v3 (ONNX): end-of-turn completeness on the last <=8 s of 16 kHz audio.

Feature extraction mirrors the reference implementation: Whisper 80-mel log spectrogram over an
8 s window, left-padded with silence. Threads are kept low so the CPU stays available for the
80 ms controller tick.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
WINDOW_SAMPLES = SAMPLE_RATE * 8


class SmartTurn:
    def __init__(self, onnx_path: str, threads: int = 4):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self._fe = WhisperFeatureExtractor(feature_size=80, chunk_length=8)

    def features(self, audio16k: np.ndarray) -> np.ndarray:
        a = audio16k[-WINDOW_SAMPLES:].astype(np.float32)
        if len(a) < WINDOW_SAMPLES:
            a = np.concatenate([np.zeros(WINDOW_SAMPLES - len(a), dtype=np.float32), a])
        f = self._fe(a, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="max_length",
                     max_length=WINDOW_SAMPLES, truncation=True, do_normalize=True)["input_features"]
        return np.ascontiguousarray(f, dtype=np.float32)

    def predict(self, audio16k: np.ndarray) -> float:
        """Probability that the user's turn is complete (the ONNX graph already applies sigmoid;
        the output tensor is named ``logits`` but lies in [0, 1], e.g. 0.99 for pure silence)."""
        out = self._sess.run(None, {self._input: self.features(audio16k)})
        return float(np.clip(np.ravel(out[0])[0], 0.0, 1.0))


_FE = None


def whisper_features(audio16k: np.ndarray) -> np.ndarray:
    """The smart-turn input (Whisper 80-mel over the last 8 s, left-padded) without a session (turn/acoustic.py)."""
    global _FE
    if _FE is None:
        from transformers import WhisperFeatureExtractor
        _FE = WhisperFeatureExtractor(feature_size=80, chunk_length=8)
    a = np.asarray(audio16k, np.float32)[-WINDOW_SAMPLES:]
    if len(a) < WINDOW_SAMPLES:
        a = np.concatenate([np.zeros(WINDOW_SAMPLES - len(a), dtype=np.float32), a])
    f = _FE(a, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="max_length", max_length=WINDOW_SAMPLES,
            truncation=True, do_normalize=True)["input_features"]
    return np.ascontiguousarray(f, dtype=np.float32)
