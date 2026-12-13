"""ASR backends behind the worker. Each backend turns 16 kHz mono float32 audio into text.

* ``qwen-vllm``   Qwen3-ASR-1.7B served by a vLLM OpenAI-compatible server (``/v1/audio/transcriptions``).
                  Continuous batching: requests from several sessions run concurrently, nothing queues
                  behind a long transcription. Cancellation closes the HTTP request (vLLM aborts it).
* ``qwen-hf``     Qwen3-ASR-1.7B in-process through the ``qwen-asr`` transformers backend. One sequence at a
                  time on the GPU; the worker's per-backend priority queue orders phrase before transcribe.
                  Cancellation stops ``generate`` within one decode step.
* ``sensevoice``  SenseVoice-Small (funasr), non-autoregressive, ~40 ms per clip regardless of length.

All backends return ``AsrOutput``. Heavy imports (torch, funasr, qwen_asr, httpx) happen in the constructors so
this module can be imported anywhere.
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alicization.asr.text import QWEN_LANG, SENSEVOICE_LANG, normalize_hint, parse_sensevoice, qwen_language_code
from alicization.net_utils import httpx_trust_env

log = logging.getLogger("asr.backends")

_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[㐀-鿿]")
_LATIN = re.compile(r"[A-Za-z]")


def guess_language(text: str) -> str:
    """Script-based language guess for backends that do not report one (kana > han > latin)."""
    if _KANA.search(text):
        return "ja"
    if _HAN.search(text):
        return "zh"
    if _LATIN.search(text):
        return "en"
    return ""


@dataclass
class AsrOutput:
    text: str
    text_raw: str = ""
    language: str = ""                 # detected (or forced) language code, "" if unknown / silence
    cancelled: bool = False
    model_ms: float = 0.0              # time inside the model call
    meta: dict[str, Any] = field(default_factory=dict)
    completion_tokens: int | None = None


class Backend:
    name = "base"
    concurrent = False                 # True: the worker may run requests in parallel (no queue)

    async def run(self, audio: np.ndarray, language: str, max_new_tokens: int, cancel: asyncio.Event) -> AsrOutput:
        raise NotImplementedError

    async def confidence(self, audio: np.ndarray, max_new_tokens: int, cancel: asyncio.Event) -> dict[str, Any]:
        """Text-token confidence of an ``auto`` transcription (asr/confidence.py); only qwen-vllm has one."""
        return {"status": "unsupported", "mean_logprob": None}

    async def warmup(self) -> None:
        rng = np.random.default_rng(0)
        for secs in (0.5, 1.0, 3.0, 8.0):
            a = (rng.standard_normal(int(16000 * secs)) * 0.01).astype(np.float32)
            for lang in ("ja", "auto"):
                await self.run(a, lang, 8, asyncio.Event())

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- Qwen3-ASR on a vLLM server
class QwenVllmBackend(Backend):
    name = "qwen-vllm"
    concurrent = True

    def __init__(self, base_url: str, model: str = "qwen3-asr", timeout_s: float = 30.0, max_concurrency: int = 32):
        import httpx

        self.url = base_url.rstrip("/") + "/v1/audio/transcriptions"
        self.chat_url = base_url.rstrip("/") + "/v1/chat/completions"     # confidence only (asr/confidence.py)
        self.tokenize_url = base_url.rstrip("/") + "/tokenize"
        self._template_ok: bool | None = None       # the server renders the transcription prompt (checked once)
        self._template_checked_at = 0.0
        self.model = model
        self._client = httpx.AsyncClient(timeout=timeout_s, limits=httpx.Limits(max_connections=max_concurrency),
                                         trust_env=httpx_trust_env(base_url))
        self._sem = asyncio.Semaphore(max_concurrency)

    @staticmethod
    def _wav(audio: np.ndarray) -> bytes:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, np.clip(audio, -1.0, 1.0), 16000, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    async def run(self, audio, language, max_new_tokens, cancel):
        lang = normalize_hint(language)
        form = {"model": self.model, "temperature": "0", "max_completion_tokens": str(int(max_new_tokens)),
                "response_format": "json"}
        if lang != "auto":
            form["language"] = lang
        files = {"file": ("audio.wav", self._wav(audio), "audio/wav")}
        async with self._sem:
            if cancel.is_set():
                return AsrOutput("", cancelled=True)
            t0 = time.monotonic()
            post = asyncio.ensure_future(self._client.post(self.url, data=form, files=files))
            stop = asyncio.ensure_future(cancel.wait())
            try:
                done, _ = await asyncio.wait({post, stop}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                stop.cancel()
            if post not in done:
                post.cancel()      # closes the connection; vLLM aborts the request
                return AsrOutput("", cancelled=True, model_ms=(time.monotonic() - t0) * 1000)
            r = post.result()
            ms = (time.monotonic() - t0) * 1000
        if r.status_code != 200:
            raise RuntimeError(f"vLLM {r.status_code}: {r.text[:300]}")
        payload = r.json()
        text = (payload.get("text") or "").strip()
        usage = payload.get("usage")
        ctok = int(usage["completion_tokens"]) if isinstance(usage, dict) and usage.get("completion_tokens") is not None else None
        return AsrOutput(text=text, text_raw=text, language=lang if lang != "auto" else guess_language(text),
                         model_ms=ms, completion_tokens=ctok)

    async def confidence(self, audio, max_new_tokens, cancel):
        """controller.addressee.asr_conf: the same audio once more through the chat endpoint with logprobs (the
        server needs ``--chat-template configs/asr/qwen3_asr_chat_template.jinja``). Always ``auto``. Returns the
        features of asr/confidence.py plus ``status`` (ok | cancelled) and ``model_ms``; raises on an HTTP error."""
        from alicization.asr.confidence import chat_body, features

        if not await self._template_check():
            return {"status": "bad_template", "mean_logprob": None}
        body = chat_body(self._wav(audio), self.model, max_new_tokens)
        async with self._sem:
            if cancel.is_set():
                return {"status": "cancelled", "mean_logprob": None}
            t0 = time.monotonic()
            post = asyncio.ensure_future(self._client.post(self.chat_url, json=body))
            stop = asyncio.ensure_future(cancel.wait())
            try:
                done, _ = await asyncio.wait({post, stop}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                stop.cancel()
            if post not in done:
                post.cancel()
                return {"status": "cancelled", "mean_logprob": None, "model_ms": (time.monotonic() - t0) * 1000}
            r = post.result()
            ms = (time.monotonic() - t0) * 1000
        if r.status_code != 200:
            raise RuntimeError(f"vLLM chat {r.status_code}: {r.text[:300]}")
        return {"status": "ok", **features(r.json()), "model_ms": ms}

    async def _template_check(self) -> bool:
        """The chat endpoint renders the transcription prompt (server started with --chat-template
        configs/asr/qwen3_asr_chat_template.jinja). Checked once; a failed check is retried after 60 s."""
        if self._template_ok or (self._template_ok is False and time.monotonic() - self._template_checked_at < 60):
            return bool(self._template_ok)
        from alicization.asr.confidence import template_probe

        chat, plain = template_probe(self.model)
        try:
            a = await self._client.post(self.tokenize_url, json=chat)
            b = await self._client.post(self.tokenize_url, json=plain)
            ok = a.status_code == 200 and b.status_code == 200 and a.json().get("tokens") == b.json().get("tokens")
            if not ok:
                log.error("confidence: the ASR server's chat template is not the transcription prompt (start vLLM with "
                          "--chat-template configs/asr/qwen3_asr_chat_template.jinja): %s / %s", a.text[:200], b.text[:200])
        except Exception as e:  # noqa: BLE001
            log.error("confidence: chat template check failed: %s", e)
            ok = False
        self._template_ok, self._template_checked_at = ok, time.monotonic()
        return ok

    def close(self) -> None:
        try:
            asyncio.get_event_loop().create_task(self._client.aclose())
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- Qwen3-ASR in-process (transformers)
class _CancelCriteria:
    def __init__(self, ev: asyncio.Event):
        self.ev = ev

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        return torch.full((input_ids.shape[0],), self.ev.is_set(), dtype=torch.bool, device=input_ids.device)


class QwenHfBackend(Backend):
    name = "qwen-hf"

    def __init__(self, model_dir: str, device: str = "cuda:0", dtype: str = "bfloat16"):
        import torch
        from qwen_asr import Qwen3ASRModel

        t0 = time.time()
        self.torch = torch
        self.m = Qwen3ASRModel.from_pretrained(model_dir, dtype=getattr(torch, dtype), device_map=device,
                                               max_new_tokens=256)
        log.info("qwen-hf loaded in %.1fs", time.time() - t0)
        self._lock = threading.Lock()

    def _infer(self, audio: np.ndarray, lang: str, max_new_tokens: int, cancel: asyncio.Event) -> AsrOutput:
        from qwen_asr.inference.utils import parse_asr_output
        from transformers import StoppingCriteriaList

        m = self.m
        forced = QWEN_LANG.get(lang) if lang != "auto" else None
        prompt = m._build_text_prompt(context="", force_language=forced)
        with self._lock, self.torch.inference_mode():
            t0 = time.monotonic()
            inputs = m.processor(text=[prompt], audio=[audio], return_tensors="pt", padding=True)
            inputs = inputs.to(m.model.device).to(m.model.dtype)
            # Without a forced language the model first writes "language Xxx<asr_text>" (~4 tokens).
            budget = int(max_new_tokens) + (0 if forced else 6)
            out = m.model.generate(**inputs, max_new_tokens=budget,
                                   stopping_criteria=StoppingCriteriaList([_CancelCriteria(cancel)]))
            gen_ids = out.sequences[:, inputs["input_ids"].shape[1]:]
            ctok = int(gen_ids.shape[1])
            raw = m.processor.batch_decode(gen_ids, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]
            ms = (time.monotonic() - t0) * 1000
        lang_name, text = parse_asr_output(raw, user_language=forced)
        return AsrOutput(text=text.strip(), text_raw=raw, language=qwen_language_code(lang_name) or guess_language(text),
                         cancelled=cancel.is_set(), model_ms=ms, completion_tokens=ctok)

    async def run(self, audio, language, max_new_tokens, cancel):
        lang = normalize_hint(language)
        return await asyncio.get_running_loop().run_in_executor(None, self._infer, audio, lang, max_new_tokens, cancel)


# ---------------------------------------------------------------- SenseVoice-Small (funasr)
class SenseVoiceBackend(Backend):
    name = "sensevoice"

    def __init__(self, model_dir: str, device: str = "cuda:0", use_itn: bool = True):
        from funasr import AutoModel

        t0 = time.time()
        # disable_update: never reach the network; the model directory is only read.
        self.m = AutoModel(model=model_dir, device=device, disable_update=True, disable_log=True)
        self.use_itn = use_itn
        self._lock = threading.Lock()
        log.info("sensevoice loaded in %.1fs", time.time() - t0)

    def _infer(self, audio: np.ndarray, lang: str, cancel: asyncio.Event) -> AsrOutput:
        if cancel.is_set():
            return AsrOutput("", cancelled=True)
        with self._lock:
            t0 = time.monotonic()
            raw = self.m.generate(input=audio, language=SENSEVOICE_LANG.get(lang, "auto"), use_itn=self.use_itn,
                                  disable_pbar=True)[0]["text"]
            ms = (time.monotonic() - t0) * 1000
        det, text, meta = parse_sensevoice(raw)
        return AsrOutput(text=text, text_raw=raw, language=det or guess_language(text), model_ms=ms, meta=meta)

    async def run(self, audio, language, max_new_tokens, cancel):
        lang = normalize_hint(language)
        return await asyncio.get_running_loop().run_in_executor(None, self._infer, audio, lang, cancel)


def build_backend(spec: str, *, qwen_model: str | None, sensevoice_model: str | None, vllm_url: str | None,
                  vllm_model: str, device: str) -> Backend:
    if spec == "qwen-vllm":
        if not vllm_url:
            raise ValueError("qwen-vllm needs --vllm-url")
        return QwenVllmBackend(vllm_url, vllm_model)
    if spec == "qwen-hf":
        if not qwen_model:
            raise ValueError("qwen-hf needs --model")
        return QwenHfBackend(qwen_model, device=device)
    if spec == "sensevoice":
        if not sensevoice_model:
            raise ValueError("sensevoice needs --sensevoice-model")
        return SenseVoiceBackend(sensevoice_model, device=device)
    raise ValueError(f"unknown backend {spec!r}")
