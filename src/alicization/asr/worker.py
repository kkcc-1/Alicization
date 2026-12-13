"""ASR worker: ``transcribe`` and ``phrase`` over the understanding-worker IPC (``overlap`` role).

usage:
  python -m alicization.asr.worker --socket PATH \
      [--transcribe-backend qwen-vllm|qwen-hf|sensevoice] [--phrase-backend ...] \
      [--model QWEN3_ASR_DIR] [--sensevoice-model DIR] [--vllm-url http://127.0.0.1:19870] \
      [--language-default en] [--language-policy hint|auto]

Protocol (same framing and client as ``understand.client.UnderstandClient``):
  op=transcribe {audio_b64|audio_path, sample_rate, language?, max_new_tokens=160}
                -> {done, text, text_raw, language, cancelled, backend, timing}
  op=phrase     {audio_b64|audio_path, sample_rate, language?, max_new_tokens=16}  -> same shape
  op=confidence {audio_b64|audio_path, sample_rate, language?, max_new_tokens=160}
                -> {done, status, mean_logprob, n_tok, min_logprob, language, lang_tag_logprob, text, finish, timing}
  op=info       -> {done, ops, backends, language_default, language_policy}
  op=cancel / op=ping are handled by UdsServer. Any other op (``respond`` ...) gets an error frame.

``timing`` carries queued_ms, prep_ms, first_token_ms, total_ms, pieces, clause_ms, audio_s, and model_ms.
ASR output is not streamed, so first_token_ms == total_ms.

``language``: ja | zh | en | auto (missing -> --language-default). With --language-policy hint (default) a
concrete language is forced on the model; with ``auto`` the hint is ignored and the model detects the language.
A session whose input language is unknown should send ``auto``.

Scheduling: a backend that batches internally (qwen-vllm) runs every request at once; an in-process backend
(qwen-hf, sensevoice) has its own priority queue (phrase before transcribe) and runs one request at a time.
Different backends run in parallel, so routing ``phrase`` to a different backend than ``transcribe`` means a
phrase never waits behind a long transcription.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import heapq
import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alicization.asr.backends import AsrOutput, Backend, build_backend
from alicization.asr.text import normalize_hint
from alicization.ipc.uds import RequestContext, UdsServer

log = logging.getLogger("asr_worker")

OPS = ("transcribe", "phrase")
PRIORITY = {"phrase": 1, "transcribe": 2}
DEFAULT_MAX_NEW = {"transcribe": 160, "phrase": 16}
MAX_AUDIO_S = 120.0


def load_audio(req: dict[str, Any]) -> np.ndarray:
    sr = int(req.get("sample_rate", 16000))
    if "audio_b64" in req:
        a = np.frombuffer(base64.b64decode(req["audio_b64"]), dtype="<i2").astype(np.float32) / 32767.0
    elif "audio_path" in req:
        import soundfile as sf

        a, sr = sf.read(req["audio_path"], dtype="float32")
        if a.ndim > 1:
            a = a.mean(axis=1)
    else:
        raise ValueError("audio_b64 or audio_path required")
    if sr != 16000:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, 16000)
        a = resample_poly(a, 16000 // g, sr // g).astype(np.float32)
    if len(a) > MAX_AUDIO_S * 16000:
        raise ValueError(f"audio longer than {MAX_AUDIO_S:.0f} s")
    return np.ascontiguousarray(a, dtype=np.float32)


@dataclass(order=True)
class _Job:
    priority: int
    seq: int
    fn: Any = field(compare=False)
    fut: asyncio.Future = field(compare=False)


class _PriorityRunner:
    """Runs coroutines for one serial backend, lowest priority value first (FIFO within a priority)."""

    def __init__(self) -> None:
        self._heap: list[_Job] = []
        self._seq = itertools.count()
        self._wake = asyncio.Event()
        self._task = asyncio.create_task(self._loop())

    async def submit(self, priority: int, fn) -> Any:
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, _Job(priority, next(self._seq), fn, fut))
        self._wake.set()
        return await fut

    async def _loop(self) -> None:
        while True:
            if not self._heap:
                self._wake.clear()
                await self._wake.wait()
                continue
            job = heapq.heappop(self._heap)
            if job.fut.cancelled():
                continue
            try:
                res = await job.fn()
            except Exception as e:  # noqa: BLE001
                if not job.fut.done():
                    job.fut.set_exception(e)
                continue
            if not job.fut.done():
                job.fut.set_result(res)


class AsrService:
    def __init__(self, backends: dict[str, Backend], language_default: str = "ja", language_policy: str = "hint"):
        self.routes = backends                         # op -> backend
        self.language_default = language_default
        self.language_policy = language_policy
        self._runners: dict[int, _PriorityRunner] = {}

    def _runner(self, b: Backend) -> _PriorityRunner | None:
        if b.concurrent:
            return None
        if id(b) not in self._runners:
            self._runners[id(b)] = _PriorityRunner()
        return self._runners[id(b)]

    def language_for(self, req: dict[str, Any]) -> str:
        hint = normalize_hint(req.get("language"), self.language_default)
        return "auto" if self.language_policy == "auto" else hint

    async def handle(self, ctx: RequestContext) -> None:
        req = ctx.req
        op = req.get("op")
        if op == "info":
            await ctx.done(ops=list(OPS), backends={k: v.name for k, v in self.routes.items()},
                           language_default=self.language_default, language_policy=self.language_policy)
            return
        if op == "confidence":
            await self.confidence(ctx)
            return
        if op not in OPS:
            await ctx.fail(f"unsupported op {op!r}: this is an ASR worker (ops: transcribe, phrase, info, cancel, ping)")
            return
        t_start = time.monotonic()
        backend = self.routes[op]
        audio = load_audio(req)
        lang = self.language_for(req)
        max_new = int(req.get("max_new_tokens") or DEFAULT_MAX_NEW[op])
        t_prep = time.monotonic()
        t_run: list[float] = []

        async def call() -> AsrOutput:
            t_run.append(time.monotonic())
            if ctx.cancelled.is_set():
                return AsrOutput("", cancelled=True)
            return await backend.run(audio, lang, max_new, ctx.cancelled)

        runner = self._runner(backend)
        out = await (runner.submit(PRIORITY[op], call) if runner is not None else call())
        t_end = time.monotonic()
        started = t_run[0] if t_run else t_end
        total = (t_end - t_start) * 1000
        cancelled = out.cancelled or ctx.cancelled.is_set()
        await ctx.done(text="" if cancelled else out.text, text_raw=out.text_raw, language=out.language,
                       cancelled=cancelled, backend=backend.name, **({"meta": out.meta} if out.meta else {}),
                       timing={"queued_ms": (started - t_prep) * 1000, "prep_ms": (t_prep - t_start) * 1000,
                               "first_token_ms": total, "total_ms": total, "model_ms": out.model_ms,
                               "pieces": 1 if out.text else 0, "clause_ms": [], "audio_s": len(audio) / 16000})


    async def confidence(self, ctx: RequestContext) -> None:
        req = ctx.req
        t_start = time.monotonic()
        lang = self.language_for(req)
        if lang != "auto":
            await ctx.done(status="skipped", reason="fixed_language", language_requested=lang, mean_logprob=None,
                           timing={"total_ms": (time.monotonic() - t_start) * 1000})
            return
        backend = self.routes["transcribe"]
        audio = load_audio(req)
        max_new = int(req.get("max_new_tokens") or DEFAULT_MAX_NEW["transcribe"])
        try:
            out = await backend.confidence(audio, max_new, ctx.cancelled)
        except Exception as e:  # noqa: BLE001 - reported, never raised into the caller's turn
            await ctx.done(status="error", error_detail=f"{type(e).__name__}: {e}"[:300], language_requested=lang,
                           mean_logprob=None, timing={"total_ms": (time.monotonic() - t_start) * 1000})
            return
        model_ms = out.pop("model_ms", None)
        await ctx.done(**out, language_requested=lang, backend=backend.name,
                       timing={"total_ms": (time.monotonic() - t_start) * 1000, "model_ms": model_ms,
                               "audio_s": len(audio) / 16000})


async def serve(args: argparse.Namespace) -> None:
    built: dict[str, Backend] = {}

    def get(spec: str) -> Backend:
        if spec not in built:
            built[spec] = build_backend(spec, qwen_model=args.model, sensevoice_model=args.sensevoice_model,
                                        vllm_url=args.vllm_url, vllm_model=args.vllm_model, device=args.device)
        return built[spec]

    routes = {"transcribe": get(args.transcribe_backend), "phrase": get(args.phrase_backend)}
    if not args.no_warmup:
        t0 = time.time()
        for b in built.values():
            await b.warmup()
        log.info("warm-up done in %.1fs", time.time() - t0)
    svc = AsrService(routes, language_default=normalize_hint(args.language_default, "ja"),
                     language_policy=args.language_policy)
    server = UdsServer(args.socket, svc.handle)
    await server.start()
    log.info("listening on %s: transcribe=%s phrase=%s language_default=%s policy=%s", args.socket,
             routes["transcribe"].name, routes["phrase"].name, svc.language_default, svc.language_policy)
    await server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--socket", required=True)
    p.add_argument("--model", help="Qwen3-ASR model directory (qwen-hf)")
    p.add_argument("--sensevoice-model", help="SenseVoice-Small directory (sensevoice)")
    p.add_argument("--vllm-url", help="base URL of a vLLM server serving Qwen3-ASR (qwen-vllm)")
    p.add_argument("--vllm-model", default="qwen3-asr", help="served model name on the vLLM server")
    p.add_argument("--transcribe-backend", default="qwen-vllm", choices=["qwen-vllm", "qwen-hf", "sensevoice"])
    p.add_argument("--phrase-backend", default="qwen-vllm", choices=["qwen-vllm", "qwen-hf", "sensevoice"])
    p.add_argument("--language-default", default="ja", help="language when a request has none (ja|zh|en|auto)")
    p.add_argument("--language-policy", default="hint", choices=["hint", "auto"],
                   help="hint: force the requested language; auto: always let the model detect it")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-warmup", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        import torch

        torch.set_num_threads(args.threads)
    except ImportError:
        pass
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
