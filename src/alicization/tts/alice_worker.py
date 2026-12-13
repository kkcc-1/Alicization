"""Streaming TTS worker (Fish S2-Pro base-only). Streams 44.1 kHz PCM16 over UDS with per-chunk timing.

Uses the first-party ``emotts`` package (``src/emotts``) together with the vendored Fish Audio ``fish_speech`` inference subset under ``third_party/fish_speech`` (overrideable via
``--code-dir`` / ``ALICE_TTS_CODE_DIR``) and loads stock Fish S2-Pro base weights (``--base-dir`` /
``FISH_S2PRO_DIR``, or Hugging Face ``fishaudio/s2-pro`` at a pinned revision). Supports:
  * chunk ramp (e.g. 5, 10, 20... codec frames) for a fast first chunk,
  * cumulative waveform cropping with a source-sample cursor emitting only new samples,
  * prompt cancellation (closing the frame generator restores KV caches),
  * ``--fast-ar`` CUDA-graph AR loop with KV window and prompt-prefix reuse,
  * ``--codec-stream`` incremental codec decode with conv context.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from alicization.audio import f32_to_pcm16
from alicization.ipc.framing import FLAG_CLAUSE_END, FLAG_FINAL, PcmFrame
from alicization.ipc.uds import RequestContext, UdsServer

log = logging.getLogger("alice_tts_worker")
SR = 44100
SAMPLES_PER_FRAME = 2048
DEFAULT_RAMP = (5, 10, 20)
DEFAULT_FISH_S2PRO_REPO = "fishaudio/s2-pro"
DEFAULT_FISH_S2PRO_REVISION = "1de9996b6be38b745688de084d87a5633f714e4e"
# Free-form tag of the base-only voice: lowercase English words (e.g., "[excited]")
FREE_TAG_RE = re.compile(r"\[([a-z][a-z ,'-]{0,40})\]")


def default_emotts_code_dir() -> Path:
    """Return the first-party ``src/`` directory (``emotts``) alongside ``third_party/fish_speech`` directory bundled in this repository."""
    return Path(__file__).resolve().parents[3] / "src"


def _looks_like_hf_repo_id(value: str) -> bool:
    s = value.strip()
    if not s or s.startswith(("/", ".", "~")) or "\\" in s:
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(part) for part in parts)


def _pick_local_model_dir(path: Path) -> Path | None:
    if (path / "config.json").is_file():
        return path
    if (path / "model" / "config.json").is_file():
        return path / "model"
    return None


def resolve_code_dir(code_dir: str | os.PathLike[str] | None = None) -> str:
    """Resolve the ``emotts`` + ``fish_speech`` source root.

    Order: explicit ``code_dir`` -> existing ``ALICE_TTS_CODE_DIR`` -> first-party ``src/emotts``
    (relative to this package or current working directory) -> already-importable ``emotts`` package.
    """
    if code_dir is not None and str(code_dir).strip() != "":
        p = Path(str(code_dir).strip())
        if not (p / "emotts").is_dir():
            raise FileNotFoundError(f"emotts package not found under code_dir={p}")
        return str(p)
    env_dir = (os.environ.get("ALICE_TTS_CODE_DIR") or "").strip()
    if env_dir:
        p = Path(env_dir)
        if (p / "emotts").is_dir():
            return str(p)
        log.warning("ALICE_TTS_CODE_DIR=%s has no emotts/ directory; falling back to first-party src/emotts", p)
    for candidate in (default_emotts_code_dir(), Path.cwd() / "src"):
        if (candidate / "emotts").is_dir():
            return str(candidate)
    spec = importlib.util.find_spec("emotts")
    if spec is not None and spec.submodule_search_locations:
        return str(Path(next(iter(spec.submodule_search_locations))).resolve().parent)
    raise FileNotFoundError(
        f"First-party emotts package not found at {default_emotts_code_dir()}; pass --code-dir or set ALICE_TTS_CODE_DIR"
    )


def resolve_model_dir(model_dir: str | os.PathLike[str] | None = None) -> str:
    """Adapter/LoRA model resolution is disabled in the base-only customer-service branch."""
    raise RuntimeError("Customer-service branch uses stock fishaudio/s2-pro in --base-only mode; LoRA adapters are not used.")


def resolve_base_dir(base_dir: str | os.PathLike[str] | None = None,
                     model_dir: str | os.PathLike[str] | None = None) -> str:
    """Resolve the Fish S2-Pro base model directory.

    Accepts a local directory, a Hugging Face repo ID, or ``None`` (checks ``FISH_S2PRO_DIR`` if present on disk,
    otherwise reads ``base_model`` / ``base_revision`` from ``<model_dir>/config.json`` and downloads/reuses it from
    the Hugging Face cache).
    """
    explicit = base_dir is not None and str(base_dir).strip() != ""
    if explicit:
        raw = str(base_dir).strip()
        p = Path(raw)
        if (p / "config.json").is_file():
            return str(p)
        if not p.exists() and _looks_like_hf_repo_id(raw):
            from huggingface_hub import snapshot_download

            rev = (os.environ.get("FISH_S2PRO_REVISION") or "").strip() or (
                DEFAULT_FISH_S2PRO_REVISION if raw == DEFAULT_FISH_S2PRO_REPO else None
            )
            log.info("fetching Fish S2-Pro base model from Hugging Face: %s@%s", raw, (rev or "main")[:8])
            return str(Path(snapshot_download(
                raw,
                revision=rev,
                allow_patterns=["*.json", "*.safetensors", "*.jinja", "codec.pth"],
            )))
        raise FileNotFoundError(f"Fish S2-Pro base model not found at {p}")

    env_base = (os.environ.get("FISH_S2PRO_DIR") or "").strip()
    if env_base:
        p = Path(env_base)
        if (p / "config.json").is_file():
            return str(p)
        log.warning("FISH_S2PRO_DIR=%s does not contain config.json; falling back to Hugging Face", p)

    base_repo = DEFAULT_FISH_S2PRO_REPO
    base_rev: str | None = (os.environ.get("FISH_S2PRO_REVISION") or "").strip() or None
    if model_dir:
        cfg_path = Path(model_dir) / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            base_repo = cfg.get("base_model") or base_repo
            base_rev = cfg.get("base_revision") or base_rev
    if base_rev is None and base_repo == DEFAULT_FISH_S2PRO_REPO:
        base_rev = DEFAULT_FISH_S2PRO_REVISION

    from huggingface_hub import snapshot_download

    log.info("fetching %s@%s from Hugging Face (first run downloads ~11 GB)",
             base_repo, (base_rev or "main")[:8])
    return str(Path(snapshot_download(
        base_repo,
        revision=base_rev,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "codec.pth"],
    )))


class AliceTTS:
    def __init__(self, code_dir: str | None = None, model_dir: str | None = None,
                 base_dir: str | None = None, device: str = "cuda:0", base_only: bool = True):
        resolved_code_dir = resolve_code_dir(code_dir)
        self.base_only = True
        resolved_base_dir = resolve_base_dir(base_dir, None)
        if not sys.path or sys.path[0] != resolved_code_dir:
            sys.path.insert(0, resolved_code_dir)
        _fs_dir = Path(__file__).resolve().parents[3] / "third_party" / "fish_speech"
        if (_fs_dir / "fish_speech").is_dir() and str(_fs_dir) not in sys.path:
            sys.path.insert(1, str(_fs_dir))
        from emotts.engine import EmotionTTS  # type: ignore

        t0 = time.time()
        self.engine = EmotionTTS(
            None,
            base_model=resolved_base_dir,
            device=device,
            base_only=True,
        )
        self.device = device
        self.base_dir = resolved_base_dir
        log.info("Alice-TTS loaded in %.1fs (%.1f GiB)", time.time() - t0,
                 torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0)
        from emotts.prompt import encode_prompt  # type: ignore
        from emotts.sampling import generate_frames  # type: ignore
        from fish_speech.models.text2semantic.inference import decode_to_audio  # type: ignore

        self._encode_prompt = encode_prompt
        self._generate_frames = generate_frames
        self._decode = decode_to_audio
        self._lock = threading.Lock()
        self.fast = None            # FastAR, see enable_fast_ar
        self.sc = None              # StreamCodec, see enable_codec_stream
        self.last: dict = {}        # facts about the last request (which path ran, prefix reuse ...)
        from alicization.tts.multi_emotion import ContextStore

        self.contexts = ContextStore()  # sentence contexts of continue-mode requests (multi_emotion.py)

    def set_precision(self, slow: str, fast: str) -> None:
        """bf16 / fp32 for the slow and the residual transformer (call before enable_fast_ar / compile)."""
        from alicization.tts.fast_ar import set_precision

        set_precision(self.engine, slow, fast)
        torch.cuda.empty_cache()
        log.info("AR precision: slow %s, fast %s", slow, fast)

    def enable_fast_ar(self, prefix_reuse: bool = True, steered: bool = False, prefix_slots: int = 0) -> None:
        """``steered``: also capture the emotion-intensity variants now (otherwise ~0.1 s each on first use).
        ``prefix_slots``: keep the prompt-prefix K/V of that many reference voices (fast_ar.PrefixSlots)."""
        from alicization.tts.fast_ar import FastAR

        self.fast = FastAR(self.engine, prefix_reuse=prefix_reuse, prefix_slots=prefix_slots)
        secs = self.fast.capture(steered=steered)
        log.info("fast AR: %d slow-step graphs captured in %.1fs (slow %s, fast %s, prefix reuse %s); self-check %s",
                 len(self.fast.g_slow), secs, self.fast.ds, self.fast.df, prefix_reuse, self.fast.self_check())

    def enable_codec_stream(self, context: int = 12, chunk: int = 10, dtype: str = "bf16") -> None:
        from alicization.tts.stream_codec import StreamCodec

        codec = self.engine.codec
        if dtype == "fp32":         # a second, float32 copy of the codec just for decoding
            from pathlib import Path

            from fish_speech.models.text2semantic.inference import load_codec_model  # type: ignore

            codec = load_codec_model(Path(self.base_dir) / "codec.pth", torch.device(self.device),
                                     torch.float32).requires_grad_(False)
        self.sc = StreamCodec(codec, context=context, chunk=chunk)
        secs = self.sc.capture()
        log.info("codec stream: context %d + chunk %d frames, %s, %d weight norms folded, captured in %.1fs",
                 context, chunk, dtype, self.sc.folded, secs)

    def recover(self) -> None:
        """After a failed synthesis (before a retry): wait for the GPU, forget the reusable prompt prefix (the failed
        request may have rewritten part of the KV cache) and clear the steering hook."""
        try:
            torch.cuda.synchronize(self.device)
        except Exception as e:  # noqa: BLE001 - a sticky error shows up again in the retry and is reported then
            log.error("synchronize after a failed synthesis: %s: %s", type(e).__name__, e)
        if self.fast is not None:
            self.fast.invalidate_prefix()
        if self.engine._steer is not None:
            self.engine._steer.clear()

    def warm_voice(self, ref_audio: str, ref_text: str, steered: bool = False) -> None:
        """Pre-capture the prefill graphs for this reference voice's prompt length."""
        if self.fast is None:
            return
        eng = self.engine
        line, emo = eng.build_text("Okay.", None)
        prompt = self._encode_prompt(eng.model, line, emo, ref_text, eng.reference_codes(ref_audio))
        with torch.no_grad():
            self.fast.warm_prefill(prompt.shape[-1])
            if steered:
                self.fast.warm_prefill(prompt.shape[-1], steered=True)

    def enable_cuda_graphs(self) -> None:
        """E3: compile the per-frame slow/fast steps with CUDA graphs (torch.compile reduce-overhead).

        Graph outputs are overwritten by the next replay, so every output is cloned before the
        sampling code touches it. Measured on B300: 41.5 -> 26 ms per codec frame (AR RTF 0.91 -> 0.58
        in fp32); transcripts of the outputs unchanged."""
        import dataclasses

        m = self.engine.model
        eager_fg = m.forward_generate
        eager_ff = m.forward_generate_fast
        cf = torch.compile(eager_fg, mode="reduce-overhead", dynamic=False)
        ff = torch.compile(eager_ff, mode="reduce-overhead", dynamic=False)

        def _clone(o):
            if torch.is_tensor(o):
                return o.clone()
            if dataclasses.is_dataclass(o):
                return type(o)(**{f.name: _clone(getattr(o, f.name)) for f in dataclasses.fields(o)})
            return o

        def fg(x, input_pos=None):
            # The prompt prefill has a different length every request; with dynamic=False that
            # would recompile (~40 s) each time. Only the fixed-shape 1-token decode step is graphed.
            if x.shape[-1] != 1:
                return eager_fg(x, input_pos)
            return _clone(cf(x, input_pos))

        def ffast(x, input_pos=None):
            if x.shape[1] != 1:
                return eager_ff(x, input_pos)
            return _clone(ff(x, input_pos))

        m.forward_generate = fg
        m.forward_generate_fast = ffast
        log.info("CUDA-graph compile enabled for the 1-token slow/fast AR steps (prefill stays eager)")

    def _base_line(self, text: str) -> tuple[str, None]:
        """Control line for the base-only voice: Fish S2-Pro reads free-form ``[tag]`` descriptions (its model card:
        ``[excited]``, ``[laughing]``, ...), so tags made of lowercase English words are accepted besides the release's
        tag list. Everything else is checked as ``build_text`` checks it (an unknown tag such as ``[1]`` still fails)."""
        eng = self.engine
        extra = {t for t in FREE_TAG_RE.findall(text) if t not in eng.tags}
        if not extra:
            return eng.build_text(text, None)
        tags = eng.tags
        eng.tags = tags + tuple(sorted(extra))     # one request at a time per worker (the serve loop's lock)
        try:
            return eng.build_text(text, None)
        finally:
            eng.tags = tags

    def stream(self, text: str, emotion: str | None, ref_audio: str | None, ref_text: str | None,
               seed: int, ramp: tuple[int, ...], guidance: float | None, intensity: str | None,
               max_frames: int | None, cancel: asyncio.Event, fast: bool | None = None,
               codec_stream: bool | None = None, segments: list[dict] | None = None,
               context: dict | None = None):
        """Generator yielding (cumulative_wave, n_frames, complete, natural_eos).

        ``fast`` / ``codec_stream``: None = whatever the worker was started with; False forces today's path.
        ``segments`` / ``context``: several emotions in one sentence (multi_emotion.py); None = today's request."""
        eng = self.engine
        t_enter = time.perf_counter()
        if (ref_audio is None) != (ref_text is None):
            raise ValueError("reference_audio and reference_text go together")
        if self.base_only:
            emotion = intensity = None
            if segments is not None:            # the base voice has no emotion tags: plain joined text
                text, segments = "".join(str(s.get("text", "")) for s in segments), None
            # ``context`` (continue the sentence so far, multi_emotion.py) is honoured when passed.
        plan = None
        codes = eng.reference_codes(ref_audio) if ref_audio else None
        if segments is None and context is None:
            line, emo = self._base_line(text) if self.base_only else eng.build_text(text, emotion)
            alpha = eng.intensity_alpha(line, emo, intensity)
            prompt = self._encode_prompt(eng.model, line, emo, ref_text, codes)
        else:
            from alicization.tts.multi_emotion import plan_request

            plan = plan_request(eng, self._encode_prompt, self.contexts, text, emotion, segments, context, ref_text, codes)
            line, emo, prompt = plan.line, plan.emotion, plan.prompt
            alpha = eng.intensity_alpha(line, emo, intensity) if plan.context_id is not None else 0.0
            if plan.context_id is not None and (alpha != 0.0 or eng.guidance_for(line, guidance)[0] > 0):
                # intensity steering / [whisper] guidance are single-line features: this clause is generated
                # as a plain request and the sentence context starts over after it
                self.contexts.drop(plan.context_id)
                line, emo = eng.build_text(text, emotion)
                prompt = self._encode_prompt(eng.model, line, emo, ref_text, codes)
                plan = None
        max_frames = max_frames or eng.cfg["max_frames"]
        if prompt.shape[-1] + max_frames > eng.model.config.max_seq_len:
            raise ValueError("prompt + max_frames exceeds model context")
        w, uncond_line = eng.guidance_for(line, guidance)
        use_fast = self.fast is not None and fast is not False and not w > 0      # no guidance in the fast loop
        use_sc = self.sc is not None and codec_stream is not False and self.sc.fits(max_frames)
        self.last = {"fast_ar": use_fast, "codec_stream": use_sc, "prompt_len": int(prompt.shape[-1]),
                     "prep_ms": (time.perf_counter() - t_enter) * 1000}      # text checks + prompt encoding (CPU)
        if plan is not None:
            self.last["sentence"] = plan.info
        torch.manual_seed(seed)
        tokens: list[torch.Tensor] = []
        frames = None
        ramp_iter = list(ramp)
        next_cut = ramp_iter[0] if ramp_iter else 20
        step_idx = 0
        if use_sc:
            self.sc.reset()
            hop = self.sc.hop
            buf = np.empty(max_frames * hop, dtype=np.float32)      # only [: decoded * hop] is ever read
        decoded = 0             # frames already decoded (incremental path)

        def decode():
            nonlocal decoded
            if use_sc:
                if len(tokens) > decoded:
                    new = self.sc.push(torch.cat(tokens[decoded:], dim=1)).cpu().numpy()
                    if not np.isfinite(new).all():
                        raise FloatingPointError("codec produced non-finite audio")
                    buf[decoded * hop: len(tokens) * hop] = new
                    decoded = len(tokens)
                return buf[: decoded * hop]
            c = torch.cat(tokens, dim=1).clone()
            wave = self._decode(c.to(self.device), eng.codec).float().cpu().numpy()
            if not np.isfinite(wave).all():
                raise FloatingPointError("codec produced non-finite audio")
            return wave

        if alpha != 0.0 and not use_fast:
            eng._steer.set(emo, alpha)
        natural_eos = False
        try:
            if use_fast:
                steer = (eng._steer.vectors[emo], alpha) if alpha != 0.0 else None
                if plan is not None and plan.keep_kv:
                    frames = self.fast.frames(prompt, max_frames, steer, keep_generated=True)
                else:
                    frames = self.fast.frames(prompt, max_frames, steer)
            else:
                if self.fast is not None:
                    self.fast.invalidate_prefix()          # the reference loop rewrites the shared KV cache
                if w > 0:
                    uncond = self._encode_prompt(eng.model, uncond_line, emo, ref_text, codes)
                    frames = self._generate_frames(eng.model, prompt, max_frames, True, uncond, w, eng._uncond_kv())
                else:
                    frames = self._generate_frames(eng.model, prompt, max_frames, True)
            while True:
                if cancel.is_set():
                    break
                try:
                    tokens.append(next(frames))
                except StopIteration as end:
                    natural_eos = bool(end.value)
                    break
                if len(tokens) >= next_cut:
                    yield decode(), len(tokens), False, False
                    step_idx = min(step_idx + 1, len(ramp_iter) - 1)
                    next_cut = len(tokens) + (ramp_iter[step_idx] if ramp_iter else 20)
        finally:
            if frames is not None:
                frames.close()
            if eng._steer is not None:
                eng._steer.clear()
            if use_fast:
                self.last.update(self.fast.stats)
        if cancel.is_set():
            # controller.resume (context.keep): the clauses before the cut stay, a resumed reply continues the sentence
            if plan is not None and not (context or {}).get("keep"):
                self.contexts.drop(plan.context_id)
            return
        if plan is not None:
            if tokens:
                self.contexts.commit(plan, torch.cat(tokens, dim=1).cpu())
            else:
                self.contexts.drop(plan.context_id)
        wave = decode() if tokens else np.zeros(int(SR * 0.2), dtype=np.float32)
        yield wave, len(tokens), True, natural_eos


class CudaThread:
    """Every piece of the worker's CUDA work after start-up runs on this one thread, in submission order.

    The request steps used to run on the event loop's default executor (any of its threads). A CUDA-graph capture in
    the default (global) capture mode is invalidated by an unsafe CUDA call (a ``.tolist()``, a synchronize) from any
    other thread of the process, and a step could outlive its request: when a client connection dropped, the handler
    task was cancelled while its step kept running in the executor, the ``busy`` lock was released and the next request
    (possibly capturing a new prefill graph) ran next to it (2026-11-19, ``cudaErrorStreamCaptureInvalidated``)."""

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-cuda")

    async def run(self, fn, *args):
        """``fn(*args)`` on the CUDA thread. A cancellation of the awaiting task is held back until the call has
        returned (then re-raised): nothing the caller does next may overlap a call that is still running."""
        fut = asyncio.get_running_loop().run_in_executor(self.pool, fn, *args)
        cancelled = False
        while not fut.done():
            try:
                await asyncio.wait({fut})
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            if not fut.cancelled() and fut.exception() is not None:
                log.warning("step finished with %s after its request was cancelled", type(fut.exception()).__name__)
            raise asyncio.CancelledError()
        return fut.result()


def is_cuda_error(e: BaseException) -> bool:
    """CUDA / accelerator runtime errors (torch.AcceleratorError, older torch: RuntimeError("CUDA error: ..."))."""
    if type(e).__name__ in ("AcceleratorError", "OutOfMemoryError"):
        return True
    return isinstance(e, RuntimeError) and "CUDA error" in str(e)


def _req_summary(req: dict) -> str:
    text = str(req.get("text", ""))
    ref = req.get("reference_audio")
    return (f"id={req.get('id')} text_chars={len(text)} emotion={req.get('emotion')} "
            f"ref={os.path.basename(os.path.dirname(ref)) + '/' + os.path.basename(ref) if ref else None} "
            f"seed={req.get('seed', 0)} max_frames={req.get('max_frames')} segments={req.get('segments') is not None} "
            f"context={req.get('context') is not None}")


def make_handler(tts, info: dict, cuda: CudaThread, retry: bool = True):
    """The UDS request handler. ``tts`` needs ``stream(...)`` / ``recover()`` / ``last`` (AliceTTS); ``info`` is the
    ``op: info`` payload. ``retry``: a synthesis that fails with a CUDA error before any audio was sent is logged and
    run once more (same request, same seed) after ``tts.recover()``; a second failure goes back to the caller."""
    busy = asyncio.Lock()  # one synthesis at a time per instance

    async def handler(ctx: RequestContext) -> None:
        req = ctx.req
        op = req.get("op")
        if op == "info":
            await ctx.done(**info)
            return
        if op != "synthesize":
            await ctx.fail(f"unknown op {op}")
            return
        t_req = time.monotonic()
        async with busy:
            t_start = time.monotonic()
            if ctx.cancelled.is_set():
                await ctx.done(cancelled=True, timing={"queued_ms": (t_start - t_req) * 1000})
                return
            ramp = tuple(int(x) for x in req.get("chunk_ramp", DEFAULT_RAMP))
            epoch = int(req.get("epoch", 0))
            emitted = 0
            seq = 0
            first_ms: float | None = None
            chunk_times: list[float] = []
            n_frames = 0
            natural_eos = False
            complete = False
            retried: dict | None = None
            for attempt in (1, 2) if retry else (1,):
                gen = tts.stream(req["text"], req.get("emotion"), req.get("reference_audio"),
                                 req.get("reference_text"), int(req.get("seed", 0)), ramp,
                                 req.get("guidance"), req.get("intensity"), req.get("max_frames"),
                                 ctx.cancelled, fast=req.get("fast"), codec_stream=req.get("codec_stream"),
                                 segments=req.get("segments"), context=req.get("context"))

                def next_item(gen=gen):
                    try:
                        return next(gen)
                    except StopIteration:
                        return None

                try:
                    while True:
                        item = await cuda.run(next_item)
                        if item is None:
                            break
                        wave, n_frames, complete, natural_eos = item
                        now = time.monotonic()
                        new = wave[emitted:]
                        if first_ms is None and len(new) > 0:
                            first_ms = (now - t_start) * 1000
                        chunk_times.append((now - t_start) * 1000)
                        if len(new) > 0 or complete:
                            flags = (FLAG_FINAL | FLAG_CLAUSE_END) if complete else 0
                            frame = PcmFrame(epoch=epoch, audio_handle=ctx.audio_handle, seq=seq,
                                             start_sample=emitted, n_samples=len(new), sample_rate=SR,
                                             flags=flags, pcm=f32_to_pcm16(new))
                            await ctx.emit_pcm(frame)
                            seq += 1
                        emitted = len(wave)
                        await ctx.emit(event="chunk", seq=seq - 1, frames=n_frames, samples=emitted,
                                       ms=chunk_times[-1], complete=complete)
                        if complete:
                            break
                    break
                except Exception as e:  # noqa: BLE001 - logged here, reported to the caller by the UDS server
                    if attempt == 1 and retry and seq == 0 and is_cuda_error(e) and not ctx.cancelled.is_set():
                        log.error("synthesize failed before any audio, retrying once: %s: %s | %s",
                                  type(e).__name__, str(e).splitlines()[0] if str(e) else "", _req_summary(req),
                                  exc_info=True)
                        retried = {"error": f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"}
                        await cuda.run(gen.close)      # before recover(): the failed generator's cleanup first
                        await cuda.run(tts.recover)
                        chunk_times.clear()
                        continue
                    log.error("synthesize failed (attempt %d, %d chunk(s) sent): %s: %s | %s", attempt, seq,
                              type(e).__name__, str(e).splitlines()[0] if str(e) else "", _req_summary(req),
                              exc_info=True)
                    raise
                finally:
                    await cuda.run(gen.close)
            total_ms = (time.monotonic() - t_start) * 1000
            audio_s = emitted / SR
            path = dict(tts.last)
            if retried is not None:
                path["retried"] = retried
                log.warning("synthesize %s: retry succeeded (%.2f s audio)", req.get("id"), audio_s)
            await ctx.done(cancelled=ctx.cancelled.is_set() and not complete, frames=n_frames,
                           natural_eos=natural_eos, samples=emitted, audio_s=audio_s,
                           timing={"queued_ms": (t_start - t_req) * 1000, "first_chunk_ms": first_ms,
                                   "chunk_ms": chunk_times, "total_ms": total_ms,
                                   "rtf": (total_ms / 1000) / audio_s if audio_s > 0 else None},
                           path=path)

    return handler


async def serve(args: argparse.Namespace) -> None:
    cuda = CudaThread()
    loop = asyncio.get_running_loop()

    def build() -> AliceTTS:
        tts = AliceTTS(args.code_dir, args.model_dir, args.base_dir, device=args.device, base_only=args.base_only)
        if args.ar_dtype != "fp32" or args.ar_fast_dtype not in (None, "fp32"):
            tts.set_precision(args.ar_dtype, args.ar_fast_dtype or args.ar_dtype)
        if args.compile:
            tts.enable_cuda_graphs()
        if args.fast_ar:
            tts.enable_fast_ar(prefix_reuse=not args.no_prefix_reuse, steered=args.warm_intensity,
                               prefix_slots=args.prefix_slots)
        if args.codec_stream:
            tts.enable_codec_stream(args.codec_context, args.codec_chunk, args.codec_dtype)
        return tts

    # model load and graph captures on the CUDA thread too (torch.compile's cudagraph trees keep per-thread state)
    tts = await loop.run_in_executor(cuda.pool, build)
    info = dict(sample_rate=SR, samples_per_frame=SAMPLES_PER_FRAME, cfg=tts.engine.cfg, base_only=tts.base_only,
                paths={"fast_ar": tts.fast is not None, "codec_stream": tts.sc is not None,
                       "compile": bool(args.compile), "ar_dtype": args.ar_dtype,
                       "ar_fast_dtype": args.ar_fast_dtype or args.ar_dtype,
                       "codec_dtype": args.codec_dtype if tts.sc is not None else "bf16"})
    handler = make_handler(tts, info, cuda, retry=not args.no_retry)

    # The socket is the readiness signal. Finish reference encoding and graph
    # capture first, and let warm-up errors fail startup before a call is accepted.
    def warm() -> None:
        t0 = time.time()
        ref = args.warm_ref
        ref_text = Path(args.warm_ref_text).read_text(encoding="utf-8").strip() if args.warm_ref_text else None
        if ref and ref_text:
            tts.warm_voice(ref, ref_text, steered=args.warm_intensity)
            warm_sentence = args.warm_text or "Hello, thank you for calling customer support."
            for _ in tts.stream(warm_sentence, None, ref, ref_text, 0, (5, 10), None, None, 60, asyncio.Event()):
                pass
            for _ in tts.stream(warm_sentence, "surprise", ref, ref_text, 0, (5, 10), None, None, 60, asyncio.Event()):
                pass
            if args.compile and args.fast_ar:
                for _ in tts.stream(warm_sentence, None, ref, ref_text, 0, (5, 10), None, None, 60,
                                    asyncio.Event(), fast=False, codec_stream=False):
                    pass
        else:
            for _ in tts.stream("Hello, thank you for calling customer support.", None, None, None, 0, (10,), None, None, 60, asyncio.Event()):
                pass
        if args.precapture and tts.fast is not None:
            t1 = time.time()
            # intensity variants too, except for the base-only voice (it ignores ``intensity``)
            n = tts.fast.precapture_prefill(steered=not tts.base_only)
            log.info("prefill graphs pre-captured for every window: %d new in %.1fs (%d in all)", n,
                     time.time() - t1, len(tts.fast.g_prefill))
        log.info("warm-up done in %.1fs", time.time() - t0)

    await cuda.run(warm)
    server = UdsServer(args.socket, handler)
    await server.start()
    log.info("listening on %s (device %s)", args.socket, args.device)
    await server.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--code-dir", default=None,
                   help="emotts + fish_speech source root (default: ALICE_TTS_CODE_DIR or first-party src/emotts)")
    p.add_argument("--model-dir", default=None,
                   help="TTS model directory or Hugging Face repo id "
                        "(default: ALICE_TTS_MODEL_DIR or Hugging Face fishaudio/s2-pro)")
    p.add_argument("--base-dir", default=None,
                   help="Fish S2-Pro base directory or Hugging Face repo id "
                        "(default: FISH_S2PRO_DIR or Hugging Face fishaudio/s2-pro)")
    p.add_argument("--socket", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=8, help="CPU threads for torch (the AR loop is CPU-bound; avoid oversubscription)")
    p.add_argument("--compile", action="store_true", help="torch.compile(reduce-overhead) the AR steps")
    p.add_argument("--base-only", action="store_true", default=True,
                   help="load stock Fish S2-Pro base model directly (default and required in customer-service branch)")
    p.add_argument("--warm-text", default=None, help="warm-up English sentence")
    p.add_argument("--fast-ar", action="store_true",
                   help="our own frame loop: CUDA graphs, KV window, semantic-only logits, prompt-prefix reuse (fast_ar.py)")
    p.add_argument("--ar-dtype", default="fp32", choices=["fp32", "bf16"],
                   help="slow transformer precision (fp32 = as released; bf16 changes the sampling distribution slightly)")
    p.add_argument("--ar-fast-dtype", default=None, choices=["fp32", "bf16"],
                   help="residual transformer precision (default: same as --ar-dtype)")
    p.add_argument("--no-prefix-reuse", action="store_true", help="fast AR: always prefill the whole prompt")
    p.add_argument("--prefix-slots", type=int, default=0,
                   help="fast AR: also keep the prompt-prefix K/V of this many reference voices (per-emotion references "
                        "of the multilingual voice); 0 = only the last prompt (as before)")
    p.add_argument("--warm-intensity", action="store_true",
                   help="fast AR: capture the emotion-intensity (steering) graph variants at start-up")
    p.add_argument("--codec-stream", action="store_true",
                   help="incremental codec decode instead of re-decoding the whole prefix per chunk (stream_codec.py)")
    p.add_argument("--codec-context", type=int, default=12, help="codec stream: frames of left context for the conv stack")
    p.add_argument("--codec-chunk", type=int, default=10, help="codec stream: frames per graph replay")
    p.add_argument("--codec-dtype", default="bf16", choices=["bf16", "fp32"],
                   help="codec stream: bf16 = the engine's codec (today's numerics); fp32 loads a float32 copy")
    p.add_argument("--warm-ref", default=None, help="reference wav to pre-encode during warm-up")
    p.add_argument("--warm-ref-text", default=None, help="text file with the reference transcript")
    p.add_argument("--no-retry", action="store_true",
                   help="do not retry a synthesis that failed with a CUDA error before any audio was sent")
    p.add_argument("--precapture", action=argparse.BooleanOptionalAction, default=True,
                   help="fast AR: capture the prefill graphs of every attention window at start-up, so no request has "
                        "to capture one (default on; --no-precapture = capture on first use, as before)")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(args.threads)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
