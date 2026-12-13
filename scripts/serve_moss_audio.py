"""OpenAI-compatible chat server for MOSS-Audio (OpenMOSS, Qwen3 backbone + audio encoder), transformers inference.

A drop-in model server for the brain worker (``alicization.brain.openai_worker``, ``mode: audio``), the same way vLLM
serves Qwen3-Omni for B1. Runs in ``envs/moss-audio`` (torch 2.9.1 cu128, transformers 4.57.1, the pins of the MOSS-Audio
repository) with the model code from a MOSS-Audio checkout (``--moss-src``; the Hub snapshots ship no modeling file).

    python scripts/serve_moss_audio.py --model OpenMOSS-Team/MOSS-Audio-8B-Instruct --served-name moss-audio-8b \
        --port 18851 [--moss-src DIR] [--mem-fraction 0.15]

Endpoints: ``GET /v1/models``; ``POST /v1/chat/completions`` (``stream`` true or false).

* Messages: ``system`` / ``user`` / ``assistant`` (with ``tool_calls``) / ``tool``. A user content part
  ``{"type": "input_audio", "input_audio": {"data": <base64 WAV>}}`` (or ``audio_url`` with a ``data:`` URL) becomes the
  model's ``<|audio_bos|><|AUDIO|><|audio_eos|>`` span; the audio is resampled to 16 kHz mono.
* The prompt is the checkpoint's own chat template (Qwen3 style: tools, ``<tool_call>`` text, thinking switch).
  ``chat_template_kwargs`` (e.g. ``{"enable_thinking": false}``), ``continue_final_message`` and
  ``add_generation_prompt`` are honoured. Tool calls are not parsed here: the model writes Hermes ``<tool_call>{json}``
  text, which the brain worker parses (``source: "text"``) and keeps out of TTS.
* Reasoning: text between ``<think>`` and ``</think>`` goes to ``delta.reasoning_content``; ``delta.content`` carries
  only the answer, so the worker's first token is the answer's first token.
* One generation at a time (no batching); later requests wait. A client that disconnects stops its generation.
* Sampling: ``temperature`` (0 = greedy), ``top_p``, ``top_k``, ``repetition_penalty``, ``seed``, ``max_tokens``.
  Unknown fields (``structured_outputs``, ``tool_choice`` ...) are ignored.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import threading
import time
import uuid
from typing import Any

import numpy as np
from fastapi import FastAPI, Request            # module level: the handler's annotations are strings (PEP 563)
from fastapi.responses import JSONResponse, StreamingResponse

AUDIO_SPAN = "<|audio_bos|><|AUDIO|><|audio_eos|>"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="Hub repo id (read from the local HF cache) or a local directory")
    p.add_argument("--served-name", default="moss-audio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--moss-src", default="./downloads/MOSS-Audio",
                   help="MOSS-Audio checkout whose src/ holds the model code (tested at 66326e6)")
    p.add_argument("--mem-fraction", type=float, default=0.15,
                   help="cap of this process on the card (torch per-process memory fraction; shared cards)")
    p.add_argument("--attn", default="sdpa", help="attn_implementation for the Qwen3 backbone")
    p.add_argument("--reasoning-extra-tokens", type=int, default=0,
                   help="Thinking checkpoints: added to max_tokens while the model thinks, so the client's reply budget "
                        "(the controller asks for 96 tokens) is left for the answer. 0 for Instruct checkpoints.")
    p.add_argument("--no-warmup", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------------------------- audio and messages
def decode_audio(part: dict[str, Any], sr_out: int) -> np.ndarray:
    import soundfile as sf
    import torch
    import torchaudio

    if part.get("type") == "input_audio":
        b64 = (part.get("input_audio") or {}).get("data") or ""
    else:                                                   # audio_url with a data: URL
        url = (part.get("audio_url") or {}).get("url") or ""
        if not url.startswith("data:"):
            raise ValueError("only data: URLs are accepted for audio_url")
        b64 = url.split(",", 1)[1]
    wav, sr = sf.read(io.BytesIO(base64.b64decode(b64)), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr != sr_out:
        mono = torchaudio.functional.resample(torch.from_numpy(mono), sr, sr_out).numpy()
    return np.ascontiguousarray(mono, dtype=np.float32)


def flatten_messages(messages: list[dict[str, Any]], sr: int) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """OpenAI messages -> template messages with string content; audio parts -> AUDIO spans + the audio list."""
    out: list[dict[str, Any]] = []
    audios: list[np.ndarray] = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            pieces: list[str] = []
            for part in c:
                t = part.get("type")
                if t == "text":
                    pieces.append(part.get("text") or "")
                elif t in ("input_audio", "audio_url"):
                    audios.append(decode_audio(part, sr))
                    pieces.append(AUDIO_SPAN + "\n")
                else:
                    raise ValueError(f"unsupported content part type {t!r}")
            m["content"] = "".join(pieces)
        elif c is None:
            m["content"] = ""
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function") or tc)
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except ValueError:
                        pass
                calls.append({"type": "function", "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out, audios


class ThinkSplitter:
    """Streams text deltas into (reasoning, content) deltas around <think> ... </think>."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf = ""
        self.state = "start"            # start -> think -> answer
        self.answer_started = False

    def feed(self, text: str, final: bool = False) -> tuple[str, str]:
        self.buf += text
        reasoning = content = ""
        while True:
            if self.state == "start":
                s = self.buf.lstrip()
                if s.startswith(self.OPEN):
                    self.buf = s[len(self.OPEN):]
                    self.state = "think"
                    continue
                if self.OPEN.startswith(s) and s and not final:
                    return reasoning, content        # could still become <think>
                if not s and not final:
                    return reasoning, content
                self.state = "answer"
                continue
            if self.state == "think":
                i = self.buf.find(self.CLOSE)
                if i >= 0:
                    reasoning += self.buf[:i]
                    self.buf = self.buf[i + len(self.CLOSE):]
                    self.state = "answer"
                    continue
                keep = 0 if final else len(self.CLOSE) - 1   # a partial </think> may straddle chunks
                cut = max(0, len(self.buf) - keep)
                reasoning += self.buf[:cut]
                self.buf = self.buf[cut:]
                return reasoning, content
            # answer
            if not self.answer_started:
                self.buf = self.buf.lstrip("\n")
                if not self.buf:
                    return reasoning, content
                self.answer_started = True
            content += self.buf
            self.buf = ""
            return reasoning, content


# --------------------------------------------------------------------------------------------- model
class Engine:
    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        sys.path.insert(0, args.moss_src)
        from src.modeling_moss_audio import MossAudioModel            # noqa: E402  (MOSS-Audio checkout)
        from src.processing_moss_audio import MossAudioProcessor      # noqa: E402

        path = args.model
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download
            path = snapshot_download(path, local_files_only=True)
        self.path = path
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
        t0 = time.time()
        self.model = MossAudioModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16,
                                                    device_map="cuda:0", attn_implementation=args.attn)
        self.model.eval()
        self.proc = MossAudioProcessor.from_pretrained(path, trust_remote_code=True, enable_time_marker=True)
        self.tok = self.proc._base_tokenizer
        with open(os.path.join(path, "chat_template.jinja"), encoding="utf-8") as f:
            self.template = f.read()
        self.sr = int(self.proc.config.mel_sr)
        self.eos_ids = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id]
        self.lock = threading.Lock()
        self.reasoning_extra = int(args.reasoning_extra_tokens)
        print(f"[moss] loaded {path} in {time.time() - t0:.1f}s", flush=True)

    def render(self, body: dict[str, Any]) -> tuple[str, list[np.ndarray]]:
        msgs, audios = flatten_messages(body.get("messages") or [], self.sr)
        cfm = bool(body.get("continue_final_message"))
        agp = bool(body.get("add_generation_prompt", not cfm))
        kw = dict(body.get("chat_template_kwargs") or {})
        prompt = self.tok.apply_chat_template(msgs, tools=body.get("tools") or None, chat_template=self.template,
                                              tokenize=False, add_generation_prompt=agp,
                                              continue_final_message=cfm, **kw)
        return prompt, audios

    def inputs(self, prompt: str, audios: list[np.ndarray]):
        import torch

        if audios:
            enc = self.proc(text=prompt, audios=audios, return_tensors="pt")
            enc = enc.to(self.model.device)
            enc["audio_data"] = enc["audio_data"].to(self.model.dtype)
            enc["audio_input_mask"] = enc["input_ids"] == self.proc.audio_token_id
            return dict(enc)
        ids = self.tok.encode(prompt, add_special_tokens=False)   # the processor would wrap text in its default prompt
        t = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    def generate(self, body: dict[str, Any], emit, stop: threading.Event) -> dict[str, int]:
        """Blocking; emit(text_delta) per decoded piece. Returns usage."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        prompt, audios = self.render(body)
        enc = self.inputs(prompt, audios)
        n_prompt = int(enc["input_ids"].shape[1])
        temp = float(body.get("temperature", 0.7) if body.get("temperature") is not None else 0.7)
        max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        thinking = (self.reasoning_extra > 0 and not body.get("continue_final_message")
                    and (body.get("chat_template_kwargs") or {}).get("enable_thinking", True) is not False)
        if thinking:
            max_new += self.reasoning_extra
        gen: dict[str, Any] = dict(max_new_tokens=max_new,
                                   use_cache=True, eos_token_id=self.eos_ids, pad_token_id=self.tok.eos_token_id)
        if temp <= 0:
            gen.update(do_sample=False)
        else:
            gen.update(do_sample=True, temperature=temp, top_p=float(body.get("top_p") or 1.0),
                       top_k=int(body.get("top_k") or 0) if (body.get("top_k") or 0) > 0 else 0)
        if body.get("repetition_penalty"):
            gen["repetition_penalty"] = float(body["repetition_penalty"])
        if body.get("seed") is not None:
            torch.manual_seed(int(body["seed"]))

        class _Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return stop.is_set()

        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        n_out = [0]

        def run() -> None:
            with torch.no_grad():
                out = self.model.generate(**enc, **gen, streamer=streamer,
                                          stopping_criteria=StoppingCriteriaList([_Stop()]))
            n_out[0] = int(out.shape[1]) - n_prompt

        with self.lock:                      # one generation at a time, even if an HTTP handler was cancelled
            th = threading.Thread(target=run, daemon=True)
            th.start()
            for piece in streamer:
                if piece:
                    emit(piece)
            th.join()
        return {"prompt_tokens": n_prompt, "completion_tokens": n_out[0], "total_tokens": n_prompt + n_out[0],
                "_max_new": max_new}


# --------------------------------------------------------------------------------------------- HTTP
def build_app(engine: Engine, name: str):
    app = FastAPI()
    gate = asyncio.Lock()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "openmoss", "root": engine.path}]}

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        stream = bool(body.get("stream"))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def emit(piece: str) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ("text", piece))

        def work() -> None:
            try:
                usage = engine.generate(body, emit, stop)
                loop.call_soon_threadsafe(q.put_nowait, ("done", usage))
            except Exception as e:  # noqa: BLE001  (reported to the client)
                loop.call_soon_threadsafe(q.put_nowait, ("error", f"{type(e).__name__}: {e}"))

        def chunk(delta: dict[str, Any], finish: str | None = None, usage: dict | None = None) -> str:
            d: dict[str, Any] = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                d["choices"] = []
                d["usage"] = usage
            return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"

        async def events():
            split = ThinkSplitter()
            async with gate:
                fut = loop.run_in_executor(None, work)
                try:
                    yield chunk({"role": "assistant", "content": ""})
                    while True:
                        kind, val = await q.get()
                        if kind == "text":
                            r, c = split.feed(val)
                            if r:
                                yield chunk({"reasoning_content": r})
                            if c:
                                yield chunk({"content": c})
                        elif kind == "done":
                            r, c = split.feed("", final=True)
                            if r:
                                yield chunk({"reasoning_content": r})
                            if c:
                                yield chunk({"content": c})
                            finish = "length" if val["completion_tokens"] >= val.pop("_max_new") else "stop"
                            yield chunk({}, finish)
                            if include_usage:
                                yield chunk({}, usage=val)
                            yield "data: [DONE]\n\n"
                            break
                        else:
                            yield "data: " + json.dumps({"error": {"message": val, "type": "server_error"}}) + "\n\n"
                            break
                finally:
                    stop.set()                      # client gone or finished: stop the generation
                    await fut

        if stream:
            return StreamingResponse(events(), media_type="text/event-stream")

        reasoning, content, usage, err = [], [], {}, None
        async for ev in events():
            if not ev.startswith("data: {"):
                continue
            d = json.loads(ev[6:])
            if "error" in d:
                err = d["error"]["message"]
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                reasoning.append(ch["delta"].get("reasoning_content") or "")
                content.append(ch["delta"].get("content") or "")
        if err:
            return JSONResponse({"error": {"message": err, "type": "server_error"}}, status_code=500)
        msg = {"role": "assistant", "content": "".join(content)}
        if any(reasoning):
            msg["reasoning_content"] = "".join(reasoning)
        return {"id": rid, "object": "chat.completion", "created": created, "model": name,
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "usage": usage}

    return app


def warmup(engine: Engine) -> None:
    rng = np.random.default_rng(0)
    for secs in (1.0, 4.0):
        audio = (rng.standard_normal(int(engine.sr * secs)) * 0.01).astype(np.float32)
        body = {"messages": [{"role": "system", "content": "短く答えて。"},
                             {"role": "user", "content": AUDIO_SPAN + "\nこれは何の音？"}],
                "max_tokens": 8, "temperature": 0}
        prompt, _ = engine.render(body)
        t0 = time.time()
        enc = engine.inputs(prompt, [audio])
        import torch
        with torch.no_grad():
            engine.model.generate(**enc, max_new_tokens=8, do_sample=False, eos_token_id=engine.eos_ids,
                                  pad_token_id=engine.tok.eos_token_id)
        print(f"[moss] warmup {secs:.0f}s audio: {time.time() - t0:.2f}s", flush=True)


def main() -> None:
    args = parse_args()
    engine = Engine(args)
    if not args.no_warmup:
        warmup(engine)
    import uvicorn
    uvicorn.run(build_app(engine, args.served_name), host=args.host, port=args.port, log_level="warning",
                access_log=False)


if __name__ == "__main__":
    main()
