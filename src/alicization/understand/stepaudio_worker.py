"""Step-Audio 2 mini understanding worker (runs inside ``envs/stepaudio``: transformers 4.53.3).

One process = one model instance on one GPU. Two roles share this code:
  * ``main``    : full replies (streamed clauses) + background user transcription
  * ``overlap`` : short-phrase recognition while the assistant is speaking

Protocol (UDS, see alicization.ipc): requests are JSON frames
  op=respond    {audio_b64|audio_path, sample_rate, history:[{role,text}], persona, max_new_tokens,
                 sampling:{...}}      -> frames {event:"first_token"} {event:"clause", text, index,
                                        tokens} ... {done, text, timing}
  op=transcribe {audio_b64|audio_path, sample_rate} -> {done, text, text_raw, timing}
  op=phrase     {audio_b64|audio_path, sample_rate, max_new_tokens=16} -> {done, text, timing}
  op=cancel     {target}  (handled by UdsServer; sets ctx.cancelled)

Cancellation: a StoppingCriteria polls ``ctx.cancelled`` every decode step so ``generate`` stops
within one token. HF ``generate`` is synchronous and runs in a worker thread; requests are
serialised per process (priority queue: respond > phrase > transcribe) because one GPU model can
only decode one sequence at a time here.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import heapq
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import soundfile as sf
import torch

from alicization.brain.clauses import ClauseSegmenter
from alicization.ipc.uds import RequestContext, UdsServer

log = logging.getLogger("stepaudio_worker")

PRIORITY = {"respond": 0, "phrase": 1, "transcribe": 2}
DEFAULT_PERSONA = (
    "あなたは「アリス」という名前の明るく元気な女の子のキャラクターです。"
    "ユーザーの音声を聞いて、日本語で短く自然に、話し言葉で返事をしてください。"
    "一文か二文で答え、長い説明はしないでください。"
    "出力は話し言葉の日本語テキストだけにしてください。角括弧のタグ、絵文字、記号による演出、ト書きは書かないでください。"
)
ASR_PROMPTS = {
    "ja": "Transcribe the Japanese speech exactly. Output only the transcript.",
    "zh": "请把这段中文语音逐字转写出来，只输出转写文本。",
    "en": "Transcribe the English speech exactly. Output only the transcript.",
}
ASR_PROMPT = ASR_PROMPTS["ja"]
# Requests carry ``language`` (ja | zh | en, default ja): it picks the transcription prompt and
# disables the Simplified-Chinese -> Japanese glyph normalisation for Chinese output. Note the model
# tends to *translate* into the prompted language rather than transcribe foreign speech.
PHRASE_PROMPT = "Transcribe the short Japanese utterance exactly. Output only the words."
PHRASE_PROMPTS = {
    "ja": PHRASE_PROMPT,
    "zh": "请把这句很短的中文语音逐字转写出来，只输出文字。",
    "en": "Transcribe the short English utterance exactly. Output only the words.",
}
# ``respond`` also takes ``reminder`` (a short system turn placed right before the current user turn: the
# rule that must not be lost to a long history or to the language of the user's turn, e.g. the reply
# language) and, in ``sampling``, ``first_script`` (kana | han | latin: the first generated token must start
# with a character of that script) and ``ban_script`` (kana: no token containing that script at any step).
# The controller uses the two sampling keys for the one regeneration after a reply started in the wrong language.
SCRIPT_RANGES = {
    "kana": ((0x3040, 0x309F), (0x30A0, 0x30FA), (0x30FC, 0x30FF)),
    "han": ((0x3400, 0x9FFF),),
    "latin": ((0x41, 0x5A), (0x61, 0x7A)),
}


def _in_script(ch: str, script: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in SCRIPT_RANGES[script])


class _ScriptMask:
    """Logits processor for ``sampling.first_script`` / ``ban_script`` (token id lists from StepAudioWorker.script_ids)."""

    def __init__(self, prompt_len: int, first_ids, banned_ids):
        self.prompt_len, self.first_ids, self.banned_ids = prompt_len, first_ids, banned_ids

    def __call__(self, input_ids, scores):  # exactly two parameters: LogitsProcessorList inspects the signature
        if self.banned_ids is not None:
            scores = scores.index_fill(-1, self.banned_ids, float("-inf"))
        if self.first_ids is not None and input_ids.shape[-1] == self.prompt_len:
            keep = torch.full_like(scores, float("-inf"))
            keep.index_fill_(-1, self.first_ids, 0.0)
            scores = scores + keep
        return scores


def _load_audio(req: dict[str, Any]) -> np.ndarray:
    sr = int(req.get("sample_rate", 16000))
    if "audio_b64" in req:
        raw = base64.b64decode(req["audio_b64"])
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    elif "audio_path" in req:
        a, sr_file = sf.read(req["audio_path"], dtype="float32")
        if a.ndim > 1:
            a = a[:, 0]
        sr = sr_file
    else:
        raise ValueError("audio_b64 or audio_path required")
    if sr != 16000:
        import torchaudio
        a = torchaudio.functional.resample(torch.from_numpy(a), sr, 16000).numpy()
    return a


class _CancelCriteria:
    """transformers StoppingCriteria that watches an asyncio.Event from another thread."""

    def __init__(self, ev: asyncio.Event):
        self.ev = ev

    def __call__(self, input_ids, scores, **kwargs):  # noqa: D401
        return self.ev.is_set()


class TokenStreamer:
    """Per-token text streamer (HF's TextIteratorStreamer buffers kana until a CJK ideograph or
    punctuation appears, which delays the first clause by several tokens).

    Decodes the whole generated sequence each step and emits the new suffix; holds back text that
    ends in an incomplete UTF-8 sequence (U+FFFD) until the next token completes it."""

    def __init__(self, tok, prompt_len: int):
        import queue
        self.tok = tok
        self.prompt_len = prompt_len
        self.q: "queue.Queue[str | None]" = queue.Queue()
        self.ids: list[int] = []
        self.emitted = ""
        self._first = True

    def put(self, value):
        if self._first:  # the prompt
            self._first = False
            return
        new = value.tolist() if hasattr(value, "tolist") else list(value)
        if isinstance(new[0], list):
            new = new[0]
        self.ids.extend(int(x) for x in new)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("�"):
            return
        if len(text) > len(self.emitted) and text.startswith(self.emitted):
            delta = text[len(self.emitted):]
            self.emitted = text
            self.q.put(delta)
        elif text != self.emitted:  # tokenizer re-segmentation; emit full resync as one piece
            self.emitted = text
            self.q.put(text)

    def end(self):
        self.q.put(None)

    def __iter__(self):
        return self

    def __next__(self):
        v = self.q.get()
        if v is None:
            raise StopIteration
        return v


@dataclass(order=True)
class _Job:
    priority: int
    seq: int
    ctx: RequestContext = field(compare=False)


class StepAudioWorker:
    def __init__(self, model_dir: str, device: str = "cuda:0", normalize: bool = True):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sys.path.insert(0, os.environ.get("STEP_AUDIO2_CODE_DIR",
                                          "./downloads/Step-Audio2"))
        import utils as sa_utils  # official helpers (log_mel_spectrogram, compute_token_num, padding_mels)

        self.sa_utils = sa_utils
        self.device = device
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, padding_side="right")
        self.llm = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True,
                                                        torch_dtype=torch.bfloat16).to(device).eval()
        self.eot = self.tok.convert_tokens_to_ids("<|EOT|>")
        self.llm.config.eos_token_id = self.eot
        log.info("model loaded in %.1fs", time.time() - t0)
        self.opencc = None
        if normalize:
            try:
                import opencc
                self._s2t = opencc.OpenCC("s2t")
                self._t2jp = opencc.OpenCC("t2jp")
                self.opencc = True
            except Exception as e:  # noqa: BLE001
                log.warning("opencc unavailable: %s", e)
        self._lock = threading.Lock()
        self._script_ids: dict[tuple[str, str], torch.Tensor] = {}

    # -- prompt building (mirrors official stepaudio2.StepAudio2.apply_chat_template) --
    def _build(self, system: str, history: list[dict[str, str]], audio: np.ndarray | None,
               user_text: str | None, reminder: str | None = None):
        parts: list[str | list[int]] = [f"<|BOT|>system\n{system}<|EOT|>"]
        for h in history:
            role = "human" if h["role"] == "user" else "assistant"
            parts.append(f"<|BOT|>{role}\n{h['text']}<|EOT|>")
        if reminder and reminder.strip():
            parts.append(f"<|BOT|>system\n{reminder.strip()}<|EOT|>")
        parts.append("<|BOT|>human\n")
        mels = []
        if audio is not None and len(audio) > 0:
            a = torch.from_numpy(audio)
            for i in range(0, a.shape[0], 16000 * 25):
                mel = self.sa_utils.log_mel_spectrogram(a[i:i + 16000 * 25], n_mels=128, padding=479)
                mels.append(mel)
                n = self.sa_utils.compute_token_num(mel.shape[1])
                parts.append(f"<audio_start>{'<audio_patch>' * n}<audio_end>")
        if user_text:
            parts.append(user_text)
        parts.append("<|EOT|><|BOT|>assistant\n")
        ids = torch.cat([self.tok(text=p, return_tensors="pt")["input_ids"] if isinstance(p, str)
                         else torch.tensor([p], dtype=torch.int32) for p in parts], dim=-1).to(self.device)
        if mels:
            wavs, lens = self.sa_utils.padding_mels(mels)
            wavs, lens = wavs.to(self.device), lens.to(self.device)
        else:
            wavs = lens = None
        return ids, wavs, lens

    def script_ids(self, script: str, mode: str) -> torch.Tensor:
        """Token ids whose text starts with (``mode="first"``) or contains (``"any"``) a character of ``script``.
        Built once per (script, mode) by decoding the vocabulary (~1 s) and cached."""
        key = (script, mode)
        if key not in self._script_ids:
            if script not in SCRIPT_RANGES:
                raise ValueError(f"unknown script {script!r}")
            n = len(self.tok)
            texts = self.tok.batch_decode([[i] for i in range(n)], skip_special_tokens=True)
            if mode == "first":
                ids = [i for i, t in enumerate(texts) if t.strip() and _in_script(t.strip()[0], script)]
            else:
                ids = [i for i, t in enumerate(texts) if any(_in_script(c, script) for c in t)]
            if not ids:
                raise ValueError(f"no tokens for script {script!r}")
            self._script_ids[key] = torch.tensor(ids, dtype=torch.long, device=self.device)
            log.info("script table %s/%s: %d tokens", script, mode, len(ids))
        return self._script_ids[key]

    def normalize(self, text: str) -> str:
        if self.opencc:
            return self._t2jp.convert(self._s2t.convert(text))
        return text

    def generate_stream(self, ids, wavs, lens, cancel: asyncio.Event, sampling: dict[str, Any],
                        max_new_tokens: int):
        """Yield (piece_text, n_tokens) as tokens are produced. Runs ``generate`` in a thread."""
        from transformers import GenerationConfig, LogitsProcessorList, StoppingCriteriaList

        streamer = TokenStreamer(self.tok, ids.shape[-1])
        do_sample = float(sampling.get("temperature", 0.0)) > 0
        gc = GenerationConfig(max_new_tokens=max_new_tokens, eos_token_id=self.eot,
                              pad_token_id=self.tok.pad_token_id, do_sample=do_sample,
                              temperature=float(sampling.get("temperature", 0.7)) if do_sample else None,
                              top_p=float(sampling.get("top_p", 0.9)) if do_sample else None,
                              repetition_penalty=float(sampling.get("repetition_penalty", 1.05)),
                              no_repeat_ngram_size=int(sampling.get("no_repeat_ngram_size", 4)))
        kwargs = dict(input_ids=ids, wavs=wavs, wav_lens=lens, attention_mask=torch.ones_like(ids),
                      streamer=streamer, generation_config=gc,
                      stopping_criteria=StoppingCriteriaList([_CancelCriteria(cancel)]))
        first, ban = sampling.get("first_script"), sampling.get("ban_script")
        if first or ban:
            kwargs["logits_processor"] = LogitsProcessorList([_ScriptMask(
                ids.shape[-1], self.script_ids(first, "first") if first else None,
                self.script_ids(ban, "any") if ban else None)])
        err: list[BaseException] = []

        def run():
            try:
                with torch.inference_mode():
                    self.llm.generate(**kwargs)
            except BaseException as e:  # noqa: BLE001
                err.append(e)
                streamer.end()

        th = threading.Thread(target=run, daemon=True)
        th.start()
        for piece in streamer:
            if piece:
                yield piece
        th.join()
        if err:
            raise err[0]


async def serve(args: argparse.Namespace) -> None:
    worker = StepAudioWorker(args.model_dir, device=args.device)
    loop = asyncio.get_running_loop()
    queue: list[_Job] = []
    seq = 0
    wake = asyncio.Event()

    async def handler(ctx: RequestContext) -> None:
        nonlocal seq
        op = ctx.req.get("op")
        if op not in PRIORITY:
            await ctx.fail(f"unknown op {op}")
            return
        seq += 1
        heapq.heappush(queue, _Job(PRIORITY[op], seq, ctx))
        ctx.req["_enqueued"] = time.monotonic()
        wake.set()
        # handler returns; the scheduler finishes the request (it must call ctx.done/fail).
        await ctx.req.setdefault("_finished", asyncio.Event()).wait()

    async def scheduler() -> None:
        while True:
            if not queue:
                wake.clear()
                await wake.wait()
                continue
            job = heapq.heappop(queue)
            ctx = job.ctx
            fin: asyncio.Event = ctx.req["_finished"]
            try:
                if ctx.cancelled.is_set():
                    await ctx.done(cancelled=True, text="")
                    continue
                await run_job(ctx)
            except Exception as e:  # noqa: BLE001
                log.exception("job failed")
                try:
                    await ctx.fail(f"{type(e).__name__}: {e}")
                except Exception:  # noqa: BLE001
                    pass
            finally:
                fin.set()

    async def run_job(ctx: RequestContext) -> None:
        req = ctx.req
        op = req["op"]
        t_start = time.monotonic()
        queued_ms = (t_start - req["_enqueued"]) * 1000
        audio = _load_audio(req) if ("audio_b64" in req or "audio_path" in req) else None
        lang = req.get("language") or "ja"
        normalize = (lambda t: t) if lang == "zh" else worker.normalize
        if op == "respond":
            system = req.get("persona") or DEFAULT_PERSONA
            history = req.get("history", [])
            max_new = int(req.get("max_new_tokens", 96))
            sampling = req.get("sampling", {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.05})
            seg = ClauseSegmenter(first_fragment_tokens=int(req.get("first_fragment_tokens", 8)))
        elif op == "transcribe":
            system, history, max_new, sampling = ASR_PROMPTS.get(lang, ASR_PROMPT), [], int(req.get("max_new_tokens", 160)), {"temperature": 0.0, "repetition_penalty": 1.05}
            seg = None
        else:  # phrase
            system, history, max_new, sampling = PHRASE_PROMPTS.get(lang, PHRASE_PROMPT), [], int(req.get("max_new_tokens", 16)), {"temperature": 0.0, "repetition_penalty": 1.05}
            seg = None
        ids, wavs, lens = worker._build(system, history, audio, req.get("user_text"),
                                        req.get("reminder") if op == "respond" else None)
        t_prep = time.monotonic()
        text_raw = ""
        n_pieces = 0
        first_ms: float | None = None
        clause_times: list[float] = []

        def gen_thread_iter():
            return worker.generate_stream(ids, wavs, lens, ctx.cancelled, sampling, max_new)

        # Iterate the blocking generator in a thread so the event loop stays responsive.
        it = gen_thread_iter()

        def next_piece():
            try:
                return next(it)
            except StopIteration:
                return None

        while True:
            piece = await loop.run_in_executor(None, next_piece)
            if piece is None:
                break
            now = time.monotonic()
            if first_ms is None:
                first_ms = (now - t_start) * 1000
                await ctx.emit(event="first_token", ms=first_ms)
            text_raw += piece
            n_pieces += 1
            if seg is not None:
                for frag in seg.push(normalize(piece), 1):
                    if frag.text:
                        clause_times.append((now - t_start) * 1000)
                        await ctx.emit(event="clause", text=frag.text, index=frag.index,
                                       tokens=frag.token_count, ms=clause_times[-1])
            if ctx.cancelled.is_set():
                break
        if seg is not None:
            for frag in seg.flush():
                if frag.text:
                    clause_times.append((time.monotonic() - t_start) * 1000)
                    await ctx.emit(event="clause", text=frag.text, index=frag.index,
                                   tokens=frag.token_count, ms=clause_times[-1], final=True)
                else:
                    await ctx.emit(event="clause_end", index=frag.index)
        text = normalize(text_raw)
        await ctx.done(text=text, text_raw=text_raw, cancelled=ctx.cancelled.is_set(),
                       timing={"queued_ms": queued_ms, "prep_ms": (t_prep - t_start) * 1000,
                               "first_token_ms": first_ms, "total_ms": (time.monotonic() - t_start) * 1000,
                               "pieces": n_pieces, "clause_ms": clause_times,
                               "audio_s": None if audio is None else len(audio) / 16000})

    server = UdsServer(args.socket, handler)
    await server.start()
    log.info("role=%s listening on %s (device %s)", args.role, args.socket, args.device)
    # warm-up: the first request for each new mel length pays a large one-off cost (observed
    # 0.7-10 s), so exercise a ladder of audio lengths for both prompt styles.
    try:
        t0 = time.time()
        rng = np.random.default_rng(0)
        for secs in (0.5, 1, 2, 4, 8, 15, 25, 30):
            a = (rng.standard_normal(int(16000 * secs)) * 0.01).astype(np.float32)
            for system in (ASR_PROMPT, DEFAULT_PERSONA):
                ids, wavs, lens = worker._build(system, [], a, None)
                for _ in worker.generate_stream(ids, wavs, lens, asyncio.Event(), {"temperature": 0.0}, 2):
                    pass
        for script, mode in (("kana", "first"), ("han", "first"), ("latin", "first"), ("kana", "any")):
            worker.script_ids(script, mode)
        log.info("warm-up done in %.1fs", time.time() - t0)
    except Exception as e:  # noqa: BLE001
        log.warning("warm-up failed: %s", e)
    asyncio.create_task(scheduler())
    await server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--role", choices=["main", "overlap"], default="main")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for torch (avoid oversubscription)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(args.threads)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
