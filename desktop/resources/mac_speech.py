"""Apple Silicon speech workers for the embedded Mac companion."""
import asyncio
from math import gcd
from concurrent.futures import ThreadPoolExecutor
import re
import time

import numpy as np
from scipy.signal import resample_poly

from alicization.asr.backends import AsrOutput, Backend, guess_language
from alicization.config import resolve_voice_dir
from alicization.audio import f32_to_pcm16
from alicization.ipc.framing import FLAG_CLAUSE_END, FLAG_FINAL, PcmFrame

RATE = 44100


class SenseVoice(Backend):
    name = "sensevoice-onnx"

    def __init__(self, models):
        import sherpa_onnx
        self.engine = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(models/"model.int8.onnx"), tokens=str(models/"tokens.txt"),
            num_threads=4, language="auto", use_itn=True)

    def decode(self, audio):
        stream = self.engine.create_stream()
        stream.accept_waveform(16000, audio)
        self.engine.decode_stream(stream)
        return stream.result.text.strip(), stream.result.lang.strip("<|>")

    async def run(self, audio, language, max_new_tokens, cancel):
        if cancel.is_set():
            return AsrOutput("", cancelled=True)
        start = time.monotonic()
        text, lang = await asyncio.to_thread(self.decode, audio)
        return AsrOutput(text, text, lang or guess_language(text), cancelled=cancel.is_set(),
                         model_ms=1000 * (time.monotonic() - start))


LANGUAGES = {"zh": "chinese", "ja": "japanese", "en": "english"}


class MacVoice:
    """Run MLX on one thread. Only use the three locally verified reference pairs."""

    def __init__(self, cfg, models):
        self.path = models / "Qwen3-TTS-12Hz-0.6B-Base-4bit"
        self.refs = {"ja": cfg, **{k: resolve_voice_dir(cfg["voices"][k]) for k in ("en", "zh")}}
        self.languages = {v["reference_audio"]: k for k, v in self.refs.items()}
        if len(self.languages) != 3 or not all(v["reference_text"] for v in self.refs.values()):
            raise ValueError("missing speech presets")
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = asyncio.Lock()

    def load(self):
        from mlx_audio.tts.utils import load_model
        from mlx_audio.utils import load_audio
        self.model = load_model(str(self.path))
        if not self.model.speech_tokenizer.has_encoder:
            raise RuntimeError("missing reference encoder")
        self.audio = {k: load_audio(v["reference_audio"], sample_rate=self.model.sample_rate)
                      for k, v in self.refs.items()}

    def generate(self, text, lang):
        for chunk in self.model.generate(
            text, ref_audio=self.audio[lang], ref_text=self.refs[lang]["reference_text"],
            lang_code=LANGUAGES[lang], stream=True, streaming_interval=0.64,
            temperature=0.55, max_tokens=min(1024, max(96, len(text) * 8)),
        ):
            samples = np.asarray(chunk.audio).reshape(-1)
            if samples.size:
                divisor = gcd(chunk.sample_rate, RATE)
                yield f32_to_pcm16(resample_poly(samples, RATE // divisor, chunk.sample_rate // divisor))

    async def render(self, text, lang, cancel):
        loop = asyncio.get_running_loop()
        async with self.lock:
            stream = self.generate(text, lang)
            try:
                while not cancel.is_set():
                    pcm = await loop.run_in_executor(self.pool, next, stream, None)
                    if pcm is None or cancel.is_set():
                        break
                    yield pcm
            finally:
                await loop.run_in_executor(self.pool, stream.close)

    async def handle(self, ctx):
        req = ctx.req
        if req["op"] == "info":
            return await ctx.done(sample_rate=RATE, base_only=True, modes=["base"])
        if req["op"] == "warm_ref":
            return await ctx.done(ok=True)
        if req["op"] != "synthesize":
            return await ctx.fail("unsupported voice operation")
        text = re.sub(r"\[[a-zA-Z_ -]+\]", "", req["text"]).strip()
        lang = self.languages.get(req.get("reference_audio")) or guess_language(text) or "ja"
        count = seq = 0

        async def emit(block, final):
            nonlocal count, seq
            flags = FLAG_FINAL | FLAG_CLAUSE_END if final else 0
            await ctx.emit_pcm(PcmFrame(req.get("epoch", 0), ctx.audio_handle, seq, count,
                                        len(block)//2, RATE, flags, block))
            count += len(block)//2
            seq += 1

        if text and not ctx.cancelled.is_set():
            pending = None
            async for pcm in self.render(text, lang, ctx.cancelled):
                for pos in range(0, len(pcm), 8820):
                    if ctx.cancelled.is_set():
                        break
                    if pending:
                        await emit(pending, False)
                    pending = pcm[pos:pos + 8820]
            if not ctx.cancelled.is_set():
                if not pending:
                    return await ctx.fail("empty speech")
                await emit(pending, True)
        await ctx.done(cancelled=ctx.cancelled.is_set(), natural_eos=not ctx.cancelled.is_set(),
                       samples=count, audio_s=count / RATE, frames=seq)
