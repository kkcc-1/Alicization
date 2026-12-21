"""CPU speech workers for the embedded Mac companion."""
import asyncio
from math import gcd
from pathlib import Path
import re
import subprocess
import tempfile
import time

import soundfile as sf
from scipy.signal import resample_poly

from alicization.asr.backends import AsrOutput, Backend, guess_language
from alicization.config import resolve_voice_dir
from alicization.audio import f32_to_pcm16
from alicization.ipc.framing import FLAG_CLAUSE_END, FLAG_FINAL, PcmFrame

RATE = 44100
SAY = "/usr/bin/say"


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


def system_voices(listing):
    choices = {}
    preferred = {"zh": "Tingting", "ja": "Kyoko", "en": "Samantha"}
    scores = {}
    for line in listing.splitlines():
        match = re.match(r"^\s*(.+?)\s+([a-z]{2})[_-]([A-Z]{2})\s+", line)
        if match:
            name, lang, region = match.groups()
            score = 2 if name == preferred.get(lang) else int(region == {"zh": "CN", "ja": "JP", "en": "US"}.get(lang))
            if score > scores.get(lang, -1):
                scores[lang] = score
                choices[lang] = name
    return choices


def read_pcm(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError("empty system speech")
    mono = samples.mean(axis=1)
    if rate != RATE:
        factor = gcd(rate, RATE)
        mono = resample_poly(mono, RATE // factor, rate // factor)
    return f32_to_pcm16(mono)


class MacVoice:
    def __init__(self, cfg):
        self.voices = system_voices(subprocess.check_output(
            [SAY, "-v", "?"], text=True, encoding="utf8", timeout=12))
        self.refs = {}
        for lang, v in {"ja": cfg, **cfg.get("voices", {})}.items():
            ref = resolve_voice_dir(v).get("reference_audio")
            if ref:
                self.refs[ref] = lang if ref not in self.refs else None

    async def render(self, text, lang, cancel):
        # Write only to a private temporary file. Playback remains in ALICE's
        # cancellable audio queue so stop, mute and echo suppression still work.
        with tempfile.TemporaryDirectory(prefix="alice-voice-") as folder:
            path = Path(folder)/"speech.aiff"
            args = ["-v", self.voices[lang]] if lang in self.voices else []
            proc = await asyncio.create_subprocess_exec(
                SAY, *args, "-o", str(path), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            # Never interpret a spoken sentence as command-line switches or embedded speech commands.
            speak = asyncio.create_task(proc.communicate(text.replace("[[", " ").replace("]]", " ").encode()))
            stop = asyncio.create_task(cancel.wait())
            try:
                done, _ = await asyncio.wait([speak, stop], timeout=30, return_when=asyncio.FIRST_COMPLETED)
                if cancel.is_set():
                    return b""
                if speak not in done:
                    raise TimeoutError("system speech timeout")
                await speak
                if proc.returncode:
                    raise RuntimeError("system speech failed")
                return await asyncio.to_thread(read_pcm, path)
            finally:
                stop.cancel()
                if proc.returncode is None:
                    proc.kill()
                await asyncio.gather(speak, stop, return_exceptions=True)

    async def handle(self, ctx):
        req = ctx.req
        if req["op"] == "info":
            return await ctx.done(sample_rate=RATE, base_only=True, modes=["base"])
        if req["op"] == "warm_ref":
            return await ctx.done(ok=True)
        if req["op"] != "synthesize":
            return await ctx.fail("unsupported voice operation")
        text = re.sub(r"\[[a-zA-Z_ -]+\]", "", req["text"]).strip()
        lang = self.refs.get(req.get("reference_audio")) or guess_language(text)
        pcm = await self.render(text, lang, ctx.cancelled) if text and not ctx.cancelled.is_set() else b""
        count = 0
        for pos in range(0, len(pcm), 8820):
            if ctx.cancelled.is_set():
                break
            block = pcm[pos:pos + 8820]
            flags = FLAG_FINAL | FLAG_CLAUSE_END if pos + len(block) == len(pcm) else 0
            await ctx.emit_pcm(PcmFrame(req.get("epoch", 0), ctx.audio_handle, pos // 8820, count,
                                        len(block)//2, RATE, flags, block))
            count += len(block)//2
        await ctx.done(cancelled=ctx.cancelled.is_set(), natural_eos=not ctx.cancelled.is_set(),
                       samples=count, audio_s=count / RATE, frames=(count + 4409) // 4410)
