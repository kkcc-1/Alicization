"""Local Windows speech process. The pipe carries one JSON message per line, never API keys."""
import base64
import ctypes
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import wave

out, sys.stdout = sys.stdout, sys.stderr
started = time.perf_counter()
os.environ["HF_HUB_OFFLINE"] = "1"
if sys.platform == "win32":
    # Some conda installations ship an older VC runtime incompatible with torch.
    system = Path(os.environ["SystemRoot"]) / "System32"
    runtimes = [ctypes.WinDLL(str(system / (n + ".dll"))) for n in (
        "vcruntime140", "vcruntime140_1", "msvcp140", "msvcp140_1", "msvcp140_2", "msvcp140_atomic_wait")]

import torch
import numpy as np
from qwen_asr import Qwen3ASRModel
from kokoro import KModel
from misaki.zh import ZHG2P

torch.set_num_threads(4)
# TF32 accelerates FP32 matmuls in the synthesizer on the desktop GPU.
torch.backends.cuda.matmul.allow_tf32 = True
models = Path(sys.argv[1]).resolve() / "models"
device = "cuda:0"
asr = Qwen3ASRModel.from_pretrained(str(models / "Qwen3-ASR-1.7B"),
    dtype=torch.bfloat16, device_map=device, max_new_tokens=160, attn_implementation="sdpa",
    local_files_only=True)
root = models / "Kokoro-82M-v1.1-zh"
tts = KModel(repo_id="hexgrad/Kokoro-82M-v1.1-zh", config=str(root / "config.json"),
             model=str(root / "kokoro-v1_1-zh.pth")).to(device).eval()
voice = torch.load(root / "voices" / "zf_001.pt", map_location=device, weights_only=True)
assert next(asr.model.parameters()).is_cuda and next(tts.parameters()).is_cuda

alphabet = "诶 比 西 迪 伊 艾弗 吉 艾尺 爱 杰 开 艾勒 艾姆 恩 欧 皮 丘 阿尔 艾斯 提 优 维 达布留 艾克斯 歪 贼".split()
zh = ZHG2P(version="1.1")
def english(word):
    return zh("".join(alphabet[ord(c)-65] for c in word.upper() if "A" <= c <= "Z"))[0]

def convert(text):
    # Make ranges audible. Otherwise the frontend drops the dash and reads two
    # consecutive times ("九点九点二十五分").
    text = re.sub(r"(\d{1,2}[:：]\d\d)\s*[-~–—－～]\s*(?=\d{1,2}[:：]\d\d)", r"\1到", text)
    text = re.sub(r"(?<=\d)\s*[-~–—－～]\s*(?=\d+\s*(?:分钟|秒|小时|天|元|人|次))", "到", text)
    def clock(m):
        hour, minute = int(m[1]), int(m[2])
        return str(hour)+"点"+(("零" if minute < 10 else "")+str(minute)+"分" if minute else "")
    text = re.sub(r'(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)(?!\d)', clock, text)
    text = re.sub(r"(?i)\balice\b", "爱丽丝", text)
    text = re.sub(r"(?i)\bdeepseek\b", "深度求索", text)
    return re.sub(r"[*_#\x60~]", "", text).strip()

def render(text):
    phones = zh(text, en_callable=english)[0]
    if len(phones) > min(490, len(voice)):
        if len(text) == 1:
            raise ValueError("unsupported symbol")
        mid = len(text)//2
        yield from render(text[:mid])
        yield from render(text[mid:])
    elif phones.strip() and any(c.isalnum() for c in text):
        yield tts(phones, voice[len(phones)-1], speed=1.04).numpy()

@torch.inference_mode()
def speak(text):
    chunks = list(render(convert(text)))
    if not chunks:
        raise ValueError("empty speech")
    # Keep a short consonant lead-in and a natural breath, not the model's full padding.
    samples = np.concatenate(chunks)
    frames = samples[:len(samples)//240*240].reshape(-1, 240)
    active = np.flatnonzero(np.mean(frames**2, axis=1) > 0.0015**2)
    if not active.size:
        raise ValueError("silent synthesis")
    tail = 20 if text.rstrip().endswith(("。", "？", "！", "?", "!")) else 10
    samples = samples[max(0, active[0]-1)*240:(active[-1]+1+tail)*240]
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes((np.clip(samples, -1, 1)*32767).astype("<i2").tobytes())
    return data.getvalue()


import asyncio
resources = Path(__file__).resolve().parent
repo = resources / 'v28'
if not repo.exists():
    repo = resources.parents[1]
sys.path[:0] = [str(resources), str(repo / 'src')]
from fast_asr import GraphDecoder
from v28_live import Engine, serve

context = ("中文口语对话，常见话题有日程安排、时间、会议、购物、学习、职场沟通和日常陪伴。"
               "常用词：标记、标成、紧急、日历、预订、订好、番茄钟、半小时、一刻、三刻、几点、分钟。")

decoder = GraphDecoder(asr, context)

def listen(pcm):
    return decoder(np.frombuffer(pcm, dtype='<i2').astype(np.float32)/32768)

def send(**data):
    print(json.dumps(data, ensure_ascii=True), file=out, flush=True)

sample = speak("你好，我在听。")
from scipy.signal import resample_poly
warm = resample_poly(np.frombuffer(sample[44:], dtype="<i2").astype(float), 2, 3).clip(-32768,32767).astype("<i2")
check = listen(warm.tobytes())
engine = Engine(repo, models, decoder, speak, send)
send(ready=True, duplex=True, gpu=torch.cuda.get_device_name(), asr=str(next(asr.model.parameters()).device),
     tts=str(next(tts.parameters()).device), memoryMiB=round(torch.cuda.memory_allocated()/1048576),
     warmupMs=round((time.perf_counter()-started)*1000), check=check)
asyncio.run(serve(engine, listen))
