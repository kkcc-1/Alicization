"""Native Windows transport for Alicization's V28 duplex controller.
The controller owns turn/revision/overlap/history. Only text goes back to the
Electron main process for the authenticated, cancellable Flash stream.
"""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from scipy.signal import resample_poly

from alicization.config import controller_config_from, load_pipeline_config
from alicization.core.controller import DuplexController
from alicization.core.session import DOWNLINK_RATE
from alicization.ipc.framing import PcmFrame
from alicization.tts.client import TtsResult
from alicization.turn.silero import SileroVAD
from alicization.turn.smart_turn import SmartTurn
from alicization.turn.stop_intent import detect_stop
from alicization.understand.client import Clause, RespondResult


class Engine:
    def __init__(self, path, models, decode, speak, send):
        self.config = load_pipeline_config(str(path / "configs/pipeline/desk_v28_windows.yaml"))
        self.vad_path = str(models / "vad-silero/silero_vad.onnx")
        self.smart = SmartTurn(str(models / "turn-smart-turn-v3/smart-turn-v3.2-cpu.onnx"))
        self.smart.predict(np.zeros(16000, np.float32))
        self.asr_pool = ThreadPoolExecutor(1, thread_name_prefix="qwen")
        self.tts_pool = ThreadPoolExecutor(1, thread_name_prefix="kokoro")
        self.decode, self.speak, self.send = decode, speak, send

    def session(self, sid):
        return Live(self, sid)


class Live:
    def __init__(self, engine, sid):
        self.engine, self.sid, self.closed = engine, sid, False
        self.queues = {}
        self.handle = 0
        self.candidate = None
        self.quiet_frames = 0
        self.request_no = 0
        self.vad = SileroVAD(engine.vad_path)
        c = controller_config_from(engine.config)
        c.input_language = c.reply_language = c.ear_language = "zh"
        c.asr_auto_language = c.language_switch_hint = False
        c.timezone = ""
        c.prefix_prime = False  # no remote dummy prompts
        c.turn_audio_dir = None
        # External tools, speaker identity, memory and proactive outreach are
        # separate server services. This audio session grants none of them.
        c.harness = c.earfix = c.addressee = c.repair = c.tools = c.resume = None
        c.max_turn_s = 30
        c.turn_model = {}  # Smart Turn on this 24 GB host
        c.turn_vote = {}
        c.endpoint.candidate_silence_ms = 64
        c.endpoint.recheck_interval_ms = 96
        c.endpoint.max_incomplete_wait_ms = 800
        c.endpoint.confirm_frames = 2
        c.endpoint.complete_threshold = .56
        c.barge_in_ms = 224
        c.overlap_decision_ms = 440
        c.client_cancel_nowait = True
        c.tts_sentence_mode = "clause"
        c.tts_emotion = False
        c.incomplete_probe = False
        c.fresh_reply_yield_ms = 120000  # yield to confirmed speech throughout playback
        c.fresh_reply_max_misses = 0
        c.thinking_safe_min_speech_ms = 0
        self.ctl = DuplexController(c, self, self, self, self, self.vad,
                                    engine.smart.predict, instance_id=sid)

    def post(self, kind, **data):
        if not self.closed:
            self.engine.send(live=self.sid, kind=kind, **data)

    async def send_event(self, ev):
        kind = ev["type"]
        if kind in ("input_audio_buffer.speech_started", "input.revision"):
            self.candidate = None
        if kind == "input_audio_buffer.speech_stopped" and not self.candidate:
            detector = self.ctl.detector
            if detector.turn_start is not None:
                start = max(self.ctl.ring.start, self.ctl._turn_end_pos, detector.turn_start - 4000)
                audio = self.ctl.ring.read(start, ev["at_sample"])
                if audio.size:
                    self.candidate = self.schedule(audio)
        if kind in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input.revision",
                    "turn.end", "response.created", "response.text.delta", "response.audio_complete",
                    "response.done", "playback.cancel", "response.cancelled_before_audio", "response.first_audio",
                    "response.first_token", "turn.score", "error", "overlap.decision"):
            self.post(kind, **{k:ev[k] for k in ("response_id","epoch","turn_id","text","cancelled_epoch",
                "at_sample","last_voiced_sample","complete_prob","reason","samples","status") if k in ev})

    async def send_audio(self, epoch, audio_handle, seq, start_sample, pcm16):
        self.post("pcm", epoch=epoch, start=start_sample, pcm=base64.b64encode(pcm16).decode("ascii"))

    def schedule(self, audio):
        t0 = time.perf_counter()
        def recognize(samples):
            text = self.engine.decode(samples)
            return text, round(1000*(time.perf_counter()-t0))
        return asyncio.get_running_loop().run_in_executor(self.engine.asr_pool, recognize, audio.copy())

    async def transcribe(self, audio, **kw):
        text, _ = await self.schedule(audio)
        return RespondResult(text=text, language="zh")

    phrase = transcribe

    async def respond(self, audio, history, **kw):
        response = self.ctl.session.current_response
        pending = self.candidate
        self.candidate = None
        prompt = kw.get("user_text", "")
        if not prompt and audio is not None:
            prompt, elapsed = await (pending or self.schedule(audio))
            self.post("transcript", text=prompt, ms=elapsed)
        prompt = (prompt or "").strip()
        intent = detect_stop(prompt)
        if not prompt or (intent and intent.kind == "bare"):
            # Intentional silence is a cancellation, not a failed generation.
            if response is not None and response is self.ctl.session.current_response:
                response.status = "cancelled"
            self.post("quiet")
            yield RespondResult(text="", cancelled=True, transcript=prompt, transcript_source="asr", finish_reason="stop",
                                stop_intent=intent.to_dict() if intent else None)
            return
        messages = []
        for item in [*history, {"role":"user","text":prompt}]:
            role = item["role"]
            text = (item.get("text") or item.get("content") or "").strip()
            if not text or role not in ("user","assistant") or (not messages and role != "user"):
                continue
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] = (messages[-1]["content"]+" "+text)[-2000:]
            else:
                messages.append({"role":role,"content":text[-2000:]})
        self.request_no += 1
        rid = str(self.request_no)
        queue = self.queues[rid] = asyncio.Queue()
        self.post("ask", request=rid, messages=messages[-21:])
        buf, total, nth = "", "", 0
        try:
            while True:
                part = await asyncio.wait_for(queue.get(), 30)
                if part.get("error"):
                    self.post("failure", text="DeepSeek 请求失败，请检查网络后继续。")
                    break
                if part.get("done"):
                    self.post("timing", ms=part["ms"], model=part["model"])
                    break
                text = part["text"]
                if not total:
                    yield {"event":"first_token"}
                total += text
                for char in text:
                    buf += char
                    if char in "。！？!?\n" or (char in "，,；" and len(buf)>= (2 if not nth else 22)) or (char == "、" and not nth and len(buf) >= 6):
                        if any(c.isalnum() for c in buf):
                            yield Clause(buf, nth, len(buf), 0, False)
                            nth += 1
                        buf = ""
            if any(c.isalnum() for c in buf):
                yield Clause(buf, nth, len(buf), 0, True)
            yield RespondResult(text=total, finish_reason="stop", transcript=prompt, transcript_source="asr",
                                transcript_status="ok", language="zh")
        finally:
            self.queues.pop(rid, None)
            self.post("abort", request=rid)

    async def cancel(self, rid):
        # Controller cancels the corresponding consumer task. Its finally block
        # tears down the matching network stream, not a newer response.
        pass

    def new_handle(self):
        self.handle += 1
        return self.handle

    async def synthesize(self, text, *, audio_handle, epoch=0, **kw):
        start = time.perf_counter()
        def render():
            wave = self.engine.speak(text)
            x = np.frombuffer(wave, dtype="<i2", offset=44).astype(np.float32)
            return resample_poly(x, DOWNLINK_RATE, 24000).clip(-32768,32767).astype("<i2")
        samples = await asyncio.get_running_loop().run_in_executor(self.engine.tts_pool, render)
        self.post("synth", ms=round(1000*(time.perf_counter()-start)), epoch=epoch)
        for i in range(0, len(samples), 4410):
            block = samples[i:i+4410]
            yield PcmFrame(epoch=epoch, audio_handle=audio_handle, seq=i//4410, start_sample=i,
                           n_samples=len(block), sample_rate=DOWNLINK_RATE, flags=0, pcm=block.tobytes())
        yield TtsResult(samples=len(samples), audio_s=len(samples)/DOWNLINK_RATE)

    async def feed(self, msg):
        if "request" in msg:
            q = self.queues.get(msg["request"])
            if q is not None:
                q.put_nowait(msg)
        elif "pcm" in msg:
            pcm = base64.b64decode(msg["pcm"], validate=True)
            # Run ASR speculatively during the endpoint decision. Only V28 may
            # commit the turn. Discard partial hypotheses as soon as voice resumes.
            detector = self.ctl.detector
            samples = np.frombuffer(pcm, "<i2").astype(np.float32)
            # The last 20 ms can already reveal a trailing pause even when
            # the packet started on the last voiced syllable.
            tail = samples[-320:]
            if np.mean(tail*tail) < (32768*.005)**2 and np.mean(samples*samples) < (32768*.02)**2:
                self.quiet_frames += 1
            else:
                self.quiet_frames = 0
                if detector.turn_start is not None and self.candidate:
                    self.candidate.cancel()
                    self.candidate = None
            await self.ctl.push_uplink(pcm)
            if (self.quiet_frames == 1 and not self.candidate and detector.turn_start is not None
                    and detector.position - detector.turn_start > 4096 and detector.state.name == "SPEAKING"):
                start = max(self.ctl.ring.start, self.ctl._turn_end_pos, detector.turn_start - 4000)
                if detector.position > start:
                    self.candidate = self.schedule(self.ctl.ring.read(start, detector.position))
        elif "ack" in msg:
            ack = msg["ack"]
            ack.update(instance_id=self.sid, sample_rate=DOWNLINK_RATE)
            if ack["reason"] == "cancelled":
                ack["reason"] = "cancel"
            if ack["reason"] == "ended":
                await self.ctl.on_playback_ended(ack)
            else:
                await self.ctl.on_playback_ack(ack)
        elif msg.get("interrupt"):
            await self.ctl.on_client_cancel({})

    async def close(self):
        self.closed = True
        await self.ctl.close()


async def serve(engine, listen):
    loop = asyncio.get_running_loop()
    live = None
    while line := await loop.run_in_executor(None, sys.stdin.readline):
        req = {}
        try:
            req = json.loads(line)
            sid = req.get("live")
            if sid:
                if req.get("open"):
                    if live:
                        await live.close()
                    live = engine.session(sid)
                    live.post("open")
                elif live and live.sid == sid:
                    if req.get("close"):
                        await live.close()
                        live = None
                    else:
                        await live.feed(req)
                continue
            t = time.perf_counter()
            if req["op"] == "asr":
                pcm = base64.b64decode(req["data"], validate=True)
                result = await loop.run_in_executor(engine.asr_pool, listen, pcm)
            else:
                data = await loop.run_in_executor(engine.tts_pool, engine.speak, req["data"])
                result = base64.b64encode(data).decode("ascii")
            engine.send(id=req["id"], result=result, ms=round((time.perf_counter()-t)*1000))
        except Exception as exc:
            traceback.print_exc()
            if req.get("live"):
                engine.send(live=req["live"], kind="failure", text="全双工服务异常，请重启会话。")
            else:
                engine.send(id=req.get("id"), error=type(exc).__name__)
    if live:
        await live.close()
