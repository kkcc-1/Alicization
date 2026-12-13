"""Headless FastAPI Realtime API server for the ALICE Customer-Service Voice Agent.

Routes:
  GET  /             -> service metadata (headless realtime mode)
  GET  /health       -> {"ok": true, "instance_id": ..., "sessions": n, ...}
  GET  /ready        -> 503 if a required worker is unavailable
  WS   /v1/realtime  -> OpenAI Realtime API WebSocket session (fail-closed Bearer auth)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import uuid
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from alicization.brain.style_director import build_director
from alicization.config import controller_config_from, load_pipeline_config
from alicization.core.controller import DuplexController
from alicization.serving.brains import BrainRegistry
from alicization.serving.desk import DeskSession
from alicization.serving.openai_realtime import (
    OpenAIRealtimeSession,
    RealtimeSink,
    check_realtime_auth,
    resolve_brain_id_for_model,
    resolve_realtime_api_key,
)
from alicization.serving.telephony_audio import parse_realtime_audio_format
from alicization.tts.client import TtsClient
from alicization.turn.silero import SileroVAD, VadConfig, build_vad
from alicization.turn.smart_turn import SmartTurn
from alicization.understand.client import UnderstandClient

log = logging.getLogger("serving")

DEFAULT_SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
DEFAULT_SMART_TURN_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
DEFAULT_SMART_TURN_FILE = "smart-turn-v3.2-gpu.onnx"
DEFAULT_SILERO_VAD_REPO = "istupakov/silero-vad-onnx"
DEFAULT_SILERO_VAD_REVISION = "cc801f548a0f17257006cf52ee319725ad7d0512"
DEFAULT_SILERO_VAD_FILE = "silero_vad.onnx"


def resolve_onnx_model(env_var: str, repo_id: str, filename: str, revision: str | None = None) -> str:
    """Return ``os.environ[env_var]`` when set; otherwise download/reuse pinned ``filename`` from Hugging Face."""
    val = (os.environ.get(env_var) or "").strip()
    if val:
        return val
    from huggingface_hub import hf_hub_download

    log.info("fetching %s/%s (rev=%s) from Hugging Face (set %s to use a local file)",
             repo_id, filename, (revision or "main")[:8], env_var)
    return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)


def validate_harness_config(harness_cfg: dict[str, Any]) -> None:
    """Validate harness configuration at startup. Raises ValueError on invalid keys."""
    from alicization.harness.runtime import HarnessConfig

    HarnessConfig.from_mapping(harness_cfg)


def create_app(config_path: str) -> FastAPI:
    cfg = load_pipeline_config(config_path)
    instance_id = "srv-" + uuid.uuid4().hex[:8]
    app = FastAPI(title="ALICE Customer-Service Voice Agent", version="0.1.0")

    state: dict[str, Any] = {"cfg": cfg, "instance_id": instance_id, "smart_turn": None, "sessions": 0}
    from alicization.turn.voxturn import TurnModelConfig, VoxTurnClient

    tm_cfg = TurnModelConfig.from_config((cfg.get("controller") or {}).get("turn_model"))
    vt_cfg = tm_cfg.voxturn if tm_cfg is not None else None
    state["voxturn"] = (
        VoxTurnClient(vt_cfg.socket, vt_cfg.timeout_ms, vt_cfg.cooldown_s)
        if vt_cfg is not None
        else None
    )
    socks = cfg.get("sockets", {})
    brains = BrainRegistry.from_config(cfg)
    if brains is not None:
        log.info("brains: default %s, %s", brains.default, ", ".join(f"{b.id}({b.arch})" for b in brains.items.values()))

    harness_cfg = dict((cfg.get("controller") or {}).get("harness") or {})
    harness_on = bool(harness_cfg.get("enabled"))
    if harness_on:
        validate_harness_config(harness_cfg)

    vad_cfg = VadConfig.from_config(cfg)
    if vad_cfg.max3:
        log.info("vad: max3, %d staggered instances every %d frames + never-reset Silero (floor %s dBFS, hold %s)",
                 vad_cfg.instances, vad_cfg.period_frames, vad_cfg.floor_dbfs, vad_cfg.plain_hold_frames)
    elif vad_cfg.staggered_reset:
        log.info("vad: staggered reset, %d instances, every %d frames", vad_cfg.instances, vad_cfg.period_frames)
    if vad_cfg.word_layer is not None:
        log.info("vad: word layer %s", vad_cfg.word_layer.describe())
    if vad_cfg.speech_gate is not None:
        sg = vad_cfg.speech_gate
        log.info("vad: speech gate min=%.1f dBFS when floor>=%.1f dBFS (rms=%d fr, floor=%d fr p%.0f)",
                 sg.min_speech_dbfs, sg.floor_dbfs, sg.rms_window_frames, sg.floor_window_frames, sg.floor_percentile)

    rt_cfg = dict(cfg.get("realtime_api") or {})
    if not rt_cfg.get("enabled"):
        raise ValueError("realtime_api.enabled must be true for the headless customer-service server")
    rt_path = str(rt_cfg.get("path") or "/v1/realtime")
    if not resolve_realtime_api_key(rt_cfg):
        log.warning(
            "realtime_api: %s has no API key configured (%s is unset) — connections will fail closed (4401) "
            "until the key is set",
            rt_path,
            rt_cfg.get("api_key_env") or "realtime_api.api_key",
        )
    rt_default_in = parse_realtime_audio_format(rt_cfg.get("default_input_format") or {"type": "audio/pcmu"})
    rt_default_out = parse_realtime_audio_format(rt_cfg.get("default_output_format") or {"type": "audio/pcmu"})
    rt_pace = bool(rt_cfg.get("pace_virtual_playback", True))
    rt_default_model = str(rt_cfg.get("default_model") or "alice")
    log.info("realtime_api: enabled on %s (in=%s, out=%s)", rt_path, rt_default_in.ga_dict, rt_default_out.ga_dict)

    @app.on_event("startup")
    async def _startup() -> None:
        if vad_cfg.word_layer is not None:
            from alicization.turn.word_layer import preload_models

            await asyncio.to_thread(preload_models, vad_cfg.word_layer)
        state["smart_turn"] = SmartTurn(
            resolve_onnx_model(
                "SMART_TURN_ONNX",
                DEFAULT_SMART_TURN_REPO,
                DEFAULT_SMART_TURN_FILE,
                DEFAULT_SMART_TURN_REVISION,
            )
        )
        state["silero_onnx"] = resolve_onnx_model(
            "SILERO_VAD_ONNX",
            DEFAULT_SILERO_VAD_REPO,
            DEFAULT_SILERO_VAD_FILE,
            DEFAULT_SILERO_VAD_REVISION,
        )
        vt = state["voxturn"]
        if vt is not None:
            if await asyncio.to_thread(vt.ping, 1000.0):
                log.info("voxturn worker up: %s (languages %s, threshold %s, re-check %s ms)",
                         vt.path, vt_cfg.languages, vt_cfg.complete_threshold, vt_cfg.recheck_interval_ms)
            else:
                log.warning("voxturn worker not reachable at %s (%s); smart-turn is used until it answers",
                            vt.path, vt.last_error)
        state["director"] = build_director(cfg.get("style_director"), (cfg.get("tts") or {}).get("default_emotion"))
        log.info("style director: %s", type(state["director"]).__name__)
        log.info("instance %s ready; config %s", instance_id, config_path)

    @app.get("/")
    async def root_status() -> JSONResponse:
        return JSONResponse({
            "service": "ALICE Customer-Service Voice Agent",
            "mode": "headless-realtime",
            "realtime_path": rt_path,
            "health": "/health",
        })

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({
            "ok": True,
            "instance_id": instance_id,
            "sessions": state["sessions"],
            **({"turn_model": {"voxturn": state["voxturn"].state}} if state["voxturn"] is not None else {}),
        })

    @app.get("/ready")
    async def ready() -> JSONResponse:
        # Probe the sockets a new call would use without generating a paid request.
        async def probe(path: str) -> bool:
            client = UnderstandClient(path)
            try:
                async with asyncio.timeout(1):
                    await client.connect_once()
                    return await client.ping()
            except Exception:
                return False
            finally:
                client.close()

        def probe_voxturn(path: str) -> bool:
            # A readiness request must not reset the live client's failure cooldown.
            client = VoxTurnClient(path)
            try:
                return client.ping(1000.0)
            finally:
                client.close()

        checks = {
            "asr": probe(socks["understand_overlap"]),
            "tts": probe(socks["tts"]),
            "brain": probe(brains[brains.default].socket if brains else socks["understand_main"]),
        }
        if vt_cfg is not None:
            checks["voxturn"] = asyncio.to_thread(probe_voxturn, vt_cfg.socket)
        workers = dict(zip(checks, await asyncio.gather(*checks.values())))
        ok = all(workers.values()) and bool(resolve_realtime_api_key(rt_cfg))
        return JSONResponse({"ok": ok, "workers": workers, "sessions": state["sessions"]},
                            status_code=200 if ok else 503)

    @app.websocket(rt_path)
    async def realtime_endpoint(ws: WebSocket) -> None:
        if not check_realtime_auth(ws, rt_cfg):
            await ws.close(code=4401, reason="unauthorized")
            return
        await ws.accept()
        state["sessions"] += 1
        req_model = (ws.query_params.get("model") or "").strip() or rt_default_model
        sink = RealtimeSink(ws, in_fmt=rt_default_in, out_fmt=rt_default_out, pace_virtual_playback=rt_pace)
        desk = DeskSession(brains, None)
        und = UnderstandClient(socks["understand_main"]) if brains is None else None
        ov = UnderstandClient(socks["understand_overlap"]) if socks.get("understand_overlap") else None
        tts = TtsClient(socks["tts"])
        tts_multi = TtsClient(socks["tts_multilingual"]) if socks.get("tts_multilingual") else None
        ctl: DuplexController | None = None
        try:
            if und is not None:
                await und.connect()
            else:
                assert desk.pool is not None and brains is not None
                bid = resolve_brain_id_for_model(brains, req_model) or brains.default
                und = await desk.pool.get(bid)
                desk.brain_id = bid
            if ov is not None:
                await ov.connect()
            await tts.connect()
            if tts_multi is not None:
                try:
                    await tts_multi.connect(retries=3)
                except Exception as e:  # noqa: BLE001
                    log.warning("realtime: multilingual TTS unavailable: %s", e)
                    tts_multi = None
            ccfg = controller_config_from(cfg)
            ccfg.turn_audio_dir = cfg.get("turn_audio_dir")
            silero_path = (
                (os.environ.get("SILERO_VAD_ONNX") or "").strip()
                or state.get("silero_onnx")
                or resolve_onnx_model(
                    "SILERO_VAD_ONNX",
                    DEFAULT_SILERO_VAD_REPO,
                    DEFAULT_SILERO_VAD_FILE,
                    DEFAULT_SILERO_VAD_REVISION,
                )
            )
            silero = build_vad(silero_path, vad_cfg, plain=SileroVAD)
            harness = None
            if harness_on:
                from alicization.harness.runtime import build_runtime

                harness = build_runtime(ccfg.harness)
            ctl = DuplexController(
                ccfg,
                sink,
                und,
                ov,
                tts,
                silero,
                state["smart_turn"].predict,
                instance_id=instance_id,
                director=state["director"],
                tts_multi=tts_multi,
                harness=harness,
                word_layer=vad_cfg.word_layer,
                turn_model_client=state["voxturn"],
            )
            desk.attach(ctl)
            if ctl.harness is not None:
                await ctl.harness_start()
            rt_sess = OpenAIRealtimeSession(
                ws,
                ctl,
                sink,
                model_name=req_model,
                in_fmt=rt_default_in,
                out_fmt=rt_default_out,
                instructions_suffix=str(rt_cfg.get("instructions_suffix") or ""),
            )
            log.info("realtime session %s opened (model=%s, brain=%s)", ctl.session.session_id, req_model, desk.brain_id)
            await rt_sess.run()
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001
            log.exception("realtime session failed")
            with contextlib.suppress(Exception):
                await sink.send_json({
                    "type": "error",
                    "error": {
                        "type": "server_error",
                        "code": "session_failed",
                        "message": "Internal session error",
                    },
                })
        finally:
            state["sessions"] -= 1
            await sink.close()
            if ctl is not None:
                await ctl.close()
                out_dir = cfg.get("session_log_dir")
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                    with open(os.path.join(out_dir, f"{ctl.session.session_id}.jsonl"), "w", encoding="utf-8") as f:
                        for e in ctl.session.events:
                            f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
                log.info("realtime session %s closed", ctl.session.session_id)
            for c in (und if brains is None else None, ov, tts, tts_multi):
                if c is not None:
                    c.close()
            desk.close()

    return app


def run(config_path: str, host: str = "127.0.0.1", port: int = 19810) -> None:
    import uvicorn

    if host != "127.0.0.1":
        raise ValueError("Use the loopback host 127.0.0.1")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run(create_app(config_path), host=host, port=port, log_level="info", ws_max_size=8 * 1024 * 1024)
