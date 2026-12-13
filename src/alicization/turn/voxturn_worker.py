"""VoxTurn v1 worker: end-of-turn probability of 16 kHz user audio over a unix socket (turn/voxturn.py protocol).

    <python> -m alicization.turn.voxturn_worker --socket PATH --model-dir SNAPSHOT [--device cuda] [--no-fast]
                                                 [--threads 2]

``<python>`` is the Python environment with torch / transformers / peft installed, not necessarily the
server's .venv. The model code is the snapshot's own ``voxturn.py`` (CC BY-NC 4.0), imported from ``--model-dir``
and never copied into this repository. Usage as the model card's pipecat / livekit plugins: audio only (no text), the
English prompt (``lang="en"``), ``speaker="user"``, question ``eot``, P(yes), the last 8 s.

Default is the deployment mode (``fast=True``: merged LoRA weights, CUDA graphs); ``--no-fast`` is the exact
evaluation computation. The model is warmed up on several audio lengths before the socket is bound; then the log says
``voxturn worker ready``. One request is computed at a time (a lock); every connection has its own thread.

Ops (a JSON frame ``{"id", "op", ...}``; the answer is one JSON frame with the same ``id``):
  score  + a float32 frame of ``n`` samples  -> {"id", "p_eot", "model_ms"}   (or {"id", "error"})
  info                                       -> {"id", "model_dir", "fast", "device", ...}
  ping                                       -> {"id", "pong": true}
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import socketserver
import sys
import threading
import time
from typing import Any

import numpy as np

from alicization.ipc.framing import KIND_JSON, encode_json
from alicization.turn.voxturn import KIND_F32, SR, WINDOW_SAMPLES, recv_frame

log = logging.getLogger("voxturn_worker")


class VoxTurnScorer:
    """The model as used here: audio only, English prompt, user speaking, P(eot = yes) of the last 8 s."""

    def __init__(self, model_dir: str, device: str = "cuda", fast: bool = True, threads: int = 2):
        import torch
        torch.set_num_threads(threads)
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        from voxturn import VoxTurn  # the snapshot's own module (CC BY-NC 4.0)
        self.torch = torch
        self.model = VoxTurn.from_pretrained(model_dir, device=device, fast=fast)
        self.info = {"model_dir": model_dir, "device": device, "fast": bool(fast and device.startswith("cuda")),
                     "threads": threads, "torch": torch.__version__, "window_s": WINDOW_SAMPLES / SR, "lang": "en",
                     "text": None, "speaker": "user", "question": "eot"}

    def __call__(self, audio: np.ndarray) -> float:
        a = np.asarray(audio, np.float32)[-WINDOW_SAMPLES:]
        r = self.model.predict_batch([{"audio": a, "text": None, "lang": "en", "speaker": "user"}], questions=("eot",))
        return float(r[0]["eot"]["yes"])

    def sync(self) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()


def warm_up(score, lengths_s=(0.5, 1.0, 2.0, 4.0, 8.0, 12.0), repeats: int = 3) -> list[float]:
    rng = np.random.default_rng(0)
    times = []
    for s in lengths_s:
        for _ in range(repeats):
            t0 = time.perf_counter()
            score((0.05 * rng.standard_normal(int(s * SR))).astype(np.float32))
            times.append((time.perf_counter() - t0) * 1000)
    return times


class Handler(socketserver.BaseRequestHandler):
    server: WorkerServer

    def handle(self) -> None:
        sock: socket.socket = self.request
        while True:
            try:
                kind, body = recv_frame(sock)
            except (ConnectionError, OSError, ValueError):
                return
            if kind != KIND_JSON:
                return                                     # out of sync: drop the connection
            try:
                req = json.loads(body.decode("utf-8"))
            except ValueError:
                return
            rid = req.get("id")
            try:
                out = self.server.answer(req, sock)
            except (ConnectionError, OSError):
                return
            except Exception as e:  # noqa: BLE001 - report to the client
                out = {"error": f"{type(e).__name__}: {e}"}
            try:
                sock.sendall(encode_json({"id": rid, **out}))
            except OSError:
                return


class WorkerServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, path: str, score, info: dict[str, Any], sync=None):
        self.score_fn = score
        self.sync = sync or (lambda: None)
        self.meta = info
        self.lock = threading.Lock()
        from alicization.ipc.uds import af_unix_path
        self.n_scored = 0
        super().__init__(af_unix_path(path), Handler)

    def answer(self, req: dict[str, Any], sock: socket.socket) -> dict[str, Any]:
        op = req.get("op")
        if op == "score":
            n = int(req.get("n", -1))
            if int(req.get("sr", SR)) != SR:
                raise ValueError(f"sample rate must be {SR}")
            kind, body = recv_frame(sock)
            if kind != KIND_F32 or len(body) != 4 * n:
                raise ConnectionError("bad audio frame")     # the stream cannot be trusted any more
            audio = np.frombuffer(body, dtype="<f4")
            with self.lock:
                t0 = time.perf_counter()
                p = self.score_fn(audio)
                self.sync()
                ms = (time.perf_counter() - t0) * 1000
                self.n_scored += 1
            return {"p_eot": p, "model_ms": round(ms, 3)}
        if op == "info":
            return {**self.meta, "n_scored": self.n_scored}
        if op == "ping":
            return {"pong": True}
        raise ValueError(f"unknown op {op!r}")


def serve(path: str, score, info: dict[str, Any], sync=None) -> WorkerServer:
    if os.path.exists(path):
        os.unlink(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return WorkerServer(path, score, info, sync)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-fast", action="store_true", help="exact evaluation computation (no merged LoRA / CUDA graphs)")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    t0 = time.time()
    scorer = VoxTurnScorer(a.model_dir, device=a.device, fast=not a.no_fast, threads=a.threads)
    log.info("model loaded in %.1f s (%s)", time.time() - t0, json.dumps(scorer.info))
    times = warm_up(scorer)
    log.info("warm-up: %d calls, last %.1f ms", len(times), times[-1])
    srv = serve(a.socket, scorer, scorer.info, scorer.sync)

    def stop(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("voxturn worker ready on %s", a.socket)
    try:
        srv.serve_forever(poll_interval=0.2)
    finally:
        srv.server_close()
        try:
            os.unlink(a.socket)
        except OSError:
            pass
        log.info("voxturn worker stopped")


if __name__ == "__main__":
    main()
