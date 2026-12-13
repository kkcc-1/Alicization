"""earfix worker: transcript recovery over the workers' UDS protocol (runs in envs/earfix).

usage:
  python -m alicization.earfix.worker --socket PATH --config configs/earfix/desk.yaml

Protocol (ipc/uds.py framing; one ``done`` frame per request):
  op=fix    {text, lang?, persona?, user?, session?, prev?, context?: [{role, text}], deadline_ms?}
            -> {done, text, note, action: none|keep|note|rewrite, candidates, probs, chosen?, error, timing}
               ``text`` is what the brain should read (rewritten or as heard); ``note`` is a line to append to it.
  op=learn  {turns: [{role: user|assistant|lookup, text}], persona?, user?, session?}
            -> {done, added, skipped, aliases, ms}   (callers do not wait for it)
  op=repair {request, text, lang?, persona?, user?, session?}
            -> {done, ok, fixed, old, new, how, unique, alternatives, hint_pattern, hints, reason, ms}
               (controller.repair: the spelled-out correction resolved against the pending request; no model call)
  op=learn_correction {surface, lang?, reading?, user?, session?} -> {done, added, layers}
  op=info   -> {done, personas, domain, users_loaded, sessions, stats, ...}
  op=reload -> {done, personas, domain, ms}   persona cards and domain files again; user layers re-read lazily
  op=ping / op=cancel: handled by UdsServer.

Start-up loads the dictionaries and lexicons and warms the judge before the socket is opened, so the first turn of
a conversation never pays the ~2 s dictionary load.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path

from alicization.ipc.uds import RequestContext, UdsServer

from .service import EarfixService, ServiceConfig

log = logging.getLogger("earfix_worker")


class EarfixWorker:
    def __init__(self, svc: EarfixService):
        self.svc = svc

    async def handle(self, ctx: RequestContext) -> None:
        op = ctx.req.get("op")
        if op == "fix":
            r = await self.svc.fix(ctx.req)
            await ctx.done(**r)
        elif op == "learn":
            # a cancel from the client (the user started a new turn) stops the learn and its model request
            job = asyncio.create_task(self.svc.learn(ctx.req))
            stop = asyncio.create_task(ctx.cancelled.wait())
            await asyncio.wait({job, stop}, return_when=asyncio.FIRST_COMPLETED)
            stop.cancel()
            if not job.done():
                job.cancel()
                try:
                    await job
                except BaseException:  # noqa: BLE001
                    pass
                self.svc.stats["learn_cancelled"] = self.svc.stats.get("learn_cancelled", 0) + 1
                await ctx.done(cancelled=True)
                return
            r = job.result()
            if r.get("added") or r.get("aliases"):
                log.info("learn user=%s added=%s aliases=%s", ctx.req.get("user"),
                         [a["surface"] for a in r["added"]], r.get("aliases"))
            await ctx.done(**r)
        elif op == "repair":
            await ctx.done(**self.svc.repair(ctx.req))
        elif op == "repair_verify":
            await ctx.done(**self.svc.repair_verify(ctx.req))
        elif op == "learn_correction":
            await ctx.done(**self.svc.learn_correction(ctx.req))
        elif op == "info":
            await ctx.done(**self.svc.info())
        elif op == "reload":
            await ctx.done(**self.svc.load())
        else:
            await ctx.fail(f"unknown op {op}")


def load_config(path: str | None) -> ServiceConfig:
    if not path:
        return ServiceConfig()
    import yaml  # type: ignore
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ServiceConfig.from_mapping(d.get("earfix", d))


async def serve(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.user_dir:
        cfg.user_dir = args.user_dir
    svc = EarfixService(cfg)
    t = time.perf_counter()
    loaded = svc.load()
    if not args.no_warmup:
        w = await svc.warmup()
        log.info("warm-up: %s", {k: (round(v) if isinstance(v, float) else v) for k, v in w.items()})
    log.info("lexicons: %s (%.0f ms)", loaded, (time.perf_counter() - t) * 1000)
    server = UdsServer(args.socket, EarfixWorker(svc).handle)
    await server.start()
    note_str = f"{cfg.note_min_prob:.2f}" if cfg.note_min_prob is not None else "off"
    log.info("earfix listening on %s (rewrite >= %.2f, note >= %s)", args.socket, cfg.rewrite_min_prob, note_str)
    try:
        await server.serve_forever()
    finally:
        await svc.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--socket", required=True)
    p.add_argument("--config", help="YAML with an `earfix:` block (or the block itself)")
    p.add_argument("--user-dir", help="overrides the config's user_dir")
    p.add_argument("--no-warmup", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
