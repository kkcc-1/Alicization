"""alicization command line.

  alicization serve --config configs/pipeline/deploy_v28_proactive_companion.yaml [--host 127.0.0.1 --port 18800]
Workers are started separately (they may live in different environments):
  .venv/bin/python -m alicization.tts.alicization_worker ...
"""

from __future__ import annotations

import argparse
import os


def _configure_native_threads() -> None:
    """Default OpenBLAS (numpy's BLAS) to one thread before anything imports numpy.

    Uncapped, OpenBLAS starts one thread per core and workers busy-wait after threaded
    calls. ``setdefault`` preserves an explicit OPENBLAS_NUM_THREADS override.
    ``serving.app.run`` re-applies the cap with threadpoolctl in case numpy was
    imported before this ran."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main(argv: list[str] | None = None) -> None:
    _configure_native_threads()        # first: must run before numpy is loaded
    p = argparse.ArgumentParser(prog="alicization")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--config", default="configs/pipeline/deploy_v28_proactive_companion.yaml")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=18800)
    args, _rest = p.parse_known_args(argv)
    if args.cmd == "serve":
        from alicization.serving.app import run
        run(args.config, args.host, args.port)


if __name__ == "__main__":
    main()
