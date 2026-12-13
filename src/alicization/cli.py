"""ALICE Customer-Service Voice Agent command line.

  alicization serve --config configs/alice_customer_service_deepseek_flash_max.yaml [--host 127.0.0.1 --port 19810]

Workers are started alongside the server (see ``scripts/start_customer_service.sh``):
  python -m alicization.asr.worker ...
  python -m alicization.tts.alice_worker --base-only --fast-ar --codec-stream --compile ...
  python -m alicization.turn.voxturn_worker ...
  python -m alicization.brain.openai_worker ...
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="alicization")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="Start the ALICE customer-service Realtime API server")
    s.add_argument("--config", default="configs/alice_customer_service_deepseek_flash_max.yaml")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=19810)
    args = p.parse_args(argv)
    if args.cmd == "serve":
        from alicization.serving.app import run
        run(args.config, args.host, args.port)


if __name__ == "__main__":
    main()
