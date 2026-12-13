"""Manual test CLI for background agents over ACP.

    python -m alicization.harness.backends.cli list
    python -m alicization.harness.backends.cli preflight [--backend NAME | --all] [--session] [--cwd DIR]
    python -m alicization.harness.backends.cli chat [--backend NAME] [--cwd DIR]

`chat` reads prompts from the terminal and prints events. While a permission request is pending,
answer `y` (allow once) or `n` (deny); `/cancel [job]` stops the running turn, `/status` prints the
panel snapshot, `/quit` exits. `--config FILE` (YAML or JSON) replaces this machine's default config.
Sending a prompt to a real agent uses its model and can change files in the session cwd.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .acp import BackendError
from .registry import BackendRegistry


def _registry(args) -> BackendRegistry:
    return BackendRegistry.from_file(args.config) if args.config else BackendRegistry.from_config(None)


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2), flush=True)


async def cmd_list(args) -> int:
    reg = _registry(args)
    for name, c in reg.configs.items():
        mark = "*" if name == reg.default_name else " "
        print(f"{mark} {name:10s} argv={c.argv} cwd={c.cwd} session_mode={c.session_mode} "
              f"env_keys={sorted(c.env)}")
    return 0


async def cmd_preflight(args) -> int:
    reg = _registry(args)
    names = reg.names() if args.all else [args.backend or reg.default_name]
    rc = 0
    try:
        for name in names:
            backend = reg.get(name)
            out: dict = {"backend": name}
            try:
                out["preflight"] = (await backend.preflight()).to_dict()
                if args.session:
                    out["session"] = (await backend.create_session(args.cwd)).to_dict()
            except BackendError as exc:
                out["error"] = str(exc)
                rc = 1
            out["stderr_log"] = backend.stderr_log
            _print(out)
    finally:
        await reg.close()
    return rc


def _fmt(ev) -> str:
    d = ev.to_dict()
    d.pop("backend", None)
    d.pop("session_id", None)
    kind = d.pop("type")
    if kind == "activity":
        return f"[{ev.job_ref}] {ev.kind}{'/' + ev.tool_status if ev.tool_status else ''}: {ev.text}"
    if kind == "permission_request":
        opts = ", ".join(f"{o.option_id}({o.kind})" for o in ev.options or ())
        return (f"[{ev.job_ref}] PERMISSION {ev.request_id}: {ev.title}\n"
                f"    details={json.dumps(ev.details.to_dict() if ev.details else {}, ensure_ascii=False)}\n"
                f"    options={opts} important={ev.important}\n    answer y / n")
    return f"{kind}: {json.dumps(d, ensure_ascii=False)}"


async def cmd_chat(args) -> int:
    reg = _registry(args)
    backend = reg.get(args.backend)
    try:
        _print({"preflight": (await backend.preflight()).to_dict()})
        session = await backend.create_session(args.cwd)
        _print({"session": session.to_dict()})
    except BackendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        await reg.close()
        return 1
    stream = backend.events(session)

    async def printer():
        async for ev in stream:
            print(_fmt(ev), flush=True)

    printer_task = asyncio.create_task(printer())
    loop = asyncio.get_running_loop()
    print("type a prompt; y/n answers the oldest pending permission; /cancel, /status, /quit", flush=True)
    try:
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            if line == "/quit":
                break
            if line == "/status":
                _print(reg.snapshot())
                continue
            if line.startswith("/cancel"):
                parts = line.split()
                print("cancel:", await backend.cancel(session, parts[1] if len(parts) > 1 else None), flush=True)
                continue
            pending = backend.broker.pending(backend=backend.name)
            if line in ("y", "n") and pending:
                res = await backend.respond_permission(pending[0].request_id, "allow" if line == "y" else "deny")
                print(f"vote: {res.status} outcome={res.outcome} option={res.option_id} "
                      f"{res.reason or ''}", flush=True)
                continue
            receipt = await backend.prompt(session, line)
            print("receipt:", json.dumps(receipt.to_dict(), ensure_ascii=False), flush=True)
    finally:
        await reg.close()
        printer_task.cancel()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m alicization.harness.backends.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML or JSON backend config (default: this machine's claude/codex)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("preflight")
    p.add_argument("--backend")
    p.add_argument("--all", action="store_true")
    p.add_argument("--session", action="store_true", help="also open a session (no prompt is sent)")
    p.add_argument("--cwd")
    c = sub.add_parser("chat")
    c.add_argument("--backend")
    c.add_argument("--cwd")
    args = ap.parse_args(argv)
    fn = {"list": cmd_list, "preflight": cmd_preflight, "chat": cmd_chat}[args.cmd]
    try:
        return asyncio.run(fn(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
