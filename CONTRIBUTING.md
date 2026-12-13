# Contributing to Alicization

Thank you for your interest in contributing to **Alicization**!

If you are using an AI coding agent (Claude Code, Codex, Cursor, Antigravity, etc.) to customize or extend a module, start by reading [`AGENT_GUIDE.md`](AGENT_GUIDE.md) — it documents every IPC wire protocol, YAML overlay convention, and verification step.

## Development Setup

```bash
git clone https://github.com/kkcc-1/Alicization.git
cd Alicization

python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[serve,dev]"
```

## Verification Checks

```bash
# Hardware, key & config preflight (zero GPU allocation)
python3 scripts/deploy_preflight.py --json

# Dry-run resolved pipeline config (zero GPU allocation)
bash scripts/deploy_standalone.sh print-config --config configs/pipeline/deploy_v28_proactive_companion.yaml

# Syntax & lint check
python -m compileall -q src/
ruff check src/
```

## Guidelines

1. **Preserve epoch-safe full-duplex invariants**: Any new brain, ASR, TTS, or turn-taking worker must handle `op=cancel` immediately and never block the FastAPI `/ws` event loop.
2. **Keep benchmark isolation intact**: Never turn on memory, proactive outreach, or ACP inside `configs/pipeline/deploy_v28_benchmark.yaml` (`ALICIZATION_BENCH=1` must remain strictly enforced).
3. **Zero host-specific paths**: Use `${DESK_DEPLOY:-./deploy}` or relative repository paths in configs and scripts.
4. **Respect third-party licenses**: Do not commit proprietary SDKs, non-redistributable datasets, or third-party voice/character assets without compatible licensing and attribution in `THIRD_PARTY_NOTICES.md`.
5. **Pull requests**: Keep PRs focused, include verification output, and note whether GPU hardware verification was performed.
