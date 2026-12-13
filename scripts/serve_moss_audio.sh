#!/usr/bin/env bash
# MOSS-Audio (OpenMOSS) as an OpenAI-compatible model server for the audio-in brain configs (b4_moss_*).
# Runs in the foreground (scripts/brain_stack.sh backgrounds it and records the PID).
#
#   GPU=2 PORT=18851 GMU=0.15 MODEL=OpenMOSS-Team/MOSS-Audio-8B-Instruct SERVED_NAME=moss-audio-8b-instruct \
#     scripts/serve_moss_audio.sh
#
# transformers inference in envs/moss-audio (torch 2.9.1 cu128, transformers 4.57.1, nvrtc 12.9.86, ptxas 12.9);
# model code from the MOSS-Audio checkout in downloads/github/MOSS-Audio (66326e6). One request at a time.
# GMU is the per-process memory fraction of the card (275 GB B300: 0.15 = 41 GB; 8B bf16 weights are 18 GB).
# Paths default under $WORKSPACE (scripts/serve_common.sh); STACK_DRY_RUN=1 prints the command and exits.
set -euo pipefail
SERVE_DRY_RUN_SUPPORTED=1   # this script calls serve_dry_run before exec
source "$(cd "$(dirname "$0")" && pwd)/serve_common.sh"
export CUDA_VISIBLE_DEVICES=${GPU:-2}
PY=${MOSS_PYTHON:-${ALICIZATION_MAIN:-$W}/envs/moss-audio/bin/python}
CMD=("$PY" "$HERE/serve_moss_audio.py" --model "${MODEL:?MODEL=<hub id or dir>}"
  --served-name "${SERVED_NAME:-moss-audio}" --port "${PORT:-18851}" --mem-fraction "${GMU:-0.15}"
  --moss-src "${MOSS_SRC:-$W/downloads/github/MOSS-Audio}"
  --reasoning-extra-tokens "${REASONING_EXTRA:-0}" "$@")
serve_dry_run serve_moss_audio "${CMD[@]}"
exec "${CMD[@]}"
