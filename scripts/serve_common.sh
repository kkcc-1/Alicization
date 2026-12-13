#!/usr/bin/env bash
# Shared environment for the vLLM model servers of the brain stacks (sourced by scripts/serve_*.sh).
# Every cache, temp file and JIT artefact lands inside $WORKSPACE (default .); the HF
# cache is read offline. STACK_DRY_RUN=1: the sourcing script prints its resolved command and exits (nothing is created).
# Only servers that call serve_dry_run before exec support that: they set SERVE_DRY_RUN_SUPPORTED=1 (a plain shell
# variable) before sourcing this file. Any other server refuses to run under STACK_DRY_RUN=1, so an inherited
# STACK_DRY_RUN can never turn into a real GPU start without the directories below.
if [ "${STACK_DRY_RUN:-0}" = 1 ] && [ "${SERVE_DRY_RUN_SUPPORTED:-0}" != 1 ]; then
  echo "$(basename "$0"): STACK_DRY_RUN=1 is not supported here; unset it to start the server" >&2; exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${WORKSPACE:-.}"   # read before env.sh, which exports its own WORKSPACE
source "$HERE/env.sh"
export HOME=$W/home                         # flashinfer / triton / pulse write under ~ otherwise
export TMPDIR=${BRAIN_TMPDIR:-$W/tmp/alice-harness/w1b}
export VLLM_CACHE_ROOT=$W/cache/vllm        # torch.compile + CUDA graph caches
export VLLM_CONFIG_ROOT=$W/home/.config/vllm
export VLLM_ASSETS_CACHE=$W/cache/vllm/assets
export FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/torchinductor CUDA_CACHE_PATH=$W/cache/nv
[ "${STACK_DRY_RUN:-0}" = 1 ] || mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" "$FLASHINFER_WORKSPACE_BASE"
# The project's main venv (read-only: never install into it). vllm 0.32 + vllm-omni 0.32.
VENV=${BRAIN_VENV:-${ALICIZATION_MAIN:-$W}/.venv}
VLLM="$VENV/bin/vllm"
# serve_dry_run NAME CMD...: with STACK_DRY_RUN=1, print the resolved environment and CMD (tab-separated), exit 0.
serve_dry_run() {
  [ "${STACK_DRY_RUN:-0}" = 1 ] || return 0
  local n=$1; shift
  echo "dry_run=$n"
  echo "workspace=$W"; echo "venv=$VENV"; echo "HOME=$HOME"; echo "TMPDIR=$TMPDIR"
  echo "VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"; echo "VLLM_CONFIG_ROOT=$VLLM_CONFIG_ROOT"; echo "VLLM_ASSETS_CACHE=$VLLM_ASSETS_CACHE"
  echo "FLASHINFER_WORKSPACE_BASE=$FLASHINFER_WORKSPACE_BASE"; echo "TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
  echo "TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"; echo "CUDA_CACHE_PATH=$CUDA_CACHE_PATH"; echo "HF_HOME=${HF_HOME:-}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
  (IFS=$'\t'; echo "argv=$*")
  exit 0
}
