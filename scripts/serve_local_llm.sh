#!/usr/bin/env bash
# Local text LLM for the cascade brain (B2): Qwen3.6-35B-A3B-FP8 by default, thinking off, Qwen3-Coder tool parser.
# Runs in the foreground (the brain launcher backgrounds it and records the PID).
#
#   GPU=1 PORT=18862 GMU=0.30 MODEL=Qwen/Qwen3.6-35B-A3B-FP8 scripts/serve_local_llm.sh [extra vllm args...]
#   MODEL=Qwen/Qwen3.8-27B-FP8 SERVED_NAME=qwen3.8-27b scripts/serve_local_llm.sh      # the alternative
#
# Per the model card: --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder;
# --language-model-only skips the vision encoder (text-only use). Thinking is switched off for every request by
# --default-chat-template-kwargs (the worker also sends chat_template_kwargs.enable_thinking=false).
# --enable-prompt-tokens-details fills usage.prompt_tokens_details.cached_tokens (prefix-cache / prime hit rate in
# perf_trace); it only adds a usage sub-field, sampled tokens are unchanged.
#
#   LOCAL_LLM_SPEC=mtp [LOCAL_LLM_SPEC_N=1]   opt-in MTP speculative decoding (Qwen3.x MTP head): appends
#                         --speculative-config '{"method":"mtp","num_speculative_tokens":N}'. Off by default:
#                         sampled tokens differ from the non-speculative run, so benchmarks must be re-collected.
#                         An unknown LOCAL_LLM_SPEC is an error. SPEC=mtp [SPEC_N] is accepted as a short alias; any
#                         other SPEC value is ignored (a generic name some other tool may have exported).
#   STACK_DRY_RUN=1       print the resolved environment and the exact vllm command, then exit 0
set -euo pipefail
SERVE_DRY_RUN_SUPPORTED=1   # this script calls serve_dry_run before exec
source "$(cd "$(dirname "$0")" && pwd)/serve_common.sh"
MODEL=${MODEL:-Qwen/Qwen3.6-35B-A3B-FP8}
NAME=${SERVED_NAME:-qwen3.6-35b-a3b}
export CUDA_VISIBLE_DEVICES=${GPU:-1}
PORT=${PORT:-18862}
GMU=${GMU:-0.30}
# Fixed KV-cache size: on a shared card vLLM's profiler counts other processes' memory growth during its
# warm-up as its own (measured 2026-11-11: "Available KV cache memory: -77 GiB" with 95 GB of foreign jobs on
# GPU 0) and refuses to start; an explicit size skips that estimate. KV_BYTES= (empty) falls back to GMU only.
KV_BYTES=${KV_BYTES-17179869184}   # 16 GiB
KV_ARGS=()
if [[ -n "$KV_BYTES" ]]; then KV_ARGS=(--kv-cache-memory-bytes "$KV_BYTES"); fi
MAX_LEN=${MAX_LEN:-32768}
EXTRA=()
if [[ "${LANGUAGE_MODEL_ONLY:-1}" == "1" ]]; then EXTRA+=(--language-model-only); fi
spec=${LOCAL_LLM_SPEC:-}
if [[ -z "$spec" && "${SPEC:-}" == mtp ]]; then spec=mtp; fi   # short alias; other SPEC values are not ours
case "$spec" in
  ""|0|off|none) ;;
  mtp)
    spec_n=${LOCAL_LLM_SPEC_N:-${SPEC_N:-1}}
    [[ "$spec_n" =~ ^[1-9][0-9]*$ ]] || { echo "LOCAL_LLM_SPEC_N must be a positive integer (got '$spec_n')" >&2; exit 2; }
    EXTRA+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$spec_n}") ;;
  *) echo "unknown LOCAL_LLM_SPEC='$spec' (mtp or unset)" >&2; exit 2 ;;
esac
CMD=("$VLLM" serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT"
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GMU" "${KV_ARGS[@]}" --max-num-seqs 16
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --enable-prefix-caching --enable-prompt-tokens-details --disable-uvicorn-access-log "${EXTRA[@]}" "$@")
serve_dry_run serve_local_llm "${CMD[@]}"
exec "${CMD[@]}"
