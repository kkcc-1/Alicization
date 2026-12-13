#!/usr/bin/env bash
# Qwen3-Omni-30B-A3B-Instruct, understanding part (thinker) only, text output, OpenAI-compatible server.
# Runs in the foreground (the brain launcher backgrounds it and records the PID).
#
#   GPU=0 PORT=18861 GMU=0.30 scripts/serve_qwen3_omni.sh [--engine vllm|omni] [extra vllm args...]
#
# --engine vllm (default): vllm core loads Qwen3OmniMoeThinkerForConditionalGeneration directly (no talker /
#   code2wav weights on the GPU), CUDA graphs, Hermes tool parser (the model's template emits <tool_call>{json}).
# --engine omni: vllm-omni with its thinker-only deploy config (enforce_eager, max_num_seqs 1 upstream);
#   measured slower here, kept for comparison (internal architecture). WARNING: vllm-omni writes
#   /tmp/vllm_omni_device_<N>_init.lock (path hard-coded in vllm_omni/engine/stage_init_utils.py, TMPDIR is
#   ignored), i.e. outside the workspace; this engine therefore refuses to start unless ALLOW_TMP_LOCK=1.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/serve_common.sh"
ENGINE=vllm
if [[ "${1:-}" == "--engine" ]]; then ENGINE=$2; shift 2; fi
MODEL=${MODEL:-Qwen/Qwen3-Omni-30B-A3B-Instruct}
NAME=${SERVED_NAME:-qwen3-omni}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
PORT=${PORT:-18861}
GMU=${GMU:-0.30}           # 275 GB cards: ~82 GB = 66 GB weights + KV cache; never the whole card
# Fixed KV-cache size: on a shared card vLLM's profiler counts other processes' memory growth during its
# warm-up as its own (measured 2026-11-11: "Available KV cache memory: -77 GiB" with 95 GB of foreign jobs on
# GPU 0) and refuses to start; an explicit size skips that estimate. KV_BYTES= (empty) falls back to GMU only.
KV_BYTES=${KV_BYTES-17179869184}   # 16 GiB
KV_ARGS=()
if [[ -n "$KV_BYTES" ]]; then KV_ARGS=(--kv-cache-memory-bytes "$KV_BYTES"); fi
MAX_LEN=${MAX_LEN:-16384}
if [[ "$ENGINE" == "vllm" ]]; then
  exec "$VLLM" serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GMU" "${KV_ARGS[@]}" --max-num-seqs 16 \
    --limit-mm-per-prompt '{"audio": 1, "image": 0, "video": 0}' \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --enable-prefix-caching --disable-uvicorn-access-log "$@"
else
  if [[ "${ALLOW_TMP_LOCK:-0}" != "1" ]]; then
    echo "--engine omni writes a lock file under /tmp (outside the workspace); set ALLOW_TMP_LOCK=1 if allowed" >&2; exit 1
  fi
  DEPLOY=$TMPDIR/qwen3_omni_thinker_only.yaml
  cat > "$DEPLOY" <<EOF
pipeline: qwen3_omni_moe_thinker_only
enable_prefix_caching: true
stages:
  - stage_id: 0
    devices: "0"
    max_num_seqs: 4
    gpu_memory_utilization: $GMU
    enforce_eager: false
    tensor_parallel_size: 1
EOF
  exec "$VLLM" serve "$MODEL" --omni --deploy-config "$DEPLOY" --served-model-name "$NAME" \
    --host 127.0.0.1 --port "$PORT" --max-model-len "$MAX_LEN" \
    --enable-auto-tool-choice --tool-call-parser hermes "$@"
fi
