#!/usr/bin/env bash
# Local Audio LLM server for fishaudio/realtime1-mini-thinker on open-source vLLM-Omni.
# Runs in the foreground (scripts/brain_stack.sh backgrounds it and records the PID).
#
#   GPU=0 PORT=18883 scripts/serve_realtime1_thinker.sh [extra vllm args...]
#   RT1_DEPLOY_CONFIG=fish_omni_thinker.yaml RT1_MTP=3 RT1_REASONING_PARSER=qwen3 scripts/serve_realtime1_thinker.sh
#   STACK_DRY_RUN=1 scripts/serve_realtime1_thinker.sh
set -euo pipefail
SERVE_DRY_RUN_SUPPORTED=1
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/serve_common.sh"

MODEL=${MODEL:-fishaudio/realtime1-mini-thinker}
NAME=${SERVED_NAME:-realtime1-mini-thinker}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
PORT=${PORT:-18883}
DEFAULT_TWS_CFG="$ROOT_DIR/configs/vllm_omni_realtime1_tws.yaml"
if [[ -z "${RT1_DEPLOY_CONFIG+x}" ]]; then
  if [[ -f "$DEFAULT_TWS_CFG" ]]; then
    DEPLOY_CFG="$DEFAULT_TWS_CFG"
  else
    DEPLOY_CFG="fish_omni_thinker.yaml"
  fi
else
  DEPLOY_CFG="$RT1_DEPLOY_CONFIG"
fi
STAGE_INIT_TIMEOUT=${RT1_STAGE_INIT_TIMEOUT:-1200}
INIT_TIMEOUT=${RT1_INIT_TIMEOUT:-1500}

EXTRA=()
if [[ -n "$DEPLOY_CFG" ]]; then
  EXTRA+=(--deploy-config "$DEPLOY_CFG")
fi
mtp=${RT1_MTP:-3}
if [[ -n "$mtp" && "$mtp" != "0" && "$mtp" != "off" ]]; then
  [[ "$mtp" =~ ^[1-9][0-9]*$ ]] || { echo "RT1_MTP must be a positive integer or 0 (got '$mtp')" >&2; exit 2; }
  EXTRA+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $mtp}")
fi
reasoning_parser=${RT1_REASONING_PARSER-qwen3}
case "$reasoning_parser" in
  ""|0|off|none) reasoning_parser="" ;;
  *) EXTRA+=(--reasoning-parser "$reasoning_parser") ;;
esac
tool_parser=${RT1_TOOL_PARSER-qwen3_coder}
case "$tool_parser" in
  ""|0|off|none) tool_parser="" ;;
  *)
    if [[ "$tool_parser" == "qwen3_coder" && -z "$reasoning_parser" ]]; then
      echo "WARNING: vLLM-Omni with --tool-call-parser qwen3_coder and no --reasoning-parser silently strips </think> on streaming tool requests; set RT1_REASONING_PARSER=qwen3." >&2
    fi
    EXTRA+=(--enable-auto-tool-choice --tool-call-parser "$tool_parser") ;;
esac

CMD=("$VLLM" serve "$MODEL" --omni --served-model-name "$NAME"
  --host 127.0.0.1 --port "$PORT"
  --stage-init-timeout "$STAGE_INIT_TIMEOUT" --init-timeout "$INIT_TIMEOUT"
  --enable-prefix-caching --disable-uvicorn-access-log
  "${EXTRA[@]}" "$@")

serve_dry_run serve_realtime1_thinker "${CMD[@]}"
exec "${CMD[@]}"
