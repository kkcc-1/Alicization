#!/bin/bash
# Single-GPU sequential-load deployment launcher for Alicization.
#
# Profiles:
#   PROFILE=local  (default): Local Qwen3.8-27B + unified trilingual Alice-TTS + Qwen3-ASR-1.7B +
#                             VoxTurn + EarFix + CAM++ Addressee + Overlap2 + Repair + Proactive Companion.
#                             Auto-scales precision to GPU VRAM (unquantized BF16 on >= 96 GB, FP8 on 80 GB,
#                             AWQ-INT4 on 48 GB).
#   PROFILE=hybrid          : 24–32 GB GPU fallback (DeepSeek Flash API + local FP8 ASR + unified BF16 TTS + optional VoxTurn).
#
# Loads GPU processes strictly sequentially (waiting for each to reach steady state before starting the next)
# so model-load VRAM spikes never stack.
#
# PROFILE=local with a 27B model does NOT fit a 32 GB card: Technical Report Table 7 measured the single-card
# 27B 4-bit stack at 43.09 GiB steady / 46.08 GiB peak. On >= 48 GB GPUs, 27B fits natively (unquantized BF16 on
# >= 96 GB, FP8 on 80 GB, AWQ-INT4 on 48 GB); on 24–32 GB GPUs, use PROFILE=hybrid (DeepSeek Flash API) or 32 GB
# local 4B (Qwen3-4B-Instruct-2507-FP8, 28.21 GiB steady / 30.69 GiB peak).
#
# Usage:
#   bash scripts/deploy_rtx5090.sh {start|status|stop|print-config} [--config PATH] [--dry-run]
#   PROFILE=hybrid bash scripts/deploy_rtx5090.sh {start|status|stop|print-config} [--config PATH] [--dry-run]
#
# Config precedence: --config PATH > $DEPLOY_CONFIG > the profile default
# (deploy_v28_proactive_companion.yaml for PROFILE=local, deploy_rtx5090_hybrid.yaml for PROFILE=hybrid).
# A relative --config is resolved against the caller's directory first, then the repo root; a relative
# $DEPLOY_CONFIG is always repo-relative. Re-running start while services are up respawns only what is down and
# keeps the config recorded in $DESK_DEPLOY/deploy.config (a different explicit config exits 2 unless FORCE=1).
#
# Offline Hugging Face (when HF_HUB_OFFLINE=1 is exported; scripts/env.sh defaults to 0): a repo-id ASR_MODEL (and, PROFILE=local,
# LOCAL_LLM_MODEL) is passed to vLLM as its local snapshot dir (lib/deploy_common.sh resolve_hf_model); with no
# snapshot in the cache, start (and start --dry-run) exits 2 before launching anything and print-config shows
# UNRESOLVED(<repo id>).
#
# Training-Free Think-While-Speaking (TWS) is off by default (START_TWS=0): nothing above changes. With PROFILE=local
# and START_TWS=1 the default config becomes deploy_v28_tws.yaml (an explicit --config / $DEPLOY_CONFIG still wins),
# two extra brain workers reuse the local-llm vLLM server (no extra VRAM), and the default brain is
# qwen38_tws_spkfirst unless DEPLOY_DEFAULT_BRAIN is set. TWS has two tiers:
#   qwen38_tws_spkfirst  Speak-First 120 (first_think_tokens 120 / think_first_tokens 160), the default TWS tier
#   qwen38_tws           Think-First 240 (first_think_tokens 240 / think_first_tokens 320)
#   START_TWS=1 bash scripts/deploy_rtx5090.sh {start|status|stop|print-config}
set -euo pipefail

CALLER_PWD="$PWD"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# shellcheck source=lib/deploy_common.sh
source "$REPO/scripts/lib/deploy_common.sh"

usage() {
  echo "Usage: PROFILE=hybrid|local bash scripts/deploy_rtx5090.sh {start|status|stop|print-config} [--config PATH] [--dry-run]"
}
parse_deploy_args "$@"
load_repo_dotenv
FLASH_CONFIG="$REPO/configs/pipeline/brains/b3_deepseek_flash.yaml"

PY="${PYTHON_BIN:-}"
if [ -z "$PY" ]; then
  if [ -x "$REPO/.venv/bin/python" ]; then
    PY="$REPO/.venv/bin/python"
  else
    PY="$(command -v python3 || command -v python)"
  fi
fi

PROFILE="${PROFILE:-local}"
export DESK_DEPLOY="${DESK_DEPLOY:-$REPO/deploy-rtx5090-$PROFILE}"
export ORT_DISABLE_TELEMETRY=1
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export_deploy_caches
export_gpu_order

GPU="${GPU:-0}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18880}"
ASR_PORT="${ASR_PORT:-18881}"
QWEN38_PORT="${QWEN38_PORT:-18882}"
export QWEN38_PORT

ASR_MODEL="${ASR_MODEL:-Qwen/Qwen3-ASR-1.7B}"
# ASR_MODEL_ARG / LOCAL_LLM_MODEL_ARG are what the launch lines get: start / print-config replace a repo id by its
# local snapshot dir when Hugging Face is offline (resolve_hf_model_var in lib/deploy_common.sh); an explicit path
# passes through untouched. The 27B fit check and the parser choice below still read the model id.
ASR_MODEL_ARG="$ASR_MODEL"
ASR_MAX_MODEL_LEN="${ASR_MAX_MODEL_LEN:-2048}"
ASR_KV_BYTES="${ASR_KV_BYTES:-536870912}"
ASR_MAX_NUM_SEQS="${ASR_MAX_NUM_SEQS:-4}"
# With --kv-cache-memory-bytes set, vLLM 0.32 skips memory profiling (gpu_worker.py:649-673), so
# --gpu-memory-utilization only gates the startup check free >= total * gmu.
ASR_GMU="${ASR_GMU:-0.05}"
LOCAL_LLM_GMU="${LOCAL_LLM_GMU:-0.40}"

# Choose default model precision and features based on total GPU VRAM.
_gpu_mib="${GPU_MEM_TOTAL_MIB:-$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -n 1 | tr -d ' ')}" || _gpu_mib=""
if [ "$PROFILE" = "local" ]; then
  if [[ "$_gpu_mib" =~ ^[0-9]+$ ]] && [ "$_gpu_mib" -ge 96000 ]; then
    # >= 96 GB (e.g. B300 / H200 / A100-141G): recommended unquantized configuration
    LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-Qwen/Qwen3.8-27B}"
    LOCAL_LLM_MAX_LEN="${LOCAL_LLM_MAX_LEN:-32768}"
    LOCAL_LLM_KV_BYTES="${LOCAL_LLM_KV_BYTES:-17179869184}"
    LOCAL_LLM_KV_DTYPE="${LOCAL_LLM_KV_DTYPE:-auto}"
    LOCAL_LLM_MAX_NUM_SEQS="${LOCAL_LLM_MAX_NUM_SEQS:-16}"
    ASR_QUANT="${ASR_QUANT-}"
    TTS_FULL_PRECISION="${TTS_FULL_PRECISION:-1}"
    TTS_PREFIX_SLOTS="${TTS_PREFIX_SLOTS:-8}"
    START_VOXTURN="${START_VOXTURN:-1}"
    START_EARFIX="${START_EARFIX:-1}"
    START_CAMPPLUS="${START_CAMPPLUS:-1}"
  elif [[ "$_gpu_mib" =~ ^[0-9]+$ ]] && [ "$_gpu_mib" -ge 75000 ]; then
    # 80 GB (H100 / A100-80G): FP8 27B + BF16 ASR + unified trilingual TTS + VoxTurn + EarFix + CAM++
    LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-Qwen/Qwen3.8-27B-FP8}"
    LOCAL_LLM_MAX_LEN="${LOCAL_LLM_MAX_LEN:-16384}"
    LOCAL_LLM_KV_BYTES="${LOCAL_LLM_KV_BYTES:-8589934592}"
    LOCAL_LLM_KV_DTYPE="${LOCAL_LLM_KV_DTYPE:-fp8}"
    LOCAL_LLM_MAX_NUM_SEQS="${LOCAL_LLM_MAX_NUM_SEQS:-8}"
    ASR_QUANT="${ASR_QUANT-}"
    TTS_FULL_PRECISION="${TTS_FULL_PRECISION:-0}"
    TTS_PREFIX_SLOTS="${TTS_PREFIX_SLOTS:-8}"
    START_VOXTURN="${START_VOXTURN:-1}"
    START_EARFIX="${START_EARFIX:-1}"
    START_CAMPPLUS="${START_CAMPPLUS:-1}"
  else
    # 48 GB (or explicit 4B on 32 GB): AWQ-INT4 27B + FP8 ASR + unified BF16 TTS + EarFix + CAM++
    LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-cyankiwi/Qwen3.8-27B-AWQ-INT4}"
    LOCAL_LLM_MAX_LEN="${LOCAL_LLM_MAX_LEN:-8192}"
    LOCAL_LLM_KV_BYTES="${LOCAL_LLM_KV_BYTES:-1610612736}"
    LOCAL_LLM_KV_DTYPE="${LOCAL_LLM_KV_DTYPE:-fp8}"
    LOCAL_LLM_MAX_NUM_SEQS="${LOCAL_LLM_MAX_NUM_SEQS:-4}"
    ASR_QUANT="${ASR_QUANT-fp8_per_channel}"
    TTS_FULL_PRECISION="${TTS_FULL_PRECISION:-0}"
    TTS_PREFIX_SLOTS="${TTS_PREFIX_SLOTS:-4}"
    START_VOXTURN="${START_VOXTURN:-0}"
    START_EARFIX="${START_EARFIX:-1}"
    START_CAMPPLUS="${START_CAMPPLUS:-1}"
  fi
  START_FLASH="${START_FLASH:-1}"
else
  LOCAL_LLM_MODEL="${LOCAL_LLM_MODEL:-cyankiwi/Qwen3.8-27B-AWQ-INT4}"
  LOCAL_LLM_MAX_LEN="${LOCAL_LLM_MAX_LEN:-8192}"
  LOCAL_LLM_KV_BYTES="${LOCAL_LLM_KV_BYTES:-1610612736}"
  LOCAL_LLM_KV_DTYPE="${LOCAL_LLM_KV_DTYPE:-fp8}"
  LOCAL_LLM_MAX_NUM_SEQS="${LOCAL_LLM_MAX_NUM_SEQS:-4}"
  ASR_QUANT="${ASR_QUANT-fp8_per_channel}"
  TTS_FULL_PRECISION="${TTS_FULL_PRECISION:-0}"
  TTS_PREFIX_SLOTS="${TTS_PREFIX_SLOTS:-4}"
  START_VOXTURN="${START_VOXTURN:-0}"
  START_EARFIX="${START_EARFIX:-0}"
  START_CAMPPLUS="${START_CAMPPLUS:-0}"
  START_FLASH="${START_FLASH:-1}"
fi
LOCAL_LLM_MODEL_ARG="$LOCAL_LLM_MODEL"
LOCAL_LLM_SERVED_NAME="${LOCAL_LLM_SERVED_NAME:-qwen3.8-27b}"
export LOCAL_LLM_SERVED_NAME

# Optional TWS brains (PROFILE=local only; see the header). Worker name -> brain YAML under configs/pipeline/brains/.
START_TWS="${START_TWS:-0}"
case "$START_TWS" in
  0|1) ;;
  *) echo "ERROR: START_TWS must be 0 or 1, got '$START_TWS'" >&2; exit 2 ;;
esac
if [ "$START_TWS" = "1" ] && [ "$PROFILE" != "local" ]; then
  echo "WARNING: START_TWS=1 needs PROFILE=local (the TWS brains reuse the local Qwen3.8 server); ignored for PROFILE=$PROFILE" >&2
  START_TWS=0
fi
TWS_WORKERS=(brain-qwen38-tws-spkfirst brain-qwen38-tws)
tws_brain_yaml() {
  case "$1" in
    brain-qwen38-tws-spkfirst) echo b2_local_qwen38_tws_spkfirst ;;
    brain-qwen38-tws) echo b2_local_qwen38_tws ;;
  esac
}

# Enable trilingual expressive Alice-TTS adapters (JA + ZH + EN from kkcc-x/Alice-Live) by default unless explicitly set empty.
export ALICE_TTS_ZH_MODEL_DIR="${ALICE_TTS_ZH_MODEL_DIR-kkcc-x/Alice-Live:tts-zh}"
export ALICE_TTS_EN_MODEL_DIR="${ALICE_TTS_EN_MODEL_DIR-kkcc-x/Alice-Live:tts-en}"

TTS_MAX_SEQ_LEN="${TTS_MAX_SEQ_LEN:-2048}"
TTS_FAST_JA_DTYPE="${TTS_FAST_JA_DTYPE:-bf16}"

if [ "$PROFILE" = "local" ] && [ "$START_TWS" = "1" ]; then
  pick_config "$REPO/configs/pipeline/deploy_v28_tws.yaml"
  # only the script's own TWS config gets the TWS default brain: other configs may not define qwen38_tws_spkfirst
  if [ "$CONFIG_SOURCE" = default ]; then
    export DEPLOY_DEFAULT_BRAIN="${DEPLOY_DEFAULT_BRAIN:-qwen38_tws_spkfirst}"
  fi
elif [ "$PROFILE" = "local" ]; then
  pick_config "$REPO/configs/pipeline/deploy_v28_proactive_companion.yaml"
elif [ "$PROFILE" = "hybrid" ]; then
  export DEPLOY_DEFAULT_BRAIN="${DEPLOY_DEFAULT_BRAIN:-flash}"
  pick_config "$REPO/configs/pipeline/deploy_rtx5090_hybrid.yaml"
else
  echo "ERROR: PROFILE must be 'local' or 'hybrid', got '$PROFILE'" >&2
  exit 2
fi

S="$DESK_DEPLOY/s"
LOGS="$DESK_DEPLOY/logs"
PIDS="$DESK_DEPLOY/pids"
SERVICES=(local-llm asr-vllm asr-worker tts-unified voxturn brain-qwen38 brain-flash earfix serve)
if [ "$START_TWS" = "1" ]; then
  SERVICES+=("${TWS_WORKERS[@]}")
fi

case "$cmd" in
  start|print-config)
    DEPLOY_CONFIG="$(resolve_config "$DEPLOY_CONFIG" "$CONFIG_SOURCE" "$CALLER_PWD")"
    reconcile_running_config "$cmd" "${SERVICES[@]}"
    resolve_hf_model_var ASR_MODEL
    # the hybrid profile never launches the local LLM: its model need not be in the cache
    if [ "$PROFILE" = "local" ]; then
      resolve_hf_model_var LOCAL_LLM_MODEL
      check_worker_settings local "$GPU" "$TTS_FULL_PRECISION" "$TTS_FAST_JA_DTYPE" "$TTS_PREFIX_SLOTS" "$LOCAL_LLM_MODEL_ARG" "$LOCAL_LLM_SERVED_NAME" "$START_VOXTURN" "${VOXTURN_MODEL_DIR:-}" "$START_FLASH" "$START_EARFIX" "$START_CAMPPLUS"
    else
      check_worker_settings hybrid "$GPU" "$TTS_FULL_PRECISION" "$TTS_FAST_JA_DTYPE" "$TTS_PREFIX_SLOTS" "$START_VOXTURN" "${VOXTURN_MODEL_DIR:-}"
    fi ;;
  status|stop)
    [ "$DRY_RUN" = 0 ] || { echo "ERROR: --dry-run only applies to start" >&2; usage >&2; exit 2; } ;;
  *)
    usage >&2; exit 2 ;;
esac

# ------------------------------------------------------------------ resolved command lines
# Only the 48 GB fit check keys on the size in the model id.
LOCAL_LLM_IS_27B=0
case "$LOCAL_LLM_MODEL" in *27B*|*27b*) LOCAL_LLM_IS_27B=1 ;; esac
# Parser flags follow the model family, not its size:
#   - Qwen3.5+ (Qwen3.6, Qwen3.8, ...) and Qwen3-Coder emit XML tool calls: the scripts/serve_local_llm.sh set,
#     i.e. qwen3_coder tool parser, qwen3 reasoning parser with thinking off by default, --language-model-only.
#   - Anything else (Qwen3 / Qwen3-*-Instruct-2507 such as the benchmarked rtx5090-local-4b model, Qwen2.5, ...)
#     emits hermes-style JSON tool calls: hermes, no reasoning parser (the previous behaviour of this script).
# Overrides: LOCAL_LLM_TOOL_PARSER, LOCAL_LLM_REASONING_PARSER (set but empty = none) and
# LOCAL_LLM_LANGUAGE_MODEL_ONLY (1|0).
case "$LOCAL_LLM_MODEL" in
  *[Qq]wen3.[0-9]*|*[Qq]wen3-[Cc]oder*) _llm_tool=qwen3_coder; _llm_reason=qwen3; _llm_lmo=1 ;;
  *) _llm_tool=hermes; _llm_reason=""; _llm_lmo=0 ;;
esac
LOCAL_LLM_TOOL_PARSER="${LOCAL_LLM_TOOL_PARSER:-$_llm_tool}"
LOCAL_LLM_REASONING_PARSER="${LOCAL_LLM_REASONING_PARSER-$_llm_reason}"
LOCAL_LLM_LANGUAGE_MODEL_ONLY="${LOCAL_LLM_LANGUAGE_MODEL_ONLY:-$_llm_lmo}"
LOCAL_LLM_VLLM_ARGS=(--model "$LOCAL_LLM_MODEL_ARG" --served-model-name "$LOCAL_LLM_SERVED_NAME"
  --host 127.0.0.1 --port "$QWEN38_PORT"
  --max-model-len "$LOCAL_LLM_MAX_LEN"
  --kv-cache-dtype "$LOCAL_LLM_KV_DTYPE"
  --kv-cache-memory-bytes "$LOCAL_LLM_KV_BYTES"
  --gpu-memory-utilization "$LOCAL_LLM_GMU"
  --max-num-seqs "$LOCAL_LLM_MAX_NUM_SEQS" --enable-prefix-caching --enable-prompt-tokens-details
  --enable-auto-tool-choice --tool-call-parser "$LOCAL_LLM_TOOL_PARSER")
if [ -n "$LOCAL_LLM_REASONING_PARSER" ]; then
  LOCAL_LLM_VLLM_ARGS+=(--reasoning-parser "$LOCAL_LLM_REASONING_PARSER"
    --default-chat-template-kwargs '{"enable_thinking": false}')
fi
if [ "$LOCAL_LLM_LANGUAGE_MODEL_ONLY" = "1" ]; then
  LOCAL_LLM_VLLM_ARGS+=(--language-model-only)
fi
if [ "$START_TWS" = "1" ] && [ -z "$LOCAL_LLM_REASONING_PARSER" ]; then
  echo "WARNING: START_TWS=1 expects a Qwen3.5+ thinking model (<think> reasoning, qwen3_coder tool calls); LOCAL_LLM_MODEL=$LOCAL_LLM_MODEL" >&2
fi

ASR_EXTRA=()
if [ -n "$ASR_QUANT" ]; then
  ASR_EXTRA=(--quantization "$ASR_QUANT")
fi
ASR_VLLM_ARGS=(--model "$ASR_MODEL_ARG" --served-model-name qwen3-asr
  --host 127.0.0.1 --port "$ASR_PORT"
  --max-model-len "$ASR_MAX_MODEL_LEN"
  --kv-cache-memory-bytes "$ASR_KV_BYTES"
  --gpu-memory-utilization "$ASR_GMU"
  --max-num-seqs "$ASR_MAX_NUM_SEQS" "${ASR_EXTRA[@]}")

DEFAULT_VOICE="$REPO/voices/test_voice"
VOICE_JA="${TTS_VOICE_DIR:-$DEFAULT_VOICE}"
VOICE_ZH="${TTS_ZH_VOICE_DIR:-$VOICE_JA/zh}"
WARM_ARGS=()
if [ -f "$VOICE_JA/ref.wav" ] && [ -f "$VOICE_JA/ref.txt" ]; then
  WARM_ARGS+=(--warm-ref "$VOICE_JA/ref.wav" --warm-ref-text "$VOICE_JA/ref.txt")
fi
if [ -f "$VOICE_ZH/ref.wav" ] && [ -f "$VOICE_ZH/ref.txt" ]; then
  WARM_ARGS+=(--warm-multi-ref "$VOICE_ZH/ref.wav" --warm-multi-ref-text "$VOICE_ZH/ref.txt")
fi
if [ "$TTS_FULL_PRECISION" = "1" ]; then
  # Unified trilingual TTS (>= 96 GB): full precision, resident codec encoder, no 2048-token cap
  TTS_UNIFIED_ARGS=(--socket "$S/tts/tts.sock" --multilingual-socket "$S/tts/tts-multilingual.sock"
    --unified --fast-ar --codec-stream --no-precapture-steered
    --prefix-slots "$TTS_PREFIX_SLOTS"
    --warm-refs-from-config "$DEPLOY_CONFIG" "${WARM_ARGS[@]}")
else
  # VRAM-optimized unified trilingual TTS (24–80 GB): BF16 slow + FP32 unmerged LoRA + codec offload
  TTS_UNIFIED_ARGS=(--socket "$S/tts/tts.sock" --multilingual-socket "$S/tts/tts-multilingual.sock"
    --unified --ar-dtype bf16 --unified-fast-ja-dtype "$TTS_FAST_JA_DTYPE"
    --fast-ar --codec-stream --no-precapture-steered --offload-codec-encoder
    --max-seq-len "$TTS_MAX_SEQ_LEN" --prefix-slots "$TTS_PREFIX_SLOTS"
    --warm-refs-from-config "$DEPLOY_CONFIG" "${WARM_ARGS[@]}")
fi

# check_local_llm_fit: refuse a 27B local LLM on a card under 48 GB (nominal; 48 GB cards report ~49140 MiB).
check_local_llm_fit() {
  [ "$PROFILE" = "local" ] && [ "$LOCAL_LLM_IS_27B" = "1" ] || return 0
  [ "${ALLOW_OVERCOMMIT:-0}" = "1" ] && return 0
  local mib="${GPU_MEM_TOTAL_MIB:-}"
  if [ -z "$mib" ]; then
    # nvidia-smi numbers cards in PCI bus order; export_gpu_order pins CUDA_DEVICE_ORDER=PCI_BUS_ID (unless set)
    # so this is the card CUDA_VISIBLE_DEVICES=$GPU selects.
    mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -n 1 | tr -d ' ')" || mib=""
  fi
  if ! [[ "$mib" =~ ^[0-9]+$ ]]; then
    echo "WARNING: could not read memory.total of GPU $GPU; skipping the 27B fit check" >&2
    return 0
  fi
  if [ "$mib" -lt 48000 ]; then
    {
      echo "ERROR: PROFILE=local with $LOCAL_LLM_MODEL does not fit GPU $GPU ($mib MiB total)."
      echo "  Measured in Technical Report Table 7: 27B 4-bit LLM alone 26.8 GiB; single-card 27B 4-bit full"
      echo "  stack 43.1 GiB steady / 46.1 GiB peak (needs a 48 GB card or a two-card split)."
      echo "  Verified single-card 32 GB local profile (28.2 GiB steady):"
      echo "    PROFILE=local LOCAL_LLM_MODEL=Qwen/Qwen3-4B-Instruct-2507-FP8 LOCAL_LLM_SERVED_NAME=qwen3-4b \\"
      echo "      bash scripts/deploy_rtx5090.sh start"
      echo "  Set ALLOW_OVERCOMMIT=1 to start the 27B anyway."
    } >&2
    exit 2
  fi
}

print_config() {
  echo "== deploy_rtx5090.sh resolved settings =="
  echo "PROFILE=$PROFILE"
  if [ "$PROFILE" = hybrid ]; then
    echo "brain_worker=brain-flash START_VOXTURN=$START_VOXTURN START_EARFIX=$START_EARFIX START_CAMPPLUS=$START_CAMPPLUS"
    print_flash_config
  else
    echo "brain_worker=brain-qwen38 START_VOXTURN=$START_VOXTURN START_EARFIX=$START_EARFIX START_CAMPPLUS=$START_CAMPPLUS START_FLASH=$START_FLASH TTS_FULL_PRECISION=$TTS_FULL_PRECISION"
  fi
  echo "DEPLOY_CONFIG=$DEPLOY_CONFIG"
  echo "config_sha=$(config_sha "$DEPLOY_CONFIG")"
  echo "config_name=$(config_name "$DEPLOY_CONFIG")"
  echo "DESK_DEPLOY=$DESK_DEPLOY"
  echo "HOST=$HOST PORT=$PORT ASR_PORT=$ASR_PORT QWEN38_PORT=$QWEN38_PORT"
  echo "GPU=$GPU CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
  echo "TTS_PREFIX_SLOTS=$TTS_PREFIX_SLOTS"
  echo "ASR_MODEL=$ASR_MODEL"
  echo "asr_model_resolved=$ASR_MODEL_ARG"
  if [ "$PROFILE" = "local" ]; then
    echo "LOCAL_LLM_MODEL=$LOCAL_LLM_MODEL"
    echo "local_llm_model_resolved=$LOCAL_LLM_MODEL_ARG"
    echo "local_llm_vllm_args=${LOCAL_LLM_VLLM_ARGS[*]}"
  fi
  echo "asr_vllm_args=${ASR_VLLM_ARGS[*]}"
  echo "tts_unified_args=${TTS_UNIFIED_ARGS[*]}"
  if [ "$START_TWS" = "1" ]; then
    echo "START_TWS=1 tws_brain_workers=${TWS_WORKERS[*]} default_brain=${DEPLOY_DEFAULT_BRAIN:-<from config>}"
    local w y
    for w in "${TWS_WORKERS[@]}"; do
      y="$(tws_brain_yaml "$w")"
      echo "  $w: brain=configs/pipeline/brains/$y.yaml $(awk '/^ *(first_segment|first_think_tokens|think_first_tokens):/ {printf "%s%s ", $1, $2}' "$REPO/configs/pipeline/brains/$y.yaml")base_url=http://127.0.0.1:${QWEN38_PORT}/v1 model=$LOCAL_LLM_SERVED_NAME socket=$S/brains/$y/brain.sock"
    done
  fi
  print_cache_env
}

# write_tws_brain_config SRC DST: copy a TWS brain YAML, pointed at this script's local-llm server and served name.
write_tws_brain_config() {
  "$PY" - "$1" "$2" "http://127.0.0.1:${QWEN38_PORT}/v1" "$LOCAL_LLM_SERVED_NAME" <<'PYCODE'
import sys
import yaml
src, dst, url, model = sys.argv[1:]
with open(src, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg.pop("server", None)  # the model server is this script's local-llm
cfg["backend"]["base_url"] = url
cfg["backend"]["model"] = model
with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PYCODE
}

# preflight_all: check every port and socket this start will need BEFORE stage 1 loads anything onto the GPU, so
# a conflict on a late stage (e.g. PORT for serve) does not leave the earlier stages loaded. The per-service
# checks right before each spawn stay.
preflight_all() {
  if [ "$PROFILE" = "local" ]; then
    preflight_port local-llm "$QWEN38_PORT" "$PIDS/local-llm.pid"
  fi
  preflight_port asr-vllm "$ASR_PORT" "$PIDS/asr-vllm.pid"
  preflight_port serve "$PORT" "$PIDS/serve.pid"
  preflight_sock asr-worker "$S/asr/asr.sock" "$PIDS/asr-worker.pid"
  preflight_sock tts-unified "$S/tts/tts.sock" "$PIDS/tts-unified.pid"
  preflight_sock tts-unified "$S/tts/tts-multilingual.sock" "$PIDS/tts-unified.pid"
  if [ "$START_VOXTURN" = "1" ]; then
    preflight_sock voxturn "$S/turn/voxturn.sock" "$PIDS/voxturn.pid"
  fi
  if [ "$PROFILE" = "local" ]; then
    preflight_sock brain-qwen38 "$S/brains/qwen38/brain.sock" "$PIDS/brain-qwen38.pid"
    if [ "$START_TWS" = "1" ]; then
      for _w in "${TWS_WORKERS[@]}"; do
        preflight_sock "$_w" "$S/brains/$(tws_brain_yaml "$_w")/brain.sock" "$PIDS/$_w.pid"
      done
    fi
    if [ "$START_FLASH" = "1" ] && [ -n "${DEEPSEEK_API_KEY:-}" ]; then
      preflight_sock brain-flash "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid"
    fi
    if [ "$START_EARFIX" = "1" ]; then
      preflight_sock earfix "$S/earfix/earfix.sock" "$PIDS/earfix.pid"
    fi
  else
    preflight_sock brain-flash "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid"
  fi
}

case "$cmd" in
  print-config)
    warn_companion_settings "$PROFILE"
    print_config
    require_hf_models print-config
    ;;

  start)
    if [ "$DRY_RUN" = "1" ]; then
      warn_companion_settings "$PROFILE"
    else
      warn_companion_settings "$PROFILE" >&2
    fi
    check_local_llm_fit
    if [ "$DRY_RUN" = "1" ]; then
      print_config
      require_hf_models start
      echo "dry run: nothing started"
      exit 0
    fi
    require_hf_models start
    if [ "$PROFILE" = "hybrid" ] && [ -z "${DEEPSEEK_API_KEY:-}" ]; then
      {
        echo "ERROR: DEEPSEEK_API_KEY is not set (required by PROFILE=hybrid)."
        echo "  Configure DEEPSEEK_API_KEY locally before retrying. Do not switch profiles without agreement."
        echo "  On a single 32 GB RTX 5090, the local Qwen/Qwen3-4B-Instruct-2507-FP8 preset may weaken"
        echo "  reasoning and disables web search and V28 proactive check-ins."
        echo "  Run 'python3 scripts/deploy_preflight.py' for full hardware/key diagnostics."
      } >&2
      exit 1
    fi
    preflight_all
    mkdir -p "$S/asr" "$S/brains/qwen38" "$S/brains/flash" "$S/tts" "$S/turn" "$S/earfix" "$DESK_DEPLOY/data" "$DESK_DEPLOY/data/personas" "$LOGS" "$PIDS"
    mkdir -p "$DEPLOY_CACHE"
    if [ "$START_TWS" = "1" ]; then
      for _w in "${TWS_WORKERS[@]}"; do mkdir -p "$S/brains/$(tws_brain_yaml "$_w")"; done
    fi
    any_alive "${SERVICES[@]}" || write_config_record
    print_config

    # Stage 1 (local profile): load the local LLM vLLM FIRST while full GPU VRAM is free
    if [ "$PROFILE" = "local" ]; then
      preflight_port local-llm "$QWEN38_PORT" "$PIDS/local-llm.pid"
      spawn local-llm "$LOGS/local-llm.log" "$PIDS/local-llm.pid" \
        env CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m vllm.entrypoints.openai.api_server "${LOCAL_LLM_VLLM_ARGS[@]}"
      wait_http "local-llm" "http://127.0.0.1:$QWEN38_PORT/health" "$PIDS/local-llm.pid" 600
    fi

    # Stage 2: ASR (Qwen3-ASR on vLLM with explicit 512 MiB KV cap + worker request coalescing)
    preflight_port asr-vllm "$ASR_PORT" "$PIDS/asr-vllm.pid"
    spawn asr-vllm "$LOGS/asr-vllm.log" "$PIDS/asr-vllm.pid" \
      env CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m vllm.entrypoints.openai.api_server "${ASR_VLLM_ARGS[@]}"
    wait_http "asr-vllm" "http://127.0.0.1:$ASR_PORT/health" "$PIDS/asr-vllm.pid" 600

    preflight_sock asr-worker "$S/asr/asr.sock" "$PIDS/asr-worker.pid"
    spawn asr-worker "$LOGS/asr-worker.log" "$PIDS/asr-worker.pid" \
      env PYTHONPATH="$REPO/src" "$PY" -m alicization.asr.worker \
        --socket "$S/asr/asr.sock" --vllm-url "http://127.0.0.1:$ASR_PORT" --vllm-model qwen3-asr \
        --transcribe-backend qwen-vllm --phrase-backend qwen-vllm --coalesce
    wait_sock "asr-worker" "$S/asr/asr.sock" "$PIDS/asr-worker.pid" 120

    # Stage 3: Unified single-process trilingual TTS (BF16 slow + FP32 unmerged LoRA + codec offload)
    preflight_sock tts-unified "$S/tts/tts.sock" "$PIDS/tts-unified.pid"
    preflight_sock tts-unified "$S/tts/tts-multilingual.sock" "$PIDS/tts-unified.pid"
    spawn tts-unified "$LOGS/tts-unified.log" "$PIDS/tts-unified.pid" \
      env CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$REPO/src" "$PY" -m alicization.tts.alicization_worker \
        "${TTS_UNIFIED_ARGS[@]}"
    wait_sock "tts-unified" "$S/tts/tts.sock" "$PIDS/tts-unified.pid" 600
    wait_sock "tts-unified-multi" "$S/tts/tts-multilingual.sock" "$PIDS/tts-unified.pid" 600

    # Stage 4: Optional VoxTurn worker (supported on both local and hybrid profiles)
    if [ "$START_VOXTURN" = "1" ]; then
      VOXTURN_MODEL_DIR="${VOXTURN_MODEL_DIR:-}"
      if [ -z "$VOXTURN_MODEL_DIR" ]; then
        VOXTURN_MODEL_DIR="$("$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('AustinXiao/voxturn', revision='fe3d4a319c4e74279544188bd0e8292325852dbc'))")"
      fi
      preflight_sock voxturn "$S/turn/voxturn.sock" "$PIDS/voxturn.pid"
      spawn voxturn "$LOGS/voxturn.log" "$PIDS/voxturn.pid" \
        env CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$REPO/src" "$PY" -m alicization.turn.voxturn_worker \
          --socket "$S/turn/voxturn.sock" --model-dir "$VOXTURN_MODEL_DIR"
      wait_voxturn_sock "voxturn" "$S/turn/voxturn.sock" "$PIDS/voxturn.pid" 300
    fi

    # Stage 4b: Ensure CAM++ speaker verification model for Addressee (Apache-2.0, ~28 MB, CPU)
    if [ "$START_CAMPPLUS" = "1" ]; then
      CAMPPLUS_ONNX="${CAMPPLUS_ONNX:-$REPO/models/campplus/campplus_cn_common.onnx}"
      if [ ! -f "$CAMPPLUS_ONNX" ] && [ "${HF_HUB_OFFLINE:-0}" != "1" ]; then
        bash "$REPO/scripts/fetch_aux_models.sh" --models-dir "$(dirname "$(dirname "$CAMPPLUS_ONNX")")" campplus || \
          echo "WARNING: could not fetch CAM++ speaker model; addressee voice-print filter will degrade gracefully." >&2
      fi
      export CAMPPLUS_ONNX
    fi

    # Stage 5: Brain worker(s), EarFix worker & FastAPI server
    if [ "$PROFILE" = "local" ]; then
      LOCAL_BRAIN_CFG="$DESK_DEPLOY/qwen38_brain.yaml"
      cat > "$LOCAL_BRAIN_CFG" <<YAML
name: b2_local_qwen38
mode: cascade
backend:
  base_url: http://127.0.0.1:${QWEN38_PORT}/v1
  model: ${LOCAL_LLM_SERVED_NAME}
  api_key_env: null
  supports_audio: false
  extra_body:
    chat_template_kwargs:
      enable_thinking: false
sampling_keys: [temperature, top_p, top_k, repetition_penalty, seed]
reminder_role: user
language_enforcement:
  regex: true
normalize: true
max_concurrency: 8
stop: ["\n\n\n"]
warmup: true
YAML
      preflight_sock brain-qwen38 "$S/brains/qwen38/brain.sock" "$PIDS/brain-qwen38.pid"
      spawn brain-qwen38 "$LOGS/brain-qwen38.log" "$PIDS/brain-qwen38.pid" \
        env PYTHONPATH="$REPO/src" "$PY" -m alicization.brain.openai_worker \
          --config "$LOCAL_BRAIN_CFG" --socket "$S/brains/qwen38/brain.sock" --asr-socket "$S/asr/asr.sock"
      wait_sock "brain-qwen38" "$S/brains/qwen38/brain.sock" "$PIDS/brain-qwen38.pid" 120

      # Optional TWS brains on the same local-llm server (START_TWS=1)
      if [ "$START_TWS" = "1" ]; then
        for _w in "${TWS_WORKERS[@]}"; do
          _y="$(tws_brain_yaml "$_w")"
          write_tws_brain_config "$REPO/configs/pipeline/brains/$_y.yaml" "$DESK_DEPLOY/${_y}_brain.yaml"
          preflight_sock "$_w" "$S/brains/$_y/brain.sock" "$PIDS/$_w.pid"
          spawn "$_w" "$LOGS/$_w.log" "$PIDS/$_w.pid" \
            env PYTHONPATH="$REPO/src" "$PY" -m alicization.brain.openai_worker \
              --config "$DESK_DEPLOY/${_y}_brain.yaml" --socket "$S/brains/$_y/brain.sock" --asr-socket "$S/asr/asr.sock"
          wait_sock "$_w" "$S/brains/$_y/brain.sock" "$PIDS/$_w.pid" 120
        done
      fi

      if [ "$START_FLASH" = "1" ] && [ -n "${DEEPSEEK_API_KEY:-}" ]; then
        preflight_sock brain-flash "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid"
        spawn brain-flash "$LOGS/brain-flash.log" "$PIDS/brain-flash.pid" \
          env PYTHONPATH="$REPO/src" "$PY" -m alicization.brain.openai_worker \
            --config "$FLASH_CONFIG" \
            --socket "$S/brains/flash/brain.sock" --asr-socket "$S/asr/asr.sock"
        wait_sock "brain-flash" "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid" 120
      fi

      if [ "$START_EARFIX" = "1" ]; then
        EARFIX_PY="${EARFIX_PYTHON_BIN:-$PY}"
        if "$EARFIX_PY" -c "import sudachipy, pypinyin, jieba, rapidfuzz" >/dev/null 2>&1; then
          EARFIX_CFG="$DESK_DEPLOY/earfix.yaml"
          cat > "$EARFIX_CFG" <<YAML
earfix:
  persona_dirs:
    - configs/personas
    - ${DESK_DEPLOY}/data/personas
  domain_files:
    - configs/earfix/domain-l1c.json
  match:
    min_phones: 5
    max_distance: 0.25
  match_lang:
    zh:
      max_distance: 0.15
      layers:
        domain:
          max_distance: 0.1
  rewrite_min_prob: 0.5
  note_min_prob: null
  judge_context: false
  persona_judge:
    mode: switch
    rewrite_min_prob: 0.7
  judge_timeout_s: 0.5
  chooser:
    endpoint:
      base_url: http://127.0.0.1:${QWEN38_PORT}/v1
      model: ${LOCAL_LLM_SERVED_NAME}
      timeout_s: 0.5
      extra_body:
        chat_template_kwargs:
          enable_thinking: false
  gazetteer_files:
    - configs/earfix/gazetteer-jp.json
  ambiguous: true
  protect_negated: true
  lang_strict: true
  learn:
    enabled: true
    aliases: false
    lookups_to_session: true
    endpoint:
      base_url: http://127.0.0.1:${QWEN38_PORT}/v1
      model: ${LOCAL_LLM_SERVED_NAME}
      timeout_s: 30
      extra_body:
        chat_template_kwargs:
          enable_thinking: false
YAML
          preflight_sock earfix "$S/earfix/earfix.sock" "$PIDS/earfix.pid"
          spawn earfix "$LOGS/earfix.log" "$PIDS/earfix.pid" \
            env PYTHONPATH="$REPO/src" "$EARFIX_PY" -m alicization.earfix.worker \
              --socket "$S/earfix/earfix.sock" --config "$EARFIX_CFG"
          wait_sock "earfix" "$S/earfix/earfix.sock" "$PIDS/earfix.pid" 180
        else
          echo "WARNING: START_EARFIX=1 but earfix NLP deps are missing; install with 'pip install -e \".[earfix]\"' to enable EarFix." >&2
        fi
      fi
    else
      preflight_sock brain-flash "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid"
      spawn brain-flash "$LOGS/brain-flash.log" "$PIDS/brain-flash.pid" \
        env PYTHONPATH="$REPO/src" "$PY" -m alicization.brain.openai_worker \
          --config "$FLASH_CONFIG" \
          --socket "$S/brains/flash/brain.sock" --asr-socket "$S/asr/asr.sock"
      wait_sock "brain-flash" "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid" 120
    fi

    preflight_port serve "$PORT" "$PIDS/serve.pid"
    if ! alive "$PIDS/serve.pid"; then
      # serve is the process that loads the pipeline config: record what it gets and log it next to its output
      write_config_record
      print_config >> "$LOGS/serve.log"
    fi
    spawn serve "$LOGS/serve.log" "$PIDS/serve.pid" \
      env PYTHONPATH="$REPO/src" "$PY" -m alicization.cli serve \
        --config "$DEPLOY_CONFIG" --host "$HOST" --port "$PORT"
    wait_http "serve" "http://127.0.0.1:$PORT/health" "$PIDS/serve.pid" 180
    echo "RTX 5090 ($PROFILE) stack ready at http://$HOST:$PORT (config: $(running_config_desc))"
    ;;

  status)
    _status=("${SERVICES[@]}")
    if [ "$START_TWS" != "1" ]; then
      # TWS workers left from a START_TWS=1 start still show up
      for _w in "${TWS_WORKERS[@]}"; do [ -f "$PIDS/$_w.pid" ] && _status+=("$_w"); done
    fi
    for name in "${_status[@]}"; do
      pf="$PIDS/$name.pid"
      if alive "$pf"; then
        echo "  $name: UP (pid $(cat "$pf"))"
      else
        echo "  $name: down"
      fi
    done
    echo "  last recorded config: $(running_config_desc)"
    curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null && echo "" || true
    ;;

  stop)
    # the TWS workers are stopped whatever START_TWS says (stop_pidfile is silent when a worker never ran)
    for name in serve earfix brain-flash brain-qwen38-tws-spkfirst brain-qwen38-tws brain-qwen38 brain-local voxturn \
                tts-unified asr-worker asr-vllm local-llm; do
      stop_pidfile "$name" "$PIDS/$name.pid"
    done
    rm -f "$S/asr/asr.sock" "$S/brains/qwen38/brain.sock" "$S/brains/flash/brain.sock" "$S/brains/local/brain.sock" \
          "$S/brains/b2_local_qwen38_tws_spkfirst/brain.sock" "$S/brains/b2_local_qwen38_tws/brain.sock" \
          "$S/earfix/earfix.sock" "$S/tts/tts.sock" "$S/tts/tts-multilingual.sock" "$S/turn/voxturn.sock"
    echo "stopped RTX 5090 ($PROFILE) stack."
    ;;
esac
