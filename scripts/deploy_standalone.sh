#!/bin/bash
# Portable standalone launcher for Alicization (V26 + Persona & Memory v4.1 + built-in Alice-TTS).
#
# Requires only this repository, public Hugging Face weights (kkcc-x/Alice-Live & fishaudio/s2-pro), and optional DEEPSEEK_API_KEY.
#
#   cp .env.example .env     # fill in DEEPSEEK_API_KEY and HF_TOKEN
#   bash scripts/deploy_standalone.sh start [--config PATH] [--dry-run]
#   bash scripts/deploy_standalone.sh print-config [--config PATH]
#   bash scripts/deploy_standalone.sh status
#   bash scripts/deploy_standalone.sh stop
#
# Config precedence: --config PATH > $DEPLOY_CONFIG > configs/pipeline/deploy_v26_v41.yaml. A relative --config
# is resolved against the caller's directory first, then the repo root; a relative $DEPLOY_CONFIG is always
# repo-relative. A missing config exits 2 before anything is spawned. print-config (or start --dry-run) prints
# the resolved settings and exits without spawning. Re-running start while services are up respawns only what
# is down and keeps the config recorded in $DESK_DEPLOY/deploy.config (a different explicit config exits 2
# unless FORCE=1).
#
# Offline Hugging Face (when HF_HUB_OFFLINE=1 is exported; scripts/env.sh defaults to 0): a repo-id ASR_MODEL is passed on as its local
# snapshot dir (lib/deploy_common.sh resolve_hf_model); with no snapshot in the cache, start (and start --dry-run)
# exits 2 before launching anything and print-config shows UNRESOLVED(<repo id>).
set -euo pipefail

CALLER_PWD="$PWD"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# shellcheck source=lib/deploy_common.sh
source "$REPO/scripts/lib/deploy_common.sh"

usage() {
  echo "Usage: bash scripts/deploy_standalone.sh {start|status|stop|print-config} [--config PATH] [--dry-run]"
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

export DESK_DEPLOY="${DESK_DEPLOY:-$REPO/deploy}"
export ORT_DISABLE_TELEMETRY=1
export_deploy_caches
export_gpu_order
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18880}"
GPU_ASR="${GPU_ASR:-0}"
GPU_TTS="${GPU_TTS:-0}"
ASR_PORT="${ASR_PORT:-18881}"
ASR_MAX_MODEL_LEN="${ASR_MAX_MODEL_LEN:-2048}"
ASR_KV_BYTES="${ASR_KV_BYTES:-536870912}"
ASR_MAX_NUM_SEQS="${ASR_MAX_NUM_SEQS:-4}"
# With --kv-cache-memory-bytes set, vLLM 0.32 skips memory profiling (gpu_worker.py:649-673), so
# --gpu-memory-utilization only gates the startup check free >= total * gmu (request_memory, utils.py:760-769,
# called from gpu_worker.py:535). The vLLM default 0.92 makes an ASR (re)start fail whenever TTS or any other
# process already holds more than ~8% of the card. --kv-cache-memory-bytes stays the real KV cap.
ASR_GMU="${ASR_GMU:-0.05}"
ASR_QUANT="${ASR_QUANT:-}"
ASR_BACKEND="${ASR_BACKEND:-qwen-vllm}"
ASR_MODEL="${ASR_MODEL:-Qwen/Qwen3-ASR-1.7B}"
# what the launch lines get: start / print-config replace a repo id by its local snapshot dir when Hugging Face is
# offline (resolve_hf_model_var in lib/deploy_common.sh); an explicit path passes through untouched
ASR_MODEL_ARG="$ASR_MODEL"
MULTILINGUAL="${MULTILINGUAL:-1}"
# Auto-enable single-process unified multi-LoRA TTS whenever ZH/EN LoRA model dirs are configured.
if [ -z "${TTS_UNIFIED:-}" ] && {
  [ -n "${ALICE_TTS_ZH_MODEL_DIR:-}" ] || [ -n "${ALICE_TTS_EN_MODEL_DIR:-}" ];
}; then
  TTS_UNIFIED=1
fi
TTS_UNIFIED="${TTS_UNIFIED:-0}"
TTS_FLAGS="${TTS_FLAGS:---fast-ar --codec-stream --no-precapture-steered}"
# Reference-prefix KV slots for the multilingual / unified worker (never the JA-only worker, which has one ref).
# Default 0 (= the worker default, byte-identical to before) until the GPU byte-identity gate for 4 slots passes.
TTS_PREFIX_SLOTS="${TTS_PREFIX_SLOTS:-0}"
pick_config "$REPO/configs/pipeline/deploy_v26_v41.yaml"

S="$DESK_DEPLOY/s"
LOGS="$DESK_DEPLOY/logs"
PIDS="$DESK_DEPLOY/pids"
SERVICES=(asr-vllm asr-worker brain-flash tts-ja tts-multi serve)

case "$cmd" in
  start|print-config)
    DEPLOY_CONFIG="$(resolve_config "$DEPLOY_CONFIG" "$CONFIG_SOURCE" "$CALLER_PWD")"
    reconcile_running_config "$cmd" "${SERVICES[@]}"
    resolve_hf_model_var ASR_MODEL
    check_worker_settings standalone "$GPU_ASR" "$GPU_TTS" "$ASR_BACKEND" "$MULTILINGUAL" "$TTS_UNIFIED" ;;
  status|stop)
    [ "$DRY_RUN" = 0 ] || { echo "ERROR: --dry-run only applies to start" >&2; usage >&2; exit 2; } ;;
  *)
    usage >&2; exit 2 ;;
esac

# ------------------------------------------------------------------ resolved command lines
ASR_EXTRA=()
if [ -n "$ASR_QUANT" ]; then
  ASR_EXTRA=(--quantization "$ASR_QUANT")
fi
ASR_VLLM_ARGS=(--model "$ASR_MODEL_ARG" --served-model-name qwen3-asr
  --host 127.0.0.1 --port "$ASR_PORT"
  --max-model-len "$ASR_MAX_MODEL_LEN" --kv-cache-memory-bytes "$ASR_KV_BYTES"
  --gpu-memory-utilization "$ASR_GMU"
  --max-num-seqs "$ASR_MAX_NUM_SEQS" "${ASR_EXTRA[@]}")

DEFAULT_VOICE="$REPO/voices/test_voice"
VOICE_JA="${TTS_VOICE_DIR:-$DEFAULT_VOICE}"
VOICE_ZH="${TTS_ZH_VOICE_DIR:-$VOICE_JA/zh}"
WARM_JA=()
if [ -f "$VOICE_JA/ref.wav" ] && [ -f "$VOICE_JA/ref.txt" ]; then
  WARM_JA=(--warm-ref "$VOICE_JA/ref.wav" --warm-ref-text "$VOICE_JA/ref.txt")
fi
WARM_ZH=("${WARM_JA[@]}")
if [ -f "$VOICE_ZH/ref.wav" ] && [ -f "$VOICE_ZH/ref.txt" ]; then
  WARM_ZH=(--warm-ref "$VOICE_ZH/ref.wav" --warm-ref-text "$VOICE_ZH/ref.txt")
fi
WARM_MULTI=()
if [ -f "$VOICE_ZH/ref.wav" ] && [ -f "$VOICE_ZH/ref.txt" ]; then
  WARM_MULTI=(--warm-multi-ref "$VOICE_ZH/ref.wav" --warm-multi-ref-text "$VOICE_ZH/ref.txt")
fi
read -r -a TTS_FLAG_ARR <<< "$TTS_FLAGS"
# Unified worker: the codec encoder is offloaded after warm-up, so every reference listed in the deploy config
# (EN and emotion refs too) is pre-encoded first via --warm-refs-from-config.
TTS_UNIFIED_ARGS=(--socket "$S/tts/tts.sock" --multilingual-socket "$S/tts/tts-multilingual.sock"
  --unified --ar-dtype bf16 --offload-codec-encoder --max-seq-len 2048
  "${TTS_FLAG_ARR[@]}" --prefix-slots "$TTS_PREFIX_SLOTS" --warm-refs-from-config "$DEPLOY_CONFIG"
  "${WARM_JA[@]}" "${WARM_MULTI[@]}")
# Dual-process default: the multilingual (--base-only) worker's --warm-ref is the zh clip only, so it also gets
# --warm-refs-from-config; otherwise the first English sentence encodes the en clip on demand (GPU smoke test of
# this script: prep 247-260 ms, first chunk 372-383 ms, vs 85-106 ms for later sentences). Pre-encoding only fills
# the reference-codes cache the request path reads (keyed by the clip's resolved path), so the audio is unchanged.
# The JA-only worker does not get it: the controller sends that worker only tts.voice_dir's clip
# (core/controller.py: cfg.reference_audio), which is its --warm-ref in every shipped deploy config, so the zh / en /
# emotion clips of the config would only add encodes it never uses.
TTS_JA_ARGS=(--socket "$S/tts/tts.sock" "${TTS_FLAG_ARR[@]}" "${WARM_JA[@]}")
TTS_MULTI_ARGS=(--socket "$S/tts/tts-multilingual.sock" --base-only "${TTS_FLAG_ARR[@]}"
  --prefix-slots "$TTS_PREFIX_SLOTS" --warm-refs-from-config "$DEPLOY_CONFIG"
  --warm-text "你好，今天过得怎么样？" "${WARM_ZH[@]}")

print_config() {
  echo "== deploy_standalone.sh resolved settings =="
  print_flash_config
  echo "DEPLOY_CONFIG=$DEPLOY_CONFIG"
  echo "config_sha=$(config_sha "$DEPLOY_CONFIG")"
  echo "config_name=$(config_name "$DEPLOY_CONFIG")"
  echo "DESK_DEPLOY=$DESK_DEPLOY"
  echo "HOST=$HOST PORT=$PORT ASR_PORT=$ASR_PORT"
  echo "GPU_ASR=$GPU_ASR GPU_TTS=$GPU_TTS CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
  echo "ASR_BACKEND=$ASR_BACKEND MULTILINGUAL=$MULTILINGUAL TTS_UNIFIED=$TTS_UNIFIED"
  echo "TTS_FLAGS=$TTS_FLAGS"
  echo "TTS_PREFIX_SLOTS=$TTS_PREFIX_SLOTS"
  echo "ASR_MODEL=$ASR_MODEL"
  echo "asr_model_resolved=$ASR_MODEL_ARG"
  if [ "$ASR_BACKEND" = "qwen-vllm" ]; then
    echo "asr_vllm_args=${ASR_VLLM_ARGS[*]}"
  else
    echo "asr_vllm_args=<none: ASR_BACKEND=$ASR_BACKEND>"
  fi
  if [ "$TTS_UNIFIED" = "1" ] && [ "$MULTILINGUAL" = "1" ]; then
    echo "tts_unified_args=${TTS_UNIFIED_ARGS[*]}"
  else
    echo "tts_ja_args=${TTS_JA_ARGS[*]}"
    if [ "$MULTILINGUAL" = "1" ]; then echo "tts_multi_args=${TTS_MULTI_ARGS[*]}"; fi
  fi
  print_cache_env
}

# preflight_all: check every port and socket this start will need BEFORE stage 1 loads anything onto the GPU, so
# a conflict on a late stage (e.g. PORT for serve) does not leave the earlier stages loaded. The per-service
# checks right before each spawn stay.
preflight_all() {
  if [ "$ASR_BACKEND" = "qwen-vllm" ]; then
    preflight_port asr-vllm "$ASR_PORT" "$PIDS/asr-vllm.pid"
  fi
  preflight_port serve "$PORT" "$PIDS/serve.pid"
  preflight_sock asr-worker "$S/asr/asr.sock" "$PIDS/asr-worker.pid"
  preflight_sock brain-flash "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid"
  if [ "$TTS_UNIFIED" = "1" ] && [ "$MULTILINGUAL" = "1" ]; then
    preflight_sock tts-ja "$S/tts/tts.sock" "$PIDS/tts-ja.pid"
    preflight_sock tts-ja "$S/tts/tts-multilingual.sock" "$PIDS/tts-ja.pid"
  else
    preflight_sock tts-ja "$S/tts/tts.sock" "$PIDS/tts-ja.pid"
    if [ "$MULTILINGUAL" = "1" ]; then
      preflight_sock tts-multi "$S/tts/tts-multilingual.sock" "$PIDS/tts-multi.pid"
    fi
  fi
}

case "$cmd" in
  print-config)
    warn_companion_settings standalone
    print_config
    require_hf_models print-config
    ;;

  start)
    if [ "$DRY_RUN" = "1" ]; then
      warn_companion_settings standalone
      print_config
      require_hf_models start
      echo "dry run: nothing started"
      exit 0
    fi
    warn_companion_settings standalone >&2
    require_hf_models start
    if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
      {
        echo "ERROR: DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill DEEPSEEK_API_KEY (https://platform.deepseek.com)."
        echo "  DEEPSEEK_API_KEY powers the default frontier brain, Memory v4.1 consolidation, and online web search."
        echo "  Do not switch without agreement. The local 4B preset can weaken reasoning and disables web search."
        echo "  Run 'python3 scripts/deploy_preflight.py' to inspect your GPU and missing prerequisites."
      } >&2
      exit 1
    fi
    preflight_all
    mkdir -p "$S/asr" "$S/brains/flash" "$S/tts" "$S/turn" "$DESK_DEPLOY/data" "$DESK_DEPLOY/workspace" "$LOGS" "$PIDS"
    mkdir -p "$DEPLOY_CACHE"
    any_alive "${SERVICES[@]}" || write_config_record
    print_config

    # 1. ASR (Qwen3-ASR-1.7B)
    if [ "$ASR_BACKEND" = "qwen-vllm" ]; then
      preflight_port asr-vllm "$ASR_PORT" "$PIDS/asr-vllm.pid"
      spawn asr-vllm "$LOGS/asr-vllm.log" "$PIDS/asr-vllm.pid" \
        env CUDA_VISIBLE_DEVICES="$GPU_ASR" "$PY" -m vllm.entrypoints.openai.api_server "${ASR_VLLM_ARGS[@]}"
      wait_http "asr-vllm" "http://127.0.0.1:$ASR_PORT/health" "$PIDS/asr-vllm.pid" 600
      preflight_sock asr-worker "$S/asr/asr.sock" "$PIDS/asr-worker.pid"
      spawn asr-worker "$LOGS/asr-worker.log" "$PIDS/asr-worker.pid" \
        env PYTHONPATH="$REPO/src" "$PY" -m alicization.asr.worker \
          --socket "$S/asr/asr.sock" --vllm-url "http://127.0.0.1:$ASR_PORT" --vllm-model qwen3-asr \
          --transcribe-backend qwen-vllm --phrase-backend qwen-vllm --coalesce
    else
      preflight_sock asr-worker "$S/asr/asr.sock" "$PIDS/asr-worker.pid"
      spawn asr-worker "$LOGS/asr-worker.log" "$PIDS/asr-worker.pid" \
        env CUDA_VISIBLE_DEVICES="$GPU_ASR" PYTHONPATH="$REPO/src" "$PY" -m alicization.asr.worker \
          --socket "$S/asr/asr.sock" --model "$ASR_MODEL_ARG" \
          --transcribe-backend qwen-hf --phrase-backend qwen-hf --coalesce
    fi
    wait_sock "asr-worker" "$S/asr/asr.sock" "$PIDS/asr-worker.pid" 300

    # 2. Default brain: DeepSeek Flash API
    preflight_sock brain-flash "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid"
    spawn brain-flash "$LOGS/brain-flash.log" "$PIDS/brain-flash.pid" \
      env PYTHONPATH="$REPO/src" "$PY" -m alicization.brain.openai_worker \
        --config "$FLASH_CONFIG" \
        --socket "$S/brains/flash/brain.sock" --asr-socket "$S/asr/asr.sock"
    wait_sock "brain-flash" "$S/brains/flash/brain.sock" "$PIDS/brain-flash.pid" 120

    # 3. Alice-TTS (uses built-in src/emotts + third_party/fish_speech + Hugging Face kkcc-x/Alice-Live & fishaudio/s2-pro)
    if [ "$TTS_UNIFIED" = "1" ] && [ "$MULTILINGUAL" = "1" ]; then
      preflight_sock tts-ja "$S/tts/tts.sock" "$PIDS/tts-ja.pid"
      preflight_sock tts-ja "$S/tts/tts-multilingual.sock" "$PIDS/tts-ja.pid"
      spawn tts-ja "$LOGS/tts-unified.log" "$PIDS/tts-ja.pid" \
        env CUDA_VISIBLE_DEVICES="$GPU_TTS" PYTHONPATH="$REPO/src" "$PY" -m alicization.tts.alicization_worker \
          "${TTS_UNIFIED_ARGS[@]}"
      wait_sock "tts-unified" "$S/tts/tts.sock" "$PIDS/tts-ja.pid" 600
      wait_sock "tts-unified-multi" "$S/tts/tts-multilingual.sock" "$PIDS/tts-ja.pid" 600
    else
      preflight_sock tts-ja "$S/tts/tts.sock" "$PIDS/tts-ja.pid"
      spawn tts-ja "$LOGS/tts-ja.log" "$PIDS/tts-ja.pid" \
        env CUDA_VISIBLE_DEVICES="$GPU_TTS" PYTHONPATH="$REPO/src" "$PY" -m alicization.tts.alicization_worker \
          "${TTS_JA_ARGS[@]}"
      wait_sock "tts-ja" "$S/tts/tts.sock" "$PIDS/tts-ja.pid" 600

      if [ "$MULTILINGUAL" = "1" ]; then
        preflight_sock tts-multi "$S/tts/tts-multilingual.sock" "$PIDS/tts-multi.pid"
        spawn tts-multi "$LOGS/tts-multi.log" "$PIDS/tts-multi.pid" \
          env CUDA_VISIBLE_DEVICES="$GPU_TTS" PYTHONPATH="$REPO/src" "$PY" -m alicization.tts.alicization_worker \
            "${TTS_MULTI_ARGS[@]}"
        wait_sock "tts-multi" "$S/tts/tts-multilingual.sock" "$PIDS/tts-multi.pid" 600
      fi
    fi

    # 4. Web server (auto-downloads Silero VAD & Smart Turn ONNX from Hugging Face if unset)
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
    echo "Alicization ready at http://127.0.0.1:$PORT (config: $(running_config_desc))"
    ;;

  status)
    for name in "${SERVICES[@]}"; do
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
    for name in serve tts-multi tts-ja brain-flash asr-worker asr-vllm; do
      stop_pidfile "$name" "$PIDS/$name.pid"
    done
    rm -f "$S/asr/asr.sock" "$S/brains/flash/brain.sock" "$S/tts/tts.sock" "$S/tts/tts-multilingual.sock"
    echo "stopped."
    ;;
esac
