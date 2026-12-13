#!/usr/bin/env bash
# Single-instance launcher for the ALICE Customer-Service Voice Agent
# (`customer-service` branch, tau2-bench voice-v1 reproduction).
#
# Binds strictly to 127.0.0.1 (loopback only) and sets umask 077 for session logs, audio, and UDS sockets.
# Requires DEEPSEEK_API_KEY and ALICE_API_KEY in `.env` (or environment).
# Defaults to a 2x 80 GB GPU split (`GPU_AUDIO=0`, `GPU_JUDGE=1`, `JUDGE_GPU_MEM_UTIL=0.80`) so Qwen3.8-27B
# runs in unmodified BF16 matching the official tau2-bench submission.
# On single >=120 GB GPUs (e.g., H200/B200/B300), set `GPU_AUDIO=0 GPU_JUDGE=0 JUDGE_GPU_MEM_UTIL=0.45`.
#
# Usage:
#   bash scripts/start_customer_service.sh print-config
#   bash scripts/start_customer_service.sh start
#   bash scripts/start_customer_service.sh status
#   bash scripts/start_customer_service.sh stop
set -euo pipefail
umask 077

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  # Parse literal KEY=value lines. Exported settings take precedence.
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^([a-zA-Z_][a-zA-Z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}" value="${BASH_REMATCH[2]%$'\r'}"
    case "$key" in
      DEEPSEEK_API_KEY|HF_TOKEN|ALICE_*|GPU_AUDIO|GPU_JUDGE|PORT_ASR|PORT_JUDGE|PORT_SERVER|\
      ASR_GPU_MEM_UTIL|JUDGE_GPU_MEM_UTIL|PYTHON_BIN|ASR_PYTHON_BIN|VOXTURN_*|QWEN3*|\
      FISH_S2PRO_*|SMART_TURN_ONNX|SILERO_VAD_ONNX) ;;
      *) continue ;;
    esac
    [[ -v "$key" ]] && continue
    case "$value" in
      \"*\") value="${value:1:-1}" ;;
      \'*\') value="${value:1:-1}" ;;
    esac
    export "$key=$value"
  done < "$REPO_ROOT/.env"
fi

# Pass credentials only to the workers that need them, never as command arguments.
export -n DEEPSEEK_API_KEY ALICE_API_KEY
CMD="${1:-help}"
PY="${PYTHON_BIN:-python3}"
ASR_PY="${ASR_PYTHON_BIN:-$PY}"
VOXTURN_PY="${VOXTURN_PYTHON_BIN:-$PY}"
if [[ -z "${VOXTURN_PYTHON_BIN:-}" && -x "$REPO_ROOT/.venv-voxturn/bin/python" ]]; then
  VOXTURN_PY="$REPO_ROOT/.venv-voxturn/bin/python"
fi

CFG_PATH="${ALICE_CONFIG:-$REPO_ROOT/configs/alice_customer_service_deepseek_flash_max.yaml}"
BRAIN_CFG="${ALICE_BRAIN_CONFIG:-$REPO_ROOT/configs/brains/deepseek_flash_max.yaml}"

export ALICE_STACK_DIR="${ALICE_STACK_DIR:-$REPO_ROOT/runtime/alice-stack}"
export ALICE_RUN_DIR="${ALICE_RUN_DIR:-$ALICE_STACK_DIR}"
export ALICE_VOICES_DIR="${ALICE_VOICES_DIR:-$REPO_ROOT/voices/alice_ljspeech_cc0/en}"
ALICE_MODELS_DIR="${ALICE_MODELS_DIR:-$REPO_ROOT/models}"
export ALICE_SHERPA_MODELS_DIR="${ALICE_SHERPA_MODELS_DIR:-$ALICE_MODELS_DIR/sherpa-onnx}"
export ALICE_CAMPP_MODEL="${ALICE_CAMPP_MODEL:-$ALICE_MODELS_DIR/campplus/campplus_cn_common.onnx}"
export VOXTURN_SOCK="${VOXTURN_SOCK:-$ALICE_STACK_DIR/s/turn/voxturn.sock}"

# GPU assignment: default 2x 80 GB GPUs (GPU 0 = ASR+TTS+VoxTurn; GPU 1 = Qwen3.8-27B BF16).
# For single >=120 GB GPUs (H200/B200/B300): set GPU_AUDIO=0 GPU_JUDGE=0 JUDGE_GPU_MEM_UTIL=0.45.
GPU_AUDIO="${GPU_AUDIO:-0}"
GPU_JUDGE="${GPU_JUDGE:-1}"
if [[ "$GPU_AUDIO" == "$GPU_JUDGE" ]]; then
  ASR_GPU_MEM_UTIL="${ASR_GPU_MEM_UTIL:-0.12}"
  JUDGE_GPU_MEM_UTIL="${JUDGE_GPU_MEM_UTIL:-0.45}"
else
  ASR_GPU_MEM_UTIL="${ASR_GPU_MEM_UTIL:-0.20}"
  JUDGE_GPU_MEM_UTIL="${JUDGE_GPU_MEM_UTIL:-0.80}"
fi

PORT_ASR="${PORT_ASR:-19871}"
PORT_JUDGE="${PORT_JUDGE:-19872}"
PORT_SERVER="${PORT_SERVER:-19810}"
export ALICE_JUDGE_URL="${ALICE_JUDGE_URL:-http://127.0.0.1:${PORT_JUDGE}/v1}"

QWEN3_ASR_MODEL="${QWEN3_ASR_MODEL:-Qwen/Qwen3-ASR-1.7B}"
QWEN3_ASR_REVISION="${QWEN3_ASR_REVISION:-7278e1e70fe206f11671096ffdd38061171dd6e5}"
QWEN38_JUDGE_MODEL="${QWEN38_JUDGE_MODEL:-Qwen/Qwen3.8-27B}"
QWEN38_JUDGE_REVISION="${QWEN38_JUDGE_REVISION:-37561816e66b5b9153b1b64c10968c18c1e6f4a0}"
FISH_S2PRO_MODEL="${FISH_S2PRO_DIR:-fishaudio/s2-pro}"
export FISH_S2PRO_REVISION="${FISH_S2PRO_REVISION:-1de9996b6be38b745688de084d87a5633f714e4e}"
VOXTURN_MODEL="${VOXTURN_MODEL_DIR:-}"
VOXTURN_REV="fe3d4a319c4e74279544188bd0e8292325852dbc"
SILERO_REV="cc801f548a0f17257006cf52ee319725ad7d0512"
SMART_TURN_REV="f766f81d3cfdf7737ac64aad813d91bbfd56bf93"

LOGS="$ALICE_STACK_DIR/logs"
PIDS="$ALICE_STACK_DIR/pids"
LOCK_FILE="$ALICE_STACK_DIR/.launcher.lock"

resolve_voxturn_dir() {
  if [[ -n "$VOXTURN_MODEL" && -d "$VOXTURN_MODEL" ]]; then
    echo "$VOXTURN_MODEL"
    return
  fi
  "$PY" - "$VOXTURN_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("AustinXiao/voxturn", revision=sys.argv[1]))
PY
}

resolve_hf_file() {
  local repo="$1" filename="$2" rev="$3"
  "$PY" - "$repo" "$filename" "$rev" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], revision=sys.argv[3]))
PY
}

proc_start_ticks() {
  local pid="$1"
  [[ -r "/proc/$pid/stat" ]] || return 1
  # Handle comm names with spaces/parens by stripping through the final ')'.
  awk '{ sub(/^.*\) /, ""); print $20 }' "/proc/$pid/stat" 2>/dev/null || return 1
}

pid_matches_stack() {
  local pid="$1" expected_tag="$2" expected_ticks="${3:-}"
  [[ -n "$pid" && -n "$expected_ticks" && -r "/proc/$pid/cmdline" ]] || return 1
  local cur_ticks
  cur_ticks="$(proc_start_ticks "$pid" || true)"
  [[ -n "$cur_ticks" && "$cur_ticks" == "$expected_ticks" ]] || return 1
  "$PY" - "$pid" "$expected_tag" "$PORT_ASR" "$PORT_JUDGE" "$PORT_SERVER" "$QWEN3_ASR_MODEL" "$QWEN38_JUDGE_MODEL" "$ALICE_STACK_DIR" "$VOXTURN_SOCK" <<'PY'
import pathlib, sys

pid, tag, p_asr, p_judge, p_srv, asr_m, judge_m, stack_dir, vox_sock = sys.argv[1:]
try:
    argv = [a for a in pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00") if a]
    args = [a.decode("utf-8", errors="replace") for a in argv]
except OSError:
    sys.exit(1)

def has_pair(flag: str, val: str) -> bool:
    for i in range(len(args) - 1):
        if args[i] == flag and args[i + 1] == val:
            return True
    return f"{flag}={val}" in args

ok = False
if tag == "asr-vllm":
    ok = "vllm.entrypoints.openai.api_server" in args and has_pair("--port", p_asr) and has_pair("--model", asr_m)
elif tag == "judge-vllm":
    ok = "vllm.entrypoints.openai.api_server" in args and has_pair("--port", p_judge) and has_pair("--model", judge_m)
elif tag == "tts-en":
    ok = "alicization.tts.alice_worker" in args and has_pair("--socket", f"{stack_dir}/s/tts/tts-en.sock")
elif tag == "voxturn":
    ok = "alicization.turn.voxturn_worker" in args and has_pair("--socket", vox_sock)
elif tag == "asr-worker":
    ok = "alicization.asr.worker" in args and has_pair("--socket", f"{stack_dir}/s/asr/asr.sock")
elif tag == "brain":
    ok = "alicization.brain.openai_worker" in args and has_pair("--socket", f"{stack_dir}/s/brains/deepseek-flash-max/brain.sock")
elif tag == "server":
    ok = "alicization.cli" in args and "serve" in args and has_pair("--port", p_srv)
sys.exit(0 if ok else 1)
PY
}

port_is_in_use() {
  local port="$1"
  "$PY" - "$port" <<'PY'
import socket, sys
port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.settimeout(0.5)
    sys.exit(0 if s.connect_ex(("127.0.0.1", port)) == 0 else 1)
PY
}

preflight_vram() {
  if [[ "${ALLOW_LOW_VRAM:-0}" == "1" ]]; then
    return 0
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found (GPU required; pass ALLOW_LOW_VRAM=1 to bypass)" >&2
    exit 1
  fi
  local judge_total judge_free audio_total audio_free
  judge_total="$(nvidia-smi -i "$GPU_JUDGE" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)"
  judge_free="$(nvidia-smi -i "$GPU_JUDGE" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)"
  audio_total="$(nvidia-smi -i "$GPU_AUDIO" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)"
  audio_free="$(nvidia-smi -i "$GPU_AUDIO" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)"
  if [[ -z "$audio_free" || -z "$judge_total" || -z "$judge_free" || -z "$audio_total" ]]; then
    echo "ERROR: Unable to query GPU $GPU_AUDIO / GPU $GPU_JUDGE total/free memory via nvidia-smi. Set GPU_AUDIO and GPU_JUDGE to valid GPU indices." >&2
    exit 1
  fi
  # Fixed KV cache sizes match the submitted run. Utilization gates free memory.
  "$PY" - "$judge_total" "$judge_free" "$audio_total" "$audio_free" "$GPU_JUDGE" "$GPU_AUDIO" \
      "$JUDGE_GPU_MEM_UTIL" "$ASR_GPU_MEM_UTIL" <<'PY'
import sys
jt, jf, at, af = map(int, sys.argv[1:5])
ju, au = map(float, sys.argv[7:9])
if not (0 < ju <= 1 and 0 < au <= 1):
    sys.exit("ERROR: GPU memory utilization must be in (0, 1].")
if sys.argv[5] == sys.argv[6]:
    if jf < max(120000, jt * ju, at * au):
        sys.exit("ERROR: Single-GPU launch needs at least 120000 MiB free and room for both vLLM checks.")
elif jf < max(74000, jt * ju) or af < max(32000, at * au):
    sys.exit("ERROR: Need 74000 MiB free for the BF16 judge and 32000 MiB for audio, plus vLLM checks.")
PY
}

print_config() {
  cat <<EOF
ALICE Customer-Service Voice Agent (Loopback-Only Configuration)
  REPO_ROOT              = $REPO_ROOT
  CFG_PATH               = $CFG_PATH
  BRAIN_CFG              = $BRAIN_CFG
  ALICE_STACK_DIR        = $ALICE_STACK_DIR
  ALICE_VOICES_DIR       = $ALICE_VOICES_DIR
  ALICE_SHERPA_MODELS_DIR= $ALICE_SHERPA_MODELS_DIR
  ALICE_CAMPP_MODEL      = $ALICE_CAMPP_MODEL
  GPU_AUDIO / GPU_JUDGE  = $GPU_AUDIO / $GPU_JUDGE (ASR_GMU=$ASR_GPU_MEM_UTIL, JUDGE_GMU=$JUDGE_GPU_MEM_UTIL)
  ASR vLLM               = http://127.0.0.1:${PORT_ASR} ($QWEN3_ASR_MODEL@${QWEN3_ASR_REVISION:0:8})
  Judge vLLM             = $ALICE_JUDGE_URL ($QWEN38_JUDGE_MODEL@${QWEN38_JUDGE_REVISION:0:8}, BF16)
  TTS Base Model         = $FISH_S2PRO_MODEL@${FISH_S2PRO_REVISION:0:8} (--base-only --fast-ar --codec-stream --compile)
  VoxTurn Python         = $VOXTURN_PY
  VoxTurn Model          = ${VOXTURN_MODEL:-AustinXiao/voxturn@${VOXTURN_REV:0:8}}
  Realtime WS Endpoint   = ws://127.0.0.1:${PORT_SERVER}/v1/realtime
  DEEPSEEK_API_KEY set   = $( [[ -n "${DEEPSEEK_API_KEY:-}" ]] && echo yes || echo NO )
  ALICE_API_KEY set      = $( [[ -n "${ALICE_API_KEY:-}" ]] && echo yes || echo NO )
EOF
}

LAST_SPAWNED_PID=""
spawn() {
  local name="$1" logf="$2"; shift 2
  # Close FD 9 in child workers so they NEVER inherit the launcher's flock descriptor.
  (
    case "$name" in
      brain) export DEEPSEEK_API_KEY ;;
      server) export ALICE_API_KEY ;;
    esac
    exec nohup "$@"
  ) >"$logf" 2>&1 < /dev/null 9>&- &
  local pid="$!"
  local ticks
  ticks="$(proc_start_ticks "$pid" || echo "")"
  echo "$name $pid $ticks" >> "$PIDS"
  LAST_SPAWNED_PID="$pid"
  echo "  started $name (pid=$pid) -> $logf"
}

stop_all_unlocked() {
  if [[ ! -f "$PIDS" ]]; then
    echo "No PID file at $PIDS"
    return 0
  fi
  while read -r name pid ticks; do
    if pid_matches_stack "${pid:-}" "${name:-}" "${ticks:-}"; then
      echo "  stopping $name (pid=$pid)"
      kill "$pid" 2>/dev/null || true
    fi
  done < "$PIDS"
  # Allow vLLM to release GPU resources before returning.
  for _ in $(seq 1 60); do
    local any_alive=0
    while read -r name pid ticks; do
      if pid_matches_stack "${pid:-}" "${name:-}" "${ticks:-}"; then
        any_alive=1
        break
      fi
    done < "$PIDS"
    [[ "$any_alive" -eq 0 ]] && break
    sleep 0.5
  done
  while read -r name pid ticks; do
    if pid_matches_stack "${pid:-}" "${name:-}" "${ticks:-}"; then
      echo "ERROR: $name still running. Retaining PID file for another stop." >&2
      return 1
    fi
  done < "$PIDS"
  rm -f "$PIDS"
  echo "Stopped."
}

stop_all() {
  mkdir -p "$ALICE_STACK_DIR"
  exec 9>"$LOCK_FILE"
  flock -n 9 || { echo "ERROR: Another launcher operation holds $LOCK_FILE" >&2; exit 1; }
  stop_all_unlocked
}

status_all() {
  if [[ ! -f "$PIDS" ]]; then
    echo "Stack is stopped (no $PIDS)."
    return 1
  fi
  local alive=0 total=0 server_up=0
  while read -r name pid ticks; do
    total=$((total + 1))
    if pid_matches_stack "${pid:-}" "${name:-}" "${ticks:-}"; then
      echo "  [UP]   $name (pid=$pid)"
      alive=$((alive + 1))
      [[ "$name" == "server" ]] && server_up=1
    else
      echo "  [DOWN] $name (pid=$pid)"
    fi
  done < "$PIDS"
  [[ "$server_up" -eq 1 ]] || { echo "  [WARN] server process is not running"; return 1; }
  curl -sf -m 2 "http://127.0.0.1:${PORT_SERVER}/ready" && echo "" || { echo "  [WARN] /ready failed"; return 1; }
  curl -fsS -m 3 "http://127.0.0.1:$PORT_ASR/v1/models" >/dev/null || return 1
  curl -fsS -m 3 "http://127.0.0.1:$PORT_JUDGE/v1/models" >/dev/null || return 1
  [[ "$alive" -eq "$total" && "$total" -eq 7 ]]
}

start_all() {
  mkdir -p "$ALICE_STACK_DIR"
  exec 9>"$LOCK_FILE"
  flock -n 9 || { echo "ERROR: Another launcher operation holds $LOCK_FILE" >&2; exit 1; }

  if [[ -f "$PIDS" ]]; then
    while read -r name pid ticks; do
      if pid_matches_stack "${pid:-}" "${name:-}" "${ticks:-}"; then
        echo "ERROR: Stack already running ($name pid=$pid). Run '$0 stop' first or use a distinct ALICE_STACK_DIR/ports." >&2
        exit 1
      fi
    done < "$PIDS"
  fi

  for p_spec in "PORT_ASR:$PORT_ASR" "PORT_JUDGE:$PORT_JUDGE" "PORT_SERVER:$PORT_SERVER"; do
    local pname="${p_spec%%:*}" pval="${p_spec##*:}"
    if port_is_in_use "$pval"; then
      echo "ERROR: 127.0.0.1:${pval} (${pname}) is already in use by another process. Stop it or override ${pname}." >&2
      exit 1
    fi
  done

  [[ -n "${DEEPSEEK_API_KEY:-}" ]] || { echo "ERROR: DEEPSEEK_API_KEY must be set in .env or env" >&2; exit 1; }
  [[ -n "${ALICE_API_KEY:-}" ]] || { echo "ERROR: ALICE_API_KEY must be set in .env or env (fail-closed auth)" >&2; exit 1; }
  [[ "${#ALICE_API_KEY}" -ge 24 && "$ALICE_API_KEY" != *'$('* ]] || {
    echo "ERROR: Generate ALICE_API_KEY with openssl rand -base64 32 and paste its value." >&2
    exit 1
  }
  "$PY" - "$ALICE_STACK_DIR/s/brains/deepseek-flash-max/brain.sock" "$VOXTURN_SOCK" <<'PY'
import os, sys
if any(len(os.fsencode(p)) > 107 for p in sys.argv[1:]):
    sys.exit("ERROR: Unix socket path too long. Set ALICE_STACK_DIR to a shorter absolute path.")
PY
  [[ -s "$ALICE_VOICES_DIR/ref.wav" && -s "$ALICE_VOICES_DIR/ref.txt" ]] || {
    echo "ERROR: Missing reference audio or transcript in $ALICE_VOICES_DIR" >&2
    exit 1
  }
  [[ -f "$ALICE_CAMPP_MODEL" ]] || { echo "ERROR: Missing $ALICE_CAMPP_MODEL; run scripts/fetch_customer_service_models.sh" >&2; exit 1; }
  for req in encoder-epoch-99-avg-1-chunk-16-left-128.onnx decoder-epoch-99-avg-1-chunk-16-left-128.onnx joiner-epoch-99-avg-1-chunk-16-left-128.onnx tokens.txt; do
    [[ -s "$ALICE_SHERPA_MODELS_DIR/sherpa-onnx-streaming-zipformer-en-2023-06-26/$req" ]] || {
      echo "ERROR: Missing Sherpa-ONNX Zipformer-EN file $req under $ALICE_SHERPA_MODELS_DIR; run scripts/fetch_customer_service_models.sh" >&2
      exit 1
    }
  done

  preflight_vram

  local vox_dir
  vox_dir="$(resolve_voxturn_dir)"
  if [[ -z "${SILERO_VAD_ONNX:-}" ]]; then
    SILERO_VAD_ONNX="$(resolve_hf_file istupakov/silero-vad-onnx silero_vad.onnx "$SILERO_REV")"
  fi
  if [[ -z "${SMART_TURN_ONNX:-}" ]]; then
    SMART_TURN_ONNX="$(resolve_hf_file pipecat-ai/smart-turn-v3 smart-turn-v3.2-gpu.onnx "$SMART_TURN_REV")"
  fi

  [[ -s "$SMART_TURN_ONNX" && -s "$SILERO_VAD_ONNX" && -s "$vox_dir/voxturn.py" &&
     -s "$vox_dir/voxturn-v1.safetensors" && -s "$vox_dir/questions.json" ]] || {
    echo "ERROR: Missing turn detection model. Run scripts/fetch_customer_service_models.sh first." >&2
    exit 1
  }
  mkdir -p "$LOGS" "$ALICE_STACK_DIR/s/asr" "$ALICE_STACK_DIR/s/tts" "$ALICE_STACK_DIR/s/turn" \
    "$ALICE_STACK_DIR/s/brains/deepseek-flash-max" "$ALICE_RUN_DIR/sessions" "$ALICE_RUN_DIR/turns"
  "$PY" - "$ALICE_STACK_DIR" "$VOXTURN_SOCK" <<'PY'
import errno, pathlib, socket, sys
root = pathlib.Path(sys.argv[1]) / "s"
paths = [root / name for name in ("asr/asr.sock", "tts/tts-en.sock", "brains/deepseek-flash-max/brain.sock")]
for path in [*paths, pathlib.Path(sys.argv[2])]:
    if path.is_socket():
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(1)
            if sock.connect_ex(str(path)) != errno.ECONNREFUSED:
                sys.exit(f"ERROR: socket in use: {path}")
        path.unlink()
PY
  rm -f "$PIDS"
  startup_ok=0
  trap 'exit 130' INT TERM
  trap 'if [[ "$startup_ok" -eq 0 ]]; then echo "Startup failed; cleaning up spawned workers..." >&2; stop_all_unlocked >/dev/null 2>&1 || true; fi' EXIT

  export VLLM_HOST_IP=127.0.0.1
  export GLOO_SOCKET_IFNAME=lo
  export NCCL_SOCKET_IFNAME=lo

  local -a asr_rev_args=()
  if [[ ! -d "$QWEN3_ASR_MODEL" && -n "$QWEN3_ASR_REVISION" ]]; then
    asr_rev_args=(--revision "$QWEN3_ASR_REVISION")
  fi
  local -a judge_rev_args=()
  if [[ ! -d "$QWEN38_JUDGE_MODEL" && -n "$QWEN38_JUDGE_REVISION" ]]; then
    judge_rev_args=(--revision "$QWEN38_JUDGE_REVISION")
  fi

  # 1. ASR vLLM (Qwen3-ASR-1.7B BF16, loopback only)
  spawn asr-vllm "$LOGS/asr-vllm.log" \
    env CUDA_VISIBLE_DEVICES="$GPU_AUDIO" \
    "$PY" -m vllm.entrypoints.openai.api_server \
      --model "$QWEN3_ASR_MODEL" "${asr_rev_args[@]}" --served-model-name qwen3-asr --dtype bfloat16 \
      --host 127.0.0.1 --port "$PORT_ASR" \
      --gpu-memory-utilization "$ASR_GPU_MEM_UTIL" --kv-cache-memory-bytes 4294967296 \
      --max-model-len 4096 --max-num-seqs 8 --disable-uvicorn-access-log
  local asr_vllm_pid="$LAST_SPAWNED_PID"

  # 2. Local Qwen3.8-27B BF16 Judge vLLM (overlap2 + addressee, loopback only)
  spawn judge-vllm "$LOGS/judge-vllm.log" \
    env CUDA_VISIBLE_DEVICES="$GPU_JUDGE" \
    "$PY" -m vllm.entrypoints.openai.api_server \
      --model "$QWEN38_JUDGE_MODEL" "${judge_rev_args[@]}" --served-model-name qwen3.8-27b-bf16 --dtype bfloat16 \
      --host 127.0.0.1 --port "$PORT_JUDGE" \
      --gpu-memory-utilization "$JUDGE_GPU_MEM_UTIL" --kv-cache-memory-bytes 17179869184 \
      --max-model-len 16384 --max-num-seqs 16 --reasoning-parser qwen3 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --language-model-only --enable-prefix-caching --disable-uvicorn-access-log
  local judge_vllm_pid="$LAST_SPAWNED_PID"

  # 3. Fish S2-Pro TTS worker (--base-only, pinned revision, exact benchmark flags)
  spawn tts-en "$LOGS/tts-en.log" \
    env CUDA_VISIBLE_DEVICES="$GPU_AUDIO" PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" FISH_S2PRO_REVISION="$FISH_S2PRO_REVISION" \
    "$PY" -m alicization.tts.alice_worker \
      --socket "$ALICE_STACK_DIR/s/tts/tts-en.sock" \
      --base-dir "$FISH_S2PRO_MODEL" \
      --base-only --fast-ar --codec-stream --compile \
      --warm-text "Hello, thank you for calling customer support. How can I help you today?" \
      --warm-ref "$ALICE_VOICES_DIR/ref.wav" \
      --warm-ref-text "$ALICE_VOICES_DIR/ref.txt"

  # 4. VoxTurn v1 turn-taking worker
  spawn voxturn "$LOGS/voxturn.log" \
    env CUDA_VISIBLE_DEVICES="$GPU_AUDIO" PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$VOXTURN_PY" -m alicization.turn.voxturn_worker \
      --socket "$VOXTURN_SOCK" --model-dir "$vox_dir" --device cuda

  echo "Waiting for ASR & Judge vLLM endpoints..."
  for _ in $(seq 1 180); do
    kill -0 "$asr_vllm_pid" 2>/dev/null || { echo "ERROR: asr-vllm exited prematurely (see $LOGS/asr-vllm.log)" >&2; exit 1; }
    curl -sf -m 2 "http://127.0.0.1:${PORT_ASR}/v1/models" >/dev/null && break
    sleep 2
  done
  kill -0 "$asr_vllm_pid" 2>/dev/null && curl -sf -m 2 "http://127.0.0.1:${PORT_ASR}/v1/models" >/dev/null || { echo "ERROR: asr-vllm timeout (see $LOGS/asr-vllm.log)" >&2; exit 1; }

  for _ in $(seq 1 240); do
    kill -0 "$judge_vllm_pid" 2>/dev/null || { echo "ERROR: judge-vllm exited prematurely (see $LOGS/judge-vllm.log)" >&2; exit 1; }
    curl -sf -m 2 "http://127.0.0.1:${PORT_JUDGE}/v1/models" >/dev/null && break
    sleep 3
  done
  kill -0 "$judge_vllm_pid" 2>/dev/null && curl -sf -m 2 "http://127.0.0.1:${PORT_JUDGE}/v1/models" >/dev/null || { echo "ERROR: judge-vllm timeout (see $LOGS/judge-vllm.log)" >&2; exit 1; }

  # 5. ASR worker
  spawn asr-worker "$LOGS/asr-worker.log" \
    env CUDA_VISIBLE_DEVICES="$GPU_AUDIO" PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$ASR_PY" -m alicization.asr.worker \
      --socket "$ALICE_STACK_DIR/s/asr/asr.sock" --model "$QWEN3_ASR_MODEL" \
      --vllm-url "http://127.0.0.1:${PORT_ASR}" --vllm-model qwen3-asr \
      --transcribe-backend qwen-vllm --phrase-backend qwen-vllm \
      --language-default en --language-policy hint

  # 6. DeepSeek-V4.1-Flash (max) brain worker
  spawn brain "$LOGS/brain.log" \
    env PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$PY" -m alicization.brain.openai_worker \
      --socket "$ALICE_STACK_DIR/s/brains/deepseek-flash-max/brain.sock" \
      --config "$BRAIN_CFG" --asr-socket "$ALICE_STACK_DIR/s/asr/asr.sock"

  for sock in "$ALICE_STACK_DIR/s/asr/asr.sock" "$ALICE_STACK_DIR/s/brains/deepseek-flash-max/brain.sock" \
              "$ALICE_STACK_DIR/s/tts/tts-en.sock" "$VOXTURN_SOCK"; do
    for _ in $(seq 1 180); do
      while read -r name pid ticks; do
        kill -0 "$pid" 2>/dev/null || { echo "ERROR: $name exited. Check $LOGS/$name.log" >&2; exit 1; }
      done < "$PIDS"
      [[ -S "$sock" ]] && break
      sleep 1
    done
    [[ -S "$sock" ]] || { echo "ERROR: socket timeout: $sock" >&2; exit 1; }
  done

  # 7. Headless FastAPI Realtime server (loopback only)
  spawn server "$LOGS/server.log" \
    env PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
      SILERO_VAD_ONNX="$SILERO_VAD_ONNX" SMART_TURN_ONNX="$SMART_TURN_ONNX" \
    "$PY" -m alicization.cli serve --config "$CFG_PATH" --host 127.0.0.1 --port "$PORT_SERVER"
  local server_pid="$LAST_SPAWNED_PID"

  for _ in $(seq 1 60); do
    kill -0 "$server_pid" 2>/dev/null || { echo "ERROR: server exited prematurely (see $LOGS/server.log)" >&2; exit 1; }
    curl -sf -m 2 "http://127.0.0.1:${PORT_SERVER}/ready" >/dev/null && break
    sleep 1
  done
  kill -0 "$server_pid" 2>/dev/null && curl -sf -m 2 "http://127.0.0.1:${PORT_SERVER}/ready" >/dev/null || { echo "ERROR: server /ready failed (see $LOGS/server.log)" >&2; exit 1; }

  status_all || { echo "ERROR: incomplete stack" >&2; exit 1; }
  startup_ok=1
  trap - EXIT INT TERM
  echo "Ready: ws://127.0.0.1:${PORT_SERVER}/v1/realtime?model=alice"
}

case "$CMD" in
  print-config) print_config ;;
  start)        start_all ;;
  status)       status_all ;;
  stop)         stop_all ;;
  *)            echo "Usage: $0 {print-config|start|status|stop}" >&2; exit 2 ;;
esac
