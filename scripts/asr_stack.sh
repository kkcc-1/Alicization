#!/bin/bash
# ASR stack ("ears"): an optional vLLM server for Qwen3-ASR-1.7B plus the ASR worker (alicization.asr.worker).
#
#   scripts/asr_stack.sh start  NAME     start vLLM (if a qwen-vllm backend is used) and the worker
#   scripts/asr_stack.sh status NAME     processes, socket, the worker's `info` reply
#   scripts/asr_stack.sh stop   NAME     stop every process of the stack (whole process groups) and wait
#
# Everything goes to $STACKS/NAME/: asr.sock, pids, logs/. Settings (environment):
#   GPU=2                         CUDA device for vLLM and in-process backends
#   VLLM_PORT=18870               port of the vLLM server (W1a 18870-18874; desk recipe 18881-18889; private A/B 19700-19999)
#                                 19700-19999 is only an allowed range, nothing allocates from it: external eval
#                                 harnesses may share parts of this range (e.g., 19700-19899), so pick
#                                 a port that is free
#   VLLM_GMU=0.12                 vLLM --gpu-memory-utilization (fraction of the whole card)
#   VLLM_KV_BYTES=                optional fixed --kv-cache-memory-bytes (shared cards: skips vLLM's free-memory estimate)
#   TRANSCRIBE_BACKEND=qwen-vllm  qwen-vllm | qwen-hf | sensevoice
#   PHRASE_BACKEND=qwen-vllm      qwen-vllm | qwen-hf | sensevoice
#   LANGUAGE_DEFAULT=ja  LANGUAGE_POLICY=hint
#   ASR_CHAT_TEMPLATE=            optional vLLM --chat-template; set it to configs/asr/qwen3_asr_chat_template.jinja for
#                                 controller.addressee.asr_conf (the ear's confidence op); transcriptions are unchanged
#   CODE=<this worktree>          source tree put on PYTHONPATH (use a frozen checkout for long runs)
#   WORKSPACE=.   workspace root (caches, HOME, TMPDIR, default STACKS)
#   STACKS=$WORKSPACE/deploy   parent of the stack dirs; kept short because a socket path
#                                 may be at most 107 bytes (AF_UNIX): `start` refuses a longer $STACKS/NAME/asr.sock
#   ALICIZATION_MAIN=$WORKSPACE     checkout that owns .venv (vLLM) and envs/asr (interpreters only)
#   QWEN3_ASR_DIR=                model dir [the read-only modelscope copy; else the HF snapshot in $WORKSPACE/cache]
#   DESK_PERF_FLAGS=0             1 = the deploy_standalone.sh ASR defaults: --max-model-len 2048, a fixed 512 MiB KV
#                                 cache (VLLM_KV_BYTES) and --coalesce on the worker; explicit settings still win
#   ASR_MAX_LEN=                  vLLM --max-model-len [4096; 2048 with DESK_PERF_FLAGS=1]
#   ASR_COALESCE=                 1 = worker --coalesce [0; 1 with DESK_PERF_FLAGS=1]
#   STACK_DRY_RUN=1               print the resolved interpreters, model dirs, socket, HOME / TMPDIR / caches and the
#                                 exact commands, then exit 0 (starts, stops and writes nothing)
set -euo pipefail
WS="${WORKSPACE:-.}"
MAIN="${ALICIZATION_MAIN:-$WS}"     # owns .venv (vLLM, read-only use) and envs/asr
CODE="${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
STACKS="${STACKS:-$WS/deploy}"   # short: socket paths must fit AF_UNIX (107 bytes)
if [ -z "${QWEN3_ASR_DIR:-}" ]; then   # read-only model copy; fall back to the HF snapshot when it is absent
  QWEN3_ASR_DIR=Qwen/Qwen3-ASR-1.7B
  if [ ! -d "$QWEN3_ASR_DIR" ]; then
    for snap in "$WS"/cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/*/; do
      [ -f "$snap/config.json" ] && { QWEN3_ASR_DIR="${snap%/}"; break; }
    done
  fi
fi
SENSEVOICE_DIR="${SENSEVOICE_DIR:-$WS/models/sensevoice_small}"
cmd="${1:?start|status|stop}"; name="${2:?stack name}"
dir="$STACKS/$name"
GPU="${GPU:-2}"; VLLM_PORT="${VLLM_PORT:-18870}"; VLLM_GMU="${VLLM_GMU:-0.12}"
TB="${TRANSCRIBE_BACKEND:-qwen-vllm}"; PB="${PHRASE_BACKEND:-qwen-vllm}"
DESK_PERF_FLAGS="${DESK_PERF_FLAGS:-0}"
if [ "$DESK_PERF_FLAGS" = 1 ]; then
  ASR_MAX_LEN="${ASR_MAX_LEN:-2048}"; ASR_COALESCE="${ASR_COALESCE:-1}"; VLLM_KV_BYTES="${VLLM_KV_BYTES:-536870912}"
else
  ASR_MAX_LEN="${ASR_MAX_LEN:-4096}"; ASR_COALESCE="${ASR_COALESCE:-0}"
fi

source "$CODE/scripts/env.sh"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

# Port range guard for standalone ASR stack invocation.
if [ "$cmd" = start ] && ! { [ "$VLLM_PORT" -ge 18870 ] && [ "$VLLM_PORT" -le 18874 ]; } \
    && ! { [ "$VLLM_PORT" -ge 18881 ] && [ "$VLLM_PORT" -le 18889 ]; } \
    && ! { [ "$VLLM_PORT" -ge 19700 ] && [ "$VLLM_PORT" -le 19999 ]; }; then
  echo "VLLM_PORT must be in 18870-18874, 18881-18889 or 19700-19999"; exit 1
fi
# On real start, never collide with an already listening server.
if [ "$cmd" = start ] && [ "${STACK_DRY_RUN:-0}" != 1 ]; then
  if "$MAIN/.venv/bin/python" -B -I - "$VLLM_PORT" <<'PYEOF'
import socket, sys
port = int(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.2)
try:
    if s.connect_ex(("127.0.0.1", port)) == 0:
        print(f"VLLM_PORT {port} is already listening on 127.0.0.1; refusing to collide with an active server")
        sys.exit(1)
finally:
    s.close()
PYEOF
  then :; else exit 1; fi
fi

# The exact commands `start` runs (STACK_DRY_RUN prints these same arrays).
VLLM_CMD=(env CUDA_VISIBLE_DEVICES="$GPU" "$MAIN/.venv/bin/python" -m vllm.entrypoints.openai.api_server
  --model "$QWEN3_ASR_DIR" --served-model-name qwen3-asr --host 127.0.0.1 --port "$VLLM_PORT"
  --gpu-memory-utilization "$VLLM_GMU" --max-model-len "$ASR_MAX_LEN" ${VLLM_KV_BYTES:+--kv-cache-memory-bytes "$VLLM_KV_BYTES"}
  ${ASR_CHAT_TEMPLATE:+--chat-template "$ASR_CHAT_TEMPLATE"})
WORKER_CMD=(env CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$CODE/src"
  "$MAIN/envs/asr/bin/python" -m alicization.asr.worker
  --socket "$dir/asr.sock" --model "$QWEN3_ASR_DIR" --sensevoice-model "$SENSEVOICE_DIR"
  --vllm-url "http://127.0.0.1:$VLLM_PORT" --transcribe-backend "$TB" --phrase-backend "$PB"
  --language-default "${LANGUAGE_DEFAULT:-ja}" --language-policy "${LANGUAGE_POLICY:-hint}")
if [ "$ASR_COALESCE" = 1 ]; then WORKER_CMD+=(--coalesce); fi

# AF_UNIX sun_path holds 108 bytes including the trailing NUL: a longer socket path fails bind() only after vLLM is up.
sock_paths_fit() {   # PATH...: names the first path over 107 bytes on stderr and returns 1
  local LC_ALL=C p
  for p in "$@"; do
    [ "${#p}" -le 107 ] || { echo "socket path is ${#p} bytes, AF_UNIX allows at most 107: $p" >&2; return 1; }
  done
}
if [ "$cmd" = start ] || [ "${STACK_DRY_RUN:-0}" = 1 ]; then
  sock_paths_fit "$dir/asr.sock" || { echo "asr_stack: set a shorter STACKS (now $STACKS) or stack name" >&2; exit 2; }
fi

if [ "${STACK_DRY_RUN:-0}" = 1 ]; then
  echo "dry_run=asr_stack"
  echo "workspace=$WS"; echo "main=$MAIN"; echo "code=$CODE"; echo "stack_dir=$dir"; echo "socket=$dir/asr.sock"
  echo "python=$MAIN/.venv/bin/python"; echo "worker_python=$MAIN/envs/asr/bin/python"
  echo "model_dir=$QWEN3_ASR_DIR"; echo "sensevoice_dir=$SENSEVOICE_DIR"
  echo "HOME=$HOME"; echo "TMPDIR=$TMPDIR"; echo "VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"; echo "PIP_CACHE_DIR=$PIP_CACHE_DIR"
  echo "MODELSCOPE_CACHE=$MODELSCOPE_CACHE"; echo "HF_HOME=${HF_HOME:-}"; echo "CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-}"
  echo "TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-}"; echo "TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-}"
  echo "desk_perf_flags=$DESK_PERF_FLAGS"
  if [ "$TB" = qwen-vllm ] || [ "$PB" = qwen-vllm ]; then (IFS=$'\t'; echo "vllm_argv=${VLLM_CMD[*]}"); fi
  (IFS=$'\t'; echo "worker_argv=${WORKER_CMD[*]}")
  exit 0
fi
mkdir -p "$TMPDIR"

alive() { kill -0 "$1" 2>/dev/null; }
# launch NAME LOG CMD...: start CMD as the leader of a new process group (so `stop` can kill its children too)
# and record the leader's real pid (setsid may fork, so $! is not reliable).
launch() {
  local n=$1 log=$2; shift 2
  rm -f "$dir/.pid.$n"
  setsid bash -c 'echo $$ > "$0"; exec "$@"' "$dir/.pid.$n" "$@" > "$log" 2>&1 < /dev/null &
  for _ in $(seq 1 50); do [ -s "$dir/.pid.$n" ] && break; sleep 0.1; done
  echo "$n $(cat "$dir/.pid.$n")" >> "$dir/pids"; rm -f "$dir/.pid.$n"
}

case "$cmd" in
  start)
    mkdir -p "$dir/logs"
    if [ -f "$dir/pids" ] && [ -s "$dir/pids" ]; then
      while read -r n pid; do alive "$pid" && { echo "stack $name already running ($n $pid); stop it first"; exit 1; }; done < "$dir/pids"
    fi
    : > "$dir/pids"
    if [ "$TB" = qwen-vllm ] || [ "$PB" = qwen-vllm ]; then
      launch vllm "$dir/logs/vllm.log" "${VLLM_CMD[@]}"
      echo "vLLM starting on 127.0.0.1:$VLLM_PORT (GPU $GPU); first start compiles (~4 min)"
      for _ in $(seq 1 180); do
        curl -sf -m 2 "http://127.0.0.1:$VLLM_PORT/v1/models" > /dev/null && break
        alive "$(awk '$1=="vllm"{print $2}' "$dir/pids")" || { echo "vLLM died; see $dir/logs/vllm.log"; exit 1; }
        sleep 5
      done
      curl -sf -m 2 "http://127.0.0.1:$VLLM_PORT/v1/models" > /dev/null || { echo "vLLM not up after 15 min"; exit 1; }
    fi
    launch worker "$dir/logs/worker.log" "${WORKER_CMD[@]}"
    for _ in $(seq 1 120); do
      grep -q "listening on" "$dir/logs/worker.log" 2>/dev/null && break
      alive "$(awk '$1=="worker"{print $2}' "$dir/pids")" || { echo "worker died; see $dir/logs/worker.log"; exit 1; }
      sleep 1
    done
    echo "ASR stack $name up: socket $dir/asr.sock (transcribe=$TB phrase=$PB)"
    ;;
  status)
    [ -f "$dir/pids" ] || { echo "no stack $name"; exit 1; }
    while read -r n pid; do if alive "$pid"; then echo "$n $pid alive"; else echo "$n $pid DEAD"; fi; done < "$dir/pids"
    if [ -S "$dir/asr.sock" ]; then
      PYTHONPATH="$CODE/src" "$MAIN/envs/asr/bin/python" -B -I -c '
import asyncio, sys
sys.path.insert(0, sys.argv[2])
from alicization.ipc.uds import WorkerClient
async def m():
    c = WorkerClient(sys.argv[1]); await c.connect(retries=3)
    print("info:", await c.call("info")); c.close()
asyncio.run(m())' "$dir/asr.sock" "$CODE/src" || echo "socket not answering"
    fi
    ;;
  stop)
    [ -f "$dir/pids" ] || { echo "no stack $name"; exit 0; }
    tac "$dir/pids" | while read -r n pid; do
      if alive "$pid"; then kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true; echo "stopping $n $pid"; fi
    done
    for _ in $(seq 1 30); do
      left=0; while read -r n pid; do alive "$pid" && left=1; done < "$dir/pids"
      [ $left = 0 ] && break; sleep 1
    done
    while read -r n pid; do alive "$pid" && { kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; echo "killed $n $pid"; }; done < "$dir/pids"
    : > "$dir/pids"; rm -f "$dir/asr.sock"
    echo "stack $name stopped"
    ;;
  *) echo "unknown command $cmd"; exit 2;;
esac
