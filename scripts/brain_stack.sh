#!/usr/bin/env bash
# Start / stop / inspect one brain stack: the local model server (if the config has a ``server`` block and it is
# not already answering) and the OpenAI-compatible brain worker.
#
#   scripts/brain_stack.sh start  <name>    # name = configs/pipeline/brains/<name>.yaml
#   scripts/brain_stack.sh stop   <name>    # stops what this script started for <name> (by PID / process group)
#   scripts/brain_stack.sh status <name>
#
# Logs are appended, never truncated: each start writes a "==== <UTC time> start ... ====" header line first, so
# the reason of an earlier failure survives a restart (worker.log, server.log). A log over LOG_ROTATE_MB (default
# 64) is renamed to <log>.<UTC stamp> at start.
#
# Everything lands in $STACKS/<name>/: brain.sock, worker.pid / worker.log, server.pid / server.log.
# Env: STACKS (default $WORKSPACE/deploy; kept short: `start` refuses a brain.sock path over
#      107 bytes, the AF_UNIX limit), ASR_SOCKET (cascade ear, W1a),
#      SERVER_WAIT_S (default 1200), KEEP_SERVER=1 on stop to leave the model server running,
#      BRAIN_CONFIG (default configs/pipeline/brains/<name>.yaml): a config file elsewhere (e.g. a recipe's copy with
#      its own server port / GPU),
#      STACK_NAME (default <name>): directory name under $STACKS, so two stacks of one config can coexist,
#      WORKSPACE (default .): workspace root (HOME, TMPDIR, .env, default STACKS),
#      BRAIN_PYTHON (default ${ALICIZATION_MAIN:-$WORKSPACE}/.venv/bin/python): the worker's interpreter,
#      STACK_DRY_RUN=1: print the resolved interpreter, config, server block, socket, HOME / TMPDIR and the .env path
#      (never its contents), then exit 0 (starts, stops and writes nothing).
#
# API keys: only the one variable named by backend.api_key_env is read from $WORKSPACE/.env, exported
# into the worker's environment inside a subshell (never on a command line, in a file or in a log).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="${WORKSPACE:-.}"
STACKS=${STACKS:-$W/deploy}   # short: socket paths must fit AF_UNIX (107 bytes)
PY=${BRAIN_PYTHON:-${ALICIZATION_MAIN:-$W}/.venv/bin/python}
cmd=${1:-}; name=${2:-}
[[ -n "$cmd" && -n "$name" ]] || { echo "usage: $0 start|stop|status <name>" >&2; exit 2; }
CFG="${BRAIN_CONFIG:-$ROOT/configs/pipeline/brains/$name.yaml}"
[[ -f "$CFG" ]] || { echo "no config $CFG" >&2; exit 2; }
D="$STACKS/${STACK_NAME:-$name}"
# AF_UNIX sun_path holds 108 bytes including the trailing NUL. Checked before anything starts: a longer brain.sock
# would make the worker fail bind() only after a local model server has spent minutes loading.
sock_paths_fit() {   # PATH...: names the first path over 107 bytes on stderr and returns 1
  local LC_ALL=C p
  for p in "$@"; do
    (( ${#p} <= 107 )) || { echo "socket path is ${#p} bytes, AF_UNIX allows at most 107: $p" >&2; return 1; }
  done
}
if [[ "$cmd" == start || "${STACK_DRY_RUN:-0}" == "1" ]]; then
  sock_paths_fit "$D/brain.sock" || { echo "brain_stack: set a shorter STACKS (now $STACKS) or STACK_NAME" >&2; exit 2; }
fi
[[ "${STACK_DRY_RUN:-0}" == "1" ]] || mkdir -p "$D"

# server block -> shell variables (SRV_SCRIPT, SRV_GPU, SRV_PORT, SRV_GMU, SRV_ENV, KEY_ENV)
eval "$("$PY" - "$CFG" <<'EOF'
import shlex, sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
s = c.get("server") or {}
env = " ".join(f"{k}={v}" for k, v in (s.get("env") or {}).items())
for k, v in (("SRV_SCRIPT", s.get("script", "")), ("SRV_GPU", s.get("gpu", "")), ("SRV_PORT", s.get("port", "")),
             ("SRV_GMU", s.get("gmu", "")), ("SRV_ENV", env), ("KEY_ENV", (c.get("backend") or {}).get("api_key_env") or "")):
    print(f"{k}={shlex.quote(str(v))}")
EOF
)"

if [[ "${STACK_DRY_RUN:-0}" == "1" ]]; then
  echo "dry_run=brain_stack"
  echo "workspace=$W"; echo "python=$PY"; echo "config=$CFG"; echo "stack_dir=$D"; echo "socket=$D/brain.sock"
  echo "HOME=$W/home"; echo "TMPDIR=$W/tmp/alice-harness/w1b"; echo "env_file=$W/.env"
  echo "server_script=${SRV_SCRIPT:+$ROOT/$SRV_SCRIPT}"; echo "server_gpu=$SRV_GPU"; echo "server_port=$SRV_PORT"
  echo "server_gmu=$SRV_GMU"; echo "server_env=$SRV_ENV"; echo "api_key_env=$KEY_ENV"
  echo "KV_BYTES=${KV_BYTES-<unset>}"; echo "BRAIN_TMPDIR=${BRAIN_TMPDIR:-}"
  exit 0
fi

# append (rotate when large) instead of truncating, with a header per start
open_log() {   # $1 = log path, $2 = what starts
  local f=$1 max=$(( ${LOG_ROTATE_MB:-64} * 1024 * 1024 ))
  if [[ -f "$f" ]] && (( $(stat -c %s "$f") > max )); then mv "$f" "$f.$(date -u +%Y%m%dT%H%M%SZ)"; fi
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start $2 ($name) ====" >> "$f"
}

alive() { [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; }
healthy() { [[ -n "$SRV_PORT" ]] && curl -sf -m 2 "http://127.0.0.1:$SRV_PORT/v1/models" >/dev/null 2>&1; }

start_server() {
  [[ -n "$SRV_SCRIPT" ]] || return 0
  if healthy; then echo "server on :$SRV_PORT already up (reused; not managed by $name)"; return 0; fi
  if alive "$D/server.pid"; then echo "server pid $(cat "$D/server.pid") still starting"; else
    open_log "$D/server.log" server
    ( cd "$ROOT"; export GPU="$SRV_GPU" PORT="$SRV_PORT" GMU="$SRV_GMU"
      for kv in $SRV_ENV; do export "$kv"; done
      exec setsid "$ROOT/$SRV_SCRIPT" ) >> "$D/server.log" 2>&1 &
    echo $! > "$D/server.pid"
    echo "server pid $(cat "$D/server.pid") (GPU $SRV_GPU, :$SRV_PORT, gmu $SRV_GMU) -> $D/server.log"
  fi
  local waited=0 limit=${SERVER_WAIT_S:-1200}
  until healthy; do
    alive "$D/server.pid" || { echo "server died; tail of log:" >&2; tail -20 "$D/server.log" >&2; exit 1; }
    (( waited >= limit )) && { echo "server not healthy after ${limit}s" >&2; exit 1; }
    sleep 5; waited=$((waited + 5))
  done
  echo "server healthy after ${waited}s"
}

start_worker() {
  if alive "$D/worker.pid"; then echo "worker pid $(cat "$D/worker.pid") already running"; return 0; fi
  rm -f "$D/brain.sock"
  open_log "$D/worker.log" worker
  (
    source "$ROOT/scripts/env.sh"
    export HOME=$W/home TMPDIR=$W/tmp/alice-harness/w1b PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
    mkdir -p "$TMPDIR"
    if [[ -n "$KEY_ENV" ]]; then
      [[ "$KEY_ENV" =~ ^[A-Z_][A-Z0-9_]*$ ]] || { echo "bad api_key_env" >&2; exit 1; }
      val="$(grep -E "^[[:space:]]*(export[[:space:]]+)?${KEY_ENV}=" "$W/.env" | tail -1 | sed -E 's/^[^=]*=//; s/^["'"'"']//; s/["'"'"']$//')"
      [[ -n "$val" ]] || { echo "$KEY_ENV not found in .env" >&2; exit 1; }
      export "$KEY_ENV=$val"; unset val
    fi
    args=(--socket "$D/brain.sock" --config "$CFG")
    [[ -n "${ASR_SOCKET:-}" ]] && args+=(--asr-socket "$ASR_SOCKET")
    exec setsid "$PY" -m alicization.brain.openai_worker "${args[@]}"
) >> "$D/worker.log" 2>&1 &
  echo $! > "$D/worker.pid"
  for _ in $(seq 1 120); do
    [[ -S "$D/brain.sock" ]] && { echo "worker pid $(cat "$D/worker.pid") listening on $D/brain.sock"; return 0; }
    alive "$D/worker.pid" || { echo "worker died:" >&2; tail -20 "$D/worker.log" >&2; exit 1; }
    sleep 0.5
  done
  echo "worker socket did not appear" >&2; exit 1
}

stop_pid() {   # $1 = pid file; kills the process group the script created with setsid
  local f=$1
  alive "$f" || { rm -f "$f"; return 0; }
  local pid; pid=$(cat "$f")
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$pid" 2>/dev/null && { kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; }
  echo "stopped pid $pid ($(basename "$f" .pid))"
  rm -f "$f"
}

case "$cmd" in
  start) start_server; start_worker ;;
  stop)
    stop_pid "$D/worker.pid"; rm -f "$D/brain.sock"
    [[ "${KEEP_SERVER:-0}" == "1" ]] || stop_pid "$D/server.pid" ;;
  status)
    for p in server worker; do
      if alive "$D/$p.pid"; then echo "$p: pid $(cat "$D/$p.pid") running"; else echo "$p: not running (managed)"; fi
    done
    [[ -n "$SRV_PORT" ]] && { healthy && echo "server :$SRV_PORT healthy" || echo "server :$SRV_PORT not answering"; }
    [[ -S "$D/brain.sock" ]] && echo "socket: $D/brain.sock" || echo "socket: none" ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
