# shellcheck shell=bash
# Shared helpers for scripts/deploy_standalone.sh and scripts/deploy_rtx5090.sh. Sourced, never executed.
#
# The caller sets REPO, PY and LOGS before using the process helpers (and PIDS / DESK_DEPLOY before the
# running-config helpers), and defines usage() before calling parse_deploy_args. Everything here is side-effect
# free until a helper is called.

# ------------------------------------------------------------------ .env loader
# load_repo_dotenv: load $REPO/.env without overriding variables already exported in the caller's shell.
# Strips matching single/double quotes and unquoted trailing ` # ...` inline comments.
load_repo_dotenv() {
  local env_file="$REPO/.env"
  [ -f "$env_file" ] || return 0
  local line key val
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in
      ''|'#'*) continue ;;
    esac
    if [[ "$line" == *=* ]]; then
      key="${line%%=*}"
      val="${line#*=}"
      key="${key#"${key%%[![:space:]]*}"}"
      key="${key%"${key##*[![:space:]]}"}"
      if [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && [ -z "${!key+x}" ]; then
        val="${val#"${val%%[![:space:]]*}"}"
        case "$val" in
          \"*\") val="${val%\"}"; val="${val#\"}" ;;
          \'*\') val="${val%\'}"; val="${val#\'}" ;;
          *)     val="${val%%[[:space:]]#*}"; val="${val%"${val##*[![:space:]]}"}" ;;
        esac
        export "$key=$val"
      fi
    fi
  done < "$env_file"
}

# Keep custom deployments possible, but surface differences even when an agent
# bypasses deploy_preflight.py. Call only for print-config and start.
warn_companion_settings() {
  local profile="$1"
  if [ "$ASR_MODEL" != "Qwen/Qwen3-ASR-1.7B" ]; then
    echo "WARNING: Verify ASR_MODEL against Qwen/Qwen3-ASR-1.7B. A smaller ASR may mishear names, numbers and commands."
  fi
  if [ "$profile" = local ]; then
    case "$LOCAL_LLM_MODEL" in
      *4[Bb]*) echo "WARNING: Local 4B may struggle with reasoning and multi-step tool calls (default benchmark brain is Qwen3.8-27B)." ;;
    esac
  else
    if [ "${DEPLOY_DEFAULT_BRAIN:-flash}" != flash ]; then
      echo "WARNING: DEPLOY_DEFAULT_BRAIN differs from flash. Hybrid mode starts only brain-flash; use PROFILE=local for local Qwen3.8-27B."
    fi
  fi
}

# A running worker keeps its original arguments even if the caller changes
# .env. Compare the effective settings before spawn() can reuse such a worker.
# Store a digest only: paths or custom model IDs may be private.
check_worker_settings() {
  local profile="$1" previous flash_sha=""
  shift
  if [ "$profile" != local ] || [ "${START_FLASH:-0}" = "1" ]; then
    flash_sha="$(config_sha "$FLASH_CONFIG")"
  fi
  WORKER_SHA="$(printf '%s\0' "$profile" "$ASR_MODEL_ARG" "$ASR_QUANT" "$flash_sha" \
      "${DEPLOY_DEFAULT_BRAIN:-qwen38}" "${ALICE_TTS_REPO:-kkcc-x/Alice-Live:tts-ja}" \
      "${ALICE_TTS_MODEL_DIR:-${ALICIZATION_TTS_MODEL_DIR:-}}" "${FISH_S2PRO_DIR:-}" \
      "${ALICE_TTS_ZH_MODEL_DIR:-${ALICIZATION_TTS_ZH_MODEL_DIR:-}}" \
      "${ALICE_TTS_EN_MODEL_DIR:-${ALICIZATION_TTS_EN_MODEL_DIR:-}}" \
      "${ALICE_TTS_EXTRA_LORAS:-${ALICIZATION_TTS_EXTRA_LORAS:-}}" "$@" | sha256sum | cut -d' ' -f1)"
  any_alive "${SERVICES[@]}" || return 0
  previous="$(recorded_config workers)"
  if [ -z "$previous" ]; then
    echo "WARNING: No worker settings recorded for this stack. Check the running models before reuse."
  elif [ "$previous" != "$WORKER_SHA" ]; then
    echo "WARNING: Worker settings changed (GPU, ASR, brain, voice or turn model). Existing workers retain their original settings." >&2
    if [ "$cmd" = start ]; then
      echo "ERROR: Restore the recorded settings or stop this deployment before applying new settings." >&2
      exit 2
    fi
  fi
}

print_flash_config() {
  echo "brain_config=$FLASH_CONFIG"
  echo "brain_config_sha=$(config_sha "$FLASH_CONFIG")"
  # Never echo a custom URL, which could contain credentials.
  if grep -Eq '^  base_url: https://api[.]deepseek[.]com[[:space:]]*$' "$FLASH_CONFIG" &&
     grep -Eq '^  model: deepseek-flash[[:space:]]*$' "$FLASH_CONFIG"; then
    echo "brain_model=deepseek-flash brain_endpoint=https://api.deepseek.com"
  else
    echo "WARNING: Cannot confirm the default DeepSeek Flash endpoint and model. Inspect the brain YAML locally."
  fi
}

# ------------------------------------------------------------------ arguments and config resolution
# parse_deploy_args "$@": sets cmd, CLI_CONFIG and DRY_RUN. The first argument is the subcommand; the rest
# may be --config PATH, --config=PATH or --dry-run. Anything else prints usage to stderr and exits 2.
parse_deploy_args() {
  cmd="${1:-}"
  CLI_CONFIG=""
  DRY_RUN=0
  [ "$#" -gt 0 ] && shift
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --config)
        if [ "$#" -lt 2 ] || [ -z "$2" ]; then
          echo "ERROR: --config needs a path" >&2; usage >&2; exit 2
        fi
        CLI_CONFIG="$2"; shift 2 ;;
      --config=*)
        CLI_CONFIG="${1#--config=}"
        if [ -z "$CLI_CONFIG" ]; then
          echo "ERROR: --config needs a path" >&2; usage >&2; exit 2
        fi
        shift ;;
      --dry-run)
        DRY_RUN=1; shift ;;
      *)
        echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
  done
}

# pick_config DEFAULT: set DEPLOY_CONFIG (not yet resolved) and CONFIG_SOURCE (cli|env|default) from
# --config PATH > $DEPLOY_CONFIG > DEFAULT.
pick_config() {
  if [ -n "${CLI_CONFIG:-}" ]; then
    DEPLOY_CONFIG="$CLI_CONFIG"; CONFIG_SOURCE=cli
  elif [ -n "${DEPLOY_CONFIG:-}" ]; then
    CONFIG_SOURCE=env
  else
    DEPLOY_CONFIG="$1"; CONFIG_SOURCE=default
  fi
}

# resolve_config PATH SOURCE CALLER_PWD: print the absolute path of an existing config file, or exit 2.
# A relative --config (SOURCE=cli) is tried against the caller's working directory first, then the repo root,
# like any CLI path. A relative $DEPLOY_CONFIG (SOURCE=env) or default is always repo-relative, as before:
# the script runs from the repo root, and many checkouts of this repo share the same relative layout.
resolve_config() {
  local p="$1" source="$2" caller="$3" cand=""
  case "$p" in
    /*) cand="$p" ;;
    *)
      cand="$REPO/$p"
      if [ "$source" = cli ] && [ -f "$caller/$p" ]; then
        cand="$caller/$p"
        if [ -f "$REPO/$p" ] && ! [ "$caller/$p" -ef "$REPO/$p" ] && ! cmp -s -- "$caller/$p" "$REPO/$p"; then
          echo "WARNING: --config $p resolves to $caller/$p (the current directory), which differs from $REPO/$p" >&2
        fi
      fi ;;
  esac
  if [ ! -f "$cand" ]; then
    echo "ERROR: deploy config not found: $p" >&2
    exit 2
  fi
  printf '%s/%s\n' "$(cd "$(dirname -- "$cand")" && pwd)" "$(basename -- "$cand")"
}

# config_name FILE: the file's own top-level `name:` (not the resolved extends chain).
config_name() {
  local n
  n="$(sed -n 's/^name:[[:space:]]*//p' "$1" | head -n 1)"
  n="${n%%[[:space:]]#*}"; n="${n%"${n##*[![:space:]]}"}"
  n="${n%\"}"; n="${n#\"}"; n="${n%\'}"; n="${n#\'}"
  printf '%s\n' "${n:-<none>}"
}

# config_sha FILE: git blob sha of the file (same id `git hash-object` / `git ls-tree` show).
config_sha() {
  git hash-object -- "$1" 2>/dev/null || echo "n/a"
}

# ------------------------------------------------------------------ running-config record
# start records the config the stack runs with in $DESK_DEPLOY/deploy.config (path, blob sha, name). Re-running
# `start` to respawn one crashed service must not silently switch the stack (or a respawned serve) to another
# config, e.g. back to the V26 default because --config was left off.

config_record() { printf '%s/deploy.config\n' "$DESK_DEPLOY"; }

# recorded_config FIELD: path | sha | name from the record, or empty.
recorded_config() {
  local rec; rec="$(config_record)"
  [ -f "$rec" ] || return 0
  sed -n "s/^$1=//p" "$rec" | head -n 1
}

write_config_record() {
  local rec; rec="$(config_record)"
  printf 'path=%s\nsha=%s\nname=%s\nrecorded=%s\n' "$DEPLOY_CONFIG" "$(config_sha "$DEPLOY_CONFIG")" \
    "$(config_name "$DEPLOY_CONFIG")" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$rec.tmp"
  printf 'workers=%s\n' "$WORKER_SHA" >> "$rec.tmp"
  mv -f "$rec.tmp" "$rec"
}

# any_alive NAME...: true if $PIDS/NAME.pid is a live process for any NAME.
any_alive() {
  local n
  for n in "$@"; do
    alive "$PIDS/$n.pid" && return 0
  done
  return 1
}

# running_config_desc: "PATH (name: NAME)" from the record, for the ready and status lines.
running_config_desc() {
  local p; p="$(recorded_config path)"
  if [ -n "$p" ]; then
    echo "$p (name: $(recorded_config name))"
  else
    echo "unknown (no $(config_record))"
  fi
}

# reconcile_running_config MODE SERVICE...: MODE is start or print-config; call after resolve_config. Nothing
# happens unless one of the listed services is already running and a record exists. Then:
#   - no --config and no $DEPLOY_CONFIG: use the recorded config instead of the default;
#   - an explicit config that differs from the record: start exits 2 (FORCE=1 proceeds with a warning; services
#     that are already up keep the recorded config); print-config only warns;
#   - same file but its content changed since: warn (services that are already up keep the old content).
reconcile_running_config() {
  local mode="$1"; shift
  any_alive "$@" || return 0
  local rec rpath rsha
  rec="$(config_record)"
  rpath="$(recorded_config path)"
  if [ -z "$rpath" ]; then
    echo "WARNING: services of this deployment are already running, but $rec does not record their config;" \
      "they keep whatever config they were started with" >&2
    return 0
  fi
  rsha="$(recorded_config sha)"
  if [ "$rpath" != "$DEPLOY_CONFIG" ] && ! [ "$rpath" -ef "$DEPLOY_CONFIG" ]; then
    if [ "$CONFIG_SOURCE" = default ]; then
      if [ ! -f "$rpath" ]; then
        echo "ERROR: the running services were started with $rpath, which no longer exists; pass --config" >&2
        exit 2
      fi
      echo "NOTE: services are already running with $rpath (recorded in $rec); using it, not the default" >&2
      DEPLOY_CONFIG="$rpath"
    elif [ "${FORCE:-0}" = "1" ]; then
      echo "WARNING: FORCE=1: the running services use $rpath; only services started now get $DEPLOY_CONFIG" >&2
      return 0
    elif [ "$mode" = start ]; then
      {
        echo "ERROR: the running services of this deployment were started with $rpath,"
        echo "  but this start resolves to $DEPLOY_CONFIG (from $CONFIG_SOURCE)."
        echo "  Pass --config $rpath to respawn only what is down, run stop first to switch configs,"
        echo "  or set FORCE=1 to mix them anyway."
      } >&2
      exit 2
    else
      echo "WARNING: the running services were started with $rpath; start with $DEPLOY_CONFIG would exit 2" \
        "unless FORCE=1" >&2
      return 0
    fi
  fi
  if [ -n "$rsha" ] && [ "$(config_sha "$DEPLOY_CONFIG")" != "$rsha" ]; then
    echo "WARNING: $DEPLOY_CONFIG changed since it was recorded (sha $rsha); services that are already up keep" \
      "the old content" >&2
  fi
}

# ------------------------------------------------------------------ caches and GPU numbering
# Pin compile / JIT caches next to the deployment so a container reset or a fresh HOME does not force a cold
# vLLM torch.compile, and nothing is written outside DESK_DEPLOY. Every variable is set only when unset.
# HF_HOME is computed FIRST from the current XDG_CACHE_HOME / HOME so the model cache never moves.
export_deploy_caches() {
  if [ -z "${HF_HOME:-}" ]; then
    if [ -n "${XDG_CACHE_HOME:-}" ]; then
      export HF_HOME="$XDG_CACHE_HOME/huggingface"
    elif [ -n "${HOME:-}" ]; then
      export HF_HOME="$HOME/.cache/huggingface"
    fi
  fi
  DEPLOY_CACHE="${DEPLOY_CACHE:-$DESK_DEPLOY/cache}"
  export DEPLOY_CACHE
  export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$DEPLOY_CACHE/vllm}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$DEPLOY_CACHE/triton}"
  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$DEPLOY_CACHE/torchinductor}"
  export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$DEPLOY_CACHE/nv}"
  export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$DEPLOY_CACHE/flashinfer}"
}

# GPU indices given to the scripts (GPU, GPU_ASR, GPU_TTS) are nvidia-smi indices, which follow PCI bus order.
# CUDA's default order is FASTEST_FIRST, which differs on hosts with mixed GPU models; pin PCI_BUS_ID (only if
# unset) so CUDA_VISIBLE_DEVICES=N and `nvidia-smi -i N` name the same card. No change on uniform hosts.
export_gpu_order() {
  export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
}

# ------------------------------------------------------------------ offline Hugging Face repo ids
# vLLM and transformers resolve a repo id such as Qwen/Qwen3-ASR-1.7B through <hub>/models--ORG--NAME/refs/main.
# When HF_HUB_OFFLINE=1 is set, a copied/restored cache snapshot lacking refs/main makes vLLM fail with
# LocalEntryNotFoundError. resolve_hf_model passes the snapshot dir itself instead. Pure bash on purpose: no
# huggingface_hub import (and no interpreter start) just to look up a directory.

# hf_offline: true when huggingface_hub runs offline. It reads HF_HUB_OFFLINE, or TRANSFORMERS_OFFLINE when
# HF_HUB_OFFLINE is unset or empty, and treats 1 / ON / YES / TRUE (any case) as true (huggingface_hub.constants).
hf_offline() {
  case "${HF_HUB_OFFLINE:-${TRANSFORMERS_OFFLINE:-}}" in
    1|[Oo][Nn]|[Yy][Ee][Ss]|[Tt][Rr][Uu][Ee]) return 0 ;;
  esac
  return 1
}

# hf_hub_cache: the hub cache huggingface_hub reads: $HF_HUB_CACHE > $HUGGINGFACE_HUB_CACHE > $HF_HOME/hub, with
# HF_HOME defaulting to $XDG_CACHE_HOME/huggingface, else $HOME/.cache/huggingface (export_deploy_caches sets
# HF_HOME the same way; scripts/env.sh sets HF_HOME=$WORKSPACE/cache/huggingface).
hf_hub_cache() {
  local home="${HF_HOME:-${XDG_CACHE_HOME:-${HOME:-}/.cache}/huggingface}"
  printf '%s\n' "${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$home/hub}}"
}

# is_hf_repo_id VALUE: an "org/name" Hub repo id (one slash, Hub-legal characters, no leading "." or "-").
is_hf_repo_id() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
}

# resolve_hf_model VALUE: print the model argument to hand to vLLM / transformers (status 0), or print nothing and
# return 1 when it cannot be loaded offline (the caller reports it). VALUE passes through unchanged unless
# Hugging Face is offline (hf_offline) and VALUE is an "org/name" repo id that is not an existing path (an explicit
# local path, absolute or relative to the repo root the scripts run from, is never touched). Then it becomes a local
# snapshot dir of <hub>/models--ORG--NAME:
#   1. the one refs/main names, when that snapshot dir exists (what huggingface_hub itself would load);
#   2. else the only snapshot dir;
#   3. else, among several: the newest (mtime) of those with a config.json (of all of them when none has one),
#      with a WARNING naming the choice.
resolve_hf_model() {
  local val="$1"
  if ! hf_offline || [ -e "$val" ] || ! is_hf_repo_id "$val"; then
    printf '%s\n' "$val"
    return 0
  fi
  local repo snaps sha d best which
  repo="$(hf_hub_cache)/models--${val//\//--}"
  snaps="$repo/snapshots"
  if [ -f "$repo/refs/main" ]; then
    sha="$(< "$repo/refs/main")"
    sha="${sha//[[:space:]]/}"
    case "$sha" in
      ''|.|..|*/*) ;;
      *) if [ -d "$snaps/$sha" ]; then printf '%s\n' "$snaps/$sha"; return 0; fi ;;
    esac
    echo "WARNING: $val: $repo/refs/main names snapshot '$sha', which is not in $snaps; looking for another one" >&2
  fi
  local all=() withcfg=()
  for d in "$snaps"/*/; do
    [ -d "$d" ] || continue
    d="${d%/}"
    all+=("$d")
    if [ -f "$d/config.json" ]; then withcfg+=("$d"); fi
  done
  if [ "${#all[@]}" -eq 0 ]; then
    return 1
  fi
  if [ "${#all[@]}" -eq 1 ]; then
    printf '%s\n' "${all[0]}"
    return 0
  fi
  local pool=("${all[@]}")
  which="newest"
  if [ "${#withcfg[@]}" -gt 0 ]; then pool=("${withcfg[@]}"); which="newest with config.json"; fi
  best="${pool[0]}"
  for d in "${pool[@]}"; do
    if [ "$d" -nt "$best" ]; then best="$d"; fi
  done
  echo "WARNING: $val: no usable refs/main in $repo and ${#all[@]} snapshot dirs (${#withcfg[@]} with config.json);" \
    "using the $which: $best" >&2
  printf '%s\n' "$best"
}

# resolve_hf_model_var VAR: set ${VAR}_ARG to resolve_hf_model "$VAR" (start / print-config call this before the
# command lines are built). Without a local snapshot ${VAR}_ARG becomes the marker UNRESOLVED(<value>), which
# print-config shows, and the reason is queued in HF_UNRESOLVED for require_hf_models.
HF_UNRESOLVED=()
resolve_hf_model_var() {
  local var="$1" val res hub
  val="${!var}"
  if res="$(resolve_hf_model "$val")"; then
    printf -v "${var}_ARG" '%s' "$res"
  else
    printf -v "${var}_ARG" 'UNRESOLVED(%s)' "$val"
    hub="$(hf_hub_cache)"
    HF_UNRESOLVED+=("$var=$val: Hugging Face is offline (HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE) and $val has no local
  snapshot under $hub (no snapshot dir in $hub/models--${val//\//--}/snapshots)")
  fi
}

# require_hf_models MODE: with a model left unresolved by resolve_hf_model_var, MODE=start prints the reason and
# exits 2 (before anything is launched); any other MODE (print-config) prints it as a WARNING and returns.
require_hf_models() {
  [ "${#HF_UNRESOLVED[@]}" -gt 0 ] || return 0
  local m level=WARNING
  if [ "$1" = start ]; then level=ERROR; fi
  for m in "${HF_UNRESOLVED[@]}"; do echo "$level: $m" >&2; done
  if [ "$1" = start ]; then
    echo "  Nothing was started. Download it with network access (HF_HUB_OFFLINE=0 hf download <repo id>) or set" \
      "the variable to a local model directory." >&2
    exit 2
  fi
  echo "  start would exit 2 here, before launching anything." >&2
}

print_cache_env() {
  echo "HF_HOME=${HF_HOME:-<unset>}"
  echo "DEPLOY_CACHE=$DEPLOY_CACHE"
  echo "VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"
  echo "TRITON_CACHE_DIR=$TRITON_CACHE_DIR"
  echo "TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"
  echo "CUDA_CACHE_PATH=$CUDA_CACHE_PATH"
  echo "FLASHINFER_WORKSPACE_BASE=$FLASHINFER_WORKSPACE_BASE"
  echo "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-<unset; serve applies its own default>}"
}

# ------------------------------------------------------------------ processes
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

stop_pidfile() {
  local name="$1" pf="$2"
  [ -f "$pf" ] || return 0
  local pid; pid="$(cat "$pf")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "stopping $name (pid $pid)..."
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$pf"
}

spawn() {
  local name="$1" log="$2" pf="$3"; shift 3
  mkdir -p "$(dirname "$log")" "$(dirname "$pf")"
  if alive "$pf"; then
    echo "$name already running (pid $(cat "$pf"))"
    return 0
  fi
  # A pidfile left by a crashed run holds a dead pid; drop it so the wait below waits for the new child's pid
  # and wait_http / wait_sock never judge the new child by the old one.
  rm -f "$pf"
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start $name ====" >> "$log"
  setsid bash -c 'echo $$ > "$0"; exec "$@"' "$pf" "$@" >> "$log" 2>&1 < /dev/null &
  for _ in $(seq 1 100); do [ -s "$pf" ] && break; sleep 0.1; done
  if [ ! -s "$pf" ]; then
    echo "ERROR: $name did not record its pid in $pf; check $log"
    return 1
  fi
  echo "started $name (pid $(cat "$pf"), log $log)"
}

# port_listening PORT: true if any local TCP socket listens on PORT (any address, IPv4 or IPv6).
PROC_NET_TCP_FILES=(/proc/net/tcp /proc/net/tcp6)
port_listening() {
  local port="$1"
  if command -v ss > /dev/null 2>&1; then
    [ -n "$(ss -ltnH "sport = :$port" 2>/dev/null)" ]
    return
  fi
  local f files=()
  for f in "${PROC_NET_TCP_FILES[@]}"; do
    # /proc/net/tcp6 is absent when IPv6 is disabled at boot; awk would abort on a missing file before END
    if [ -r "$f" ]; then files+=("$f"); fi
  done
  if [ "${#files[@]}" -gt 0 ]; then
    local hex; hex="$(printf ':%04X' "$port")"
    awk -v h="$hex" '$4 == "0A" && substr($2, length($2) - 4) == h { f = 1 } END { exit !f }' "${files[@]}"
    return
  fi
  (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null
}

# preflight_port NAME PORT PIDFILE: before spawning an HTTP service, refuse (exit 3) to start when PORT already
# has a listener that is not this service's own live process. Otherwise wait_http would accept whatever
# answers there (for example the live stack on the default ports) as our freshly started service.
preflight_port() {
  local name="$1" port="$2" pf="$3"
  alive "$pf" && return 0
  if port_listening "$port"; then
    echo "ERROR: port $port in use by a foreign process (needed by $name; $pf is not a live process of this deployment)" >&2
    exit 3
  fi
}

# sock_live SOCKET: true if a process accepts (or has queued) connections on the Unix socket. This is the same
# probe UdsServer.start uses to refuse a live path, so it predicts whether a new worker could bind there.
sock_live() {
  [ -S "$1" ] || return 1
  "$PY" -c '
import os, socket, sys
p = sys.argv[1]
if len(p.encode("utf-8")) >= 104:
    try:
        rel = os.path.relpath(p)
        if len(rel.encode("utf-8")) < len(p.encode("utf-8")):
            p = rel
    except ValueError:
        pass
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(0.5)
try:
    s.connect(p)
except (TimeoutError, BlockingIOError):
    sys.exit(0)  # bound but its accept queue is full: still live
except OSError:
    sys.exit(1)
sys.exit(0)' "$1" > /dev/null 2>&1
}

# preflight_sock NAME SOCKET PIDFILE: before spawning a worker, refuse (exit 3) when SOCKET is served by a
# process that is not this worker's own live process (a lost pidfile, or another stack on the same path).
# Otherwise wait_sock would accept that process's ping as our worker being ready, while our child later dies
# on "live server already bound" after loading its model onto the GPU.
preflight_sock() {
  local name="$1" sock="$2" pf="$3"
  alive "$pf" && return 0
  if sock_live "$sock"; then
    echo "ERROR: socket $sock is served by a foreign process (needed by $name; $pf is not a live process of this deployment). Stop that process first." >&2
    exit 3
  fi
}

# wait_http NAME URL PIDFILE [SECS]: the child must be alive before any HTTP answer counts as ours.
wait_http() {
  local name="$1" url="$2" pf="$3" secs="${4:-300}"
  for _ in $(seq 1 "$secs"); do
    alive "$pf" || { echo "ERROR: $name exited early; check logs under $LOGS"; return 1; }
    curl -fsS --max-time 5 "$url" > /dev/null 2>&1 && return 0
    sleep 1
  done
  echo "ERROR: timed out waiting for $name at $url"
  return 1
}

# wait_sock NAME SOCKET PIDFILE [SECS]: same rule for worker sockets (a ping answered by another process on
# the same path must not count as our worker being ready).
wait_sock() {
  local name="$1" sock="$2" pf="$3" secs="${4:-600}"
  for _ in $(seq 1 "$secs"); do
    alive "$pf" || { echo "ERROR: $name exited early; check logs under $LOGS"; return 1; }
    if [ -S "$sock" ]; then
      PYTHONPATH="$REPO/src" "$PY" -c '
import asyncio, sys
from alicization.ipc.uds import WorkerClient
async def main():
    c = WorkerClient(sys.argv[1]); await c.connect(retries=1); await c.call("ping"); c.close()
asyncio.run(asyncio.wait_for(main(), 30))' "$sock" > /dev/null 2>&1 && return 0
    fi
    sleep 1
  done
  echo "ERROR: timed out waiting for $name socket $sock"
  return 1
}

# wait_voxturn_sock NAME SOCKET PIDFILE [SECS]: VoxTurn uses its own sync binary framing (`VoxTurnClient`).
wait_voxturn_sock() {
  local name="$1" sock="$2" pf="$3" secs="${4:-300}"
  for _ in $(seq 1 "$secs"); do
    alive "$pf" || { echo "ERROR: $name exited early; check logs under $LOGS"; return 1; }
    if [ -S "$sock" ]; then
      PYTHONPATH="$REPO/src" "$PY" -c '
import sys
from alicization.turn.voxturn import VoxTurnClient
c = VoxTurnClient(sys.argv[1])
ok = c.ping(timeout_ms=3000)
c.close()
sys.exit(0 if ok else 1)' "$sock" > /dev/null 2>&1 && return 0
    fi
    sleep 1
  done
  echo "ERROR: timed out waiting for $name socket $sock"
  return 1
}
