#!/usr/bin/env bash
# Fetch auxiliary models for Project Alicization (first-party style tagger + public third-party models).
#
# Subcommands (combine any, or omit / pass `all` to fetch style-tagger + campplus + sherpa-en):
#   style-tagger  kkcc-x/Alice-Live:style-tagger (first-party Apache-2.0 multilingual emotion & paralinguistic tagger)
#   campplus      FunAudioLLM/CosyVoice-300M campplus.onnx (Apache-2.0, SHA-256 verified before install)
#   sherpa-en     k2-fsa/sherpa-onnx streaming Zipformer-EN FP32 (Apache-2.0, 4-file verified)
#   voxturn       AustinXiao/voxturn (CC BY-NC 4.0) + Qwen/Qwen3-ASR-0.6B-hf pinned backbone
#   smart-turn    pipecat-ai/smart-turn-v3 ONNX (BSD-2-Clause)
#   all           style-tagger + campplus + sherpa-en + smart-turn
#
# Usage:
#   bash scripts/fetch_aux_models.sh [--models-dir ./models] [style-tagger|voxturn|campplus|sherpa-en|smart-turn|all ...]
#   bash scripts/fetch_aux_models.sh --dry-run style-tagger voxturn campplus
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ALICE_MODELS_DIR:-$REPO_ROOT/models}"
PY="${PYTHON_BIN:-python3}"
DRY_RUN=0
TARGETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    sed -n '2,14p' "$0"; exit 0 ;;
    style-tagger|--style-tagger) TARGETS+=(style-tagger); shift ;;
    campplus|--campplus)     TARGETS+=(campplus); shift ;;
    sherpa-en|--sherpa-en)   TARGETS+=(sherpa-en); shift ;;
    voxturn|--voxturn)       TARGETS+=(voxturn); shift ;;
    smart-turn|--smart-turn) TARGETS+=(smart-turn); shift ;;
    all|--all)               TARGETS+=(style-tagger campplus sherpa-en smart-turn); shift ;;
    *) echo "Unknown argument: $1 (expected: style-tagger, campplus, sherpa-en, voxturn, smart-turn, all, --models-dir, --dry-run)" >&2; exit 2 ;;
  esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=(style-tagger campplus sherpa-en)
fi

fetch_campplus() {
  local out="$MODELS_DIR/campplus/campplus_cn_common.onnx"
  local url="https://huggingface.co/FunAudioLLM/CosyVoice-300M/resolve/main/campplus.onnx"
  local sha="a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] campplus -> $out ($url, sha256=$sha)"
    return 0
  fi
  mkdir -p "$MODELS_DIR/campplus"
  if [[ -f "$out" ]] && echo "${sha}  ${out}" | sha256sum -c - >/dev/null 2>&1; then
    echo "[campplus] verified existing $out"
    return 0
  fi
  local tmp="${out}.tmp.$$" qtmp
  printf -v qtmp '%q' "$tmp"
  trap "rm -f $qtmp" EXIT
  echo "[campplus] Downloading -> $out"
  curl -fL --retry 3 "$url" -o "$tmp"
  echo "${sha}  ${tmp}" | sha256sum -c -
  mv -f "$tmp" "$out"
  trap - EXIT
  echo "[campplus] installed and verified at $out"
}

fetch_sherpa_en() {
  local dir="$MODELS_DIR/sherpa-onnx/sherpa-onnx-streaming-zipformer-en-2023-06-26"
  local url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2"
  local req_files=(
    encoder-epoch-99-avg-1-chunk-16-left-128.onnx
    decoder-epoch-99-avg-1-chunk-16-left-128.onnx
    joiner-epoch-99-avg-1-chunk-16-left-128.onnx
    tokens.txt
)
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] sherpa-en -> $dir ($url)"
    return 0
  fi
  mkdir -p "$MODELS_DIR/sherpa-onnx"
  local ok=1
  for req in "${req_files[@]}"; do
    [[ -s "$dir/$req" ]] || ok=0
  done
  if [[ "$ok" -eq 1 ]]; then
    echo "[sherpa-en] verified existing $dir"
    return 0
  fi
  local stage="$MODELS_DIR/sherpa-onnx/.stage-sherpa-en.$$" qstage
  local archive="$stage/archive.tar.bz2"
  rm -rf "$stage" && mkdir -p "$stage"
  printf -v qstage '%q' "$stage"
  trap "rm -rf $qstage" EXIT
  echo "[sherpa-en] Downloading -> $dir"
  curl -fL --retry 3 "$url" -o "$archive"
  tar -xjf "$archive" -C "$stage"
  local extracted="$stage/sherpa-onnx-streaming-zipformer-en-2023-06-26"
  for req in "${req_files[@]}"; do
    [[ -s "$extracted/$req" ]] || { echo "ERROR: Missing or empty $req in Sherpa archive" >&2; exit 1; }
  done
  rm -rf "$dir"
  mv "$extracted" "$dir"
  rm -rf "$stage"
  trap - EXIT
  echo "[sherpa-en] installed and 4-file verified at $dir"
}

fetch_voxturn() {
  local vox_repo="AustinXiao/voxturn"
  local vox_rev="fe3d4a319c4e74279544188bd0e8292325852dbc"
  local bb_repo="Qwen/Qwen3-ASR-0.6B-hf"
  local bb_rev="7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] voxturn -> $vox_repo@$vox_rev + $bb_repo@$bb_rev"
    return 0
  fi
  echo "[voxturn] Prefetching $vox_repo@$vox_rev (CC BY-NC 4.0) + $bb_repo@$bb_rev..."
  "$PY" - "$vox_repo" "$vox_rev" "$bb_repo" "$bb_rev" <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo, rev in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    p = snapshot_download(repo, revision=rev)
    print(f"  ready: {repo}@{rev[:8]} -> {p}")
PY
}

fetch_style_tagger() {
  local spec="${ALICE_STYLE_TAGGER_DIR:-kkcc-x/Alice-Live:style-tagger}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] style-tagger -> $spec (Apache-2.0, Hugging Face cache)"
    return 0
  fi
  if [[ -d "$spec" ]]; then
    echo "[style-tagger] verified existing local directory $spec"
    return 0
  fi
  echo "[style-tagger] Prefetching $spec (Apache-2.0)..."
  "$PY" - "$spec" <<'PY'
import sys
from huggingface_hub import snapshot_download
spec = sys.argv[1]
if ":" in spec:
    repo, sub = spec.split(":", 1)
    sub = sub.strip("/")
    p = snapshot_download(repo, allow_patterns=[f"{sub}/*", "config.json", "LICENSE*", "NOTICE"])
else:
    p = snapshot_download(spec, allow_patterns=["style-tagger/*", "*.json", "*.safetensors", "LICENSE*", "NOTICE"])
print(f"  ready: {spec} -> {p}")
PY
}

fetch_smart_turn() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] smart-turn -> pipecat-ai/smart-turn-v3 (smart-turn-v3.2-{cpu,gpu}.onnx)"
    return 0
  fi
  echo "[smart-turn] Prefetching pipecat-ai/smart-turn-v3..."
  "$PY" - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("pipecat-ai/smart-turn-v3", allow_patterns=["smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-gpu.onnx"])
print(f"  ready: pipecat-ai/smart-turn-v3 -> {p}")
PY
}

for tgt in "${TARGETS[@]}"; do
  case "$tgt" in
    style-tagger) fetch_style_tagger ;;
    campplus)     fetch_campplus ;;
    sherpa-en)    fetch_sherpa_en ;;
    voxturn)      fetch_voxturn ;;
    smart-turn)   fetch_smart_turn ;;
  esac
done
echo "Auxiliary model fetch complete."
