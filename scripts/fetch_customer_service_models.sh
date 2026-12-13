#!/usr/bin/env bash
# Fetch and verify all public third-party models required by the ALICE Customer-Service Voice Agent
# (`customer-service` branch, tau2-bench voice-v1 reproduction).
#
# All downloaded models are public third-party artifacts pinned to verified revisions / SHA-256 checksums:
#   - fishaudio/s2-pro @ 1de9996b6be38b745688de084d87a5633f714e4e             (Fish Audio Research License — Non-Commercial)
#   - Qwen/Qwen3-ASR-1.7B @ 7278e1e70fe206f11671096ffdd38061171dd6e5          (Apache-2.0)
#   - Qwen/Qwen3.8-27B @ 37561816e66b5b9153b1b64c10968c18c1e6f4a0             (Apache-2.0)
#   - AustinXiao/voxturn @ fe3d4a319c4e74279544188bd0e8292325852dbc           (CC BY-NC 4.0 — Non-Commercial)
#   - Qwen/Qwen3-ASR-0.6B-hf @ 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c       (Apache-2.0, VoxTurn backbone)
#   - istupakov/silero-vad-onnx @ cc801f548a0f17257006cf52ee319725ad7d0512    (MIT)
#   - pipecat-ai/smart-turn-v3 @ f766f81d3cfdf7737ac64aad813d91bbfd56bf93     (BSD-2-Clause)
#   - FunAudioLLM/CosyVoice-300M campplus.onnx                                (Apache-2.0, SHA-256 verified)
#   - k2-fsa/sherpa-onnx streaming-zipformer-en-2023-06-26 FP32               (Apache-2.0, 4-file SHA-256 verified)
#
# Usage:
#   bash scripts/fetch_customer_service_models.sh [--models-dir ./models] [--skip-hf]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ALICE_MODELS_DIR:-$REPO_ROOT/models}"
SKIP_HF=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --skip-hf)    SKIP_HF=1; shift ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY="${PYTHON_BIN:-python3}"
mkdir -p "$MODELS_DIR/campplus" "$MODELS_DIR/sherpa-onnx"

# 1. CAM++ speaker encoder ONNX (Apache-2.0, verify SHA-256 on temp file BEFORE atomic install)
CAMPP_OUT="$MODELS_DIR/campplus/campplus_cn_common.onnx"
CAMPP_REV="24c40509c3c5ea6fe06b5f8790ff99e3714a6bee"
CAMPP_URL="https://huggingface.co/FunAudioLLM/CosyVoice-300M/resolve/${CAMPP_REV}/campplus.onnx"
CAMPP_SHA256="a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"

if [[ -f "$CAMPP_OUT" ]] && echo "${CAMPP_SHA256}  ${CAMPP_OUT}" | sha256sum -c - >/dev/null 2>&1; then
  echo "[1/3] CAM++ speaker encoder verified at $CAMPP_OUT"
else
  echo "[1/3] Downloading CAM++ speaker encoder -> $CAMPP_OUT"
  CAMPP_TMP="${CAMPP_OUT}.tmp.$$"
  trap 'rm -f "$CAMPP_TMP"' EXIT
  curl -fL --retry 3 "$CAMPP_URL" -o "$CAMPP_TMP"
  echo "${CAMPP_SHA256}  ${CAMPP_TMP}" | sha256sum -c -
  mv -f "$CAMPP_TMP" "$CAMPP_OUT"
  trap - EXIT
  echo "[1/3] CAM++ speaker encoder installed and SHA-256 verified"
fi

# 2. Sherpa-ONNX streaming Zipformer-EN (2023-06-26, 4 FP32 files SHA-256 verified BEFORE atomic install)
SHERPA_DIR="$MODELS_DIR/sherpa-onnx/sherpa-onnx-streaming-zipformer-en-2023-06-26"
SHERPA_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2"
declare -A SHERPA_SHA256=(
  ["encoder-epoch-99-avg-1-chunk-16-left-128.onnx"]="d1d74ba2fd9ce2186662cec93eab9f9c102d97a18e86dafdaf584776c961ab1d"
  ["decoder-epoch-99-avg-1-chunk-16-left-128.onnx"]="85914f840b71110487ece7a30ebd0bd4b8fb5c2623215bba3aa5ab4c138fc591"
  ["joiner-epoch-99-avg-1-chunk-16-left-128.onnx"]="5fe99bb91ea035ab82765f65955b6a9cd2f8b7ebd320761e432d16e432dcaad9"
  ["tokens.txt"]="49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb"
)

verify_sherpa_dir() {
  local dir="$1"
  local req
  for req in "${!SHERPA_SHA256[@]}"; do
    [[ -f "$dir/$req" ]] || return 1
    echo "${SHERPA_SHA256[$req]}  ${dir}/${req}" | sha256sum -c - >/dev/null 2>&1 || return 1
  done
  return 0
}

if verify_sherpa_dir "$SHERPA_DIR"; then
  echo "[2/3] Sherpa-ONNX Zipformer-EN FP32 SHA-256 verified at $SHERPA_DIR"
else
  echo "[2/3] Downloading Sherpa-ONNX Zipformer-EN -> $SHERPA_DIR"
  STAGE="$MODELS_DIR/sherpa-onnx/.stage-sherpa-en.$$"
  rm -rf "$STAGE" && mkdir -p "$STAGE"
  trap 'rm -rf "$STAGE"' EXIT
  ARCHIVE="$STAGE/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2"
  curl -fL --retry 3 "$SHERPA_URL" -o "$ARCHIVE"
  members=()
  for file in "${!SHERPA_SHA256[@]}"; do
    members+=("${SHERPA_DIR##*/}/$file")
  done
  tar -xjf "$ARCHIVE" -C "$STAGE" -- "${members[@]}"
  EXTRACTED="$STAGE/sherpa-onnx-streaming-zipformer-en-2023-06-26"
  if ! verify_sherpa_dir "$EXTRACTED"; then
    echo "ERROR: SHA-256 verification failed for extracted Sherpa-ONNX Zipformer-EN files" >&2
    exit 1
  fi
  rm -rf "$SHERPA_DIR"
  mv "$EXTRACTED" "$SHERPA_DIR"
  rm -rf "$STAGE"
  trap - EXIT
  echo "[2/3] Sherpa-ONNX Zipformer-EN FP32 installed and 4-file SHA-256 verified at $SHERPA_DIR"
fi

# 3. Hugging Face snapshots (public upstream models, pinned revisions)
if [[ "$SKIP_HF" -eq 0 ]]; then
  echo "[3/3] Prefetching pinned public Hugging Face models into HF cache..."
  "$PY" - <<'PY'
from huggingface_hub import snapshot_download

REPOS = [
    ("fishaudio/s2-pro", "1de9996b6be38b745688de084d87a5633f714e4e", ["*.json", "*.safetensors", "*.jinja", "codec.pth"]),
    ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5", None),
    ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", None),
    ("AustinXiao/voxturn", "fe3d4a319c4e74279544188bd0e8292325852dbc", None),
    ("Qwen/Qwen3-ASR-0.6B-hf", "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c", None),
    ("istupakov/silero-vad-onnx", "cc801f548a0f17257006cf52ee319725ad7d0512", ["silero_vad.onnx"]),
    ("pipecat-ai/smart-turn-v3", "f766f81d3cfdf7737ac64aad813d91bbfd56bf93", ["smart-turn-v3.2-gpu.onnx"]),
]
for repo_id, rev, patterns in REPOS:
    print(f"  -> {repo_id} (rev={rev[:8]})")
    path = snapshot_download(repo_id, revision=rev, allow_patterns=patterns)
    print(f"     ready: {path}")
PY
else
  echo "[3/3] Skipped Hugging Face prefetch (--skip-hf)"
fi

echo "All required customer-service models are ready."
