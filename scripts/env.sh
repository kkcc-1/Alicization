#!/bin/bash
# Source this before running Alicization commands to keep caches and temp files self-contained under $WORKSPACE.
_ENV_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORKSPACE="${WORKSPACE:-$_ENV_REPO_ROOT}"
export ALICIZATION_ROOT="$_ENV_REPO_ROOT"
export HOME_FOR_TOOLS="${HOME_FOR_TOOLS:-$WORKSPACE/home}"
export TMPDIR="${TMPDIR:-$WORKSPACE/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORKSPACE/cache}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$WORKSPACE/home/.config}"
export XDG_DATA_HOME="${XDG_DATA_HOME:-$WORKSPACE/home/.local/share}"
export HF_HOME="${HF_HOME:-$WORKSPACE/cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORKSPACE/cache/uv}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$WORKSPACE/cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORKSPACE/cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$WORKSPACE/cache/nv}"
export ORT_DISABLE_TELEMETRY=1
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$WORKSPACE/cache/ms-playwright}"

# Optional local overrides for Alice-TTS code and cached HF snapshots
export ALICE_TTS_CODE_DIR="${ALICE_TTS_CODE_DIR:-$_ENV_REPO_ROOT/src}"
export ALICE_TTS_REPO="${ALICE_TTS_REPO:-kkcc-x/Alice-Live:tts-ja}"
_alice_tts_snap=$(ls -d "$HF_HOME"/hub/models--kkcc-x--Alice-Live/snapshots/*/tts-ja 2>/dev/null | head -1) || _alice_tts_snap=
if [ -n "$_alice_tts_snap" ]; then
  export ALICE_TTS_MODEL_DIR="${ALICE_TTS_MODEL_DIR:-$_alice_tts_snap}"
fi
_smart_turn_onnx=$(ls "$HF_HOME"/hub/models--pipecat-ai--smart-turn-v3/snapshots/*/smart-turn-v3.2-cpu.onnx 2>/dev/null | head -1) || _smart_turn_onnx=
if [ -n "$_smart_turn_onnx" ]; then
  export SMART_TURN_ONNX="${SMART_TURN_ONNX:-$_smart_turn_onnx}"
fi
_silero_vad_onnx=$(ls "$HF_HOME"/hub/models--istupakov--silero-vad-onnx/snapshots/*/silero_vad.onnx 2>/dev/null | head -1) || _silero_vad_onnx=
if [ -n "$_silero_vad_onnx" ]; then
  export SILERO_VAD_ONNX="${SILERO_VAD_ONNX:-$_silero_vad_onnx}"
fi
unset _ENV_REPO_ROOT _alice_tts_snap _smart_turn_onnx _silero_vad_onnx
