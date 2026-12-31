# Server launch arguments used by the evaluation runs (as run). One file per server role.
# ${...} are placeholders for local checkpoint paths and ports; everything else is verbatim.
# Model placeholders: RT1_MODEL = Realtime1-Mini-Thinker (BF16), QWEN38_FP8_MODEL = Qwen3.8-27B-FP8,
# QWEN3_ASR_MODEL = Qwen3-ASR-1.7B, MING_MODEL = Ming-3.0-audio-tiny, S2PRO_MODEL = Fish Audio S2-Pro (base, no LoRA).
# Controller process env for every live run: ALICIZATION_ZERO_TRAIN=1 ALICIZATION_BENCH=1 DEPLOY_DEFAULT_BRAIN=<family default>.
# Smart Turn / Silero VAD are fetched from the Hugging Face cache (SMART_TURN_ONNX / SILERO_VAD_ONNX unset);
# file hashes are in ../MANIFEST.sha256.
