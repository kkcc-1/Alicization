# Alicization deployment and usage guide

[中文部署指南](DEPLOY_ZH.md) · [Deployment with a coding agent](../AGENT_GUIDE.md#deploy-from-a-repository-url) · [Using the web app](#using-the-web-app)

Choose **V28 Proactive Companion** for everyday conversation. If you already have a checkout, start in its root directory. Otherwise, clone the repository first.

```bash
git clone https://github.com/kkcc-1/Alicization.git
cd Alicization
```

## 0. Check the host before installation

Preflight runs with the system Python and allocates no GPU memory.

```bash
python3 scripts/deploy_preflight.py --lang en  # human-readable report
python3 scripts/deploy_preflight.py --json # structured JSON for AI Agents
```

Read `hardware_plan.recommended`, `missing_requirements` and `warnings`. Record the agreed physical `GPU` in `.env`. Hardware selection uses **free** VRAM on a single card. Confirm the card is available to you.

- Keep **Qwen3-ASR-1.7B**. A smaller speech recognizer can mishear names, numbers and tool arguments.
- **Default brain is local Qwen3.8-27B** (`PROFILE=local`, `DEPLOY_DEFAULT_BRAIN=qwen38`, requires ≥ 48 GB VRAM on one card or 2× 32 GB split), matching the benchmarked voice stack. On a single 24–32 GB GPU, use optional `PROFILE=hybrid` (DeepSeek Flash API) or local Qwen3-4B-FP8.
- For expressive Chinese or English, confirm access to the relevant adapters and set `ALICE_TTS_ZH_MODEL_DIR` or `ALICE_TTS_EN_MODEL_DIR`. Verify loaded modes after startup.

---

## 1. Platform and hardware requirements

Use a Linux server with Python 3.12 and NVIDIA drivers compatible with your PyTorch and vLLM wheels. Allow 45–60 GiB of disk space for caches.

| GPU | Configuration | Estimated peak VRAM |
| --- | --- | ---: |
| 100 GB+ (e.g., B300 / H200) | **Default:** Local Qwen3.8-27B (BF16) + V28 companion + VoxTurn | ~85 GiB |
| 80 GB | **Default:** Local Qwen3.8-27B (FP8 or NVFP4) + V28 companion | ~60.4 GiB |
| 48 GB (at least 48,000 MiB) | **Default:** Local Qwen3.8-27B (AWQ-INT4) + V28 companion | ~46.1 GiB |
| Two RTX 5090s (2× 32 GB) | Split local Qwen3.8-27B NVFP4 + speech workers | Allow headroom above 26.8 and 23.6 GiB per card |
| 32 GB (single card fallback) | Hybrid with DeepSeek Flash API (optional VoxTurn) or Local Qwen3-4B FP8 | ~25.5 GiB (hybrid) / 30.7 GiB (4B) |
| 24 GB (single card fallback) | Hybrid with DeepSeek Flash API + Smart Turn | ~23 GiB |

Follow [the default Qwen3.8-27B setup](#default-v28-companion-local-qwen38-27b) below, or see [model selection by GPU tier](#launch-commands-by-gpu-tier).

## 2. Required Keys & Model Access

| Environment Variable | Required | Purpose |
| --- | :---: | --- |
| `HF_TOKEN` *(or `hf auth login`)* | **Required** | Pulls first-party [`kkcc-x/Alice-TTS`](https://huggingface.co/kkcc-x/Alice-TTS) (`-ZH` / `-EN`) and [`kkcc-x/Alice-Style-Tagger`](https://huggingface.co/kkcc-x/Alice-Style-Tagger), plus upstream weights (`Qwen/Qwen3.8-27B*`, `fishaudio/s2-pro`, `Qwen/Qwen3-ASR-1.7B`, `pipecat-ai/smart-turn-v3`, `istupakov/silero-vad-onnx`, `intfloat/multilingual-e5-small`). Note: ensure you have accepted any gated terms on `fishaudio/s2-pro` and requested access to `kkcc-x/Alice-TTS*`. |
| `DEEPSEEK_API_KEY` | Optional *(required for `PROFILE=hybrid`)* | Optional `flash` API brain (for 24–32 GB GPUs) and optional cloud web-search extraction |
| `ALICIZATION_ACCESS_PASSWORD` | Required for remote access or background agents | Shared password gate for web UI & WebSocket (`/login`). Keep the service bound to `127.0.0.1`. |

---

## 3. Installation

`constraints-v28.txt` pins the verified CUDA 13.0 runtime (`torch==2.13.0+cu130`, `vllm==0.32.0`). Include the PyTorch CUDA wheel index when installing with constraints, or install without `-c constraints-v28.txt` to match your system's CUDA 12.x PyTorch wheel:

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# Option A: Reproducible CUDA 13.0 install (full-blood stack including EarFix NLP deps)
pip install -e ".[tts,serve,gpu,earfix]" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -c constraints-v28.txt

# Option B: Standard CUDA 12.x environment (install matching torch/vllm for your CUDA version first)
# pip install -e ".[tts,serve,gpu,earfix]"

# Required for Fish S2-Pro DAC codec (installed with --no-deps because descript-audiotools==0.7.2
# pins legacy protobuf<3.20, whereas vLLM requires protobuf>=5.29.6; its runtime deps are already installed above):
pip install --no-deps descript-audio-codec==1.0.0 descript-audiotools==0.7.2

# Optional (recommended on first install to speed up vLLM cold start):
# vllm download-kernels

# Optional extras:
#   pip install -e ".[memory-rerank]"   # FP32 Cross-Encoder for ALICE Memory Deep
#   pip install -e ".[earfix]"          # Japanese/Chinese NLP libs (separate env recommended)
```

---

## 4. Configure `.env` and Launch

```bash
(umask 077 && cp -n .env.example .env)
# Edit .env: set HF_TOKEN (and optional ALICIZATION_ACCESS_PASSWORD; DEEPSEEK_API_KEY only if using hybrid/web search)
```

Set `GPU` to the selected physical device and keep `HOST=127.0.0.1`. Exported variables take precedence over `.env`. Leave `ALICIZATION_BENCH` unset in both the shell and `.env`.

### Default V28 companion (full-blood experience-first · local Qwen3.8-27B)

The default launch is the **Full-Blood V28 Companion** (`PROFILE=local`, `configs/pipeline/deploy_v28_proactive_companion.yaml`), running local **Qwen3.8-27B** (`qwen38`), **Qwen3-ASR-1.7B**, **unified trilingual Alice-TTS** (`ja`/`zh`/`en`), **Alice-Style-Tagger** ([`kkcc-x/Alice-Style-Tagger`](https://huggingface.co/kkcc-x/Alice-Style-Tagger), CPU ~29 ms), **VoxTurn** (auto-enabled on ≥ 75 GB GPUs), **EarFix** entity repair, **CAM++** voice-print addressee filtering, **Overlap2**, **Repair**, **Memory v4.1** (4-thread E5), and **Proactive Companion**. On ≥ 96 GB GPUs, `scripts/deploy_rtx5090.sh` runs unquantized BF16 LLM, BF16 ASR, and full-precision trilingual TTS automatically; on 80 GB it picks FP8 27B, and on 48 GB AWQ-INT4 27B. If `DEEPSEEK_API_KEY` is also set in `.env`, web search and the optional `DeepSeek Flash` brain are enabled alongside local Qwen3.8-27B.

```dotenv
# Example .env for full-blood default (>= 48 GB GPU)
GPU=0
HOST=127.0.0.1
PROFILE=local
DEPLOY_DEFAULT_BRAIN=qwen38
```

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
cfg=configs/pipeline/deploy_v28_proactive_companion.yaml
python3 scripts/deploy_preflight.py --lang en --strict &&
  bash scripts/deploy_rtx5090.sh print-config --config "$cfg" &&
  bash scripts/deploy_rtx5090.sh start --dry-run --config "$cfg"
```

Strict mode exits 2 for blockers or deviations. Resolve them before starting:

```bash
bash scripts/deploy_rtx5090.sh start --config "$cfg"
bash scripts/deploy_rtx5090.sh status
```

> **Full-Blood Policy & Post-Deployment Configuration Report:** Unless the user explicitly consents to a downgrade, always deploy the **Full-Blood Edition** above (`deploy_v28_proactive_companion.yaml`, unquantized BF16 `Qwen/Qwen3.8-27B` + BF16 `Qwen/Qwen3-ASR-1.7B` + full-precision trilingual Alice-TTS + `Alice-Style-Tagger` + VoxTurn + EarFix + CAM++ + Overlap2 + Repair). If hardware or environment constraints require any downgrade (quantized 27B, FP8 ASR, VRAM-capped TTS, rule-based style director fallback, Smart Turn fallback, `PROFILE=hybrid`, 4B, or disabling any full-blood module), **explicitly notify the user that the setup is not Full-Blood and ask for approval before deploying**. Once deployed, always provide a **Configuration Report** (see [Post-Deployment Configuration Report](../AGENT_GUIDE.md#post-deployment-configuration-report)) confirming Full-Blood vs. Non-Full-Blood status and listing every actually running model and module.
>
> **Optional cloud utilities alongside Qwen3.8-27B:** If you also set `DEEPSEEK_API_KEY` in `.env` (with `START_FLASH=1`, enabled by default), local **Qwen3.8-27B** stays the default dialogue brain while adding cloud web search and an optional DeepSeek Flash switch in the UI.
>
> **24–32 GB single-GPU fallback (`PROFILE=hybrid`, Non-Full-Blood — requires user consent):** If your card has < 48 GB VRAM and cannot fit 27B, inform the user it is not Full-Blood; after approval, set `PROFILE=hybrid`, `DEPLOY_DEFAULT_BRAIN=flash`, and `DEEPSEEK_API_KEY` in `.env`, then run the same commands with `cfg=configs/pipeline/deploy_rtx5090_hybrid.yaml` (use `START_VOXTURN=0` on 24 GB, or `1` on 32 GB with ≥ 25.5 GiB free). Or use local 4B on 32 GB (see [below](#launch-commands-by-gpu-tier)).

[Verify the active models and a spoken turn](../AGENT_GUIDE.md#verify-the-running-stack). Use `bash scripts/deploy_rtx5090.sh stop` with the same profile and deployment directory to shut down.

### Using the web app

1. Open `http://127.0.0.1:18880` in Chrome or Edge. Choose the input and reply languages under **Settings → Conversation**. Click **Start Conversation** and allow microphone access. Say a name and a number, check the transcript and spoken reply, then try interrupting.
2. In **Settings → Proactive Companion**, select voice, banner only or off. Gentle, Balanced (default) and Active wait at least 5 minutes, 2 minutes and 45 seconds respectively, with daily limits of 1, 3 and 6 check-ins. Customize the frequency, set quiet hours or turn on Do Not Disturb.
3. Click **Memory** to review, edit or switch libraries. Deleting a fact removes it from active memory. Original transcripts remain archived.
4. Use **Live Room** for viewer messages and subtitles. For a transparent OBS browser source, open `http://127.0.0.1:18880/?mode=live&bg=transparent&hud=clean&sub=1`. Press `H` to toggle the controls. Check the [avatar and voice licenses](../THIRD_PARTY_NOTICES.md) before commercial use.

### A. Standalone launcher

Use `GPU_ASR` and `GPU_TTS` to place speech workers on separate cards. The default BF16 ASR and dual TTS processes suit larger GPUs (48 GB or more). For 24–32 GB, use the sequential launcher above. Stop any existing stack before switching launchers.

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
cfg=configs/pipeline/deploy_v28_proactive_companion.yaml
bash scripts/deploy_standalone.sh print-config --config "$cfg"
bash scripts/deploy_standalone.sh start --config "$cfg"
bash scripts/deploy_standalone.sh status
# bash scripts/deploy_standalone.sh stop
```

### Local and remote access

The default address is `127.0.0.1:18880`. To use the same address on a laptop, forward it with `ssh -L 127.0.0.1:18880:127.0.0.1:18880 <user>@<host>`.

For remote HTTPS, use a Cloudflare Named Tunnel. Review [deployment security](../SECURITY.md), keep `HOST=127.0.0.1`, generate a unique `ALICIZATION_ACCESS_PASSWORD` with `openssl rand -base64 24` and set `ALICIZATION_ALLOWED_HOSTS` to your hostname in `.env`. Set `ALICIZATION_DISABLE_VOICE_UPLOAD=1` for shared demos.

Keep the tunnel configuration and credentials outside the repository. This example excludes voice uploads and the debug page.

```yaml
tunnel: <YOUR_TUNNEL_UUID>
credentials-file: /path/to/<YOUR_TUNNEL_UUID>.json
protocol: http2
ingress:
  - hostname: alice.example.com
    path: ^(/|/index\.html|/login|/health|/info|/ws|/api/(brains|info|personas(/.*)?|memory(/.*)?)|/(js|css|worklets|assets|vendor|v|characters)/.*)$
    service: http://127.0.0.1:18880
  - service: http_status:404
```

Configure Cloudflare Access and edge rate limits first. The built-in `/ws` handler checks the login cookie and origin. Add independent server-side Bearer authentication for the WebSocket handshake before enabling external access. Once these checks are in place, start the named tunnel with `cloudflared --config /path/to/cloudflared-alice.yml tunnel run <tunnel-name>`.

### B. Local Qwen model tiers and dual-GPU deployment

`deploy_rtx5090.sh` loads workers sequentially with FP8 ASR, unified BF16 TTS and local Qwen3.8-27B (default `PROFILE=local`). ASR and TTS use standard weights. To use similar speech settings with `deploy_standalone.sh`, set `MULTILINGUAL=1 TTS_UNIFIED=1 ASR_QUANT=fp8_per_channel`.

#### Launch commands by GPU tier

Stop any running stack with its original settings first. `deploy_rtx5090_local.yaml` extends `deploy_v28_proactive_companion.yaml` (full V28 proactive companion + Memory v4.1 + optional `START_VOXTURN=1`, zero cloud APIs; only cloud web search is disabled). On a 32 GB card, select 4B explicitly (or switch to `PROFILE=hybrid`) since 27B exceeds 32 GB VRAM.

| GPU | `LOCAL_LLM_MODEL` | `LOCAL_LLM_SERVED_NAME` |
| --- | --- | --- |
| 100 GB+ (B300 / H200) | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) *(BF16, auto-selected)* | `qwen3.8-27b` |
| H100 80 GB | [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) *(auto-selected on 80 GB)* | `qwen3.8-27b` |
| Blackwell 80 GB or larger | [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) | `qwen3.8-27b` |
| 48 GB or A100 80 GB | [`cyankiwi/Qwen3.8-27B-AWQ-INT4`](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4) *(auto-selected on 48 GB)* | `qwen3.8-27b` |
| RTX 5090 32 GB (fallback) | [`Qwen/Qwen3-4B-Instruct-2507-FP8`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507-FP8) | `qwen3-4b` |

vLLM downloads the weights on first start. You can also run `hf download <repo_id>` in advance or give `LOCAL_LLM_MODEL` a local directory.

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
cfg=configs/pipeline/deploy_rtx5090_local.yaml
PROFILE=local bash scripts/deploy_rtx5090.sh start --dry-run --config "$cfg"
```

Check the GPU, model, served name and `PROFILE=local` before starting.

```bash
PROFILE=local bash scripts/deploy_rtx5090.sh start --config "$cfg"
PROFILE=local bash scripts/deploy_rtx5090.sh status
# PROFILE=local bash scripts/deploy_rtx5090.sh stop
```

#### Split across two RTX 5090s

To run local **Qwen3.8-27B** across two 32 GB GPUs (GPU 0 for 27B NVFP4, GPU 1 for ASR + Alice-TTS), activate `.venv`, start vLLM in the first terminal, and wait for `http://127.0.0.1:18882/health` to respond.

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
CUDA_VISIBLE_DEVICES=0 vllm serve unsloth/Qwen3.8-27B-NVFP4 \
  --served-model-name qwen3.8-27b --host 127.0.0.1 --port 18882 \
  --max-model-len 8192 --kv-cache-dtype fp8 --kv-cache-memory-bytes 1610612736 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --language-model-only
```

In a second terminal, start the speech stack and local `qwen38` worker from the repository root (if you have no `DEEPSEEK_API_KEY`, use `configs/pipeline/deploy_rtx5090_local.yaml` instead):

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
GPU_ASR=1 GPU_TTS=1 ASR_QUANT=fp8_per_channel TTS_UNIFIED=1 DEPLOY_DEFAULT_BRAIN=qwen38 \
  bash scripts/deploy_standalone.sh start --config configs/pipeline/deploy_v28_proactive_companion.yaml
PYTHONPATH="$PWD/src" .venv/bin/python -m alicization.brain.openai_worker \
  --config configs/pipeline/brains/b2_local_qwen38.yaml \
  --socket ./deploy/s/brains/qwen38/brain.sock \
  --asr-socket ./deploy/s/asr/asr.sock
```

Check that `qwen38` is available in `/api/brains`. To shut down, press Ctrl+C in both terminals and run `bash scripts/deploy_standalone.sh stop`.

### C. Standalone Expressive TTS Worker (`Alice-TTS`)

```bash
export ALICE_TTS_REPO=kkcc-x/Alice-TTS   # or kkcc-x/Alice-TTS-ZH / kkcc-x/Alice-TTS-EN
python -m alicization.tts.alicization_worker \
  --socket ./deploy/s/tts/tts.sock \
  --fast-ar --codec-stream --compile
```

**Unified Single-Process Trilingual Multi-LoRA (`--unified`):**
By default, `--unified` loads the primary Japanese LoRA (`kkcc-x/Alice-TTS`) plus Fish S2-Pro base mode (`base`) on one shared GPU model. To enable switchable FP32 Chinese and English expressive LoRAs in the same unified worker, pass `--model-dir-zh` / `--model-dir-en` or set in `.env`:

```dotenv
ALICE_TTS_ZH_MODEL_DIR=kkcc-x/Alice-TTS-ZH
ALICE_TTS_EN_MODEL_DIR=kkcc-x/Alice-TTS-EN
```

Use `--model-dir` / `--base-dir` (or `ALICE_TTS_MODEL_DIR` / `FISH_S2PRO_DIR`) to load pre-downloaded local checkpoints completely offline (`HF_HUB_OFFLINE=1`).

### D. Optional models and phone service

- **Auxiliary model downloader (`scripts/fetch_aux_models.sh`)**: Pre-download `Alice-Style-Tagger` (auto-downloaded on startup by default) or optional workers (`START_VOXTURN=1`, `speaker_verify` CAM++, Sherpa-ONNX English word-layer VAD, or explicit Smart Turn v3 ONNX) cleanly with:
  ```bash
  bash scripts/fetch_aux_models.sh style-tagger # kkcc-x/Alice-Style-Tagger (Apache-2.0)
  bash scripts/fetch_aux_models.sh voxturn      # AustinXiao/voxturn (CC BY-NC 4.0)
  bash scripts/fetch_aux_models.sh campplus     # FunAudioLLM/CosyVoice-300M campplus.onnx (SHA-256 verified)
  bash scripts/fetch_aux_models.sh sherpa-en    # Sherpa-ONNX streaming Zipformer-EN FP32
  bash scripts/fetch_aux_models.sh smart-turn   # pipecat-ai/smart-turn-v3 ONNX
  ```
- For phone calls, see the [customer-service branch](https://github.com/kkcc-1/Alicization/tree/customer-service).

## 5. Custom voices and troubleshooting

### Change the voice

The [bundled samples](../voices/test_voice/README.md) are for noncommercial testing only. Use an authorized recording with 5–12 seconds of clean speech from one speaker and an exact transcript.

- In **Settings → Conversation → Voice → Upload / Manage**, select the language, upload the clip and transcript, and choose immediate activation. The new voice applies after warmup. Turn off **Emotional TTS** for closer voice matching or if Chinese speech sounds too slow.
- To change server defaults, put `ref.wav` and `ref.txt` in each language directory. Set `TTS_VOICE_DIR` (Japanese), `TTS_ZH_VOICE_DIR` and `TTS_EN_VOICE_DIR` in `.env`. Restart with the same launcher and configuration.
- Set `ALICIZATION_CUSTOM_VOICES_DIR` to change the upload directory. For shared demos, set `ALICIZATION_DISABLE_VOICE_UPLOAD=1` and block `/api/voices*` at the edge.

### Startup issues

- **Unexpected configuration**. The launcher checks `--config` first, then `DEPLOY_CONFIG`, then the profile default. Relative command-line paths resolve from the current directory first, then the repository root. Environment paths for `DEPLOY_CONFIG` are relative to the repository root. Check `status`. Another `start` only replaces missing processes. Stop the original stack before changing models or profiles.
- **Offline startup**. Cache all weights and adapters in `HF_HOME` before setting `HF_HUB_OFFLINE=1`. If `print-config` shows `UNRESOLVED`, check `HF_HUB_CACHE` or provide local directories for `ASR_MODEL` and `LOCAL_LLM_MODEL`. Missing snapshots for these models cause `start --dry-run` to exit 2. Hybrid mode still needs DeepSeek connectivity.
- **Port or socket conflict**. Exit 3 indicates another process owns a required endpoint. For a second deployment choose separate `DESK_DEPLOY`, `PORT`, `ASR_PORT` and, for local Qwen, `QWEN38_PORT` settings.
- **Logs and state**. Check `logs/serve.log` and the relevant worker log in `DESK_DEPLOY`. The default directory is `deploy-rtx5090-hybrid/`, `deploy-rtx5090-local/` or `deploy/` for standalone. Memories and uploaded voices live under `data/`. Set `DEPLOY_CACHE` to relocate compilation caches.
