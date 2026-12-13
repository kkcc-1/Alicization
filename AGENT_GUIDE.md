# Deploy and customize Alicization

[Manual installation](docs/DEPLOY.md) · [中文部署指南](docs/DEPLOY_ZH.md) · [Technical report](docs/Project-Alicization-Technical-Report.pdf)

## Deploy from a repository URL

> **Mandatory Policy — Full-Blood Edition Default & Explicit Downgrade Consent**
> 1. **Full-Blood Only by Default:** Unless the user explicitly agrees otherwise, you **MUST** deploy the **Full-Blood Experience-First Edition** (`PROFILE=local`, `configs/pipeline/deploy_v28_proactive_companion.yaml`): unquantized **BF16 `Qwen/Qwen3.8-27B`** (`qwen38`, 32k context), **BF16 `Qwen/Qwen3-ASR-1.7B`**, **full-precision unified trilingual Alice-TTS** (`ja`/`zh`/`en`, `--prefix-slots 8`), **`Alice-Style-Tagger`** (`kkcc-x/Alice-Style-Tagger`, `ModelStyleDirector`), **`VoxTurn`**, **`EarFix`**, **`CAM++`** voice-print addressee filtering, **`Overlap2`**, **`Repair`**, **`Office`/`Reason`/`Auto-Search`**, **Memory v4.1** (4-thread E5), and **Proactive Companion**.
> 2. **No Silent Downgrades — Stop & Ask First:** If GPU VRAM (< 96 GB for full unquantized BF16, or < 48 GB for 27B), missing weights/keys, or missing dependencies prevent installing the Full-Blood Edition (for example: quantizing `Qwen3.8-27B` to FP8/AWQ-INT4, switching to `Qwen3-4B`, switching to `PROFILE=hybrid` DeepSeek Flash API, quantizing ASR to FP8, offloading/capping TTS, falling back from `ModelStyleDirector` to `RuleStyleDirector`, falling back from VoxTurn to Smart Turn, or disabling EarFix / CAM++ / Overlap2 / Repair / ZH-EN TTS adapters), you **MUST STOP before installing/launching**, explicitly inform the user that **the proposed setup is NOT the Full-Blood Edition**, list every exact downgrade and its experience impact, and **ask for the user's explicit consent** before proceeding.
> 3. **Mandatory Configuration Report:** After deployment completes, you **MUST** output a complete [Post-Deployment Configuration Report](#post-deployment-configuration-report) stating explicitly whether the running system is the **Full-Blood Edition** or a **user-approved Non-Full-Blood (Downgraded) setup**, along with every verified runtime component.

Leave `ALICIZATION_BENCH` unset so users can [adjust proactive check-ins](docs/DEPLOY.md#using-the-web-app).

### 1. Inspect the host before choosing models

If given only the URL, clone the requested revision into a new directory, or use the user's existing checkout. Preserve local changes and secrets. From the repository root run the following CPU-only check.

```bash
python3 scripts/deploy_preflight.py --json
```

Read `hardware_plan.recommended`, `missing_requirements` and `warnings`. Report the chosen physical GPU, **free and total** VRAM, driver, disk space, missing access and proposed model choices. Exclude shared or reserved devices. Respect `GPU` and `CUDA_VISIBLE_DEVICES`. If numeric device mapping is ambiguous, resolve it with the host scheduler before launch. Never override a visibility restriction, stop other workloads or use `ALLOW_OVERCOMMIT` to make a plan fit.

Establish the desired languages, whether the GPU has ≥ 48 GB for the default local **Qwen3.8-27B** (or needs the optional metered DeepSeek API hybrid fallback on 24–32 GB), and whether the user needs offline operation or background coding. Hybrid sends transcripts and relevant context to the provider. If any capability must change, explain the impact and get agreement before substituting models. Never request a secret in chat.

### 2. Choose the speech and dialogue stack

| Check | Full-Blood default (experience-first) | What to tell the user & confirm BEFORE any downgrade |
| --- | --- | --- |
| Host | Linux, Python 3.12, NVIDIA GPU (≥ 96 GB for 100% unquantized Full-Blood; 48–80 GB for quantized 27B; 24–32 GB for hybrid/4B). Allow 45–80 GiB of free disk for caches. | If VRAM cannot fit the unquantized Full-Blood stack, explicitly state it is **not Full-Blood** and ask for consent before choosing a lower-VRAM tier. |
| Speech recognition | Unquantized BF16 `ASR_MODEL=Qwen/Qwen3-ASR-1.7B` (`ASR_QUANT=`). Verify the identity of a local snapshot. | Switching to FP8 quantization (`ASR_QUANT=fp8_per_channel`) or a smaller ASR model is a downgrade and can affect names, numbers, and tool arguments — ask before downgrading. |
| Turn detection | `START_VOXTURN=1` (VoxTurn on GPU). | Falling back to CPU Smart Turn (`START_VOXTURN=0`) changes pause/interruption behavior and is **not Full-Blood** — disclose and get consent first. |
| Dialogue | Unquantized BF16 local **`Qwen/Qwen3.8-27B`** (`PROFILE=local`, `DEPLOY_DEFAULT_BRAIN=qwen38`, 32k ctx). Optional `DeepSeek Flash` (`START_FLASH=1`) alongside it if `DEEPSEEK_API_KEY` is configured. | Quantizing to FP8/NVFP4/AWQ-INT4 (48–80 GB), switching to `PROFILE=hybrid` (DeepSeek Flash API on 24–32 GB), or using 4B are all **non-Full-Blood** — explain VRAM/quality trade-offs and get explicit user approval first. |
| Speech synthesis | Full-precision unified trilingual Alice-TTS (`TTS_FULL_PRECISION=1`, `ja`/`zh`/`en`, `--prefix-slots 8`, resident codec encoder) + `Alice-Style-Tagger` (`kkcc-x/Alice-Style-Tagger`, CPU ~29 ms). | BF16 + codec offload (`TTS_FULL_PRECISION=0`, `--max-seq-len 2048`), omitting ZH/EN emotion LoRAs, or falling back to `RuleStyleDirector` is **not Full-Blood** — disclose and confirm first. |
| Full-blood guards & tools | `EarFix` (`START_EARFIX=1`, `.[earfix]`), `CAM++` voice-print addressee (`START_CAMPPLUS=1`), `Overlap2`, `Repair`, `Office`, `Reason`, `Auto-Search`, Memory v4.1 (4-thread E5), Proactive Companion. | Disabling any of these (e.g., under `deploy_rtx5090_hybrid.yaml` or `deploy_rtx5090_local.yaml`) means **not Full-Blood** — list every disabled module and ask for consent first. |
| Agent tools | Start with built-in tools. For delegated coding, review `configs/pipeline/deploy_v28_proactive_companion_acp.yaml` and [SECURITY.md](SECURITY.md) with the user first. | The default companion does not launch Claude Code or Codex. Use the ACP overlay only for an explicitly requested custom deployment. |

**Local Qwen3.8-27B default vs. 24–32 GB fallback.** The [local preset](configs/pipeline/deploy_rtx5090_local.yaml) extends `deploy_v28_proactive_companion.yaml` (full V28 proactive companion + Memory v4.1 + optional `START_VOXTURN=1`, zero cloud APIs; only cloud web search is disabled). For local **Qwen3.8-27B**, check the [model and hardware matrix](docs/DEPLOY.md#launch-commands-by-gpu-tier): ≥ 100 GB uses unquantized BF16, 80 GB uses FP8 / NVFP4 (~60.4 GiB peak), and 48 GB uses AWQ-INT4 (~46.1 GiB peak). On a single 24–32 GB GPU where 27B does not fit, use `PROFILE=hybrid` (`DEPLOY_DEFAULT_BRAIN=flash`, DeepSeek Flash API) or the 32 GB local 4B fallback (peaks at 30.7 GiB; weaker reasoning and tool calls). A missing API key never authorizes an unapproved fallback.

### 3. Prepare dependencies and model access

1. Follow [installation](docs/DEPLOY.md#3-installation) for the host's CUDA version, including the `--no-deps descript-audio-codec==1.0.0 descript-audiotools==0.7.2` step. Use a Python 3.12 `.venv`. (Note: `pip check` will report a known metadata-only warning on `descript-audiotools`'s legacy `protobuf<3.20` pin while `vllm` requires `protobuf>=5.29.6`; verify `import torch, vllm, audiotools, dac, emotts, alicization` directly.) The pinned CUDA 13 wheels require the matching index.
2. Create `.env` only if absent with `(umask 077 && cp -n .env.example .env)`. Have the user configure `HF_TOKEN` or `hf auth login` (and `DEEPSEEK_API_KEY` only if using `PROFILE=hybrid` on 24–32 GB GPUs or optional web search). Exported variables take precedence. Keep secrets out of commands, reports and Git.
3. Verify download or cache access for `Qwen/Qwen3.8-27B*` (matching GPU tier), `Qwen/Qwen3-ASR-1.7B`, `kkcc-x/Alice-TTS`, `kkcc-x/Alice-Style-Tagger`, `fishaudio/s2-pro`, the turn models and the [remaining dependencies](docs/DEPLOY.md#2-required-keys--model-access). A token or snapshot directory alone cannot establish access or completeness. For offline use verify all actual files, including adapters. `HF_HUB_OFFLINE=1` only affects model fetching.
4. For expressive Chinese or English, check access and set the corresponding `ALICE_TTS_ZH_MODEL_DIR=kkcc-x/Alice-TTS-ZH` or `ALICE_TTS_EN_MODEL_DIR=kkcc-x/Alice-TTS-EN` in `.env`. Keep extra LoRAs enabled. If VoxTurn is selected, use `bash scripts/fetch_aux_models.sh voxturn` to prefetch its pinned weights and backbone. Leave `VOXTURN_MODEL_DIR` unset unless pointing to a local directory.
5. Save the agreed GPU index, `PROFILE` (`local` default on ≥ 48 GB, or `hybrid` on 24–32 GB), and `START_VOXTURN=0` or `1` in the same shell or `.env`. Keep `HOST=127.0.0.1`, unset benchmark mode and any test mocks, and prevent stale `PYTHON_BIN`, `ASR_MODEL`, `DEPLOY_CONFIG` or brain overrides. Keep existing user preferences visible until differences are resolved.

### 4. Dry-run the exact launch

The following commands launch the default **Full-Blood Experience-First V28 Companion** (`PROFILE=local`, `deploy_v28_proactive_companion.yaml`: local `Qwen3.8-27B` + VoxTurn + EarFix + CAM++ Addressee + Overlap2 + Repair + trilingual Alice-TTS; on 24–32 GB GPUs with `PROFILE=hybrid`, set `cfg=configs/pipeline/deploy_rtx5090_hybrid.yaml`). Use the same console and settings throughout.

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
cfg=configs/pipeline/deploy_v28_proactive_companion.yaml
python3 scripts/deploy_preflight.py --json --strict &&
  bash scripts/deploy_rtx5090.sh print-config --config "$cfg" &&
  bash scripts/deploy_rtx5090.sh start --dry-run --config "$cfg"
```

Exit 2 from strict preflight means the recommended plan is blocked. Resolve each item and rerun. A custom or offline preset can intentionally differ. Record its differences and run its own dry-run. Check the resolved GPU, host, profile, config path, `LOCAL_LLM_MODEL` (or Flash config in `hybrid` mode), ASR model, turn option and TTS flags. If services already exist, compare their running configuration before changing anything. A changed worker configuration blocks reuse. Restore the settings or schedule a clean restart. Older deployments without a worker record require manual verification.

Once checks pass and the user has authorized the deployment, run the following on the chosen idle card.

```bash
bash scripts/deploy_rtx5090.sh start --config "$cfg"
bash scripts/deploy_rtx5090.sh status
```

### Verify the running stack

- **Server and brain.** Open the local address printed by the launcher (default `http://127.0.0.1:18880`). In the authenticated browser session, inspect `/health` and `/api/brains`. Expect `ok: true`, default `qwen38` and an available `qwen38` item (or `flash` when running 24–32 GB `PROFILE=hybrid`). Check the active session's selected brain too.
- **Speech & full-blood modules.** Check `local-llm`, `asr-vllm`, `tts-unified` (`lora_modes=['ja', 'zh', 'en']`), `style director: ModelStyleDirector`, `voxturn`, `earfix`, and `prewarm: speaker model ready` (CAM++) in `$DESK_DEPLOY/logs/`. Under `DESK_DEPLOY` (default `deploy-rtx5090-local`, or `deploy-rtx5090-hybrid` in hybrid mode), compare the latest startup block in `logs/serve.log` with the plan. Check the actual modes for each requested language.
- **Live turn.** Speak a harmless name and number, check the transcript and audible answer, then interrupt a longer response. When using VoxTurn, check `/health` again after an eligible turn. Expect `turn_model.voxturn` to be `up`. An initial `unknown` means no score yet. A `down` result means you must investigate or report the fallback.
- **Handoff & Mandatory Configuration Report:** Complete the live checks above and deliver the structured report below to the user (redacting all credentials and conversation content).

### Post-Deployment Configuration Report

Every deployment **MUST** end with a clear Configuration Report filled with **verified runtime values** (from `deploy_rtx5090.sh status`, `/health`, `/api/brains`, and worker logs — never guessed):

```markdown
## Alicization Deployment Configuration Report

- **Edition Status:** FULL-BLOOD EDITION (满血版)  <!-- OR: NON-FULL-BLOOD / DOWNGRADED (非满血版 — user-approved) -->
- **Access URL & Mode:** http://127.0.0.1:18880 (Local loopback only | Cloudflare Named Tunnel; Password gate: enabled/disabled)
- **GPU & VRAM:** GPU <index> (<model name>), <used> GiB / <total> GiB
- **Pipeline Config:** <path> (`PROFILE=local|hybrid`)
- **Dialogue Brain:** <default brain id & model + precision, e.g. Qwen/Qwen3.8-27B BF16 32k ctx> (optional brains: <list>)
- **ASR Model:** <model + precision, e.g. Qwen/Qwen3-ASR-1.7B BF16>
- **Alice-TTS:** <full-precision | BF16+offload>, `lora_modes=['ja', 'zh', 'en']`, `prefix_slots=<N>`
- **Style Tagger:** <ModelStyleDirector (`kkcc-x/Alice-Style-Tagger`) | RuleStyleDirector fallback>
- **Turn-Taking:** <VoxTurn (`up`) | Smart Turn CPU fallback>
- **Full-Blood Modules:** EarFix (`UP|off`), CAM++ Addressee (`ready|off`), Overlap2 (`on|off`), Repair (`on|off`), Office/Reason/Auto-Search (`on|off`), Memory v4.1 (`embed_threads=4|2`), Proactive Companion (`on|off`)
- **Downgrades vs. Full-Blood:** None — 100% Full-Blood  <!-- OR: bulleted list of every downgraded item, its impact, and confirmation that the user explicitly approved it -->
- **Verification:** `/health` OK, `/api/brains` verified, live spoken turn <passed | pending microphone>
- **Stop Command:** `PROFILE=<profile> DESK_DEPLOY=<dir> bash scripts/deploy_rtx5090.sh stop`
```

---


## 0.1 Architectural Invariants (Read Before Editing)

1. **Epoch-safe turn contract (`src/alicization/core/controller.py`, `src/alicization/core/episode.py`)**: Every live user turn and assistant reply carries a monotonic `epoch`. Any new worker (brain, ASR, TTS, turn scorer) **must** respect `op=cancel {target}` immediately so barge-in stops audio cleanly.
2. **Benchmark isolation (`ALICIZATION_BENCH=1`)**: `src/alicization/serving/app.py` hard-refuses companion/proactive/ACP features when `ALICIZATION_BENCH=1`. Never silently enable proactive outreach, memory, or ACP inside `configs/pipeline/deploy_v28_benchmark.yaml`.
3. **Config inheritance**: Pipeline YAML files use `extends: <parent.yaml>` loaded via `alicization.config.load_pipeline_config()`. Prefer adding a child overlay YAML over mutating base `desk.yaml`.
4. **Zero-host-path portability**: Never commit absolute host paths; use `${DESK_DEPLOY:-./deploy}`, relative repo paths, or environment variables.
5. **No bundler on the frontend**: `web/` is pure ES Modules served directly by FastAPI (`src/alicization/serving/static.py`). Any new frontend runtime must ship as prebuilt ES/UMD bundle(s) under `web/vendor/` and stay functional offline.

---

## 1. Quick Module Map (Where Everything Lives)

| Subsystem | Primary Code | Config / Entrypoint | Wire Protocol / Contract |
| --- | --- | --- | --- |
| **Brain LLM** | `src/alicization/brain/openai_worker.py`, `openai_stream.py` | `configs/pipeline/brains/*.yaml` & `brains.items` in pipeline YAML | UDS JSON framing (`op=respond`, `transcribe`, `phrase`, `cancel`) |
| **ASR / Ear** | `src/alicization/asr/worker.py`, `backends.py` | `scripts/deploy_standalone.sh` (`ASR_BACKEND`, `ASR_MODEL`) | UDS JSON framing (`op=transcribe`, `phrase`, `confidence`, `info`) |
| **TTS Engine** | `src/alicization/tts/alicization_worker.py`, `client.py` | `ALICE_TTS_REPO`, `tts:` block in pipeline YAML | UDS JSON + binary `PcmFrame` (`44.1 kHz int16`, `op=synthesize`, `cancel`, `info`) |
| **Style Tagger** | `src/alicization/brain/style_director.py`, `src/alicization/style_tagger/{model,infer}.py` | `ALICE_STYLE_TAGGER_DIR` (`kkcc-x/Alice-Style-Tagger`), `style_director:` YAML | In-process CPU classifier (`emotion` / `intensity` / `laugh, sigh, cry`) |
| **VAD** | `src/alicization/turn/silero.py` | `vad:` block in pipeline YAML (`staggered_reset`) | In-process `build_vad()` returning per-frame speech probability |
| **End-of-Turn** | `src/alicization/turn/smart_turn.py`, `voxturn.py`, `voxturn_worker.py` | `controller.turn_model.voxturn.socket` | UDS JSON + `float32` audio frame (`op=score -> {p_eot, model_ms}`) |
| **Overlap & Addressee** | `src/alicization/core/overlap2_hooks.py`, `addressee_hooks.py`, `src/alicization/addressee/` | `controller.overlap2`, `controller.addressee` | 4-way gate: `interrupt` / `backchannel` / `side_speech` / `bg_noise` |
| **EarFix Entity Repair** | `src/alicization/earfix/worker.py`, `service.py` | `controller.earfix`, `configs/earfix/` | Separate UDS worker (`configs/earfix/requirements.txt`) |
| **Personas** | `src/alicization/brain/persona.py`, `src/alicization/harness/prompting.py` | `configs/personas/<id>.yaml` or `configs/personas/<id>/{persona.yaml,SOUL.md}` | `persona-spec/v1` YAML |
| **Memory v4.1** | `src/alicization/harness/memory/{config,store,db,embed,sota,dream}.py` | `controller.harness.memory` | SQLite append-only ledger + local embedder + optional `v4_sota` reranker |
| **Proactive Companion** | `src/alicization/harness/proactive/{gate,affective_tom,dispatcher,store}.py`, `src/alicization/core/proactive_scheduler.py` | `controller.proactive_companion` | Local `0.028 ms` utility gate + WS `proactive.config` hot updates |
| **Tools & ACP Agents** | `src/alicization/harness/tools.py`, `runtime.py`, `agent_host.py`, `src/alicization/harness/backends/acp.py`, `src/alicization/core/tool_gate.py` | `controller.harness`, `controller.tools` | Declarative `side_effect: read_only|write`, turn-gated execution |
| **Web Avatar & Audio** | `web/js/live2d.js`, `web/js/main.js`, `web/js/engine.js`, `web/worklets/` | `web/index.html`, `web/vendor/`, `web/assets/` | `Character` class (`load`, `start`, `stop`, `attachAudio`, `setEmotion`) |

---

## 2. Step-by-Step Swap Recipes

### Recipe A — Swap the Brain LLM (OpenAI, Claude-compatible proxy, Gemini, local vLLM, Ollama, SGLang)

Any OpenAI-compatible `/v1/chat/completions` endpoint plugs directly into `alicization.brain.openai_worker` with **zero Python changes**:

1. Copy an existing brain config in `configs/pipeline/brains/` (e.g., `b3_deepseek_flash.yaml` for cloud API or `b2_local_qwen38.yaml` for local vLLM) to `configs/pipeline/brains/custom_brain.yaml`.
2. Set `base_url`, `api_key_env`, `model`, `mode: cascade` (or `audio` for native audio-input models), and optional `extra_body` / `sampling`.
3. Register the brain under `brains.items` in your pipeline YAML overlay (e.g., `configs/pipeline/my_custom.yaml` with `extends: deploy_v28_proactive_companion.yaml`) and set `brains.default: custom`.
4. Launch the worker pointing at its socket:
   ```bash
   python -m alicization.brain.openai_worker \
     --socket ./deploy/s/brains/custom/brain.sock \
     --config configs/pipeline/brains/custom_brain.yaml
   ```
5. **Verify:** Check `GET /api/brains` after startup and confirm your custom brain replies cleanly via `bash scripts/deploy_standalone.sh print-config --config configs/pipeline/my_custom.yaml`.

---

### Recipe B — Swap the Voice or Replace the Entire TTS Engine

#### B1. Change Voice Cloning Reference Only (Keep `Alice-TTS`)
Provide a directory containing `ref.wav` (clean 5–15 s speech clip) and `ref.txt` (exact transcript), then export:
```bash
export TTS_VOICE_DIR=/path/to/my_ja_voice
export TTS_ZH_VOICE_DIR=/path/to/my_zh_voice
export TTS_EN_VOICE_DIR=/path/to/my_en_voice
```
Or override `tts.voice_dir` and `tts.voices.{zh,en}.voice_dir` in a child YAML overlay.

#### B2. Switch Language Model Repo (`JA` / `ZH` / `EN`)
```bash
export ALICE_TTS_REPO=kkcc-x/Alice-TTS-ZH   # or kkcc-x/Alice-TTS / Alice-TTS-EN
```

#### B3. Replace `Alice-TTS` with Another TTS Engine (CosyVoice, Kokoro, Chatterbox, ElevenLabs, etc.)
Implement a standalone UDS worker matching `src/alicization/tts/client.py` (see `src/alicization/tts/alicization_worker.py` as reference):
- Bind a Unix socket with `alicization.ipc.uds.UdsServer`.
- Handle `op=info` → return `{done: true, sample_rate: 44100, ...}`.
- Handle `op=synthesize` with request fields `text`, `audio_handle`, `epoch`, `emotion`, `intensity`, `reference_audio`, `reference_text`, `id`:
  - Stream `PcmFrame` chunks (`44.1 kHz` signed `int16` mono PCM — resample inside the worker if your engine outputs 24 kHz or 22.05 kHz!).
  - Emit a final JSON frame `{done: true, frames, samples, audio_s, natural_eos, cancelled, timing}`.
  - Check `ctx.cancelled` between chunks so barge-in stops synthesis immediately.
- Point `sockets.tts` (and optionally `sockets.tts_multilingual`) in your pipeline YAML to your new worker socket.
- **Verify:** Start your TTS worker and verify `op=info` and streaming `PcmFrame` output (`44.1 kHz int16`) via `bash scripts/deploy_standalone.sh status` and a live spoken turn.

---

### Recipe C — Swap the ASR Backend (Qwen3-ASR, SenseVoice, Whisper, Deepgram, Parakeet)

#### C1. Switch Built-In Backends
`src/alicization/asr/worker.py` already supports `qwen-vllm`, `qwen-hf`, and `sensevoice`:
```bash
ASR_BACKEND=qwen-hf bash scripts/deploy_standalone.sh start --config configs/pipeline/deploy_v28_proactive_companion.yaml
```
You can also route short overlap phrases (`--phrase-backend`) to a lighter/faster model than full turns (`--transcribe-backend`).

#### C2. Add a Brand-New ASR Backend
1. Subclass `Backend` in `src/alicization/asr/backends.py` and register it in `build_backend()`.
2. Return `AsrOutput(text=..., text_raw=..., language=..., model_ms=...)`.
3. Handle `language="auto"` cleanly (return detected ISO code `ja` / `zh` / `en` so multilingual routing and `EarFix` work).
4. **Verify:** Start the stack with `ASR_BACKEND=<your_backend>` and confirm `/health` reports ASR ready and transcripts arrive cleanly.

---

### Recipe D — Swap VAD or End-of-Turn Detector

- **VAD (`src/alicization/turn/silero.py`)**: Toggle `vad.staggered_reset.enabled: true` (`period_ms: 992, instances: 2`) in YAML for noisy environments. To swap the VAD model altogether, return a compatible object from `build_vad()` implementing `__call__(pcm_chunk_f32) -> float` and `reset()`.
- **Turn Detector (`src/alicization/turn/smart_turn.py`, `voxturn.py`)**:
  - Default standalone falls back cleanly to local CPU/GPU ONNX **Smart Turn v3.2**.
  - To enable **VoxTurn v1** (CC BY-NC 4.0) or swap in your own endpointing scorer, run a UDS worker implementing `op=score` + 16 kHz `float32` audio frame → `{"id", "p_eot": float, "model_ms": float}` (see `src/alicization/turn/voxturn_worker.py`) and point `controller.turn_model.voxturn.socket` at it.
- **Verify:** Confirm `turn_model` status in `/health` and test both normal pauses and barge-in interruptions in the web UI.

---

### Recipe E — Create or Swap a Persona (Character Card & `SOUL.md`)

Alicization supports **two persona formats** (see `src/alicization/brain/persona.py` and `src/alicization/harness/prompting.py`):

1. **Single-file YAML card**: `configs/personas/<id>.yaml` (follow `configs/personas/alice.yaml`, `schema: persona-spec/v1`).
2. **Directory persona package (for `SOUL.md` rich companion cards)**:
   ```text
   configs/personas/<id>/
   ├── persona.yaml
   └── SOUL.md
   ```
3. Set the active default in your pipeline YAML overlay:
   ```yaml
   personas:
     dir: configs/personas
     default: alice        # replace with your <id>
     fallback: alice
   ```
4. **Persona isolation guarantee**: Memory v4.1 separates persona-scoped facts per persona ID (`Persona Vault`, preventing persona A's private interactions/secrets from leaking to persona B) while user-scoped profile facts remain available across personas when configured (`src/alicization/harness/memory/db.py`).
5. **Verify:** Confirm your persona loads via `python -c "from alicization.brain.persona import load_spec; print(load_spec('configs/personas/<id>.yaml').id)"` and shows up in the UI persona selector.

---

### Recipe F — Swap Memory Mode, Embedder, or Reranker (`Memory v4.1`)

All knobs live under `controller.harness.memory.kwargs` (`src/alicization/harness/memory/config.py`):
- **Real-time voice mode (default, 0 LLM)**: `retrieve.v4_fast: true`, `retrieve.v41_fast: true`, `retrieve.v4_sota: false`.
- **Deep deliberative planned mode**: set `retrieve.v4_sota: true` (install optional `pip install -e ".[memory-rerank]"` for FP32 Cross-Encoder reranking via `sota_rerank_model`).
- **Swap embedding model**: change `embed.model` (default `intfloat/multilingual-e5-small`; set `model: none` for zero-model keyword-only FTS, or `model: hash` for deterministic offline CPU tests).
- **Swap consolidation LLM**: change `consolidate.llm` (`{preset: deepseek-flash}` or any configured OpenAI-compatible preset in `src/alicization/harness/llm.py`).
- **Verify:** Check memory startup in `logs/serve.log` and confirm retrieval works across turns in the web UI.

---

### Recipe G — Add a Tool or Configure ACP Background Agents

1. **Built-in / Python tools**: Register a tool spec in `src/alicization/harness/tools.py` with explicit **`side_effect: "read_only"`** (safe to survive cooperative backchannels) or **`side_effect: "write"`** (strictly held behind `src/alicization/core/tool_gate.py` until user turn completion!).
2. **Client-side / Desktop tools**: Implemented in `src/alicization/harness/client_tools.py`.
3. **ACP background agents**: Use `configs/pipeline/deploy_v28_proactive_companion_acp.yaml` (`src/alicization/harness/backends/acp.py`).
4. **Verify:** Confirm tool declarations in `logs/serve.log` and verify write tools wait until user turn completion.

---

### Recipe H — Switch LivLiv Characters or Replace the Web Avatar Renderer

Alicization's default avatar stack is already 100% open-source and self-hosted:
- **Engine**: `@livliv-dev/player@0.6.2` (Apache-2.0, WebGL2, zero external CDN dependencies) vendored unmodified under `web/vendor/livliv/`.
- **Bundled character**: `Kujira (p01)` (CC BY-NC-SA 4.0) under `web/assets/kujira/`, supporting all 4 native emotions (`smile`, `angry`, `sad`, `surprised`).
- **On-demand LivLiv characters** (not bundled in git under the LivLiv Featured Characters License 1.1: *"You may — distribute unchanged as part of the LivLiv Player repository (or a fork)"* / *"You may not — separately distribute"*):
  ```bash
  python scripts/fetch_livliv_character.py --list
  python scripts/fetch_livliv_character.py v05   # saves to git-ignored ./deploy/data/characters/v05/
  # Served automatically by src/alicization/serving/app.py at /characters/<id>/model.json
  # Open: http://127.0.0.1:18880/?character=v05  (or ?character=/characters/v05/model.json)
  ```
  Override the on-demand directory via `ALICIZATION_CHARACTERS_DIR` or `characters_dir:` in your pipeline YAML.

To swap to a **completely different renderer** (e.g., Three.js VRM, PNGTuber, or a custom 2D/3D canvas), the web UI (`web/js/main.js` & `web/js/debug.js`) talks to the avatar **strictly through `Character` and `resolveCharacterModelUrl` exported by `web/js/live2d.js`**. Preserve this contract and you need zero backend changes:

```js
// Required contract consumed by web/js/main.js & web/js/debug.js:
export function resolveCharacterModelUrl(override, { allowCrossOrigin = false } = {}) {}
export class Character extends EventTarget {
  static async load({ canvas, modelUrl, expressions, fit, focus, zoom, eyeBlink, idleMotion, lipSync }) {}
  start() {}                                        // start rAF loop (pause on visibilitychange)
  stop() {}                                         // stop rAF loop
  resize() {}                                       // refit backing store / view after layout change
  setView(partial) {}                               // update fit / focus / zoom / offsets without reload
  setClockWindow(win) {}                            // Document PiP always-on-top window rAF clock
  attachAudio(audioContext, playbackNode) {}        // tap AnalyserNode (keep output unconnected!) -> mouth openness
  detachAudio() {}                                  // release audio tap
  setLipSync(enabled) {}                            // toggle lip-sync driver
  setIdleMotion(enabled) {}                         // toggle idle motion
  setEmotion(emotion) {}                            // 'joy' | 'anger' | 'sadness' | 'surprise' | null
  destroy() {}                                      // free WebGL/GPU resources
}
```

- Keep vendor runtime files self-hosted under `web/vendor/` and bundled character assets under `web/assets/` so the app stays offline-capable (referenced via `<meta name="alice-vendor-base">` and `<meta name="alice-assets-base">` in `web/index.html` and `web/debug.html`).
- **Verify:** Open `http://127.0.0.1:18880` and confirm the avatar loads with zero browser console errors and reacts to lip-sync and emotions.

---

## 3. Standard Verification Checks for Agents

Before finishing a deployment or customization change, run:

```bash
# 1. Hardware, key & preset preflight (spawns zero GPU processes)
python3 scripts/deploy_preflight.py --json

# 2. Config & launcher dry-run (spawns zero GPU processes)
bash scripts/deploy_standalone.sh print-config --config configs/pipeline/deploy_v28_proactive_companion.yaml

# 3. Python syntax & package import check
PYTHONPATH="$PWD/src" .venv/bin/python -m compileall -q src/
PYTHONPATH="$PWD/src" .venv/bin/python -c "import alicization, emotts; print('OK')"
```
