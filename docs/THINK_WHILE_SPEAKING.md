# Training-Free Think-While-Speaking (TWS)

<p align="right">
  <a href="../README.md">← Back to README</a> · <a href="THINK_WHILE_SPEAKING_ZH.md">中文版</a>
</p>

> **Scope of this page:** it describes the product default configuration and an early 779-item preview. The controlled zero-weight-training evaluation settings and the values that actually ran are recorded in [`configs/eval/`](../configs/eval/README.md); where the two differ, `configs/eval/` is the reference.

**ALICE** supports pure **Training-Free Think-While-Speaking (TWS)** on standard local open-source inference engines (`vLLM` and `vLLM-Omni`) — **zero fine-tuning, zero extra VRAM, and zero custom engine patches**. A single local reasoning model shares its KV Prefix Cache across two concurrent streams: a continuous **Formulation (`F`)** thinking stream inside `<think>…</think>` and paced **Articulation (`A`)** spoken clauses streamed into Alice-TTS while reasoning continues in the background.

![Training-Free Think-While-Speaking dual-stream timeline comparing Native, Think-First, and Speak-First modes](assets/tws/tws-timeline.svg)

---

## 1. Two Architectures × Three Live-Switchable Modes

Every mode shares the same underlying local model server (zero duplicate weights) and can be switched live from the Web UI selector using [`configs/pipeline/deploy_v28_tws.yaml`](../configs/pipeline/deploy_v28_tws.yaml):

| Architecture | Local Stack (100% Open-Source) | Native (Single-Stream) | Think-First (TWS) | Speak-First (TWS) |
| :--- | :--- | :--- | :--- | :--- |
| **Native Audio LLM** | `fishaudio/realtime1-mini-thinker` on `vLLM-Omni` (`/v1/chat/completions`, raw 16 kHz audio, `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, MTP=3, APC) | `realtime1` ([config](../configs/pipeline/brains/b5_realtime1_thinker.yaml)) | `realtime1_tws` ([config](../configs/pipeline/brains/b5_realtime1_thinker_tws.yaml)) | `realtime1_tws_spkfirst` ([config](../configs/pipeline/brains/b5_realtime1_thinker_tws_spkfirst.yaml)) |
| **ASR + Text Cascade** | `Qwen3-ASR-1.7B` → `Qwen3.8-27B` on `vLLM` (`/v1/completions`, APC) | `qwen38` ([config](../configs/pipeline/brains/b2_local_qwen38.yaml)) | `qwen38_tws` ([config](../configs/pipeline/brains/b2_local_qwen38_tws.yaml)) | `qwen38_tws_spkfirst` ([config](../configs/pipeline/brains/b2_local_qwen38_tws_spkfirst.yaml)) |

---

## 2. How It Works (Training-Free Dual-Stream Design)

1. **In-Place KV Prefix Sharing (Zero Extra VRAM)**
   - **Formulation (`F`)** streams `<think>…</think>` continuously without interruption.
   - **Articulation (`A`)** forks from the exact current thought prefix and already-spoken text (`said_prefix`) to produce the next short, natural spoken clause.
   - On `vLLM-Omni` (`vllm_omni_chat`), forks use **Way-A `inline_think`** (`continue_final_message: true`, `add_generation_prompt: false`, `enable_thinking: false` on already-closed `<think>…</think>\n\n{spoken}`) so Jinja chat templates never strip historical `<think>` blocks and reasoning parsers start directly in content mode across both vLLM 0.32 and 0.35+.
   - When a query finishes thinking before the first gate (`scheme_b` / simple questions), `F` switches seamlessly to **zero-RTT Path A direct passthrough** without issuing a second request.

2. **Playback-Watermark Pacing (`τ`) & Mind Pacing**
   - ALICE's Web AudioWorklet reports exact 44.1 kHz `rendered_samples` every ~100 ms. The scheduler computes remaining unplayed audio (`unplayed_s`) and only triggers the next `A` fork when `unplayed_s <= τ` (with `tau_auto` adapting to measured LLM + TTS lead times) **and** `F` has produced enough new settled reasoning tokens.

3. **Two Switchable Opening Modes**
   - **`Think-First` (Recommended default)**: Waits until `F` hits a sentence boundary past `first_think_tokens` (120 or 240 tokens), then speaks only settled conclusions while continuing to reason. In the 779-item preview below, its accuracy ranged from 3.2 pp below to 1.7 pp above Native. The later controlled evaluation (`configs/eval/`) found small changes on full item sets and losses on the items both modes answered, so treat Think-First as a latency feature rather than an accuracy gain.
   - **`Speak-First` (MPS v2 + A2 Dynamic Opener)**: Fires a parallel model-generated opening clause immediately at `t = 0` (no hardcoded filler phrases). Uses a **20-token soft target + 12-token punctuation grace window** and an **A2 no-boundary guard** (never flushes unpunctuated stubs to TTS, cutting opener truncation from ~13% down to **0.00%** and opener-only stalls to **0.00%**), paired with an anti-drift pivot rule in subsequent continuations if the opener took a wrong angle.

4. **Speech Cleanliness, Tool Safety & Full-Duplex Barge-In**
   - **Stage A+ 3-State Boundary & Spoken Filter**: Protects decimals (`3.14`), thousands (`3,000`), timestamps (`12:30`), URLs (`https://…`), honorifics (`Dr.`), and balanced quotes/Markdown — yielding **0.00 rendered Markdown defects per 100 turns** and **0 control-token leaks**.
   - **Strict Tool Boundary**: Speculative `opener` and mid-thought `think` calls never execute or vocalize `<tool_call>` payloads; structured tool calls execute only after `</think>` closes.
   - **Sub-Millisecond Full-Duplex Barge-In**: Interruption cancels in-flight `F`/`A` HTTP streams immediately (`0.4–0.6 ms` active abort), clears unplayed TTS buffers, and commits only the heard portion to dialogue history with a model-side ` [interrupted by user]` marker.

---

## 3. Full 779-Item Locked Benchmark & 12-Run E2E Results

All results below were measured on the **same commit (`f2adb0a`)**, using **100% open-source serving engines** on **8× NVIDIA B200**, across **4 frozen benchmark suites** (`AudioMC-v2` 179×2 + `Scheme-B` 389 + `BBA-50` 50×2 + `E-Fresh-Hold` 161 = **1,008 official trials per mode**, plus **12 full-duplex normal/barge-in E2E runs per TWS mode**), scored identically by the frozen OpenRouter Judge (`deepseek-v4.1-flash`).

> Every mode includes the same simulated first-chunk TTS buffer (`+0.15s`) in **First Audio** latency. **Substantive p50** measures time to the first reasoning-backed spoken clause (excluding dynamic openers). Zero failed or experimental variants are shown; Native is the think-then-speak single-stream reference baseline.

[![Full 779-Item Locked Benchmark Table comparing Native, Think-First, and Speak-First across Realtime1-Mini and Qwen3.8-27B](assets/tws/tws-benchmark-table.png)](assets/tws/tws-benchmark-table.png)

[![Accuracy vs First-Audio Latency Pareto and Per-Suite Speedup](assets/tws/tws-latency-accuracy.svg)](assets/tws/tws-latency-accuracy.svg)

### 3.1 Overall 779-Item & Full-Duplex E2E Summary

#### Panel A · Native Audio LLM (`fishaudio/realtime1-mini-thinker` on `vLLM-Omni`, MTP=3, APC)

| Mode | Locked Score ↑ | 779-Item Acc ↑ | First Audio p50 ↓ | First Audio p90 ↓ | Substantive p50 ↓ | Premature (390) ↓ | Trunc. (Open / C1) ↓ | Active Barge Max ↓ | E2E Follow-Up | Ctrl Leak / v2 MD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native** *(Ref)* | — | 71.05% | 1.353s | 3.053s | 1.353s | — | — | — | — | 0 / 0.00 |
| **Think-First · 240** *(Recommended)* | **78.08** | **72.78%** | 0.926s | 1.286s | 0.926s | **5.77%** | — / **0.00%** | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Think-First · 120** | 75.84 | 69.90% | 0.771s | 1.072s | **0.771s** | 12.31% | — / 0.18% | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Speak-First · 240** *(MPS v2+A2)* | 71.04 | 66.75% | 0.383s | 0.532s | 3.354s | 34.74% | **0.00%** / 0.17% | 0.0 ms† | 6/6 | 0 / 0.00 |
| **Speak-First · 120** *(MPS v2+A2)* | 71.03 | 67.27% | **0.381s** | **0.531s** | 3.337s | 36.02% | **0.00%** / 0.16% | 0.0 ms† | 6/6 | 0 / 0.00 |

#### Panel B · ASR + Text LLM Cascade (`Qwen3-ASR-1.7B` → `Qwen3.8-27B-FP8` on `vLLM`, APC)

| Mode | Locked Score ↑ | 779-Item Acc ↑ | First Audio p50 ↓ | First Audio p90 ↓ | Substantive p50 ↓ | Premature (390) ↓ | Trunc. (Open / C1) ↓ | Active Barge Max ↓ | E2E Follow-Up | Ctrl Leak / v2 MD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native** *(Ref)* | — | **59.37%** | 3.755s | 8.319s | 3.755s | — | — | — | — | 0 / 0.00 |
| **Think-First · 240** *(Recommended)* | 57.78 | 56.16% | 2.411s | 2.755s | 2.411s | **11.02%** | — / **0.00%** | 0.6 ms | 6/6 | 0 / 0.00 |
| **Think-First · 120** *(product default‡)* | 61.83 | 56.61% | 1.586s | 1.810s | **1.586s** | 16.54% | — / **0.00%** | 0.6 ms | 6/6 | 0 / 0.00 |
| **Speak-First · 240** *(MPS v2+A2)* | **67.30** | 54.11% | **0.386s** | **0.472s** | 3.445s | 19.36% | **0.00% / 0.00%** | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Speak-First · 120** *(MPS v2+A2)* | 66.45 | 53.02% | 0.396s | 0.486s | 3.401s | 20.00% | **0.00% / 0.00%** | 0.5 ms | 6/6 | 0 / 0.00 |

> † On B200 with MTP=3, RT1 `Speak-First` completed all ~725–792 thinking tokens plus the final answer while its ~2 s dynamic opener was still playing (before the 3.78 s E2E barge-in timer fired), so all 6 barge-ins landed in `playback_only` (`0.0 ms`, 6/6 Paris follow-up pass); active mid-LLM stream cancellation on the same `vLLM-Omni` engine is verified at **0.4 ms** on `Think-First`.
>
> ‡ `qwen38_tws` ships with `first_think_tokens: 120`. This preview does not report playback stalls. In the later controlled evaluation, 120 caused frequent simulated playback stalls on Qwen3.8, so the evaluated configuration in `configs/eval/` uses `first_think_tokens: 240` with `think_first_tokens: 320`.

### 3.2 Per-Suite Breakdown (Accuracy & First-Audio Latency p50 / p90)

| Architecture | Suite (*n*) | Native (Acc / p50 / p90) | Think-First · 240 | Think-First · 120 | Speak-First · 240 | Speak-First · 120 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Realtime1-Mini** | `AudioMC-v2` (179) | 58.10% / 3.00s / 6.74s | 56.70% / 1.51s / 1.78s | 57.54% / 1.06s / 1.32s | 47.49% / 0.45s / 0.65s | 50.28% / 0.45s / 0.65s |
| *(Audio LLM)* | `E-Fresh-Hold` (161) | 64.60% / 1.77s / 4.93s | **72.05%** / 1.29s / 1.83s | 63.35% / 1.03s / 1.40s | 67.08% / 0.47s / 0.79s | 65.84% / 0.46s / 0.78s |
| | `BBA-50` (50) | 99.00% / 0.94s / 1.87s | **99.00%** / 0.91s / 1.29s | 91.00% / 0.81s / 0.94s | 96.00% / 0.33s / 0.38s | 96.00% / 0.33s / 0.39s |
| | `Scheme-B` (389) | 76.09% / 0.47s / 0.73s | **77.12%** / 0.51s / 0.83s | 75.58% / 0.53s / 0.84s | 71.72% / 0.32s / 0.39s | 71.98% / 0.32s / 0.39s |
| **Qwen3.8-27B** | `AudioMC-v2` (179) | 50.00% / 5.31s / 13.58s | 48.32% / 2.51s / 2.81s | 46.37% / 1.60s / 1.84s | 45.53% / 0.40s / 0.49s | 45.81% / 0.41s / 0.53s |
| *(ASR Cascade)* | `E-Fresh-Hold` (161) | 47.20% / 5.68s / 9.92s | 40.99% / 2.50s / 2.76s | 47.20% / 1.62s / 1.86s | 39.75% / 0.40s / 0.50s | 38.51% / 0.41s / 0.53s |
| | `BBA-50` (50) | 100.00% / 2.05s / 4.87s | 98.00% / 2.36s / 2.73s | 98.00% / 1.58s / 1.73s | **100.00%** / 0.39s / 0.43s | **100.00%** / 0.40s / 0.43s |
| | `Scheme-B` (389) | 63.50% / 2.46s / 5.68s | 60.67% / 2.34s / 2.73s | 59.90% / 1.57s / 1.78s | 58.10% / 0.37s / 0.46s | 56.30% / 0.38s / 0.46s |

---

## 4. Objective Analysis & Honest Boundaries

1. **`Think-First` cuts tail latency; its accuracy effect is small and depends on the model**:
   - On `Realtime1-Mini`, **`Think-First · 240`** achieves **72.78% accuracy (+1.73 pp over Native)** while cutting p90 first-audio latency **2.4×** (`3.05s → 1.29s`), with **5.77%** premature claims and **0.00%** truncation.
   - On `Qwen3.8-27B`, **`Think-First · 120`** cuts p90 latency **4.6×** (`8.32s → 1.81s`) with **0.00%** truncation, but scores 2.76 pp below Native, and the controlled evaluation found frequent simulated playback stalls at this setting. **`Think-First · 240`** cuts p90 **3.0×** (`8.32s → 2.76s`) and is the setting used in `configs/eval/`.
2. **`Speak-First` hits sub-400 ms TTFA, with clear zero-training trade-offs**:
   - Cuts first-audio p50/p90 down to **`0.38s / 0.53s`** (`Realtime1-Mini`) and **`0.39s / 0.47s`** (`Qwen3.8-27B`) — up to **6.7×–14.2× faster** on long multi-step queries, with **0.00% opener truncation** and **0.00% opener-only stalls**.
   - **Trade-off**: Because the base models were not trained with *Think-Incomplete SFT*, opening before any reasoning reduces 779-item accuracy by **3.8–6.4 pp** (concentrated on multiple-choice audio `AudioMC-v2`), increases premature-claim rate (`19–36%`), and delays the first *substantive* clause to `~3.3–3.4s` while the opener plays. This aligns with the accuracy trade-off reported in StepFun's own `MPS-spkfirst` evaluations.
3. **Native Audio LLM vs. ASR + Text Cascade**:
   - Direct acoustic encoding gives `Realtime1-Mini` a **+16.2 pp** advantage on audio-native benchmarks (`AudioMC-v2` / `E-Fresh-Hold`) and **1.7× faster** `Think-First` latency; on pure text-extractable logic (`BBA-50`), `Qwen3.8-27B` reaches **98–100%**.
4. **Short queries (`Scheme-B`)**:
   - When `Realtime1-Mini` thinks for only ~45 tokens (`Native` 0.47s), `Think-First` adds ~0.04–0.06s overhead (`0.51–0.53s`), whereas `Speak-First` still speeds it up (`0.32s`).

### Recommended Mode by Scenario

| Scenario | Recommended Brain | Why |
| :--- | :--- | :--- |
| **Default voice companion (best accuracy + smooth pacing)** | `realtime1_tws` (`Think-First · 240`) | Highest accuracy in the 779-item preview (**72.78%**), 2.4× faster p90 than Native, 5.77% premature rate, 0.00% truncation. In live full-duplex tests it gave no clear interruption gain over Native, because serial replies on this model are already fast. |
| **Ultra-low TTFA / instant conversational responsiveness** | `realtime1_tws_spkfirst` or `qwen38_tws_spkfirst` | Sub-400 ms first audio (`0.38–0.40s` p50), natural dynamic opener (zero canned scripts), 0.00% opener truncation. |
| **Text-heavy / strong coding & logic on existing vLLM stack** | `qwen38_tws` with `first_think_tokens: 240` and `think_first_tokens: 320` (`Think-First · 240`). The shipped file uses 120/180, so change both keys: 240 alone fails the `first_think_tokens <= think_first_tokens` check at load. The evaluated TF-240 brain is [`configs/eval/live_fdb_v1/brains/q38_tf240.yaml`](../configs/eval/live_fdb_v1/brains/q38_tf240.yaml) | Reuses standard `Qwen3.8-27B` vLLM server with zero extra VRAM; 3.0× faster p90 than Native and 98% BBA-50. 120 is faster but caused frequent playback stalls in controlled tests. |
| **Offline accuracy baseline / zero speculative speech** | `realtime1` or `qwen38` (`Native`) | Pure single-stream think-then-speak (or non-thinking fast reply on `qwen38`). |

---

## 5. Quick Start (Local Deployment)

1. **Start the local model server(s)** (pure open-source `vLLM` / `vLLM-Omni`):
   ```bash
   # Native Audio LLM (fishaudio/realtime1-mini-thinker on vLLM-Omni, --reasoning-parser qwen3 enabled by default)
   GPU=0 PORT=18883 scripts/serve_realtime1_thinker.sh

   # Text Cascade LLM (Qwen3.8-27B on vLLM)
   GPU=0 PORT=18882 MODEL=Qwen/Qwen3.8-27B-FP8 SERVED_NAME=qwen3.8-27b scripts/serve_local_llm.sh
   ```
2. **Launch with the live-switchable TWS profile**:
   ```bash
   DEPLOY_DEFAULT_BRAIN=realtime1_tws python -m alicization.cli serve \
     --config configs/pipeline/deploy_v28_tws.yaml --host 0.0.0.0 --port 18880
   ```
   Switch freely among all 6 brains (`qwen38`, `qwen38_tws`, `qwen38_tws_spkfirst`, `realtime1`, `realtime1_tws`, `realtime1_tws_spkfirst`) from the Web UI brain selector.
