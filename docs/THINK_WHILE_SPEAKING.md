# Training-Free Think-While-Speaking (TWS)

<p align="right">
  <a href="../README.md">← Back to README</a> · <a href="THINK_WHILE_SPEAKING_ZH.md">中文版</a>
</p>

> **Where the numbers come from:** every result on this page comes from the controlled zero-weight-training evaluation, whose exact configurations are recorded in [`configs/eval/`](../configs/eval/README.md). The product brains in `configs/pipeline/` differ from those files in pacing, token caps, thinking mode and decoding, so numbers on your own machine will not match exactly.

**ALICE** supports pure **Training-Free Think-While-Speaking (TWS)** on standard local open-source inference engines (`vLLM` and `vLLM-Omni`) — **zero fine-tuning, zero extra VRAM, and zero custom engine patches**. A single local reasoning model shares its KV Prefix Cache across two concurrent streams: a continuous **Formulation (`F`)** thinking stream inside `<think>…</think>` and paced **Articulation (`A`)** spoken clauses streamed into Alice-TTS while reasoning continues in the background.

![Training-Free Think-While-Speaking dual-stream timeline comparing Serial-Think, Think-First 240 and Speak-First 120](assets/tws/tws-timeline.svg)

---

## 1. Two Architectures, TWS Off Plus Two TWS Tiers

Every mode shares the same underlying local model server (zero duplicate weights) and can be switched live from the Web UI selector using [`configs/pipeline/deploy_v28_tws.yaml`](../configs/pipeline/deploy_v28_tws.yaml):

| Architecture | Local Stack (100% Open-Source) | TWS off (single stream) | Think-First 240 (TWS) | Speak-First 120 (default TWS tier) |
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
   - **`Think-First`**: Waits until `F` hits a sentence boundary past `first_think_tokens` (240 in the shipped tier), then speaks only settled conclusions while continuing to reason. In the controlled evaluation it cut offline p90 onset by 28–61% while full-set accuracy stayed near Serial-Think, so treat it as a latency feature rather than an accuracy gain (section 3).
   - **`Speak-First` (MPS v2 + A2 Dynamic Opener; the default TWS tier)**: Fires a parallel model-generated opening clause immediately at `t = 0` (no hardcoded filler phrases). Uses a **20-token soft target + 12-token punctuation grace window** and an **A2 no-boundary guard** (never flushes unpunctuated stubs to TTS), paired with an anti-drift pivot rule in subsequent continuations if the opener took a wrong angle.
   - **Shipped tiers.** TWS is off by default and has two tiers. **`Speak-First · 120`** (`first_think_tokens: 120` / `think_first_tokens: 160`, the `*_tws_spkfirst` brains) is the default TWS tier. **`Think-First · 240`** (`240` / `320`, the `*_tws` brains) is the other. `Think-First · 120` and `Speak-First · 240` in the tables below are preview measurements and do not ship. Section 5 shows how to turn TWS on.

4. **Speech Cleanliness, Tool Safety & Full-Duplex Barge-In**
   - **Stage A+ 3-State Boundary & Spoken Filter**: Protects decimals (`3.14`), thousands (`3,000`), timestamps (`12:30`), URLs (`https://…`), honorifics (`Dr.`), and balanced quotes/Markdown, so these are not cut into broken spoken fragments.
   - **Strict Tool Boundary**: Speculative `opener` and mid-thought `think` calls never execute `<tool_call>` payloads; structured tool calls execute only after `</think>` closes. On Full-Duplex-Bench v3.0, Speak-First 240 still leaked tool markup into speech twice on Qwen3.8 (section 3.3).
   - **Full-Duplex Barge-In**: Interruption cancels in-flight `F`/`A` HTTP streams immediately, clears unplayed TTS buffers, and commits only the heard portion to dialogue history with a model-side ` [interrupted by user]` marker.

---

## 3. Results on Public Benchmarks

Every comparison stays inside one model family. Four modes appear in the tables:

- **No-Think**: reasoning switched off.
- **Serial-Think (TWS off)**: the model reasons first and starts speaking after `</think>`. In `configs/eval/` these are the `*_native.*` files.
- **Think-First 240** and **Speak-First 120**: the two shipped TWS tiers.

Offline onset uses a simulated playback clock (character rate, 0.15 s buffer, empty turns excluded; Qwen3.8 excludes ASR time), and a simulated stall is a playback gap over 100 ms. Live runs use real audio clocks. DeepSeek-V4.1-Flash judges the offline answers; GPT-4o labels Full-Duplex-Bench v1.5 behaviour.

[![Offline p90 onset vs. AudioMC strict pass rate, and live Full-Duplex-Bench v1.5 interruption response](assets/tws/tws-latency-accuracy.svg)](assets/tws/tws-latency-accuracy.svg)

### 3.1 Offline Audio Understanding and Reasoning (6,908 items)

BBA, AudioMC (452) and VoiceBench AlpacaEval / CommonEval / OpenBookQA (199 / 200 / 455), 2,306 items together, plus MMAR (1,000), Speech-IFEval (1,333) and Spoken-MQA (2,269), on Realtime1-Mini-Thinker, the Qwen3.8 cascade and Ming-3.0-audio-tiny:

[![Offline results: No-Think, Serial-Think, Think-First 240 and Speak-First 120 on six benchmarks for three model families](assets/tws/tws-offline-benchmarks.png)](assets/tws/tws-offline-benchmarks.png)

| Family | Mode | p90 onset (s) | Sim. stall (%) | BBA (%) | AudioMC APR | Speech-IFEval Official | Spoken-MQA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Realtime1-Mini | Serial-Think | 4.910 | 0.00 | 99.8 | 60.18 | 95.80 | 93.79 |
| | Think-First 240 | 1.938 | 2.12 | 97.7 | 57.52 | 97.75 | 93.74 |
| | Speak-First 120 | 0.506 | 2.43 | 98.0 | 53.10 | 65.72 | 93.83 |
| Qwen3.8 cascade | Serial-Think | 3.718 | 0.00 | 98.7 | 50.44 | 94.90 | 94.27 |
| | Think-First 240 | 2.214 | 2.08 | 97.8 | 49.34 | 91.97 | 94.27 |
| | Speak-First 120 | 0.489 | 1.95 | 98.5 | 40.93 | 47.71 | 94.36 |
| Ming-3.0-audio-tiny | Serial-Think | 2.926 | 0.00 | 98.0 | 25.00 | 82.30 | 91.67 |
| | Think-First 240 | 2.110 | 2.21 | 98.1 | 25.66 | 84.70 | 91.67 |
| | Speak-First 120 | 0.614 | 25.33 | 88.9 | 23.01 | 66.92 | 90.52 |

Onset and stall columns are for BBA, AudioMC and VoiceBench (2,306 items).

- **Think-First 240** trims p90 onset on BBA, AudioMC and VoiceBench by 28–61% and keeps simulated stalls near 2%. Median onset rises slightly. Full-set AudioMC APR stays near Serial-Think; on the items all four modes answered it is slightly lower, without reaching significance. On Ming and on Speech-IFEval, part of the full-set gain comes from recovering serial turns that ended empty.
- **Speak-First 120** starts speaking at a 0.364–0.380 s median, but the opener commits to an answer before reasoning settles. AudioMC APR drops (53.10 vs. 60.18 on Realtime1-Mini, 40.93 vs. 50.44 on Qwen3.8), Speech-IFEval formatting scores fall to 65.72 / 47.71 / 66.92, and Ming stalls on 25.33% of items.
- **Think-First 120** does not ship: it pushes Qwen3.8 simulated stalls to 14.48% and drops Realtime1-Mini BBA by 8.8 points.

### 3.2 Full-Duplex Interaction (Full-Duplex-Bench v1.0 / v1.5, 1,225 clips)

Live runs on the Qwen3.8 cascade (3-token MTP, plus a slower no-MTP control) and Realtime1-Mini, with stock Fish Audio S2-Pro TTS, next to simple baselines and a fixed-filler control. Sophon-Realtime v2 was evaluated live through its official voice gateway as an external reference.

[![Live Full-Duplex-Bench v1.0/v1.5, simple baselines and the fixed-filler control, and Full-Duplex-Bench v3.0 tool calling](assets/tws/tws-duplex-benchmarks.png)](assets/tws/tws-duplex-benchmarks.png)

| Deployment | Mode | v1.0 interruption onset (s) | v1.5 judged response (%) | CANDOR pause TOR (%) | Backchannel resume (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3.8 (3-token MTP) | Serial-Think | 2.40 | 67.5 | 6.9 | 94.9 |
| | Think-First 240 | 0.86 | 87.0 | 5.6 | 82.7 |
| | Speak-First 120 | 0.63 | 90.5 | 10.6 | 84.7 |
| | No-Think (control job) | 0.610 | 92.0 | 12.0 | 85.7 |
| | Think+Filler (control job) | 0.741 | 54.0 | 7.4 | 93.9 |
| Qwen3.8 (no MTP) | Serial-Think | 5.13 | 18.0 | 1.9 | 82.7 |
| | Think-First 240 | 1.43 | 80.5 | 2.8 | 73.5 |
| Realtime1-Mini | Serial-Think | 0.63 | 87.0 | 18.1 | 87.8 |
| | Think-First 240 | 0.63 | 86.5 | 18.1 | 81.6 |
| | Speak-First 120 | 0.59 | 92.0 | 14.8 | 87.8 |
| | No-Think (control job) | 0.593 | 83.0 | 21.8 | 78.6 |
| | Think+Filler (control job) | 0.704 | 48.5 | 12.5 | 78.6 |
| Sophon-Realtime v2 (reference) | official gateway | 0.66 | 72.0 | 8.8 | 82.7 |

- **Think-First 240 helps when serial reasoning is slow.** On Qwen3.8 with MTP it cuts interruption onset from 2.40 s to 0.86 s and lifts judged response from 67.5% to 87.0% (p < 10⁻⁵). Without MTP, judged response goes from 18.0% to 80.5%. Realtime1-Mini already replies fast, and there TF-240 shows no clear gain (86.5% vs. 87.0%).
- **Its cost is backchannel handling on Qwen3.8.** Backchannel resumption falls from 94.9% to 82.7%, a net loss of 12 of 98 clips (p = 0.008). The other backchannel shifts are not significant.
- **Speak-First 120** gives the highest judged response with MTP (90.5% / 92.0%), but on Qwen3.8 it takes over more often during pauses (CANDOR TOR 10.6% vs. 6.9%).
- **No-Think** on Qwen3.8 is fast (0.610 s) and reaches 92.0% judged response, not significantly above TF-240 (p = 0.087), while pause takeovers rise to 12.0%.
- **A fixed filler fails.** Speaking "Hmm, let me think about that." at every turn onset drops judged response to 54.0% on Qwen3.8 and 48.5% on Realtime1-Mini. The transcript then carries the same filler before and after the interruption on 198/200 and 200/200 clips, and `C_UNKNOWN` rises to 24.5% and 36.0%.
- Same-job Serial-Think reruns move v1.5 behaviour shares by up to about 7 points, so single-run differences of that size need caution.

### 3.3 Real-Time Tool Calling (Full-Duplex-Bench v3.0, 100 scenarios)

On this benchmark the Speak-First runs used **240**, not 120 (`first_think_tokens` = `think_first_tokens` = 240 on the TWS modes); Speak-First 120 was not run. Pass@1 is listed for three judges: DeepSeek-V4.1-Flash / GPT-4o / exact argument matching. Latencies are DeepSeek-judged medians in seconds.

| Family | Mode | Pass@1 (%) DS / G4 / Ex | First response p50 | First tool call p50 | Completion p50 |
| :--- | :--- | :---: | ---: | ---: | ---: |
| Realtime1-Mini | Serial-Think | 67 / 57 / 47 | 1.36 | 0.90 | 1.36 |
| | Think-First 240 | 67 / 57 / 47 | 1.44 | 0.93 | 1.44 |
| | Speak-First 240 | 68 / 59 / 50 | 0.88 | 1.37 | 6.00 |
| Qwen3.8 cascade | Serial-Think | 73 / 62 / 55 | 1.84 | 1.16 | 2.24 |
| | Think-First 240 | 73 / 62 / 55 | 1.84 | 1.04 | 2.08 |
| | Speak-First 240 | 71 / 61 / 52 | 0.80 | 1.97 | 5.76 |

- Think-First 240 gets the same pass/fail verdict as Serial-Think on all 100 scenarios under all three judges. Most queries here are short and finish before the first fork, so we claim no Think-First gain on this benchmark.
- Speak-First 240 answers sooner, but paired task completion is slower by +4.32 s on Realtime1-Mini and +2.88 s on Qwen3.8. Its 1–3 point Pass@1 shifts are not significant (McNemar p ≥ 0.38), and it leaked tool markup into speech twice on Qwen3.8.

### 3.4 Mechanism Checks

**Is Think-First just thinking less?** A separate serial-budget job (cold cache, the same 2,306 items) caps serial reasoning at 240 units, which gives a p90 onset close to Think-First 240's:

| Family | Serial-240 AudioMC APR (p90 onset) | Think-First 240 APR (p90 onset) | Difference [95% CI] |
| :--- | ---: | ---: | ---: |
| Realtime1-Mini | 51.33 (1.911 s) | 59.07 (1.988 s) | −7.74 [−11.73, −3.76] |
| Qwen3.8 cascade | 41.37 (2.020 s) | 49.56 (2.234 s) | −8.19 [−11.95, −4.42] |
| Ming-3.0-audio-tiny | 19.91 (2.006 s) | 23.45 (2.151 s) | −3.54 [−7.08, +0.00] |

On Ming the drop is not significant, and longer serial decoding wins there: Serial-1024 reaches 29.42 APR against 23.45 for both TF-240 and Serial-Think. Think-First 240 also generates more total units than Serial-240, so its edge reflects continued reasoning at a similar onset, not equal compute.

**Server-side KV prefix cache.** A 300-item stratified sample with an explicit cache reset before every mode measures reuse inside one mode (No-Think and Serial-Think: 0.00%). Speak-First was audited at 240.

| Family (engine block size) | Think-First 240 hit rate (%) | Speak-First 240 hit rate (%) |
| :--- | ---: | ---: |
| Realtime1-Mini (1,088 tokens) | 72.48 | 74.46 |
| Qwen3.8 (800 tokens) | 16.71 | 13.94 |
| Ming-3.0-audio-tiny (1,024 tokens) | 82.13 | 81.30 |

Qwen3.8 reads compact ASR transcripts that average 441.6 prompt tokens, below its 800-token block, so prefix reuse only starts once continuations cross a block.

---

## 4. Choosing a Mode

TWS is off by default (`START_TWS=0`). Turn it on when the backbone's serial reasoning is slow enough to hurt the conversation.

| Situation | Brain | Why, and what it costs |
| :--- | :--- | :--- |
| **Default (TWS off)** | `qwen38` (replies without reasoning) or `realtime1` (reasons, then speaks) | On a fast native-audio model such as Realtime1-Mini, Think-First 240 adds no clear live gain (86.5% vs. 87.0% judged response). |
| **Lowest first-audio latency (default TWS tier)** | `qwen38_tws_spkfirst`, `realtime1_tws_spkfirst` (Speak-First 120) | 0.364–0.380 s offline median onset and the highest live judged response. Costs: lower AudioMC APR, much lower Speech-IFEval formatting scores, more Qwen3.8 pause takeovers, frequent stalls on Ming, and slower tool completion (measured at Speak-First 240). Avoid it where formatting, consistency, pause hold or tool completion matter. |
| **Slow cascade that must keep reasoning** | `qwen38_tws` (Think-First 240; evaluated brain: [`configs/eval/live_fdb_v1/brains/q38_tf240.yaml`](../configs/eval/live_fdb_v1/brains/q38_tf240.yaml)) | Qwen3.8 interruption onset 2.40 → 0.86 s and judged response 67.5% → 87.0%. Costs: backchannel resumption 94.9% → 82.7% and more serving requests per item (2.08 on Qwen3.8). |
| **Accuracy first, offline** | serial decoding with a token cap (not a shipped brain) | When a 1–2 s longer tail wait is acceptable, capped serial decoding can beat TF-240, e.g. Ming Serial-1024 at 29.42 APR. |

---

## 5. Quick Start (Local Deployment)

**One-command local stack.** `scripts/deploy_rtx5090.sh` keeps TWS off by default (`START_TWS=0`): it starts only the plain `qwen38` brain with `deploy_v28_proactive_companion.yaml`, exactly as before. With `PROFILE=local`, `START_TWS=1` switches the default config to `deploy_v28_tws.yaml` and starts two more brain workers on the same local Qwen3.8 vLLM server, so no extra VRAM is needed:

```bash
START_TWS=1 bash scripts/deploy_rtx5090.sh start         # also: print-config | status | stop
```

- `qwen38_tws_spkfirst`: `Speak-First · 120` (120 / 160), the default brain
- `qwen38_tws`: `Think-First · 240` (240 / 320)

Set `DEPLOY_DEFAULT_BRAIN` to start on another brain, for example `DEPLOY_DEFAULT_BRAIN=qwen38`. An explicit `--config` or `$DEPLOY_CONFIG` still wins over the TWS default config. The realtime1 brains need their own vLLM-Omni server (step 1 below).

**Manual launch.**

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
   Without `DEPLOY_DEFAULT_BRAIN` the profile starts on `qwen38_tws_spkfirst`. Switch freely among all 6 brains (`qwen38`, `qwen38_tws`, `qwen38_tws_spkfirst`, `realtime1`, `realtime1_tws`, `realtime1_tws_spkfirst`) from the Web UI brain selector. Next to the model picker, the **Parallel Mind** switch offers **Sealed** (TWS off), **Chantless** (Speak-First 120) and **Quick Chant** (Think-First 240). It changes the selected model's tier without a page reload; during a conversation the change applies from the next reply. On a server started without `START_TWS=1`, the switch stays on Sealed and the two TWS tiers are greyed out.
