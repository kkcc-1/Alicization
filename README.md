![Project Alicization — ALICE](docs/assets/readme/alicization-banner.webp)

<p align="center">
  <strong>ALICE</strong> is a voice companion with long-term memory and a personal agent.
</p>
<p align="center">
  <a href="#setup"><img src="docs/assets/readme/navigation/setup.svg" alt="Setup"></a>
  <a href="docs/Project-Alicization-Technical-Report.pdf" title="Technical report (PDF)"><img src="docs/assets/readme/navigation/report.svg" alt="Technical report"></a>
  <a href="#expressive-speech"><img src="docs/assets/readme/navigation/tts.svg" alt="Alice-TTS"></a>
  <a href="AGENT_GUIDE.md"><img src="docs/assets/readme/navigation/customize.svg" alt="Customize"></a>
  <a href="README_ZH.md"><img src="docs/assets/readme/navigation/language.svg" alt="Chinese"></a>
</p>

> **2027-01-01 · Development preview · Computer use (`cua_runner`) · branch [`feat/alice-skydive`](https://github.com/kkcc-1/Alicization/tree/feat/alice-skydive)**
> ALICE's own computer-use executor looks at one window, asks a vision model for one step at a time, asks you before anything that sends, pays or deletes, and checks the screen again before it calls a task done. It runs on scripted screens today. The link to a real macOS window through Cua Driver is written and tested against a stand-in, and has not been run on a real Mac. It is a development command: not in `main`, and not yet connected to voice or the conversation model.
> 👉 **[What is there, how to try it and known limits →](https://github.com/kkcc-1/Alicization/blob/feat/alice-skydive/docs/computer-use.md)**

> **2027-01-01 · Preview · Live Canvas · branch [`feat/alice-live-canvas`](https://github.com/kkcc-1/Alicization/tree/feat/alice-live-canvas)**
> Ask for slides, a diagram or a comparison table and ALICE puts the pages next to her character one at a time while you keep talking. Turn pages, stop her or ask for changes by voice. It is off by default, not yet in `main`, and has only been run in short live sessions.
> 👉 **[Setup, design and known limits →](https://github.com/kkcc-1/Alicization/blob/feat/alice-live-canvas/docs/live-canvas.md)**

> **2026-12-23 · Windows and macOS desktop beta · [Download 0.3.7 Beta 1](https://github.com/kkcc-1/Alicization/releases/tag/v0.3.7-beta.1) · [Getting started](https://github.com/kkcc-1/Alicization/blob/codex/alice-desktop-beta/desktop/docs/windows-beta.md)**
> With Live and desktop control enabled, ALICE asks for confirmation before handing a task to Codex. Windows x64 is unsigned and requires a 24 GB NVIDIA GPU and about 45 GB of storage for Live. The Apple Silicon build requires macOS 15 or later and is not notarized. DeepSeek receives conversation text through your own API key, and desktop control may share screen content with the model. The [preset voices](https://github.com/kkcc-1/Alicization/blob/e4492ba0600de2e85f9f21678b88cdd3fba3c3d5/voices/test_voice/README.md) are for research and non-commercial testing only, and the source does not document speaker consent.

> **2026-12-17 · Training-Free Think-While-Speaking (TWS)**
> ALICE thinks while she speaks on local open-source engines with one model, zero extra VRAM and no fine-tuning. TWS is off by default, and `START_TWS=1 bash scripts/deploy_rtx5090.sh start` turns it on. On the Qwen3.8 cascade, Think-First 240 raised live interruption response from 67.5% to 87.0% but lowered backchannel resumption. Speak-First 120 starts speaking at a 0.364–0.380 s median and gives up accuracy and instruction formatting.
> 👉 **[Design, full results and trade-offs →](docs/THINK_WHILE_SPEAKING.md)**

## <a name="full-duplex-voice-system"></a><picture><img src="docs/assets/readme/navigation/section-voice.svg" width="36" align="top" alt=""></picture>Full-Duplex Voice

**ALICE-Live** listens while speaking in desktop chats, live streams and [phone calls](docs/Project-Alicization-Technical-Report.pdf#page=5). Speech recognition and turn detection run in parallel. Say “mm-hmm” and she continues. Interrupt her and she stops, keeping only what you heard in the conversation history.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/readme/voice-flow-static.png">
    <img src="docs/assets/readme/voice-flow.svg" alt="Speech flows through ASR, dialogue and Alice-TTS. Turn control gates playback in parallel. Agent tasks and post-session memory updates run asynchronously." width="780">
  </picture>
</p>

<details open>
<summary><strong>Full architecture in motion · Figure 1</strong></summary>

Follow the highlights from the microphone up. Teal tracks turn control, blue follows text, green follows audio, and purple traces a background task.

**ALICE-Live** transcribes speech with Qwen3-ASR-1.7B, generates replies with Qwen3.8-27B and streams them through Alice-TTS. The [V28 hybrid preset](#setup) uses DeepSeek Flash for dialogue and leaves EarFix off.

**ALICE-Omni** runs Qwen3-Omni alongside speech recognition to pick up sounds, music and tone of voice. In [offline tests on MMAU, MMAR and MMSU](docs/Project-Alicization-Technical-Report.pdf#page=7), it averaged **74.3%** accuracy compared with **65.5%** for ALICE-Live.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/architecture-overview.png">
  <img src="docs/assets/readme/system-flow.svg" alt="Follow the full research stack from speech input at the bottom through parallel turn control, memory, tools, streaming TTS and avatar playback." width="100%">
</picture>

[Original figure, p. 3](docs/Project-Alicization-Technical-Report.pdf#page=3) · [Full resolution](docs/assets/architecture-overview.png) · [Module map](AGENT_GUIDE.md#1-quick-module-map-where-everything-lives)

</details>

### Voice benchmarks

Across 400 FDB v2 conversations, ALICE-Live took a median of **589 ms** from the end of user speech to the first audible reply, counting only turns it answered. [Table A.2, p. 18](docs/Project-Alicization-Technical-Report.pdf#page=18)

We combined our measurements with published results. Protocols vary by system. [Table 2, p. 4](docs/Project-Alicization-Technical-Report.pdf#page=4) · [Sources and protocols, p. 19](docs/Project-Alicization-Technical-Report.pdf#page=19)

[![Full-duplex and voice-agent results across 37 configurations, including ALICE-Live with 90.5% interruption response and 98.0% backchannel resumption](docs/assets/readme/voice-comparison.png)](docs/assets/readme/voice-comparison.png)

### Expressive speech

<p align="center">
  <img src="docs/assets/readme/alice-tts-emotions.webp" width="650" alt="ALICE expressing joy, sadness, surprise and anger.">
</p>

Alice-TTS can [switch emotions mid-sentence](docs/Project-Alicization-Technical-Report.pdf#page=9), whisper, laugh or sigh. It streams speech at **44.1 kHz**. In a standalone, single-language test with a warm reference, the [first audio chunk arrived in 84 ms](docs/Project-Alicization-Technical-Report.pdf#page=9). All first-party speech weights are published openly (no access approval required) in one Hugging Face repository — [**`kkcc-x/Alice-Live`**](https://huggingface.co/kkcc-x/Alice-Live): [Japanese (`tts-ja`)](https://huggingface.co/kkcc-x/Alice-Live/tree/main/tts-ja), [Chinese (`tts-zh`)](https://huggingface.co/kkcc-x/Alice-Live/tree/main/tts-zh) and [English (`tts-en`)](https://huggingface.co/kkcc-x/Alice-Live/tree/main/tts-en) adapters sharing one Fish S2-Pro base, driven automatically per clause by [Alice-Style-Tagger (`style-tagger`)](https://huggingface.co/kkcc-x/Alice-Live/tree/main/style-tagger) (Apache-2.0, CPU ~29 ms).

**Japanese listening test · 3.85/5 overall MOS** · [Separate automated evaluation, Table D.1](docs/Project-Alicization-Technical-Report.pdf#page=22)

[![Japanese listening test comparing naturalness, emotion, speaker similarity and listener preferences. Alice-TTS averaged 3.85 out of 5.](docs/assets/readme/alice-tts-listening.png)](docs/assets/readme/alice-tts-listening.png)

## <picture><img src="docs/assets/readme/navigation/section-memory.svg" width="36" align="top" alt=""></picture>Memory System

Full-duplex voice cannot wait hundreds of milliseconds for memory lookup. Unlike general-purpose text memory frameworks, ALICE Memory is built for **persona-grounded voice companions** — keeping retrieval local on CPU in **26.5 ms** (zero query-time LLM calls) while enforcing persona consistency, anti-OOC recall, and per-persona confidentiality isolation.

“I switched to coffee.” Next time you ask what you drink, ALICE finds the correction and your original words. You can pin a fact or ask her to forget it.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/alice-memory-architecture.png">
  <img src="docs/assets/readme/memory-flow.svg" alt="Committed turns feed two asynchronous writers. Dreaming checks past quotes. Five CPU retrieval channels bring evidence from the active persona to the next reply." width="100%">
</picture>

**ALICE Memory Fast** searches five local indexes on the CPU without an LLM call. **Dreaming** checks new facts against earlier conversations between sessions and pauses when you speak. [Figure 2, p. 8](docs/Project-Alicization-Technical-Report.pdf#page=8) · [Full resolution](docs/assets/alice-memory-architecture.png)

[![ALICE Memory records conversations, checks facts between sessions and retrieves evidence through Fast or Deep recall. Each persona has a separate memory vault.](docs/assets/readme/memory-overview.png)](docs/assets/readme/memory-overview.png)

**LoCoMo10 · 26.5 ms median retrieval** · One CPU thread, warm cache, 1,540 questions (categories 1–4) · [Table 4, Panel A, p. 8](docs/Project-Alicization-Technical-Report.pdf#page=8)

[![ALICE Memory Fast on LoCoMo10 with GPT-4o-mini. Overall accuracy is 77.08% and median retrieval time is 26.5 ms.](docs/assets/readme/memory-retrieval.png)](docs/assets/readme/memory-retrieval.png)

## <picture><img src="docs/assets/readme/navigation/section-agent.svg" width="36" align="top" alt=""></picture>Personal Agent

“Remind me at six… actually, make it seven.” ALICE waits for the correction before setting a reminder. In [81 tool-use clips](docs/Project-Alicization-Technical-Report.pdf#page=6), the controller cut rule violations from **18 to 0**. No write went out early in the eight pause tests.

<p align="center">
  <img src="docs/assets/readme/alice-agent.webp" width="760" alt="ALICE hears a request, works on it in parallel and reports back.">
</p>

With [background agents](AGENT_GUIDE.md#recipe-g--add-a-tool-or-configure-acp-background-agents) enabled, ALICE can hand a coding task to Claude Code or Codex and report back while you keep talking. You choose the workspace and approve permissions.

### Proactive check-ins

ALICE respects quiet hours and yields when you speak. No memories crossed between personas in 128 privacy tests. [Table 5, p. 9](docs/Project-Alicization-Technical-Report.pdf#page=9)

[![Companion evaluations with and without ALICE modules, including proactive timing, role-play, emotional support and privacy.](docs/assets/readme/companion-comparison.png)](docs/assets/readme/companion-comparison.png)

## <picture><img src="docs/assets/readme/navigation/section-notebook.svg" width="36" align="top" alt=""></picture>Project Notebook

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/readme/notebook/notebook-mobile.svg">
  <img src="docs/assets/readme/notebook/notebook.svg" width="100%" alt="Current issue — Japanese expressive TTS works well. We’re fixing sudden shifts in timbre in Chinese and English. To-do list — Add screen and camera interaction (30% complete). Publish a benchmark for proactive, full-duplex AI companions. Windows desktop beta is available with local agents. The macOS app is still in testing.">
</picture>

---

## Setup

Give your coding agent the repository URL and this request.

> Deploy https://github.com/kkcc-1/Alicization using [AGENT_GUIDE.md](AGENT_GUIDE.md). Run the preflight check and use the recommended configuration for best quality. If any downgrade is necessary, explain each change and its impact, then wait for my explicit approval. Verify the active models, test a spoken reply and give me the full configuration report.

**Prepare** a Linux host, Python 3.12, a compatible NVIDIA GPU (≥ 48 GB for local Qwen3.8-27B, or ≥ 24 GB with an optional DeepSeek API key), and Hugging Face downloads for [`kkcc-x/Alice-Live`](https://huggingface.co/kkcc-x/Alice-Live) (public, non-gated) and `fishaudio/s2-pro`. Configure secrets locally.

**Performance note** — Your GPU can noticeably affect how quickly ALICE responds. Using a smaller or quantized model to fit available VRAM may also reduce reasoning quality. The local ALICE-Live voice benchmarks above used an [unquantized configuration](docs/Project-Alicization-Technical-Report.pdf#page=4).

The **recommended V28 configuration** runs Qwen3.8-27B and Qwen3-ASR-1.7B locally in BF16 with full-precision trilingual Alice-TTS + Alice-Style-Tagger ([`kkcc-x/Alice-Live`](https://huggingface.co/kkcc-x/Alice-Live)), VoxTurn, EarFix, CAM++ speaker filtering, overlap detection, reply repair and Memory v4.1. This setup requires at least **96 GB of VRAM**.

On GPUs with less VRAM, the launcher selects a quantized 27B model (FP8 on 80 GB or AWQ-INT4 on 48 GB). For 24–32 GB, use `PROFILE=hybrid` with the DeepSeek Flash API. A local 4B model also fits on 32 GB but can struggle with multi-step requests. Smaller ASR models can miss names and numbers.

[Install manually](docs/DEPLOY.md) · [Check your setup](AGENT_GUIDE.md#verify-the-running-stack) · [Use the web app](docs/DEPLOY.md#using-the-web-app)

## Citation

If you find Project Alicization or ALICE useful in your research or applications, please cite our [technical report](https://arxiv.org/abs/2612.28911):

```bibtex
@misc{alicization2026,
  title         = {Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech},
  author        = {Xiangxiang Ji and Chang Zeng and Xuan Shi and Junqing Ma and Chuanbo Hua and Xuehao Yang and Jun Liu and Xiaolong Lin},
  year          = {2026},
  eprint        = {2612.28911},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.28911},
}
```

---

[Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party licenses](THIRD_PARTY_NOTICES.md) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

**Built with Fish Audio** · For commercial use, replace or separately license [Alice-TTS](third_party/fish_speech/LICENSE.md), the [Kujira avatar and derived brand icons](web/assets/kujira/credits.html), the test voices and optional VoxTurn model.
