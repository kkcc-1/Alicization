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

Alice-TTS can [switch emotions mid-sentence](docs/Project-Alicization-Technical-Report.pdf#page=9), whisper, laugh or sigh. It streams speech at **44.1 kHz**. In a standalone, single-language test with a warm reference, the [first audio chunk arrived in 84 ms](docs/Project-Alicization-Technical-Report.pdf#page=9). The [Japanese](https://huggingface.co/kkcc-x/Alice-TTS), [Chinese](https://huggingface.co/kkcc-x/Alice-TTS-ZH) and [English](https://huggingface.co/kkcc-x/Alice-TTS-EN) adapters share one Fish S2-Pro base and require model access, driven automatically per clause by the [Alice-Style-Tagger](https://huggingface.co/kkcc-x/Alice-Style-Tagger) emotion & paralinguistic classifier (Apache-2.0, CPU ~29 ms).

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
  <img src="docs/assets/readme/notebook/notebook.svg" width="100%" alt="Current issue — Japanese expressive TTS works well. We’re fixing sudden shifts in timbre in Chinese and English. To-do list — Add screen and camera interaction (30% complete). Publish a benchmark for proactive, full-duplex AI companions. Release Windows and macOS clients that let users send tasks to Codex and Claude directly from either app (50% complete).">
</picture>

---

## Setup

Give your coding agent the repository URL and this request.

> Deploy https://github.com/kkcc-1/Alicization following [AGENT_GUIDE.md](AGENT_GUIDE.md). Run the preflight and default to the Full-Blood Edition; never downgrade without telling me it is not Full-Blood, explaining the trade-offs, and getting my explicit approval first. Verify the active models and a spoken reply, then give me the full Configuration Report.

**Prepare** a Linux host, Python 3.12, a compatible NVIDIA GPU (≥ 48 GB for local Qwen3.8-27B, or ≥ 24 GB with an optional DeepSeek API key), and Hugging Face access to Alice-TTS. Configure secrets locally.

**Performance note** — Your GPU can noticeably affect how quickly ALICE responds. Using a smaller or quantized model to fit available VRAM may also reduce reasoning quality. The local ALICE-Live voice benchmarks above used an [unquantized configuration](docs/Project-Alicization-Technical-Report.pdf#page=4).

**Default V28 companion (experience-first)** runs the full-stack local pipeline — **Qwen3.8-27B**, Qwen3-ASR-1.7B, trilingual Alice-TTS + [Alice-Style-Tagger](https://huggingface.co/kkcc-x/Alice-Style-Tagger), VoxTurn, EarFix, CAM++ voice-print addressee gating, overlap/repair guards, and Memory v4.1 (matching the benchmarked stack; auto-scaling precision from unquantized BF16 on ≥ 96 GB GPUs down to FP8 on 80 GB and AWQ-INT4 on 48 GB). On 24–32 GB GPUs, switch to `PROFILE=hybrid` (DeepSeek Flash API) or the 32 GB local 4B preset. Smaller ASR models can miss names and numbers, and the 4B option can struggle with multi-step requests.

[Install manually](docs/DEPLOY.md) · [Check your setup](AGENT_GUIDE.md#verify-the-running-stack) · [Use the web app](docs/DEPLOY.md#using-the-web-app)

[Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party licenses](THIRD_PARTY_NOTICES.md) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

**Built with Fish Audio** · For commercial use, replace or separately license [Alice-TTS](third_party/fish_speech/LICENSE.md), the [Kujira avatar and derived brand icons](web/assets/kujira/credits.html), the test voices and optional VoxTurn model.
