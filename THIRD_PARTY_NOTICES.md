# Licenses & Third-Party Notices

> **License Scope — First-Party Code (Apache-2.0), First-Party Derivative Adapters (Alice-TTS), and Third-Party Components**
>
> - **Project Alicization original source code** (`src/alicization/`, `src/emotts/`, `scripts/`, `configs/`, and original `web/` UI) is developed by `kkcc-1` and licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), `SPDX: Apache-2.0`, [`NOTICE`](NOTICE)) — **permissive and commercially usable**.
> - **First-party Alice-TTS adapters** (`kkcc-x/Alice-TTS`, `kkcc-x/Alice-TTS-ZH`, `kkcc-x/Alice-TTS-EN`) are trained by Project Alicization (`kkcc-1`) on top of upstream `fishaudio/s2-pro`; as derivative works of Fish Audio S2-Pro, they inherit the **Fish Audio Research License** (non-commercial / research use only; **Built with Fish Audio**).
> - **First-party Alice-Style-Tagger** (`kkcc-x/Alice-Style-Tagger`) is trained by Project Alicization (`kkcc-1`) on top of MIT-licensed `FacebookAI/xlm-roberta-base` and released under the **Apache License, Version 2.0** — **permissive and commercially usable** (retaining the upstream MIT notice).
> - **Third-party code, vendored modules, upstream pretrained weights, voice assets, and 2.5D character assets** strictly follow their respective original upstream licenses listed below. For commercial deployments, replace or separately license any component marked non-commercial (Fish Audio S2-Pro / Alice-TTS, Kujira `p01` + derived brand icons, optional VoxTurn, or `voices/test_voice/`).

---

## First-Party Models (Project Alicization / `kkcc-1`)

- **Alice-Style-Tagger (`kkcc-x/Alice-Style-Tagger`)**:
  First-party multilingual emotion and paralinguistic style tagger trained by Project Alicization (`kkcc-1`) on top of MIT-licensed [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) (Copyright © Facebook, Inc. / Meta Platforms, Inc.). Released under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)) — **permissive and commercially usable**.
- **Alice-TTS Adapters (`kkcc-x/Alice-TTS`, `kkcc-x/Alice-TTS-ZH`, `kkcc-x/Alice-TTS-EN`)**:
  First-party expressive TTS adapters trained by Project Alicization (`kkcc-1`) on top of Fish Audio S2-Pro. Inherit the **Fish Audio Research License** ([`third_party/fish_speech/LICENSE.md`](third_party/fish_speech/LICENSE.md)), Copyright © 39 AI, INC. for upstream Fish Audio Materials. **Research and non-commercial / personal study use only.** Commercial use requires swapping the TTS backend or obtaining a separate commercial license from Fish Audio (`https://fish.audio`, `business@fish.audio`). **Built with Fish Audio.**

---

## Third-Party Components, Upstream Base Weights & Assets

- **Upstream Fish Audio S2-Pro Base Model (`fishaudio/s2-pro`) & Vendored `third_party/fish_speech/`**:
  Licensed under the **Fish Audio Research License** ([`third_party/fish_speech/LICENSE.md`](third_party/fish_speech/LICENSE.md), [`third_party/fish_speech/NOTICE`](third_party/fish_speech/NOTICE)), Copyright © 39 AI, INC. **Research and non-commercial / personal study use only.** **Built with Fish Audio.**
- **Bundled Customer-Service Default Voice (`voices/alice_ljspeech_cc0/en/` — LJSpeech v1.1)**:
  **Public Domain (`CC0`)** — Linda Johnson, The LJ Speech Dataset v1.1 / LibriVox ([`voices/alice_ljspeech_cc0/en/PROVENANCE.md`](voices/alice_ljspeech_cc0/en/PROVENANCE.md)). Open-source and directly usable for both research and commercial deployments.
- **`web/vendor/livliv/` (`@livliv-dev/player@0.6.2`)**: Apache License 2.0 ([`web/vendor/livliv/LICENSE`](web/vendor/livliv/LICENSE), [`web/vendor/livliv/NOTICE`](web/vendor/livliv/NOTICE)).
- **`web/assets/kujira/` (`Kujira / p01`) & derived `web/assets/brand/` icons**: CC BY-NC-SA 4.0 ([`web/assets/kujira/LICENSE`](web/assets/kujira/LICENSE), [`web/assets/kujira/credits.html`](web/assets/kujira/credits.html)): *"Kujira: 上善无形, ZipZipPipe (CC BY-NC-SA 4.0); model by LivLiv"* (AI-assisted; non-commercial ShareAlike). Commercial deployments should replace both `web/assets/kujira/` and the Kujira-derived header logo/favicons in `web/assets/brand/`.
- **Optional `VoxTurn` (`AustinXiao/voxturn`)**: CC BY-NC 4.0 (non-commercial research only).
- **Placeholder Test Voice (`voices/test_voice/`)**: Non-commercial testing only ([`voices/test_voice/README.md`](voices/test_voice/README.md)); replace with `voices/alice_ljspeech_cc0/en/` or your own authorized voice for public/commercial use.
- **Other Public Upstream & Community Models**: `Qwen/Qwen3-ASR-1.7B`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.8-27B-FP8`, `Qwen/Qwen3-4B-Instruct-2507-FP8`, `unsloth/Qwen3.8-27B-NVFP4` (community quantization by Unsloth), `cyankiwi/Qwen3.8-27B-AWQ-INT4` & `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit` (community quantizations by cyankiwi), `FunAudioLLM/CosyVoice-300M` (`campplus.onnx`), `k2-fsa/sherpa-onnx` Zipformer-EN, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache-2.0); `istupakov/silero-vad-onnx`, `intfloat/multilingual-e5-small`, `FacebookAI/xlm-roberta-base` (MIT); `pipecat-ai/smart-turn-v3` (BSD-2-Clause).

**Non-Affiliation Notice**: Project Alicization, ALICE, and Alice-TTS are an independent open-source project and are not affiliated with Yandex Alice, Microsoft VibeVoice, Fish Audio (39 AI, INC.), or any commercial anime or game IP.
