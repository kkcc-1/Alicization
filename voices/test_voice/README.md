# Default Test Reference Voice (`test_voice`)

> **NOTICE — NON-COMMERCIAL TESTING ONLY**
>
> All audio samples in this directory (`ref.wav`, `zh/ref.wav`, `en/ref.wav`, and their corresponding `ref.txt` transcripts) are sourced from the internet and are provided **strictly for testing and non-commercial evaluation purposes only**.
>
> **Do NOT use these audio files for any commercial purpose.**

## Directory Layout

- `ref.wav` / `ref.txt` — Default Japanese reference clip
- `zh/ref.wav` / `zh/ref.txt` — Default Chinese reference clip
- `en/ref.wav` / `en/ref.txt` — Default English reference clip

## Open-Source Ready-to-Use Voice Included

If you need an **open-source, directly usable (including commercial use)** English reference voice right out of the box, use the bundled **Customer-Service Default Voice** at [`../alice_ljspeech_cc0/en/`](../alice_ljspeech_cc0/en/PROVENANCE.md) (**LJSpeech v1.1, Public Domain / CC0**).

## Using Your Own Voice

For production, redistribution, or custom character deployments, replace this folder with your own properly authorized 5–15 second clean speech clips (`ref.wav` + exact `ref.txt`), or point the environment variables below at your own directory:

```bash
TTS_VOICE_DIR=/path/to/your_voice
TTS_ZH_VOICE_DIR=/path/to/your_voice/zh
TTS_EN_VOICE_DIR=/path/to/your_voice/en
```

You can also upload and switch custom reference voices directly in the web UI via **Settings → Voice → Upload / Manage** (when `tts.custom_dir` is enabled).
