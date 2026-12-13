# A.L.I.C.E. Fixed English Customer-Service Voice (`LJSpeech CC0`)

- **Source Dataset**: The LJ Speech Dataset v1.1 (`https://keithito.com/LJ-Speech-Dataset/`)
- **Speaker**: Linda Johnson (LibriVox public-domain human studio narration, US English female)
- **License**: Public Domain (`CC0`) — unrestricted redistribution and public audio hosting
- **Reference Audio**: `ref.wav` (`22,050 Hz`, 16-bit PCM mono, `7.55 s`, SHA-256 `d003373f9c769b17995cfff2a99818e720a56f3376678b27fc6c9c27539c3f75`)
- **Reference Transcript**: `ref.txt` (SHA-256 `4e0c739549d5f0c56b93880badfcf43741360cc1739c782dbeb28c3824687ddb`)
  > Printing, then, for our purpose, may be considered as the art of making books by means of movable types.
- **Measured Quality on Production Fish S2-Pro BF16 (`--base-only --fast-ar --codec-stream --compile`, 6 customer-service utterances)**:
  - Reference UTMOS22: `4.4018`
  - Fullband Synthesized UTMOS22: **`4.5204`** (min `4.4682`, std `0.0246`)
  - 8 kHz G.711 μ-law Telephony UTMOS22: **`4.4681`** (min `4.4001`, #1 among all 10 tested voices)
  - CAM++ Speaker Cosine Similarity: **`0.8848`** (min `0.8351`, #1 among all 9 open voices)
  - Natural EOS: `6/6` | Avg TTFB: `90 ms` | Avg Speaking Rate: `155 WPM` | Loudness: `-20.9 dBFS` (peak `0.699`, zero clipping)
- **TTS Attribution**: Generated speech uses Fish S2-Pro (*Built with Fish Audio*, Fish Audio Research License; generated outputs must not be used to train or distill foundation generative models).
