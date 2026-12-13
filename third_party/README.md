# Third-Party Components

## Fish Audio Inference Subset (`third_party/fish_speech/`)

Minimal streaming inference subset of Fish Audio's `fish-speech` repository, bundled so Alice-TTS (`src/emotts/` + `src/alicization/tts/`) runs self-contained with only this repository and Hugging Face model weights (`kkcc-x/Alice-TTS*` and `fishaudio/s2-pro`).

| | |
|---|---|
| Source | https://github.com/fishaudio/fish-speech |
| Commit | `befe4001745417f8c42131739d862b8a6fdbd15a` |
| License | Fish Audio Research License (`third_party/fish_speech/LICENSE.md`, `third_party/fish_speech/NOTICE`). **Built with Fish Audio.** |
| Included | Inference-only subset under `fish_speech/`, `LICENSE.md`, `NOTICE` |
| Left out | Model weights (fetched from Hugging Face on first run), training loops, datasets, and unused utilities |

Note: `src/emotts/` and `src/alicization/tts/` are first-party Project Alicization code (`kkcc-1`, Apache-2.0); using them with Fish Audio S2-Pro or Alice-TTS weights requires complying with the Fish Audio Research License.

## Web Avatar Engine & Bundled Character (`web/vendor/livliv/` & `web/assets/kujira/`)

- **`web/vendor/livliv/`**: Unmodified `@livliv-dev/player@0.6.2` core ES modules (`index.js` + 8 chunks, zero external CDN dependencies), Apache-2.0 (`web/vendor/livliv/LICENSE`, `web/vendor/livliv/NOTICE`, `web/vendor/livliv/VERSION.txt`). Source: <https://github.com/livliv-dev/player> (`58a5a4fc6463347009382daf9aa320645f61aba2`).
- **`web/assets/kujira/` & `web/assets/brand/`**: Unmodified `Kujira (p01)` LivLiv v4 model plus Kujira-derived web header logo/favicons, CC BY-NC-SA 4.0 (`web/assets/kujira/LICENSE`, `web/assets/kujira/credits.html`). Required credit: `"Kujira: 上善无形, ZipZipPipe (CC BY-NC-SA 4.0); model by LivLiv"` (AI-assisted). Replace both directories for commercial deployments. Other LivLiv Featured Characters are governed by the LivLiv Featured Characters License 1.1 (no standalone redistribution outside LivLiv's repo/fork) and are fetched on demand via `scripts/fetch_livliv_character.py`.
