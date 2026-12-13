# Alicization Web Client (`web/`)

Plain ES2022 browser frontend served directly by FastAPI (`src/alicization/serving/static.py`) — no bundler, no build step, and no external CDN dependencies.

## Layout

| File(s) | Purpose |
| --- | --- |
| `index.html`, `js/main.js`, `css/main.css` | User-facing voice companion stage (LivLiv 2.5D avatar, speech controls, EN/ZH/JA switcher, settings, Live Room / OBS mode) |
| `debug.html`, `js/debug.js`, `css/debug.css` | Full-duplex diagnostic view (transcript timeline, barge-in / turn telemetry, session export) |
| `js/engine.js` | Browser audio capture/playback and WebSocket client (`alicization.v0` binary PCM + JSON control frames) |
| `js/live2d.js` | Avatar adapter (`Character`, `resolveCharacterModelUrl`) wrapping `@livliv-dev/player` |
| `js/api.js`, `js/persona-admin.js`, `js/memory.js`, `js/voice-admin.js` | Owner admin UI (personas, memory vault inspection/pin/delete, custom voice upload & warm-up) |
| `js/live-room.js`, `js/i18n.js`, `js/settings-store.js` | Live Room danmaku / OBS HUD (`?mode=live&bg=transparent&hud=clean&sub=1`), localization, local preferences |
| `worklets/capture.js`, `worklets/playback.js` | `AudioWorklet` processors (16 kHz uplink capture, 44.1 kHz PCM16 streaming downlink playback with immediate barge-in flush) |
| `vendor/livliv/` | Self-hosted `@livliv-dev/player@0.6.2` (Apache-2.0) |
| `assets/kujira/`, `assets/brand/` | Bundled `Kujira (p01)` LivLiv model and derived header/favicon icons (CC BY-NC-SA 4.0 — replace both for commercial use) |

## Verification

Open `http://127.0.0.1:18880` after starting the server (`docs/DEPLOY.md`) and verify the avatar loads cleanly with zero browser console errors, `/health` reports `ok: true`, and a spoken turn completes and interrupts cleanly.
