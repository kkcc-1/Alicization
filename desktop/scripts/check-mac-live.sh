#!/bin/bash
# Run after the first Live setup. No desktop actions, mic access or model API calls.
set -euo pipefail
[[ "$(uname -s)" == Darwin ]] || { echo 'Requires macOS.' >&2; exit 2; }
app="${1:-/Applications/ALICE.app}"
res="$app/Contents/Resources"
exe="$app/Contents/MacOS/ALICE"
[[ -x "$exe" && -r "$res/mac_speech.py" ]] || { echo 'Missing ALICE Live app.' >&2; exit 1; }
version=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$app/Contents/Info.plist")
echo "ALICE $version / macOS $(sw_vers -productVersion)"
/usr/bin/codesign --verify --deep --strict --verbose=2 "$app"
case "$(/usr/bin/file -b "$exe")" in
  *arm64*) arch=arm64 ;;
  *x86_64*) arch=x64 ;;
  *) echo 'Unknown CPU.' >&2; exit 1 ;;
esac
runtime="${ALICE_LIVE_HOME:-$HOME/Library/Application Support/ALICE/LiveRuntime-$arch}"
py="$runtime/venv/bin/python"
[[ -x "$py" ]] || { echo "Complete ALICE Live setup first. Missing $py" >&2; exit 1; }
"$py" -I -B -X utf8 - "$res" "$runtime/models" <<'PY'
import asyncio, os, sys
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
res, models = map(Path, sys.argv[1:])
sys.path[:0] = [str(res), str(res/'v28/src')]
os.chdir(res/'v28')
from mac_speech import MacVoice, SenseVoice
import desktop_live
from alicization.config import load_pipeline_config
desktop_live.configure(models, models.parent)
voice = MacVoice(load_pipeline_config(str(desktop_live.CONFIG))['tts'], models)
recognizer = SenseVoice(models/'sensevoice')
async def verify():
    await asyncio.get_running_loop().run_in_executor(voice.pool, voice.load)
    for lang, phrase, target in [('zh', '请打开计算器。', '计算器'), ('ja', '今日はいい天気ですね。', '天気'),
                                 ('en', 'Please open the calculator.', 'calculator')]:
        data = b''.join([chunk async for chunk in voice.render(phrase, lang, asyncio.Event())])
        wave = np.frombuffer(data, '<i2').astype('float32') / 32768
        text, detected = recognizer.decode(resample_poly(wave, 160, 441))
        print('Local loopback', lang, detected, text)
        if target not in text.lower():
            raise SystemExit('Check the reference voice and recognition.')
asyncio.run(verify())
PY
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
cli="$(command -v codex || true)"
if [[ -z "$cli" ]]; then
  for bundle in /Applications/Codex.app /Applications/ChatGPT.app; do
    if [[ -x "$bundle/Contents/Resources/codex-cli/bin/codex" ]]; then
      cli="$bundle/Contents/Resources/codex-cli/bin/codex"
      break
    elif [[ -x "$bundle/Contents/Resources/codex" ]]; then
      cli="$bundle/Contents/Resources/codex"
      break
    fi
  done
fi
[[ -x "$cli" ]] || { echo 'No Codex CLI detected.' >&2; exit 1; }
"$cli" --version
"$cli" queue --help >/dev/null
"$cli" login status >/dev/null 2>&1 || { echo 'Check Codex login.' >&2; exit 1; }
echo 'Local checks passed. Test the microphone, app approvals and Calculator in ALICE with Skydive installed.'
