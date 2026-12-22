# 第三方声明（ALICE 桌面端）

ALICE 桌面端本身**尚未选择开源许可证**（`package.json` 里是 `UNLICENSED`）。下面列出安装包里包含的、或程序运行时会下载的第三方内容及其许可证。

## 参考音频

用户选择「使用预设音色开启语音」后，桌面 Live 首次启动时从项目的 [test_voice](https://github.com/kkcc-1/Alicization/tree/e4492ba0600de2e85f9f21678b88cdd3fba3c3d5/voices/test_voice) 取得中、英、日三套参考音频和文本，按 live-voices.json 校验。仅限非商业测试。[参考音频来源和限制](https://github.com/kkcc-1/Alicization/blob/e4492ba0600de2e85f9f21678b88cdd3fba3c3d5/voices/test_voice/README.md)。源目录注明这些片段取自互联网，未列出说话人授权。Fish Audio 相关代码声明与条款在 v28/third_party/fish_speech 内。

src/emotts 是项目源码，条款见包内 NOTICE 和 LICENSE-ALICE.txt。Mac 语音引擎使用 [MLX Audio](https://github.com/Blaizzy/mlx-audio)（MIT）与 [Qwen3-TTS 0.6B Base 4-bit](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit)（Apache-2.0）。

## LivLiv 2.5D 与角色

- Kujira: 上善无形, ZipZipPipe (CC BY-NC-SA 4.0); model by LivLiv
- 角色素材使用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，仅限非商业用途。模型及表情由 LivLiv 借助 AI 制作，详见包内 web/assets/kujira/LICENSE 和 credits.html。
- @livliv-dev/player 0.6.2 使用 Apache-2.0，原始 LICENSE 与 NOTICE 保留在 web/vendor/livliv。
- 桌面 ACP 适配器参考 Qwen-Live-Harness 的 Apache-2.0 实现。

## 程序依赖（随安装包分发）

| 组件 | 版本 | 许可证 |
|---|---|---|
| Electron（含 Chromium、Node.js；Chromium 的完整声明见安装目录 `LICENSES.chromium.html`） | 45.3.2 | MIT |
| electron-log | 5.4.4 | MIT |
| fflate | 0.8.3 | MIT |
| React / React DOM / scheduler | 19.3.1 / 19.3.1 / 0.28.0 | MIT |
| Radix UI（radix-ui，shadcn/ui 的底层组件）、@floating-ui/dom | 1.8.1、1.8.0 | MIT |
| shadcn/ui 组件代码（复制进 `src/renderer/src/components/ui/`） | CLI 4.23.0 | MIT |
| lucide-react | 1.72.0 | ISC |
| motion / framer-motion / motion-dom / motion-utils | 14.14.0 / 14.14.0 / 14.14.0 / 14.7.0 | MIT |
| Tailwind CSS（生成的样式）、tw-animate-css | 4.3.5、1.4.0 | MIT |
| tailwind-merge、clsx | 3.7.0、2.1.1 | MIT |
| class-variance-authority | 0.7.1 | Apache-2.0 |
| tslib | 2.9.1 | 0BSD |
| Qwen-Live-Harness（`src/main/acp/{acp-adaptor,agent-detector,redact}.ts` 部分协议与脱敏逻辑参考改写） | upstream | Apache-2.0 |

构建工具（electron-vite、Vite、TypeScript、electron-builder、ESLint、Vitest、Playwright 等）只在开发时使用，不进安装包。

## 运行时按用户选择下载的模型（不在安装包里）

ALICE Live 语音文件采用 `resources/live-models.json` 中的固定版本。手动模型目录使用 `resources/model-catalog.json`。运行时使用 uv、CPython 和 `resources/live-requirements.txt` 中列出的依赖。

macOS 本机 Live 使用 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 加载 [SenseVoice Small](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17)，并使用 [MLX Audio](https://github.com/Blaizzy/mlx-audio) 和 [Qwen3-TTS 0.6B Base](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit) 合成本机语音。语音识别模型及上游 LICENSE 在启动时按 `live-mac-models.json` 下载，另使用 Silero VAD 和 Smart Turn。请查阅[上游模型条款](https://github.com/modelscope/FunASR#license)。运行依赖见 `live-mac-requirements.txt`。

Built with Fish Audio。参见包内 v28/third_party/fish_speech。项目的 [Alice-Live](https://huggingface.co/kkcc-x/Alice-Live) 提供三语适配器和情感模型。参考音频仅限非商业测试，见上方说明。

| 模型 | 许可证 |
|---|---|
| Silero VAD（ONNX，istupakov/silero-vad-onnx） | MIT |
| Smart Turn v3.2（pipecat-ai/smart-turn-v3） | BSD-2-Clause |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | MIT |
| Qwen3-ASR 0.6B / 1.7B | Apache-2.0 |
| Qwen3 4B / 8B / 14B（官方 GGUF） | Apache-2.0 |
| Qwen3.8-27B（Unsloth 社区 GGUF） | Apache-2.0。[原模型](https://huggingface.co/Qwen/Qwen3.8-27B)、[量化文件](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) |
| Fish Audio S2-Pro（TTS 底座和编解码器） | **Fish Audio Research License**（[非商用研究许可](https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md)） |
| Alice-TTS（S2-Pro 的衍生模型，LoRA） | **Fish Audio Research License**；Built with Fish Audio |

Fish Audio Research License 要点：只允许研究和非商业用途，商用需要另找 Fish Audio 授权；不能用它的输出训练其他基础生成模型。
