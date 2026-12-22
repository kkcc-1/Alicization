# Windows 本机全双工语音

## ALICE Live · V28（默认）

Windows 0.3.1 使用 CUDA Graph 加速 Qwen3-ASR 的逐词解码，保留自动语种检测和中日英指定语言。超出静态缓存的长音频会走原版 Transformers 推理。未能启用加速时也会回退。Smart Turn 每隔约 160 ms 复查尚未说完的句子。语音合成保留 BF16 和流式解码，先预热常用提示长度，较长窗口按需加载。

选择界面语言后输入 DeepSeek API Key，再点「使用预设音色开启语音」。语音在本地识别与合成，API 会收到转写、提示词及相关对话记忆。启动完成后桌宠开始听，点「结束语音」可停止。重开应用时需要主动开启麦克风。

桌面端继承 `configs/pipeline/deploy_v28_proactive_companion.yaml`，通过 `configs/pipeline/desktop_live.yaml` 仅使用项目内的 `b3_deepseek_flash.yaml` 对话大脑。在 Windows 上使用 CUDA Qwen3-ASR 1.7B（Transformers）、Silero、CPU Smart Turn、E5 记忆、情感模型和 Alice-TTS（Fish S2 Pro、BF16、44.1 kHz 流式解码、中文日文英文 LoRA）。此配置不加载本地千问对话大模型、VoxTurn 和 EarFix。使用单独进程和带临时密码的回环服务，模型加载失败时显示错误。

首次使用需联网访问 GitHub、Python 安装源、PyPI、PyTorch、Hugging Face 及 DeepSeek。建议预留 45 GB、NVIDIA 24 GB 级显卡与支持 CUDA 13 的驱动。运行环境位于用户数据目录下的 `LiveRuntime`，可通过 `ALICE_LIVE_HOME` 指定其他目录。模型版本及 SHA-256 见 `resources/live-models.json`。会话状态与记忆位于用户数据目录下的 `companion`。请勿公开个人资料目录。

## 旧版 GPU 测试入口（仅限手工配置）

双击项目里 `desktop/release/Start-ALICE.cmd`。工作台显示 GPU 名称后，点一次「连续对话」。看到「正在听」即可自然说话。ALICE 说话时可以直接插话，单说「停一下」会停播并继续听。点「结束对话」或离开工作台会关闭麦克风。建议外放时开启系统回声消除，优先用耳机。保留了「说一轮」、听写和文字对话。

## 本机运行环境

- `release/ALICE-Duplex/win-unpacked/ALICE.exe` 是 Windows x64 客户端。两个 GPU 启动器使用同一份配置，同一时间只启动一个实例。
- `ALICE_GPU_HOME` 指向 `release/cuda`。该目录包含 Python 3.12 虚拟环境、`models/Qwen3-ASR-1.7B`、`models/Kokoro-82M-v1.1-zh`、`models/vad-silero` 和 `models/turn-smart-turn-v3`。中文合成音色为 `voices/zf_001.pt`。显卡驱动和 Python 基础安装来自本机，换机需要重建虚拟环境。
- `ALICE_USER_DATA` 指向 `release/DeepSeek-profile`。每次使用已验证的模型和地址，密钥仅由主进程读取。不要分享该目录。真实聊天会产生接口费用，语音仅在本机处理，最近至多十轮上下文以文字发送。只支持聊天，不能替用户发消息、设闹钟或预订。
- `resources/gpu-speech.py` 启动离线 GPU 推理。进入工作台预热，退出客户端释放模型。另有 `Start-ALICE-CPU.cmd` 保留最初的系统语音版本。

## 连续模式

`configs/pipeline/desk_v28_windows.yaml` 继承 V28 配置并停用参考音频加载。`resources/v28_live.py` 把仓库的 DuplexController 接到 Electron。Silero VAD 和 Smart Turn 在本机 CPU 上判断语音与句尾。音频为单声道 16 kHz 上行。Qwen3-ASR 1.7B 在 CUDA 上提前识别候选片段，续说时撤销候选，V28 确认句尾后才发文字。单段最长 30 秒。DeepSeek Flash 流式返回文本，Kokoro 在 CUDA 上按短句合成 24 kHz 音频，再转成 V28 的 44.1 kHz 下行。

麦克风持续工作。确认新语音后，控制器撤回旧回复，客户端立即断开排队的声音，并回传实际播放样本数。说话中途的大停顿可能被判成两轮。安静环境下短促的「嗯」也可能打断。Windows 版没有启用服务端的 VoxTurn、Alice-TTS 情感适配器、声纹识别、主动找人、外部工具与跨会话记忆。

界面「停声到出声」从输入末个有效 8 ms 帧结束计到输出首个有效 10 ms 帧开始，使用同一 Web Audio 时钟与 RMS 0.008 阈值。该测量覆盖本机断句、识别、网络、生成、合成和播放调度。它不覆盖物理声卡与空气传播。候选识别与断句会重叠，各阶段数字不能直接相加。首次进入的模型预热单独统计。

## 测试

- `npm run typecheck`、`npm run lint` 和 `npm test` 为本地检查。
- 真实接口验收需显式设置 `ALICE_GPU_HOME`、`ALICE_TEST_EXE`、`ALICE_TEST_PROFILE` 和 `ALICE_TEST_WAV`。仅用模拟录音。运行 `node test/e2e/gpu-duplex.mjs` 让 Chromium 以单段 PCM WAV 作为麦克风，录音应包含至少一次对助手的插话和下一次追问。脚本检查一次开启、打断、关闭与重新开启。单轮回归为 `node test/e2e/gpu-turn.mjs`。
- 本机验收材料在 `release/qa-duplex`。每次录制的两个 PCM 通道、时钟、逐轮事件与窗口帧保留在同名子目录。模拟音频没有经过物理扬声器与话筒回录。
