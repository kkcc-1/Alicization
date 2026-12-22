# ALICE 桌面助手 0.3.7-beta.1 · ALICE Live

[English guide](docs/windows-beta.md) · [桌面版下载](https://github.com/kkcc-1/Alicization/releases/tag/v0.3.7-beta.1) · [授权测试](docs/ALICE-Windows-Computer-Use.md)

本版面向研究与非商业测试，Windows x64 安装包未签名。请先在 PowerShell 用 `Get-FileHash` 核对下载页 SHA256SUMS.txt。安装包选 EXE，便携包需完整解压。Mac 测试包适用于 Apple 芯片和 macOS 15 及以上，临时签名，未经 Apple 公证。首次启动本机 Live 会下载约 2 GB 模型，建议预留 8 GB。使用 SenseVoice 和本机 Qwen3-TTS。点击启动按钮即选择使用三语预设。两端仅在主动启用 Live 后下载并校验原项目中英日参考音色，随回复语言切换。Mac 用户可用 `shasum -a 256` 校验下载包。

ALICE 在桌面上显示 LivLiv 2.5D 角色，把回复、提醒和任务进度放到角色身旁。首次打开先从中文、日本語、English 三个大块选择界面语言，再进入配置向导。语言选择保存在 `general.language`，后续启动不再询问，可点向导底部或设置侧栏的语言图标切换。旧配置缺少该字段时会补问一次。原有配置和语音输入、回复语言保持不变。

三种界面语言随应用离线提供，不依赖 API Key，也不会把界面文字发送到翻译服务。当前没有接入在线界面翻译，所以暂不显示「其他语言」。服务端返回的内容、原始诊断和模型目录说明可能保留来源语言。选择语言后，点「离线预览」就能试四种表情、重点标记、固定与展开，不需要账号或麦克风。

点工作台左上角的侧栏按钮，可在图标和完整菜单之间切换。侧栏会记住上次选择。悬停或用 Tab 聚焦图标可查看名称。点选项旁的圈问号查看说明，按 Esc 关闭。展开「语音链路」可查看当前模型和对应设置。

## Windows 首次使用

选择界面语言，查看本机显卡和下载量，粘贴 DeepSeek API Key，点击「使用预设音色开启语音」。准备完成后桌宠会使用麦克风。已验证的密钥保存在本机，重启后从工作台手动开启。启动失败会提示所在步骤，支持重试。也可以选「API 对话 · 免下载」直接配置文字聊天。Live 沿用「对话」中的输入语言、回复语言和情绪开关，选择「跟随服务器默认」时由服务端决定语言。

- V28 Proactive Companion 使用 Qwen3-ASR 1.7B 识别、本项目的 DeepSeek Flash 对话配置和基于 Fish S2 Pro 的 Alice-TTS。包含中日英情感语音、插话、主动对话和 E5 长期记忆。Built with Fish Audio。
- 需要支持 CUDA 13、BF16 的 NVIDIA 24 GB 级显卡。首次联网获取约 18.4 GB 模型及 Python 运行环境，建议预留 45 GB。大文件从模型仓库下载并按 SHA-256 校验，安装包不含模型权重和用户密钥。模型和参考音色供研究及非商业测试使用。
- 语音识别和合成在本机完成。转写、对话和相关记忆发给 DeepSeek，产生 API 费用。本机的 companion 目录保存会话信息和记忆。点「结束语音」关闭麦克风及服务。详见 [Windows 语音说明](docs/windows-gpu-speech.md)。

## 其他配置方式

- **只用 API**　支持 DeepSeek、OpenAI、通义百炼、火山方舟、OpenRouter、硅基流动和自定义 OpenAI 兼容接口，以及 Claude、Gemini 官方原生接口。每套配置填写 Base URL、模型 ID 和 API Key，测试成功后自动保存；Claude/Gemini 的模型 ID 按控制台填写。聊天中通过下拉框切换已保存的 API，停止旧请求并保留已完成的聊天，下一条消息携带最近十轮上下文发往所选服务。密钥由主进程使用系统加密保存，不返回界面；新地址需输入对应密钥。离开聊天页面清空记录。在连接设置中可移除保存的配置，当前正在使用的配置不受影响。
- **API 模式下的 Windows 听写**　用系统默认麦克风听写，结束后核对文字再发送。需安装 Windows 中文语音包。支持本机朗读，另设的云端语音服务仅作单项测试。全双工语音可从工作台开启 ALICE Live，也可以连接自建服务。
- **本机文本**　选择已验证的大脑，可跳过下载，稍后在模型与硬件页下载权重并试运行。语音模型选填。
- **语音对话**　在「连接服务器」填写自己部署的 ALICE 服务，测试通过后点「开始」。默认 `http://127.0.0.1:18880` 只指当前电脑。语音、翻译、情绪和主动建议的可用性随服务端配置而定。
- **桌面气泡**　优先突出原文里加粗的短语，或时间、数量和金额。译文可以展开查看原文。普通气泡约 12 秒后收起，固定后继续更新。提醒、任务或错误会替换已固定的回复。关闭「对话 → 情绪语音与表情」可停止随语音切换表情。
- **语音操作电脑**　Windows 本机 Live 专用。登录官方 Codex CLI，在「本机代理」添加目录、授权本机 Live，打开 Codex 和「Codex 语音操作电脑」。说「帮我操作电脑，在计算器里点击七乘八等于，读出显示的数字」。每次任务先核对本机确认卡片，Codex 还可能请求访问单个应用。屏幕和操作内容可能发给模型，操作不限于工作区。排队后请等结果通知，关闭代理不能撤销已经发生的操作。支持 `codex queue` 的 CLI 和电脑操作权限缺一不可。
- **本机代理**　默认关闭。在「本机代理」添加工作区并授权。Live 和外部服务器需要分别开启。优先使用 Codex app-server、Claude Code CLI 和 Antigravity ACP，需要先登录对应客户端。已授权的服务会收到工作区路径、任务事件和结果。Codex 命令只接受桌面卡片的单次批准。工作区限定启动位置，文件访问范围由代理和操作系统决定。
- **角色大小**　拖动桌面角色左上角的斜箭头，双击复原。也可以按住 Ctrl 滚动，或在「角色窗口」调节滑块。开启鼠标穿透时请用滑块。
- **Windows 更新**　仅从 GitHub Releases 手动下载，详见[更新说明](docs/windows-updates.md)。
- **扩展代理**　DeepSeek Harness 使用 `dsh acp`，腾讯 WorkBuddy Code 使用 `codebuddy --acp` 或 `cbc --acp`。两者需在终端单独安装、登录，在「本机代理」中显式开启。DeepSeek Flash 对话密钥不会传给子进程。使用 CLI 的独立账号可能计费。检测到命令仅表示程序存在。具体使用方法见 [Windows 指南](docs/windows-beta.md)。
- **电脑操作**　使用独立的 `client_tools` 协议，工具策略和本机代理授权分开配置。
- **隐私**　客户端默认关闭对话文字调试日志、日志上传和可选模型自动下载。ALICE Live 在用户点击启动后下载所需模型。客户端不内置服务密码、模型权重或代理账号。

## 角色库

工作台和「角色窗口」均可打开「角色库」。内置默认角色「大飞鱼」为 Kujira，另外 19 个角色可从 GitHub 按需加载。点击头像预览，点击「使用此角色」后保存在本机，可离线复用。也可导入有使用权的 `.livliv` 模型包。详见[资源与授权说明](docs/character-authoring.md)。

## 常用键

| 快捷键 | 作用 |
|---|---|
| Alt + Shift + X | 显示或隐藏角色 |
| Alt + Shift + M | 切换麦克风静音 |
| Alt + Shift + S | 打断当前回复 |

Windows 默认快捷键被占用时，程序会尝试临时加上 Ctrl，每四秒重试原组合键。实际可用的组合键可在快捷键设置或托盘查看。自定义快捷键不会被替换。托盘可以恢复角色、打开设置或完全退出。Windows 内部预览包默认不签名。发布构建需配置受信任的 Windows 代码签名证书及 electron-builder 凭据，设置环境变量 `ALICE_SIGN_WINDOWS=1` 后执行 `npm run dist:win`，签名失败时构建会中止。

## 文档

API 协议参考：[Claude Messages 流式协议](https://platform.claude.com/docs/en/build-with-claude/streaming)、[Gemini GenerateContent](https://ai.google.dev/api/generate-content)。连续语音切换 API 时会停止当前录音和回复；重新开启麦克风后沿用最近已完成的聊天。

新增配置优先提供响应较快的模型，也可手填模型 ID。已有配置保留原来的选择。[OpenAI](https://developers.openai.com/api/docs/models/gpt-6-luna) 默认用 `gpt-6-luna`，[Claude](https://platform.claude.com/docs/en/models/haiku-5-5/overview) 用 `claude-haiku-5-5`，[Gemini](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) 用 `gemini-3.5-flash-lite`，[百炼](https://help.aliyun.com/zh/model-studio/models) 用 `qwen3.8-flash`，[火山方舟](https://docs.volcengine.com/docs/ark/model-list?lang=zh&redirect=1) 用 `doubao-seed-2-0-mini-260428`，[硅基流动](https://docs.siliconflow.cn/docs/api/chat-completions-post) 用 `deepseek-ai/DeepSeek-V4-Flash`。实际延迟取决于网络、服务商和负载。

对话模型的连接测试会发送一条独立的简短请求，不携带聊天记录。收到完整文字后才保存配置，显示的用时是从请求发出到第一段可见文字返回的时间。聊天和测试都请求流式回复，也能读取代理直接返回的完整 JSON。编辑时点击「放弃修改」可恢复当前配置。「从列表移除」保留当前连接和密钥，切换到其他配置后，移除的项目不会自动回来。

OpenRouter 默认 `openai/gpt-6-luna`，支持改选 Claude、Gemini 或手填平台上的其他完整 ID，保留厂商前缀及模型后缀。自定义代理可选择 OpenAI 兼容（「自定义」）、Claude 或 Gemini 协议；填写代理自己的 Base URL、密钥和模型别名，不会自动补厂商前缀或把请求转发到官方地址。需要现代 OpenAI 参数的 GPT 代理也可选择「OpenAI」后修改 Base URL。模型名按原样发送，Gemini 的模型路径会做 URL 编码。说明见 [OpenRouter 接入文档](https://openrouter.ai/docs/quickstart)。

源码内见 [Windows Computer Use 验收指南](docs/ALICE-Windows-Computer-Use.md)、[配置与诊断](docs/ai-setup.md)、[本地能力](docs/local-models.md) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。安装包内这些文件位于程序的 `resources` 目录。角色素材仅限非商业用途，详见模型许可。

## 从源代码运行

需要整个 Alicization 仓库及其 `web/` 目录。建议用 Node.js 24。在 `desktop/` 中运行以下命令。

```sh
npm ci
npm run prepare:web
npm run typecheck
npm run lint
npm test
npm run build
npm run test:e2e
```

构建时从同一仓库复制语音引擎、音频处理器、LivLiv 播放器与角色模型，生成资源校验清单。`npm run dev` 运行 Electron，`npm run dist:win` 构建 Windows x64，`npm run dist:mac` 构建 macOS 双架构。Linux 交叉打包 macOS 需要 `RCODESIGN`。自动端到端脚本使用 Linux 无头 Electron 和本地模拟服务。已安装服务端 Python 依赖时，可用 `ALICE_PYTHON=/path/to/python node test/e2e/agent-protocol.mjs` 运行真实协议往返测试。
