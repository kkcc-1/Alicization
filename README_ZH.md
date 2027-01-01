![Project Alicization — ALICE](docs/assets/readme/alicization-banner.webp)

<p align="center">
  <strong>ALICE</strong> 是一位全双工语音伙伴，拥有长期记忆和个人 Agent。
</p>
<p align="center">
  <a href="#部署"><img src="docs/assets/readme/navigation/setup-zh.svg" alt="开始部署"></a>
  <a href="docs/Project-Alicization-Technical-Report.pdf" title="技术报告 (PDF)"><img src="docs/assets/readme/navigation/report-zh.svg" alt="技术报告"></a>
  <a href="#情感语音"><img src="docs/assets/readme/navigation/tts.svg" alt="Alice-TTS"></a>
  <a href="AGENT_GUIDE.md"><img src="docs/assets/readme/navigation/customize-zh.svg" alt="模块定制"></a>
  <a href="README.md"><img src="docs/assets/readme/navigation/language-zh.svg" alt="English"></a>
</p>

> **2027-01-01 · 开发预览 · 电脑操作（`cua_runner`）· 分支 [`feat/alice-skydive`](https://github.com/kkcc-1/Alicization/tree/feat/alice-skydive)**
> ALICE 自己的电脑操作执行器：盯着一个窗口，每次让视觉模型给出一步操作，遇到发送、支付、删除这类动作先问你，模型说做完以后再看一次屏幕核对。目前能在脚本化的屏幕上运行。通过 Cua Driver 连接真实 macOS 窗口的链路已经写好，只在模拟驱动上测过，还没有在真实的 Mac 上跑过。它现在是一条开发用命令，尚未合入 `main`，也还没有接上语音和对话模型。
> 👉 **[查看现有内容、试用方法与已知局限 →](https://github.com/kkcc-1/Alicization/blob/feat/alice-skydive/docs/computer-use_ZH.md)**

> **2027-01-01 · 预览 · 实时画布（Live Canvas）· 分支 [`feat/alice-live-canvas`](https://github.com/kkcc-1/Alicization/tree/feat/alice-live-canvas)**
> 说一句「做几页幻灯片讲讲光合作用」，ALICE 会继续陪你聊，同时把页面一页页放到角色旁边。翻页、叫停、改内容都可以直接开口说。该功能默认关闭，尚未合入 `main`，目前只在短时真机会话里跑过。
> 👉 **[查看开启方法、设计与已知局限 →](https://github.com/kkcc-1/Alicization/blob/feat/alice-live-canvas/docs/live-canvas_ZH.md)**

> **2026-12-23 · Windows 和 macOS 桌面版公开测试 · [下载 0.3.7 Beta 1](https://github.com/kkcc-1/Alicization/releases/tag/v0.3.7-beta.1) · [上手指南](https://github.com/kkcc-1/Alicization/blob/codex/alice-desktop-beta/desktop/README.md)**
> 开启本机 Live 和 Codex 电脑操作后，ALICE 会先让你确认任务，再交给 Codex 执行。Windows x64 安装包未签名，Live 需要 24 GB 级 NVIDIA 显卡和约 45 GB 可用空间。Mac 版适用于 Apple 芯片和 macOS 15 及以上，未经 Apple 公证。请自备 DeepSeek API 密钥，对话文字会发给 DeepSeek，电脑操作授权后可能将屏幕内容发给模型。[预设音色](https://github.com/kkcc-1/Alicization/blob/e4492ba0600de2e85f9f21678b88cdd3fba3c3d5/voices/test_voice/README.md)仅供研究与非商业测试，源目录未列出说话人授权。

> **2026-12-17 · Training-Free 边想边说（Think-While-Speaking，TWS）**
> ALICE 在本地开源推理引擎上支持零训练的边想边说：单模型，不占额外显存，不需要微调。TWS 默认关闭，用 `START_TWS=1 bash scripts/deploy_rtx5090.sh start` 打开。在 Qwen3.8 级联上，Think-First 240 把实时打断判定响应从 67.5% 升到 87.0%，附和后恢复率则有所下降。Speak-First 120 中位首响 0.364–0.380 s，代价是准确率和指令格式下降。
> 👉 **[查看边想边说方案设计、完整结果与取舍 →](docs/THINK_WHILE_SPEAKING_ZH.md)**

## <picture><img src="docs/assets/readme/navigation/section-voice.svg" width="36" align="top" alt=""></picture>全场景语音系统

从桌面陪伴、直播互动到[电话客服](docs/Project-Alicization-Technical-Report.pdf#page=5)，**ALICE-Live** 都能边说边听。语音识别和轮次判断并行进行。你说「嗯嗯」，她会继续讲。你打断她，未播出的回答会被取消，对话历史只保留你听到的部分。

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/readme/voice-flow-static.png">
    <img src="docs/assets/readme/voice-flow.svg" alt="语音经识别、对话和合成后播出。轮次判断并行控制播放，后台任务和会后记忆整理异步执行。" width="780">
  </picture>
</p>

<details open>
<summary><strong>完整系统架构动画 · 技术报告图 1</strong></summary>

从底部的麦克风沿高亮路径向上看。青色是轮次控制，蓝色是文本，绿色是回复音频，紫色是后台任务。

**ALICE-Live** 用 Qwen3-ASR-1.7B 识别语音，由 Qwen3.8-27B 生成回答，再通过 Alice-TTS 流式播出。[V28 混合预设](#部署) 使用 DeepSeek Flash 生成回答，默认关闭 EarFix。

**ALICE-Omni** 在语音识别的同时，用 Qwen3-Omni 分析环境声、音乐和说话语气。在 [MMAU、MMAR 和 MMSU 三项离线评测](docs/Project-Alicization-Technical-Report.pdf#page=7)中，ALICE-Omni 的平均准确率为 **74.3%**，ALICE-Live 为 **65.5%**。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/architecture-overview.png">
  <img src="docs/assets/readme/system-flow.svg" alt="从图底部的语音输入开始，跟随并行轮次控制、记忆、工具、流式合成和虚拟形象播放的完整路径。" width="100%">
</picture>

[论文原图，第 3 页](docs/Project-Alicization-Technical-Report.pdf#page=3) · [高清静态图](docs/assets/architecture-overview.png) · [模块地图](AGENT_GUIDE.md#1-quick-module-map-where-everything-lives)

</details>

### 语音评测

在 FDB v2 的 400 场对话中，从用户说完到听见 ALICE-Live 的回答，中位耗时为 **589 毫秒**（仅统计有回复的轮次）。[技术报告表 A.2，第 18 页](docs/Project-Alicization-Technical-Report.pdf#page=18)

部分结果由我们实测，部分引自论文和模型报告。各系统评测协议有所不同，详见[表 2，第 4 页](docs/Project-Alicization-Technical-Report.pdf#page=4)和[来源与测试条件，第 19 页](docs/Project-Alicization-Technical-Report.pdf#page=19)。

[![37 种全双工及语音智能体配置对比。ALICE-Live 打断响应率为 90.5%，附和后续说率为 98.0%。](docs/assets/readme/voice-comparison.png)](docs/assets/readme/voice-comparison.png)

### 情感语音

<p align="center">
  <img src="docs/assets/readme/alice-tts-emotions.webp" width="650" alt="ALICE 的开心、悲伤、惊讶和生气四种表情。">
</p>

Alice-TTS 能[在一句话中切换情绪](docs/Project-Alicization-Technical-Report.pdf#page=9)，也能耳语、笑出声或叹气。它以 **44.1 kHz** 流式合成语音。在单语独立测试中，预热参考音频后，[首个音频块耗时 84 毫秒](docs/Project-Alicization-Technical-Report.pdf#page=9)。全部自研语音与情绪模型已统一公开在 Hugging Face 仓库 [**`kkcc-x/Alice-Live`**](https://huggingface.co/kkcc-x/Alice-Live)（免申请直接下载）：包含共用 Fish S2-Pro 底座的[日语（`tts-ja`）](https://huggingface.co/kkcc-x/Alice-Live/tree/main/tts-ja)、[中文（`tts-zh`）](https://huggingface.co/kkcc-x/Alice-Live/tree/main/tts-zh)和[英语（`tts-en`）](https://huggingface.co/kkcc-x/Alice-Live/tree/main/tts-en)适配器，以及每句自动驱动情绪与笑声/叹气标记的多语情绪打标器 [Alice-Style-Tagger（`style-tagger`）](https://huggingface.co/kkcc-x/Alice-Live/tree/main/style-tagger)（Apache-2.0，CPU 约 29 ms）。

**日语听感盲测 · 综合 MOS 3.85/5** · [另见自动评测，表 D.1](docs/Project-Alicization-Technical-Report.pdf#page=22)

[![日语盲测比较自然度、情感匹配、说话人相似度和听众偏好。Alice-TTS 综合 MOS 为 3.85。](docs/assets/readme/alice-tts-listening.png)](docs/assets/readme/alice-tts-listening.png)

## <picture><img src="docs/assets/readme/navigation/section-memory.svg" width="36" align="top" alt=""></picture>记忆系统

全双工实时语音对话无法接受动辄几百毫秒的记忆检索延迟。与通用文本记忆框架不同，ALICE 记忆系统专为**带有人物模板约束的语音伙伴**设计——在保证人设一致、减少 OOC 和按角色隔离保密记忆的前提下，将本地 CPU 检索压到 **26.5 ms**（查询阶段零大模型调用）。

「我改喝咖啡了。」下次问起你喝什么，ALICE 能找到这次更新和你当时的原话。你可以置顶一条记忆，也可以让她忘掉。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/alice-memory-architecture.png">
  <img src="docs/assets/readme/memory-flow.svg" alt="对话提交后分两路异步写入，离线整理核对原话。下次提问时，五路 CPU 检索将当前角色的证据交给对话模型。" width="100%">
</picture>

**ALICE Memory Fast** 在本地 CPU 上查询五路索引，无需调用大模型。**离线整理**在会话间隙用原始对话核对新事实，你一开口就暂停。[技术报告图 2，第 8 页](docs/Project-Alicization-Technical-Report.pdf#page=8) · [高清静态图](docs/assets/alice-memory-architecture.png)

[![ALICE Memory 保存对话原文，在会话间隙核对事实，并通过 Fast 或 Deep 两种检索方式找回相关记忆。不同角色的记忆彼此隔离。](docs/assets/readme/memory-overview.png)](docs/assets/readme/memory-overview.png)

**LoCoMo10 · CPU 单线程预热后检索中位耗时 26.5 毫秒** · 第 1–4 类共 1,540 道题 · [技术报告表 4 的 A 组，第 8 页](docs/Project-Alicization-Technical-Report.pdf#page=8)

[![ALICE Memory Fast 搭配 GPT-4o-mini 在 LoCoMo10 上的总体准确率为 77.08%，检索中位耗时为 26.5 毫秒。](docs/assets/readme/memory-retrieval.png)](docs/assets/readme/memory-retrieval.png)

## <picture><img src="docs/assets/readme/navigation/section-agent.svg" width="36" align="top" alt=""></picture>个人 Agent

「六点提醒我……还是改成七点吧。」ALICE 会等你说完再设提醒。在 [81 段工具调用测试](docs/Project-Alicization-Technical-Report.pdf#page=6)中，加入轮次控制后，违规次数从 **18 次降到 0 次**。8 次停顿测试均未提前执行写入。

<p align="center">
  <img src="docs/assets/readme/alice-agent.webp" width="760" alt="ALICE 听取请求、并行处理任务、返回结果。">
</p>

开启[后台 Agent](AGENT_GUIDE.md#recipe-g--add-a-tool-or-configure-acp-background-agents) 后，ALICE 可以把编程任务交给 Claude Code 或 Codex，继续和你聊天，等有了结果再告诉你。你可以指定工作目录并审批权限。

### 主动关怀

ALICE 遵守免打扰时段，你先开口时她会让你先说。128 次隐私测试中没有出现跨角色记忆泄漏。[技术报告表 5，第 9 页](docs/Project-Alicization-Technical-Report.pdf#page=9)

[![对比启用和关闭 ALICE 模块时的主动搭话时机、角色扮演、情感支持和隐私表现。](docs/assets/readme/companion-comparison.png)](docs/assets/readme/companion-comparison.png)

## <picture><img src="docs/assets/readme/navigation/section-notebook.svg" width="36" align="top" alt=""></picture>开发手记

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/readme/notebook/notebook-zh-mobile.svg">
  <img src="docs/assets/readme/notebook/notebook-zh.svg" width="100%" alt="现在的问题：日语情感语音已较稳定，中文和英文仍有音色跳变，正在优化。待办清单：让 ALICE 根据屏幕和摄像头画面与你互动（已完成 30%）；发布全双工主动陪伴 AI Benchmark；Windows 桌面测试版已发布，可调用本机 Agent。macOS 仍在测试。">
</picture>

---

## 部署

把仓库地址和下面这段话交给你的编程 Agent。

> 请按 [AGENT_GUIDE.md](AGENT_GUIDE.md) 部署 https://github.com/kkcc-1/Alicization 。先运行预检并默认安装满血版；如果无法安装满血版，必须先明确告知我不是满血版、列出所有降级项与影响并征得我同意后再继续。启动后请核验实际模型并测试一次语音回复，最后给我一份完整的配置报告。

**准备环境**需要 Linux、Python 3.12、兼容 NVIDIA 显卡（本地默认 Qwen3.8-27B 需 ≥ 48 GB 显存；24–32 GB 显卡可配可选 DeepSeek API Key 跑混合档），以及从 Hugging Face 下载公开模型 [`kkcc-x/Alice-Live`](https://huggingface.co/kkcc-x/Alice-Live)（免申请直接下载）与 `fishaudio/s2-pro`。请在本地配置密钥。

**请注意**，部署所用 GPU 的性能会明显影响语音交互的流畅度，因显存限制改用小模型或量化模型也可能降低推理能力。上文 ALICE-Live 的本地语音评测均采用[未量化配置](docs/Project-Alicization-Technical-Report.pdf#page=4)。

**默认 V28 陪伴版（满血体验优先）**直接启用完整主栈——本地 **Qwen3.8-27B**、Qwen3-ASR-1.7B、三语 Alice-TTS + 情绪打标器（[`kkcc-x/Alice-Live`](https://huggingface.co/kkcc-x/Alice-Live)）、VoxTurn、EarFix 专名纠错、CAM++ 声纹旁人过滤、重叠打断与回复修复、以及记忆 V4.1（与评测主配置一致，按显卡显存自动匹配 ≥ 96 GB 原生 BF16 / 80 GB FP8 / 48 GB AWQ-INT4）。24–32 GB 显存显卡可改用 `PROFILE=hybrid`（DeepSeek Flash API）或 32 GB 本地 4B 预设。小 ASR 可能听错人名和数字，4B 处理多步指令的能力也可能下降。

[手动安装](docs/DEPLOY_ZH.md) · [核验运行配置](AGENT_GUIDE.md#verify-the-running-stack) · [网页使用指南](docs/DEPLOY_ZH.md#网页使用指南)

## 引用

如果 Project Alicization 或 ALICE 对你的研究或应用有所帮助，欢迎引用我们的[技术报告](https://arxiv.org/abs/2612.28911)：

```bibtex
@misc{alicization2026,
  title         = {Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech},
  author        = {Xiangxiang Ji and Chang Zeng and Xuan Shi and Junqing Ma and Chuanbo Hua and Xuehao Yang and Jun Liu and Xiaolong Lin},
  year          = {2026},
  eprint        = {2612.28911},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.28911},
}
```

---

[Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [第三方许可](THIRD_PARTY_NOTICES.md) · [引用](CITATION.cff) · [参与贡献](CONTRIBUTING.md) · [安全](SECURITY.md)

**Built with Fish Audio** · 商用时请替换 [Alice-TTS](third_party/fish_speech/LICENSE.md)、[Kujira 角色及衍生品牌图标](web/assets/kujira/credits.html)、测试音色和可选的 VoxTurn 模型，或单独取得授权。
