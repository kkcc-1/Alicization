# 纯 Training-Free 边想边说（Think-While-Speaking）

<p align="right">
  <a href="../README_ZH.md">← 返回 README</a> · <a href="THINK_WHILE_SPEAKING.md">English</a>
</p>

**ALICE** 现已在本地纯开源推理框架（`vLLM` 与 `vLLM-Omni`）上实现 **纯 Training-Free 边想边说（TWS）**——**零权重微调、零额外显存、零定制引擎补丁**。单个本地推理模型复用同一份 KV Prefix Cache，在后台持续运行 **思考流（Formulation, `F`）** 生成 `<think>…</think>` 的同时，按节拍分叉出 **说话流（Articulation, `A`）** 实时送入 Alice-TTS 播报，大幅缩短复杂推理题的开口静默等待。

![纯 Training-Free 边想边说双流时序对比图：Native、Think-First 与 Speak-First](assets/tws/tws-timeline.svg)

---

## 一、两套本地架构 × 三种实时可切换模式

同一架构下的三种模式完全共用同一个本地推理进程（零重复占卡），使用 [`configs/pipeline/deploy_v28_tws.yaml`](../configs/pipeline/deploy_v28_tws.yaml) 即可在网页端实时切换全部 6 个脑：

| 架构 | 本地纯开源栈 | 原生单流（Native） | 先想边说（Think-First） | 先开口（Speak-First） |
| :--- | :--- | :--- | :--- | :--- |
| **原生 Audio LLM** | `fishaudio/realtime1-mini-thinker` + `vLLM-Omni`（`/v1/chat/completions`、原始 16 kHz 语音直入、`--reasoning-parser qwen3`、`--tool-call-parser qwen3_coder`、MTP=3、APC） | `realtime1`（[配置](../configs/pipeline/brains/b5_realtime1_thinker.yaml)） | `realtime1_tws`（[配置](../configs/pipeline/brains/b5_realtime1_thinker_tws.yaml)） | `realtime1_tws_spkfirst`（[配置](../configs/pipeline/brains/b5_realtime1_thinker_tws_spkfirst.yaml)） |
| **ASR + 文本级联** | `Qwen3-ASR-1.7B` → `Qwen3.8-27B` + `vLLM`（`/v1/completions` + APC） | `qwen38`（[配置](../configs/pipeline/brains/b2_local_qwen38.yaml)） | `qwen38_tws`（[配置](../configs/pipeline/brains/b2_local_qwen38_tws.yaml)） | `qwen38_tws_spkfirst`（[配置](../configs/pipeline/brains/b2_local_qwen38_tws_spkfirst.yaml)） |

---

## 二、核心方案设计（零训练如何稳跑双流）

1. **单模型原位共享 KV Prefix Cache（零额外显存）**
   - **思考流 `F`** 从头到尾连续流式推理 `<think>…</think>`，不打断推理链条。
   - **说话流 `A`** 复用当前已完成的思考前缀和已播出口语文本（`said_prefix`），分叉出下一句简短自然的口语片段。
   - 在 `vLLM-Omni`（`vllm_omni_chat`）上采用 **方式 A（`inline_think`）**：末轮 assistant 原位闭合 `<think>…</think>\n\n{spoken}` 并传 `continue_final_message: true`、`add_generation_prompt: false`、`enable_thinking: false`，既避免 Jinja 模板剥离历史 `<think>`，又确保 Qwen3 解析器在 vLLM 0.32 与 0.35+ 均直接以正文态输出。
   - 简单短思考题若在首段门槛前自然输出 `</think>`，引擎直接走 **零 RTT 直通（Path A）**，无需多发二次请求。

2. **播音水位门（`τ`）与思考节拍双门控**
   - 前端 AudioWorklet 每 ~100 ms 上报 44.1 kHz 精确渲染采样点 `rendered_samples`，调度器实时算出未播缓冲 `unplayed_s`，仅当 `unplayed_s <= τ`（`tau_auto` 自动贴合实测首块 LLM + TTS 耗时）**且** `F` 推进到新的完整句思考边界时才触发下一次 `A` 分叉。

3. **两种可切换开口策略**
   - **`Think-First`（先想一小段再边想边说，主力推荐）**：等 `F` 思考过 120 或 240 token 并落到句末后再开口，只播报已经想清楚的结论，在大幅砍掉长尾等待的同时保住（甚至反超）Native 准确率。
   - **`Speak-First`（MPS v2 + A2 动态先开口，极致首音）**：收到问题 `t = 0` 瞬间并发让模型动态生成一句贴合语境的开场短句（**绝非写死固定话术**）；通过 **20 token 软上限 + 12 token 标点宽限窗** 与 **A2 无标点防硬切保护**（绝不把无标点半截词送进 TTS，将开场白截断率从 ~13% 压到 **0.00%**、仅开场白卡停率压到 **0.00%**），并在中段/终态加入防跑偏纠偏指令，发现开场白方向有偏差时立刻转口。

4. **口语清洗、工具安全边界与全双工毫秒级打断**
   - **Stage A+ 三态断句与口语管线**：精确保护小数（`3.14`）、千分位（`3,000`）、时间（`12:30`）、网址（`https://…`）、头衔缩写（`Dr.`）及成对引号/Markdown，全量达成 **0.00 条/百轮 Markdown 泄露** 与 **0 控制标记泄露**。
   - **严格工具边界**：开场白与思考中 `A` 严禁触发或播报 `<tool_call>`；仅在 `</think>` 闭合后放开结构化工具调用。
   - **毫秒级全双工打断**：用户插话瞬间中止在途 `F`/`A` HTTP 流（活跃打断耗时 **0.4–0.6 ms**），清空未播 TTS 队列，并按实际听到的采样点截断对话历史，在送模型的上下文末尾追加 ` [interrupted by user]` 避免失忆或跨语串戏。

---

## 三、全量 779 题锁定评测与 12 轮全双工 E2E 实测结果

以下数据全部在同一代码版本（`f2adb0a`）、纯开源推理引擎（8× NVIDIA B200）上同口径实测，覆盖 **4 个永久锁定子集**（`AudioMC-v2` 179×2 + `Scheme-B` 389 + `BBA-50` 50×2 + `E-Fresh-Hold` 161 = **每模式 1,008 次正式推理**，外加每 TWS 模式 **12 轮正常/打断全双工 E2E**），由同一冻结 Judge（OpenRouter `deepseek-v4.1-flash`）打分。

> 所有模式（含 `Native`）的**首音延迟**均按完全一致口径计入首块模拟 TTS 缓冲（`+0.15s`）；**实质首句 p50** 指首次说出基于思考的实质性内容耗时（不含动态开场白）。下表已剔除所有历史失败方案，仅展示每套架构干净的 **Native / Think-First / Speak-First** 三范式同口径对比。

[![全量 779 题同口径评测汇总表（Realtime1-Mini 与 Qwen3.8-27B）](assets/tws/tws-benchmark-table.png)](assets/tws/tws-benchmark-table.png)

[![准确率 vs 首音延迟帕累托图与分套件加速比可视化](assets/tws/tws-latency-accuracy.svg)](assets/tws/tws-latency-accuracy.svg)

### 3.1 全量 779 题与全双工 E2E 总表

#### A 组 · 原生 Audio LLM（`fishaudio/realtime1-mini-thinker` · `vLLM-Omni`，MTP=3，APC）

| 模式 | 锁定综合分 ↑ | 779 题准确率 ↑ | 首音 p50 ↓ | 首音 p90 ↓ | 实质首句 p50 ↓ | 390 题抢答率 ↓ | 截断（开场 / C1）↓ | 活跃打断最大耗时 ↓ | E2E 追问通过 | 标记泄露 / v2 MD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native** *（参考基线）* | — | 71.05% | 1.353s | 3.053s | 1.353s | — | — | — | — | 0 / 0.00 |
| **Think-First · 240** *（主力推荐）* | **78.08** | **72.78%** | 0.926s | 1.286s | 0.926s | **5.77%** | — / **0.00%** | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Think-First · 120** | 75.84 | 69.90% | 0.771s | 1.072s | **0.771s** | 12.31% | — / 0.18% | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Speak-First · 240** *（MPS v2+A2）* | 71.04 | 66.75% | 0.383s | 0.532s | 3.354s | 34.74% | **0.00%** / 0.17% | 0.0 ms† | 6/6 | 0 / 0.00 |
| **Speak-First · 120** *（MPS v2+A2）* | 71.03 | 67.27% | **0.381s** | **0.531s** | 3.337s | 36.02% | **0.00%** / 0.16% | 0.0 ms† | 6/6 | 0 / 0.00 |

#### B 组 · ASR + 文本级联（`Qwen3-ASR-1.7B` → `Qwen3.8-27B-FP8` · `vLLM`，APC）

| 模式 | 锁定综合分 ↑ | 779 题准确率 ↑ | 首音 p50 ↓ | 首音 p90 ↓ | 实质首句 p50 ↓ | 390 题抢答率 ↓ | 截断（开场 / C1）↓ | 活跃打断最大耗时 ↓ | E2E 追问通过 | 标记泄露 / v2 MD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native** *（参考基线）* | — | **59.37%** | 3.755s | 8.319s | 3.755s | — | — | — | — | 0 / 0.00 |
| **Think-First · 240** | 57.78 | 56.16% | 2.411s | 2.755s | 2.411s | **11.02%** | — / **0.00%** | 0.6 ms | 6/6 | 0 / 0.00 |
| **Think-First · 120** *（均衡推荐）* | 61.83 | 56.61% | 1.586s | 1.810s | **1.586s** | 16.54% | — / **0.00%** | 0.6 ms | 6/6 | 0 / 0.00 |
| **Speak-First · 240** *（MPS v2+A2）* | **67.30** | 54.11% | **0.386s** | **0.472s** | 3.445s | 19.36% | **0.00% / 0.00%** | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Speak-First · 120** *（MPS v2+A2）* | 66.45 | 53.02% | 0.396s | 0.486s | 3.401s | 20.00% | **0.00% / 0.00%** | 0.5 ms | 6/6 | 0 / 0.00 |

> † 透明说明：在 B200 + MTP=3 上，RT1 `Speak-First` 约 2 秒的动态开场白还没播完时，后台 725–792 token 思考与终态回复已全部生成完毕（早于 3.78s 的 E2E 打断触发点），因此 6 次打断均落在纯播音阶段（`0.0 ms`、6/6 巴黎追问全过）；同一 `vLLM-Omni` 引擎的活跃生成中打断耗时已在 `Think-First` 上实测为 **0.4 ms**。

### 3.2 四子集细分成绩（准确率 / 首音 p50 / 首音 p90）

| 架构 | 子集（题数） | Native（准 / p50 / p90） | Think-First · 240 | Think-First · 120 | Speak-First · 240 | Speak-First · 120 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Realtime1-Mini** | `AudioMC-v2` (179) | 58.10% / 3.00s / 6.74s | 56.70% / 1.51s / 1.78s | 57.54% / 1.06s / 1.32s | 47.49% / 0.45s / 0.65s | 50.28% / 0.45s / 0.65s |
| *（Audio LLM）* | `E-Fresh-Hold` (161) | 64.60% / 1.77s / 4.93s | **72.05%** / 1.29s / 1.83s | 63.35% / 1.03s / 1.40s | 67.08% / 0.47s / 0.79s | 65.84% / 0.46s / 0.78s |
| | `BBA-50` (50) | 99.00% / 0.94s / 1.87s | **99.00%** / 0.91s / 1.29s | 91.00% / 0.81s / 0.94s | 96.00% / 0.33s / 0.38s | 96.00% / 0.33s / 0.39s |
| | `Scheme-B` (389) | 76.09% / 0.47s / 0.73s | **77.12%** / 0.51s / 0.83s | 75.58% / 0.53s / 0.84s | 71.72% / 0.32s / 0.39s | 71.98% / 0.32s / 0.39s |
| **Qwen3.8-27B** | `AudioMC-v2` (179) | 50.00% / 5.31s / 13.58s | 48.32% / 2.51s / 2.81s | 46.37% / 1.60s / 1.84s | 45.53% / 0.40s / 0.49s | 45.81% / 0.41s / 0.53s |
| *（ASR 级联）* | `E-Fresh-Hold` (161) | 47.20% / 5.68s / 9.92s | 40.99% / 2.50s / 2.76s | 47.20% / 1.62s / 1.86s | 39.75% / 0.40s / 0.50s | 38.51% / 0.41s / 0.53s |
| | `BBA-50` (50) | 100.00% / 2.05s / 4.87s | 98.00% / 2.36s / 2.73s | 98.00% / 1.58s / 1.73s | **100.00%** / 0.39s / 0.43s | **100.00%** / 0.40s / 0.43s |
| | `Scheme-B` (389) | 63.50% / 2.46s / 5.68s | 60.67% / 2.34s / 2.73s | 59.90% / 1.57s / 1.78s | 58.10% / 0.37s / 0.46s | 56.30% / 0.38s / 0.46s |

---

## 四、客观综合分析与真实边界（不夸大不隐瞒）

1. **`Think-First` 是零训练下综合收益最稳的主力模式**：
   - `Realtime1-Mini` 上 **`Think-First · 240`** 准确率达 **72.78%（反超 Native +1.73pp）**，其中 `BBA-50` **99.00%**、`E-Fresh-Hold` **72.05%**（高出 Native +7.45pp），首音 p90 从 `3.05s` 压到 **`1.29s`（快 2.4×）**，抢答率仅 **5.77%**、截断 **0.00%**。
   - `Qwen3.8-27B` 上 **`Think-First · 120`** 将首音 p90 从 `8.32s` 压到 **`1.81s`（快 4.6×）**，截断严格 **0.00%**。
2. **`Speak-First` 首音压进 400 ms 内，但存在零训练固有权衡**：
   - 双架构首音 p50/p90 全面压到 **`0.38s / 0.53s`**（RT1）与 **`0.39s / 0.47s`**（Qwen3.8），长推理题加速 **6.7×–14.2×**，且开场白截断 **0.00%**、仅开场白卡停 **0.00%**，`BBA-50` 仍达 **96–100%**。
   - **真实代价**：由于底座未经专门的 *Think-Incomplete SFT* 对齐，在 0 思考时提前开口会使 779 题总准确率下降 **3.8–6.4 pp**（主要集中在多选听力题 `AudioMC-v2`）、抢答率升至 **19–36%**，且实质首句要等 ~2 秒动态开场白播完（`~3.3–3.4s`）。这与阶跃 `MPS-spkfirst` 论文汇报的精度权衡一致。
3. **原生 Audio LLM vs ASR 文本级联**：
   - 原生听觉编码让 `Realtime1-Mini` 在语音理解类评测中领先级联版 **+16.2 pp** 且快 **1.7×**；而在纯文本可提取的逻辑题（`BBA-50`）上，`Qwen3.8-27B` 同样具备 **98–100%** 的顶尖推理能力。
4. **超短思考题（`Scheme-B`）**：
   - `Realtime1-Mini` 面对 `Scheme-B` 中位仅需 45 token 思考（Native `0.47s`），`Think-First` 与之基本持平（`0.51–0.53s`），`Speak-First` 可进一步压到 `0.32s`。

### 分场景选型推荐

| 使用场景 | 推荐脑配置 | 推荐理由 |
| :--- | :--- | :--- |
| **默认主力语音陪伴（精度与流畅度兼顾）** | `realtime1_tws`（`Think-First · 240`） | 准确率最高（**72.78%**），p90 快 2.4×，抢答仅 5.77%，0 截断。 |
| **追求极致秒开口、强实时对话体验** | `realtime1_tws_spkfirst` 或 `qwen38_tws_spkfirst` | 首音 **0.38–0.40s**，模型动态自然接话（无写死套话），0% 开场截断。 |
| **已有本地 Qwen3.8 vLLM 栈 / 偏重文本逻辑** | `qwen38_tws`（`Think-First · 120`） | 复用原 vLLM 服务零额外显存，p90 快 4.6×，`BBA-50` 98%。 |
| **纯单流参考 / 不做中途播报** | `realtime1` 或 `qwen38`（`Native`） | 标准单流先想后说（或 `qwen38` 关思考快答）。 |

---

## 五、快速启动

```bash
# 1. 启动本地纯开源模型服务（默认已开启 --reasoning-parser qwen3 与 --tool-call-parser qwen3_coder）
GPU=0 PORT=18883 scripts/serve_realtime1_thinker.sh
GPU=0 PORT=18882 MODEL=Qwen/Qwen3.8-27B-FP8 SERVED_NAME=qwen3.8-27b scripts/serve_local_llm.sh

# 2. 使用支持 6 脑实时切换的 TWS 配置启动服务
DEPLOY_DEFAULT_BRAIN=realtime1_tws python -m alicization.cli serve \
  --config configs/pipeline/deploy_v28_tws.yaml --host 0.0.0.0 --port 18880
```

启动后可在网页端脑选择器自由切换全部 6 个脑：`qwen38`、`qwen38_tws`、`qwen38_tws_spkfirst`、`realtime1`、`realtime1_tws`、`realtime1_tws_spkfirst`。
