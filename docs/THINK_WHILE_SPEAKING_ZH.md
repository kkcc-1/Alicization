# 纯 Training-Free 边想边说（Think-While-Speaking）

<p align="right">
  <a href="../README_ZH.md">← 返回 README</a> · <a href="THINK_WHILE_SPEAKING.md">English</a>
</p>

**ALICE** 现已在本地纯开源推理框架（`vLLM` 与 `vLLM-Omni`）上实现 **纯 Training-Free 边想边说（TWS）**——**零权重微调、零额外显存、零定制引擎补丁**。单个本地推理模型复用同一份 KV Prefix Cache，在后台持续运行 **思考流（Formulation, `F`）** 生成 `<think>…</think>` 的同时，按节拍分叉出 **说话流（Articulation, `A`）** 实时送入 Alice-TTS 播报，大幅缩短复杂推理题的开口静默等待。

![纯 Training-Free 边想边说双流时序对比图：Serial-Think、Think-First 240 与 Speak-First 120](assets/tws/tws-timeline.svg)

> **数字来源**：本页所有结果都来自受控的零权重训练评测，实际运行的配置记录在 [`configs/eval/`](../configs/eval/README.md)。`configs/pipeline/` 里产品脑的节拍和 token 上限与评测配置不同，思考模式和解码参数也不一样，所以在你自己机器上跑出的数字不会完全一致。

---

## 一、两套本地架构：关闭 TWS 加两档 TWS

同一架构下的三种模式完全共用同一个本地推理进程（零重复占卡），使用 [`configs/pipeline/deploy_v28_tws.yaml`](../configs/pipeline/deploy_v28_tws.yaml) 即可在网页端实时切换全部 6 个脑：

| 架构 | 本地纯开源栈 | 关闭 TWS（单流） | 先想边说（Think-First 240） | 先开口（Speak-First 120，默认 TWS 档） |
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

2. **播音缓冲阈值（`τ`）与思考节拍双门控**
   - 前端 AudioWorklet 每 ~100 ms 上报 44.1 kHz 精确渲染采样点 `rendered_samples`，调度器实时算出未播缓冲 `unplayed_s`，仅当 `unplayed_s <= τ`（`tau_auto` 自动贴合实测首块 LLM + TTS 耗时）**且** `F` 推进到新的完整句思考边界时才触发下一次 `A` 分叉。

3. **两种可切换开口策略**
   - **`Think-First`（先想一段再边想边说）**：等 `F` 思考过 `first_think_tokens`（发布档为 240）并落到句末后再开口，只播报已经想清楚的结论。受控评测里它把离线 p90 首响压低 28–61%，全量准确率与 Serial-Think 接近，应当把它看作降延迟手段，而非提精度手段（见第三节）。
   - **`Speak-First`（MPS v2 + A2 动态先开口，默认 TWS 档）**：收到问题 `t = 0` 瞬间并发让模型动态生成一句贴合语境的开场短句（**绝非写死固定话术**）；通过 **20 token 软上限 + 12 token 标点宽限窗** 与 **A2 无标点防硬切保护**（绝不把无标点半截词送进 TTS），并在中段/终态加入防跑偏纠偏指令，发现开场白方向有偏差时立刻转口。

4. **口语清洗、工具安全边界与全双工打断**
   - **Stage A+ 三态断句与口语管线**：保护小数（`3.14`）、千分位（`3,000`）、时间（`12:30`）、网址（`https://…`）、头衔缩写（`Dr.`）及成对引号/Markdown，避免被切成残缺的口语片段。
   - **严格工具边界**：开场白与思考中的 `A` 不执行 `<tool_call>`，`</think>` 闭合后才放开结构化工具调用。在 Full-Duplex-Bench v3.0 上，Speak-First 240 在 Qwen3.8 上仍有 2 次把工具标记念了出来（见 3.3）。
   - **全双工打断**：用户插话时立即中止在途 `F`/`A` HTTP 流，清空未播 TTS 队列，并按实际听到的采样点截断对话历史，在送模型的上下文末尾追加 ` [interrupted by user]`，避免失忆或跨语串戏。

---

## 三、公开基准实测结果

所有对比都只在同一模型家族内部进行。表里出现四种模式：

- **No-Think**：关闭推理。
- **Serial-Think（TWS 关闭）**：模型先想完，`</think>` 之后才开口。对应 `configs/eval/` 里的 `*_native.*` 文件。
- **Think-First 240** 与 **Speak-First 120**：发布的两档 TWS。

离线首响用模拟播放时钟计算（按字符速率，加 0.15 s 缓冲，不计空回复，Qwen3.8 不含 ASR 耗时），播放间隙超过 100 ms 记一次模拟卡顿。实时测试用真实音频时钟。离线答案由 DeepSeek-V4.1-Flash 评判，Full-Duplex-Bench v1.5 的行为标签由 GPT-4o 给出。

[![离线 p90 首响与 AudioMC 严格通过率，以及实时 Full-Duplex-Bench v1.5 打断响应](assets/tws/tws-latency-accuracy.svg)](assets/tws/tws-latency-accuracy.svg)

### 3.1 离线音频理解与推理（6,908 题）

覆盖 BBA、AudioMC（452）和 VoiceBench AlpacaEval / CommonEval / OpenBookQA（199 / 200 / 455），三者合计 2,306 题，另有 MMAR（1,000）、Speech-IFEval（1,333）和 Spoken-MQA（2,269），在 Realtime1-Mini-Thinker、Qwen3.8 级联和 Ming-3.0-audio-tiny 三个家族上测试：

[![离线结果：三个模型家族在六个基准上的 No-Think、Serial-Think 与两档 TWS](assets/tws/tws-offline-benchmarks.png)](assets/tws/tws-offline-benchmarks.png)

| 家族 | 模式 | p90 首响（s） | 模拟卡顿（%） | BBA（%） | AudioMC APR | Speech-IFEval Official | Spoken-MQA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Realtime1-Mini | Serial-Think | 4.910 | 0.00 | 99.8 | 60.18 | 95.80 | 93.79 |
| | Think-First 240 | 1.938 | 2.12 | 97.7 | 57.52 | 97.75 | 93.74 |
| | Speak-First 120 | 0.506 | 2.43 | 98.0 | 53.10 | 65.72 | 93.83 |
| Qwen3.8 级联 | Serial-Think | 3.718 | 0.00 | 98.7 | 50.44 | 94.90 | 94.27 |
| | Think-First 240 | 2.214 | 2.08 | 97.8 | 49.34 | 91.97 | 94.27 |
| | Speak-First 120 | 0.489 | 1.95 | 98.5 | 40.93 | 47.71 | 94.36 |
| Ming-3.0-audio-tiny | Serial-Think | 2.926 | 0.00 | 98.0 | 25.00 | 82.30 | 91.67 |
| | Think-First 240 | 2.110 | 2.21 | 98.1 | 25.66 | 84.70 | 91.67 |
| | Speak-First 120 | 0.614 | 25.33 | 88.9 | 23.01 | 66.92 | 90.52 |

首响和卡顿两列取自 BBA、AudioMC 和 VoiceBench 三个集合（2,306 题）。

- **Think-First 240** 在 BBA、AudioMC 和 VoiceBench 上把 p90 首响压低 28–61%，模拟卡顿保持在 2% 左右，中位首响略有上升。全量 AudioMC APR 与 Serial-Think 接近。只看四种模式都给出回答的题，它略低，但差异不显著。在 Ming 和 Speech-IFEval 上，全量指标的提升有一部分来自补回了 Serial-Think 的空回复。
- **Speak-First 120** 中位首响只有 0.364–0.380 s，代价是开场白在推理完成前就定下了答案方向。AudioMC APR 下降（Realtime1-Mini 53.10 对 60.18，Qwen3.8 40.93 对 50.44），Speech-IFEval 格式类得分降到 65.72 / 47.71 / 66.92，Ming 上 25.33% 的题出现模拟卡顿。
- **Think-First 120** 不再发布：它让 Qwen3.8 的模拟卡顿升到 14.48%，让 Realtime1-Mini 的 BBA 下降 8.8 个点。

### 3.2 全双工交互（Full-Duplex-Bench v1.0 / v1.5，1,225 段）

实时测试覆盖 Qwen3.8 级联（3-token MTP，外加一组更慢的无 MTP 对照）和 Realtime1-Mini，TTS 用原版 Fish Audio S2-Pro，并与简单基线和固定垫词对照放在一起。Sophon-Realtime v2 通过其官方语音网关实测，作为外部参考。

[![实时 Full-Duplex-Bench v1.0/v1.5、简单基线与固定垫词对照，以及 Full-Duplex-Bench v3.0 工具调用](assets/tws/tws-duplex-benchmarks.png)](assets/tws/tws-duplex-benchmarks.png)

| 部署 | 模式 | v1.0 打断响应延迟（s） | v1.5 判定响应（%） | CANDOR 停顿抢话率（%） | 附和后恢复（%） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3.8（3-token MTP） | Serial-Think | 2.40 | 67.5 | 6.9 | 94.9 |
| | Think-First 240 | 0.86 | 87.0 | 5.6 | 82.7 |
| | Speak-First 120 | 0.63 | 90.5 | 10.6 | 84.7 |
| | No-Think（对照作业） | 0.610 | 92.0 | 12.0 | 85.7 |
| | Think+Filler（对照作业） | 0.741 | 54.0 | 7.4 | 93.9 |
| Qwen3.8（无 MTP） | Serial-Think | 5.13 | 18.0 | 1.9 | 82.7 |
| | Think-First 240 | 1.43 | 80.5 | 2.8 | 73.5 |
| Realtime1-Mini | Serial-Think | 0.63 | 87.0 | 18.1 | 87.8 |
| | Think-First 240 | 0.63 | 86.5 | 18.1 | 81.6 |
| | Speak-First 120 | 0.59 | 92.0 | 14.8 | 87.8 |
| | No-Think（对照作业） | 0.593 | 83.0 | 21.8 | 78.6 |
| | Think+Filler（对照作业） | 0.704 | 48.5 | 12.5 | 78.6 |
| Sophon-Realtime v2（参考） | 官方网关 | 0.66 | 72.0 | 8.8 | 82.7 |

- **串行推理慢的时候，Think-First 240 才有用。** Qwen3.8 开 MTP 时，打断响应延迟从 2.40 s 降到 0.86 s，判定响应从 67.5% 升到 87.0%（p < 10⁻⁵）。不开 MTP 时，判定响应从 18.0% 升到 80.5%。Realtime1-Mini 本来就回得快，TF-240 在它上面看不出明显收益（86.5% 对 87.0%）。
- **代价在 Qwen3.8 的附和处理上。** 附和后恢复率从 94.9% 降到 82.7%，98 段里净少 12 段（p = 0.008）。其余附和类变化不显著。
- **Speak-First 120** 在两个开 MTP 的家族上判定响应最高（90.5% / 92.0%），但在 Qwen3.8 上停顿时更容易抢话（CANDOR 抢话率 10.6% 对 6.9%）。
- **No-Think** 在 Qwen3.8 上很快（0.610 s），判定响应 92.0%，与 TF-240 的差异不显著（p = 0.087），停顿抢话率升到 12.0%。
- **固定垫词不可用。** 每轮开口先说一句 "Hmm, let me think about that."，判定响应在 Qwen3.8 上掉到 54.0%，在 Realtime1-Mini 上掉到 48.5%。这时转写里打断前后各有一遍同样的垫词（198/200 段和 200/200 段），`C_UNKNOWN` 分别升到 24.5% 和 36.0%。
- 同一作业里重跑 Serial-Think，v1.5 行为占比最多会差约 7 个点，单次运行里这个量级的差别要谨慎看待。

### 3.3 实时工具调用（Full-Duplex-Bench v3.0，100 个场景）

这个基准上的 Speak-First 跑的是 **240 档**，不是 120（TWS 模式的 `first_think_tokens` 与 `think_first_tokens` 均为 240），Speak-First 120 没有跑过。Pass@1 列出三个评判口径：DeepSeek-V4.1-Flash / GPT-4o / 参数精确匹配。延迟为 DeepSeek 口径的中位数，单位秒。

| 家族 | 模式 | Pass@1（%）DS / G4 / Ex | 首次响应 p50 | 首次工具调用 p50 | 任务完成 p50 |
| :--- | :--- | :---: | ---: | ---: | ---: |
| Realtime1-Mini | Serial-Think | 67 / 57 / 47 | 1.36 | 0.90 | 1.36 |
| | Think-First 240 | 67 / 57 / 47 | 1.44 | 0.93 | 1.44 |
| | Speak-First 240 | 68 / 59 / 50 | 0.88 | 1.37 | 6.00 |
| Qwen3.8 级联 | Serial-Think | 73 / 62 / 55 | 1.84 | 1.16 | 2.24 |
| | Think-First 240 | 73 / 62 / 55 | 1.84 | 1.04 | 2.08 |
| | Speak-First 240 | 71 / 61 / 52 | 0.80 | 1.97 | 5.76 |

- Think-First 240 在全部 100 个场景、三个评判口径下的通过与否都和 Serial-Think 完全一致。这里的请求大多很短，在第一次分叉前就已想完，所以我们不认为 Think-First 在这个基准上有收益。
- Speak-First 240 开口更早，但配对后的任务完成时间反而更长：Realtime1-Mini 多 4.32 s，Qwen3.8 多 2.88 s。它的 Pass@1 只变动 1–3 个点，差异不显著（McNemar p ≥ 0.38），而且在 Qwen3.8 上有 2 次把工具标记念了出来。

### 3.4 机制佐证

**Think-First 是不是只是想得少？** 另起一个串行预算作业（冷缓存，同样 2,306 题），把串行推理截断在 240 个单位，此时它的 p90 首响与 Think-First 240 接近：

| 家族 | Serial-240 的 AudioMC APR（p90 首响） | Think-First 240 的 APR（p90 首响） | 差值 [95% CI] |
| :--- | ---: | ---: | ---: |
| Realtime1-Mini | 51.33（1.911 s） | 59.07（1.988 s） | −7.74 [−11.73, −3.76] |
| Qwen3.8 级联 | 41.37（2.020 s） | 49.56（2.234 s） | −8.19 [−11.95, −4.42] |
| Ming-3.0-audio-tiny | 19.91（2.006 s） | 23.45（2.151 s） | −3.54 [−7.08, +0.00] |

Ming 上的下降不显著，而且在 Ming 上更长的串行解码更好：Serial-1024 达到 29.42 APR，TF-240 和 Serial-Think 都是 23.45。Think-First 240 生成的总单位数也多于 Serial-240，所以它的优势来自在相近首响下继续推理，并不是同等算力下的比较。

**服务端 KV 前缀缓存。** 从三个集合分层抽 300 题，每种模式运行前都显式清空缓存，只测同一模式内部的复用（No-Think 与 Serial-Think 为 0.00%）。这项审计里的 Speak-First 是 240 档。

| 家族（引擎块大小） | Think-First 240 命中率（%） | Speak-First 240 命中率（%） |
| :--- | ---: | ---: |
| Realtime1-Mini（1,088 tokens） | 72.48 | 74.46 |
| Qwen3.8（800 tokens） | 16.71 | 13.94 |
| Ming-3.0-audio-tiny（1,024 tokens） | 82.13 | 81.30 |

Qwen3.8 读的是精简的 ASR 转写，平均 441.6 个提示 token，不到一个 800-token 块，所以续写越过块边界之后才开始复用前缀。

---

## 四、怎么选模式

TWS 默认关闭（`START_TWS=0`）。模型串行推理慢到影响对话，才值得打开。

| 场景 | 脑 | 依据与代价 |
| :--- | :--- | :--- |
| **默认（关闭 TWS）** | `qwen38`（不推理直接回答）或 `realtime1`（先想后说） | 在 Realtime1-Mini 这类回得快的原生音频模型上，Think-First 240 实时测试中看不出明显收益（判定响应 86.5% 对 87.0%）。 |
| **首音最快（默认 TWS 档）** | `qwen38_tws_spkfirst`、`realtime1_tws_spkfirst`（Speak-First 120） | 离线中位首响 0.364–0.380 s，实时判定响应最高。代价：AudioMC APR 更低，Speech-IFEval 格式类得分大幅下降，Qwen3.8 停顿抢话更多，Ming 卡顿频繁，工具任务完成更慢（在 Speak-First 240 上测得）。对格式和前后一致性有要求，或需要停顿时不抢话、按时完成工具任务的场景，不要用。 |
| **慢级联且必须保留推理** | `qwen38_tws`（Think-First 240，评测用的脑见 [`configs/eval/live_fdb_v1/brains/q38_tf240.yaml`](../configs/eval/live_fdb_v1/brains/q38_tf240.yaml)） | Qwen3.8 打断响应延迟 2.40 → 0.86 s，判定响应 67.5% → 87.0%。代价：附和后恢复率 94.9% → 82.7%，每题服务请求数更多（Qwen3.8 上为 2.08）。 |
| **离线准确率优先** | 带 token 上限的串行解码（非发布脑） | 能接受尾部多等 1–2 s 时，带上限的串行解码可能胜过 TF-240，例如 Ming Serial-1024 达到 29.42 APR。 |

---

## 五、快速启动

**一条命令起本地全栈。** `scripts/deploy_rtx5090.sh` 默认不开 TWS（`START_TWS=0`）：只启动普通的 `qwen38` 脑，配置仍是 `deploy_v28_proactive_companion.yaml`，行为和以前完全一样。在 `PROFILE=local` 下设 `START_TWS=1`，默认配置会换成 `deploy_v28_tws.yaml`，并在同一个本地 Qwen3.8 vLLM 服务上多起两个脑 worker，不占额外显存：

```bash
START_TWS=1 bash scripts/deploy_rtx5090.sh start         # 另有 print-config | status | stop
```

- `qwen38_tws_spkfirst`：`Speak-First 120`（120 / 160），默认脑
- `qwen38_tws`：`Think-First 240`（240 / 320）

想换默认脑就设 `DEPLOY_DEFAULT_BRAIN`，例如 `DEPLOY_DEFAULT_BRAIN=qwen38`。显式传入的 `--config` 或 `$DEPLOY_CONFIG` 仍然优先于 TWS 默认配置。realtime1 系列脑需要自己的 vLLM-Omni 服务（见下面手动启动的第 1 步）。

**手动启动。**

```bash
# 1. 启动本地纯开源模型服务（默认已开启 --reasoning-parser qwen3 与 --tool-call-parser qwen3_coder）
GPU=0 PORT=18883 scripts/serve_realtime1_thinker.sh
GPU=0 PORT=18882 MODEL=Qwen/Qwen3.8-27B-FP8 SERVED_NAME=qwen3.8-27b scripts/serve_local_llm.sh

# 2. 使用支持 6 脑实时切换的 TWS 配置启动服务
DEPLOY_DEFAULT_BRAIN=realtime1_tws python -m alicization.cli serve \
  --config configs/pipeline/deploy_v28_tws.yaml --host 0.0.0.0 --port 18880
```

不设 `DEPLOY_DEFAULT_BRAIN` 时，这份配置默认从 `qwen38_tws_spkfirst` 开始。启动后可在网页端脑选择器自由切换全部 6 个脑：`qwen38`、`qwen38_tws`、`qwen38_tws_spkfirst`、`realtime1`、`realtime1_tws`、`realtime1_tws_spkfirst`。网页模型选择器旁边有 **「并列思考」** 开关：**封印**（不开 TWS）、**无咏唱**（Speak-First 120）、**短咏唱**（Think-First 240）。切档不用刷新页面，对话中从下一句回复起生效。服务端没用 `START_TWS=1` 启动时，开关停在封印，另外两档是灰的。
