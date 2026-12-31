# Alicization 部署与使用指南

[English](DEPLOY.md) · [交给编程 Agent 部署](../AGENT_GUIDE.md#deploy-from-a-repository-url) · [网页使用指南](#网页使用指南)

日常对话推荐 **V28 主动陪伴版**。在 Linux 服务器上准备 Python 3.12、兼容的 NVIDIA 显卡和驱动，建议预留 45–60 GiB 磁盘用于缓存。首次部署请先获取仓库，已有仓库则直接进入根目录。

```bash
git clone https://github.com/kkcc-1/Alicization.git
cd Alicization
```

## 0. 检查硬件和模型权限

用系统 `python3` 运行预检，无需安装依赖或分配显存。

```bash
python3 scripts/deploy_preflight.py        # 人类可读中文报告（加 --lang en 输出英文）
python3 scripts/deploy_preflight.py --json # 供 AI Agent 解析的结构化 JSON
```

配置前先查看 `hardware_plan.recommended`、`missing_requirements` 和 `warnings`。预检会读取显卡总量和空闲显存。请把确认可用的物理卡号写入 `.env` 的 `GPU`，保留 `HOST=127.0.0.1`，不要在聊天中发送密钥。

- **对话**。**默认大脑为本地 Qwen3.8-27B**（`PROFILE=local`、`DEPLOY_DEFAULT_BRAIN=qwen38`，单卡需 ≥ 48 GB 显存或双卡 32 GB 拆分），与技术报告大部分评测配置一致。单卡 24–32 GB 显存可选 `PROFILE=hybrid`（DeepSeek Flash API，文字和上下文发往服务商）或 32 GB 本地 Qwen3-4B-FP8。
- **语音**。保留 `Qwen/Qwen3-ASR-1.7B`，小模型可能听错人名、数字和指令。24 GB 使用 Smart Turn。32 GB 以上且有约 25.5 GiB 空闲显存时，在符合模型许可的前提下优先考虑 `START_VOXTURN=1`。
- **音色**。需要中文或英文情感语音时，核对模型权限并配置对应的 `ALICE_TTS_ZH_MODEL_DIR` 或 `ALICE_TTS_EN_MODEL_DIR`。启动后核验 `tts-unified.log` 中的 `lora_modes=`。

## 1. 需要准备的 Key 与权限

| 环境变量 | 必填 | 用途 |
|---|---|---|
| `HF_TOKEN`（或 `hf auth login`） | **推荐** *（若 `fishaudio/s2-pro` 需门控则必填）* | 拉取统一公开仓 [`kkcc-x/Alice-Live`](https://huggingface.co/kkcc-x/Alice-Live)（免申请直接下载，内含 `tts-ja/`、`tts-zh/`、`tts-en/` 与 `style-tagger/`），以及上游公开模型 `Qwen/Qwen3.8-27B*`、`fishaudio/s2-pro`、`Qwen/Qwen3-ASR-1.7B`、`pipecat-ai/smart-turn-v3`、`istupakov/silero-vad-onnx`、`intfloat/multilingual-e5-small` |
| `DEEPSEEK_API_KEY` | 可选 *（`PROFILE=hybrid` 必填）* | 可选 `flash` API 大脑（适配 24–32 GB 显存）及可选云端联网搜索 |
| `ALICIZATION_ACCESS_PASSWORD` | 按需 | 网页登录密码，远程访问或启用后台 Agent 时必须设置 |

### 按可用显存选择配置

| 显卡 | 运行方式 | 显存峰值参考 |
| --- | --- | ---: |
| 单卡 100 GB 及以上（如 B300 / H200） | **默认**：本地 Qwen3.8-27B（BF16）+ V28 陪伴 + VoxTurn | 约 85 GiB |
| 单卡 80 GB | **默认**：本地 Qwen3.8-27B（FP8 或 NVFP4）+ V28 陪伴 | 约 60.4 GiB |
| 单卡 48 GB（至少 48,000 MiB） | **默认**：本地 Qwen3.8-27B（AWQ-INT4）+ V28 陪伴 | 约 46.1 GiB |
| 双 RTX 5090（2× 32 GB） | 双卡拆分本地 Qwen3.8-27B NVFP4 + 语音栈 | 分别预留约 26.8 和 23.6 GiB 并留余量 |
| 单卡 32 GB（低显存备选） | 混合模式（DeepSeek Flash API，可选 VoxTurn）或本地 Qwen3-4B FP8 | 约 25.5 GiB（混合）/ 30.7 GiB（4B） |
| 单卡 24 GB（低显存备选） | 混合模式（DeepSeek Flash API + Smart Turn） | 约 23 GiB |

≥ 48 GB 单卡直接按第 3 节以默认本地 **Qwen3.8-27B** 启动；其他精度档位与双卡拆分见第 6 节。

## 2. 安装依赖并配置环境

以下命令使用 CUDA 13.0 对应的版本（包含满血版所需的 `earfix` 纠错依赖）。若使用 CUDA 12.x，先安装兼容的 PyTorch 和 vLLM，再用 `pip install -e '.[tts,serve,gpu,earfix]'` 安装项目。两种方式都要单独安装音频编解码包，避免 `descript-audiotools` 的旧版 protobuf 依赖与 vLLM 冲突。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[tts,serve,gpu,earfix]' \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -c constraints-v28.txt
pip install --no-deps descript-audio-codec==1.0.0 descript-audiotools==0.7.2
(umask 077 && cp -n .env.example .env)
```

编辑 `.env`，按第 1 节填写 `HF_TOKEN`（如需联网搜索或可选 Flash 切换再填 `DEEPSEEK_API_KEY`，如用远程访问再设 `ALICIZATION_ACCESS_PASSWORD`）。以下为 **满血体验优先默认配置**（假设预检选中 0 号卡；≥ 96 GB 显存自动启用全精度 BF16 Qwen3.8-27B + BF16 ASR + 全精度三语 Alice-TTS + VoxTurn + EarFix + CAM++ 声纹旁人过滤；80 GB 自动选 FP8，48 GB 自动选 AWQ-INT4）。其余选项见 [环境变量模板](../.env.example)，切勿提交 `.env`。

```dotenv
GPU=0
HOST=127.0.0.1
PROFILE=local
DEPLOY_DEFAULT_BRAIN=qwen38
```

> **24–32 GB 单卡备选**：显存不足 48 GB 放不下 27B 时，在 `.env` 改为 `PROFILE=hybrid`、`DEPLOY_DEFAULT_BRAIN=flash` 并填入 `DEEPSEEK_API_KEY`（启动自动选用 `configs/pipeline/deploy_rtx5090_hybrid.yaml`）；或 32 GB 单卡改用本地 4B（见第 6.2 节）。

## 3. 启动满血 V28 主动陪伴版（默认本地 Qwen3.8-27B）

在同一终端完成检查和启动，清除环境和 `.env` 中的 `ALICIZATION_BENCH=1`。默认即启动满血体验优先配置 `configs/pipeline/deploy_v28_proactive_companion.yaml`（含本地 Qwen3.8-27B、三语 Alice-TTS、[`Alice-Style-Tagger`](https://huggingface.co/kkcc-x/Alice-Live/tree/main/style-tagger) 情绪打标器、VoxTurn、EarFix、CAM++ 声纹旁人过滤、Overlap2、Repair、记忆 V4.1 与主动陪伴；若 `.env` 填了 `DEEPSEEK_API_KEY` 会同时启用联网搜索和可选 Flash 切换）：

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
cfg=configs/pipeline/deploy_v28_proactive_companion.yaml
python3 scripts/deploy_preflight.py --strict &&
  bash scripts/deploy_rtx5090.sh print-config --config "$cfg" &&
  bash scripts/deploy_rtx5090.sh start --dry-run --config "$cfg"
```

严格预检返回 2 时，先处理报告中的阻塞项。确认显卡、模型、端口和配置路径无误后再启动。

```bash
bash scripts/deploy_rtx5090.sh start --config "$cfg"
bash scripts/deploy_rtx5090.sh status
```

在本机打开 `http://127.0.0.1:18880`。登录后检查 `/health` 和 `/api/brains`，确认默认大脑 **`qwen38`（Qwen3.8-27B）** 可用且已选中（若经用户同意使用 24–32 GB `PROFILE=hybrid` 非满血备选，则对应 `flash`）。VoxTurn 在首次有效打分前可能显示 `unknown`，之后 `turn_model.voxturn` 应为 `up`。详见[运行核验](../AGENT_GUIDE.md#verify-the-running-stack)。

> **满血版硬性要求与部署后配置报告**：
> 1. **非经用户主动同意，只装满血版**：默认必须部署完整满血版（`deploy_v28_proactive_companion.yaml`：全精度 BF16 `Qwen/Qwen3.8-27B` + BF16 `Qwen/Qwen3-ASR-1.7B` + 全精度三语 Alice-TTS + `Alice-Style-Tagger` 情绪打标器 + `VoxTurn` + `EarFix` + `CAM++` 声纹旁人过滤 + `Overlap2` + `Repair` + 记忆 V4.1 + 主动陪伴）。
> 2. **降级必须先告知并征得同意**：若因显存、权重或环境限制无法装满血版（如量化 27B 为 FP8/AWQ-INT4、切 4B 或 `PROFILE=hybrid` DeepSeek Flash、ASR 量化、TTS 省显存卸载、情绪打标器退回规则版、VoxTurn 退回 Smart Turn、或关闭 EarFix/CAM++/Overlap2/Repair 等任意模块），**必须先明确告诉用户「当前要安装的不是满血版」、列出具体降级项和体验影响，征得用户明确同意后再执行部署**，严禁静默降级。
> 3. **部署结束必须输出配置报告**：部署完成后，必须向用户交付一份[完整配置报告](../AGENT_GUIDE.md#post-deployment-configuration-report)，在顶部明确写清当前是 **满血版** 还是 **非满血版（已获用户同意）**，并逐项列出实际生效的 GPU/显存、配置文件、对话大脑与精度、ASR、三语 Alice-TTS 加载状态、轮次模型、各满血模块开关、降级差异与实测结果。

> **可选的边想边说脑（默认关闭）**：在 `PROFILE=local` 下设 `START_TWS=1`，会在同一个本地 Qwen3.8 服务上多起两个脑 worker，不占额外显存：`qwen38_tws_spkfirst`（Speak-First 120，默认脑）和 `qwen38_tws`（Think-First 240）。不传 `--config`、也没设 `$DEPLOY_CONFIG` 时，脚本改用 `configs/pipeline/deploy_v28_tws.yaml`。显式配置优先，所以按上面的命令部署时请设 `cfg=configs/pipeline/deploy_v28_tws.yaml`。`print-config`、`status`、`stop` 都会带上这两个 worker。各档取舍见[边想边说文档](THINK_WHILE_SPEAKING_ZH.md#四怎么选模式)。

停止时沿用启动时的 `PROFILE` 和 `DESK_DEPLOY`，运行 `bash scripts/deploy_rtx5090.sh stop`。

### 网页使用指南

1. 点击右上角齿轮，在「对话」中分别选择输入和回复语言。点击「开始对话」并允许麦克风访问。说一句带人名和数字的话，核对转写和语音回复，再试着打断一次。
2. 在「设置 → 主动陪伴」选择语音、仅文字提醒或关闭。轻柔、适中（默认）、活跃分别至少等待 5 分钟、2 分钟、45 秒，每天最多主动搭话 1、3、6 次。可自定义频率、设置免打扰时段或开启「暂时免打扰」。
3. 点击「记忆」查看、修改或切换记忆库。删除条目会将其移出当前记忆，原始对话记录仍保留。
4. 切换至「直播间」可使用弹幕和字幕。OBS 浏览器源可用 `http://127.0.0.1:18880/?mode=live&bg=transparent&hud=clean&sub=1`，按 `H` 切换界面。商用前请检查[角色和音色许可](../THIRD_PARTY_NOTICES.md)。

### 本机与远程访问

默认只监听 `127.0.0.1:18880`。在另一台电脑上可通过 SSH 本地转发 `ssh -L 127.0.0.1:18880:127.0.0.1:18880 <user>@<host>` 打开同一本机地址。

远程 HTTPS 访问只用 Cloudflare 命名隧道。先阅读[安全说明](../SECURITY.md)，在 `.env` 中保持 `HOST=127.0.0.1`，用 `openssl rand -base64 24` 生成独立的 `ALICIZATION_ACCESS_PASSWORD`，将自己的域名填入 `ALICIZATION_ALLOWED_HOSTS`。共享演示时设置 `ALICIZATION_DISABLE_VOICE_UPLOAD=1`。

将隧道配置和凭据保存在仓库外。下例不开放音色上传和调试页面。

```yaml
tunnel: <你的隧道UUID>
credentials-file: /path/to/<你的隧道UUID>.json
protocol: http2
ingress:
  - hostname: alice.example.com
    path: ^(/|/index\.html|/login|/health|/info|/ws|/api/(brains|info|personas(/.*)?|memory(/.*)?)|/(js|css|worklets|assets|vendor|v|characters)/.*)$
    service: http://127.0.0.1:18880
  - service: http_status:404
```

启用前配置 Cloudflare Access 和边缘限流。内置 `/ws` 使用登录 Cookie 和同源检查。如需对外开放，先在服务端为 WebSocket 握手增加独立的 Bearer 鉴权，再用 `cloudflared --config /path/to/cloudflared-alice.yml tunnel run <隧道名>` 启动命名隧道。

### 启动选项和排障

- **配置不生效**。优先级为 `--config`、`DEPLOY_CONFIG`、脚本默认值。相对路径在 `--config` 下先查当前目录再查仓库根目录，`DEPLOY_CONFIG` 始终从仓库根目录解析。`status` 显示已记录的配置。再次 `start` 仅补起缺失进程，换配置或模型前请先用原参数 `stop`。
- **离线启动**。提前将模型和适配器下载到 `HF_HOME`，再设 `HF_HUB_OFFLINE=1`。`print-config` 若显示 `UNRESOLVED`，请检查 `HF_HUB_CACHE` 或用本地目录指定 `ASR_MODEL`、`LOCAL_LLM_MODEL`。`start --dry-run` 在缺少对应快照时返回 2。离线缓存只影响模型下载，混合模式仍需访问 DeepSeek。
- **端口或套接字冲突**。退出码 3 表示资源被其他进程占用。运行第二套服务时，单独设置 `DESK_DEPLOY`、`PORT`、`ASR_PORT`，本地大模型还要换 `QWEN38_PORT`。不要覆盖其他服务的套接字。
- **日志和数据**。默认目录是 `deploy-rtx5090-hybrid/`、`deploy-rtx5090-local/` 或独立脚本的 `deploy/`。用 `DESK_DEPLOY` 覆盖目录。查看 `logs/serve.log` 和对应的工作进程日志，记忆与音色保存在 `data/`。编译缓存可用 `DEPLOY_CACHE` 单独指定。
- **显存不足**。核对空闲显存、模型大小和量化方式。`ASR_GMU` 和 `LOCAL_LLM_GMU` 配合显式 KV 缓存大小使用，调低它们只会放宽启动时的显存检查。

### 独立启动脚本

需要单独指定 `GPU_ASR` 和 `GPU_TTS` 时，可用 `scripts/deploy_standalone.sh`。它默认使用 BF16 ASR 和双进程 TTS，适合 48 GB 及以上显卡。24–32 GB 优先用上方的顺序启动脚本。切换前先停止已有服务，启动后用同一脚本查看状态和停止。

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
cfg=configs/pipeline/deploy_v28_proactive_companion.yaml
bash scripts/deploy_standalone.sh print-config --config "$cfg"
bash scripts/deploy_standalone.sh start --config "$cfg"
bash scripts/deploy_standalone.sh status
# bash scripts/deploy_standalone.sh stop
```

## 4. 自定义音色

[内置三语音色](../voices/test_voice/README.md)仅供非商业测试。请使用获得授权的单人录音，建议 5–12 秒，配上逐字转写。

- **网页上传**。在「设置 → 对话 → 声音（音色）→ 上传 / 管理」中选择语言，上传音频和转写，勾选立即启用。预热完成后从下一次回复生效。中文语速过慢或希望更接近原声时，可关闭「情感 TTS」。
- **服务器默认音色**。为每种语言准备包含 `ref.wav` 和 `ref.txt` 的目录，在 `.env` 中设置 `TTS_VOICE_DIR`（日语）、`TTS_ZH_VOICE_DIR` 和 `TTS_EN_VOICE_DIR`，然后用原启动脚本及配置重启。
- **共享演示**。设置 `ALICIZATION_DISABLE_VOICE_UPLOAD=1` 并在入口禁用 `/api/voices*`。本地上传目录可用 `ALICIZATION_CUSTOM_VOICES_DIR` 指定。

## 5. 语音合成配置

`deploy_rtx5090.sh` 默认使用单进程三语 BF16 TTS 和在线 FP8 ASR。独立脚本可设置 `MULTILINGUAL=1 TTS_UNIFIED=1 ASR_QUANT=fp8_per_channel` 启用同类配置。无需另下量化版 ASR 或 TTS 权重。

- 日语默认加载 `kkcc-x/Alice-Live:tts-ja`。按需在 `.env` 设置 `ALICE_TTS_ZH_MODEL_DIR=kkcc-x/Alice-Live:tts-zh` 和 `ALICE_TTS_EN_MODEL_DIR=kkcc-x/Alice-Live:tts-en`（满血脚本默认已开启三语）。离线时可指定本地目录，日语和基座对应 `ALICE_TTS_MODEL_DIR` 和 `FISH_S2PRO_DIR`。
- 统一进程会预热配置中的参考音，再卸载编码器。`TTS_PREFIX_SLOTS` 可用额外显存加快语言切换，顺序启动脚本默认为 `4`，独立脚本默认为 `0`。

## 6. 本地千问与双卡部署

### 6.1 下载模型

`LOCAL_LLM_MODEL` 支持 Hugging Face 仓库 ID 或本地目录。首次启动会自动下载，也可以用 `hf download <仓库ID>` 提前缓存。按显卡选择 [Qwen3.8-27B（未量化 BF16）](https://huggingface.co/Qwen/Qwen3.8-27B)、[27B FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)、[27B NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4)、[27B AWQ-INT4](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4) 或 32 GB 备选 [Qwen3-4B FP8](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507-FP8)。

### 6.2 单卡本地部署（默认 `PROFILE=local`）

先用原脚本停止正在运行的其他配置。`deploy_rtx5090_local.yaml` 已继承完整 V28 主动陪伴与记忆 V4.1，支持 `START_VOXTURN=1`，零云端 API（仅关闭云端联网搜索）。未显式设置 `LOCAL_LLM_MODEL` 时脚本会按单卡总显存自动选择对应精度的 Qwen3.8-27B；32 GB 卡放不下 27B，需显式指定 4B 或改用 `PROFILE=hybrid`。

| 显卡 | `LOCAL_LLM_MODEL` | `LOCAL_LLM_SERVED_NAME` |
| --- | --- | --- |
| ≥ 100 GB（B300 / H200） | `Qwen/Qwen3.8-27B` *（BF16，自动默认）* | `qwen3.8-27b` |
| H100 80 GB | `Qwen/Qwen3.8-27B-FP8` *（80 GB 自动默认）* | `qwen3.8-27b` |
| 80 GB 及以上 Blackwell | `unsloth/Qwen3.8-27B-NVFP4` | `qwen3.8-27b` |
| 48 GB 或 A100 80 GB | `cyankiwi/Qwen3.8-27B-AWQ-INT4` *（48 GB 自动默认）* | `qwen3.8-27b` |
| 32 GB RTX 5090（备选） | `Qwen/Qwen3-4B-Instruct-2507-FP8` | `qwen3-4b` |

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
cfg=configs/pipeline/deploy_rtx5090_local.yaml
PROFILE=local bash scripts/deploy_rtx5090.sh start --dry-run --config "$cfg"
```

确认输出为 `PROFILE=local`，且模型、显卡和服务名符合预期后执行以下命令。

```bash
PROFILE=local bash scripts/deploy_rtx5090.sh start --config "$cfg"
PROFILE=local bash scripts/deploy_rtx5090.sh status
# PROFILE=local bash scripts/deploy_rtx5090.sh stop
```

### 6.3 双 RTX 5090 分卡部署本地 Qwen3.8-27B

在双 32 GB 显卡上可把本地 **Qwen3.8-27B NVFP4** 放在卡 0、语音服务放在卡 1。先在第一个终端激活 `.venv` 并启动 vLLM，等 `http://127.0.0.1:18882/health` 就绪。

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
CUDA_VISIBLE_DEVICES=0 vllm serve unsloth/Qwen3.8-27B-NVFP4 \
  --served-model-name qwen3.8-27b --host 127.0.0.1 --port 18882 \
  --max-model-len 8192 --kv-cache-dtype fp8 --kv-cache-memory-bytes 1610612736 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --language-model-only
```

在第二个终端进入仓库根目录，启动语音服务和本地 `qwen38` 对话进程（无 `DEEPSEEK_API_KEY` 时请把 `--config` 改为 `configs/pipeline/deploy_rtx5090_local.yaml`）。

```bash
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
GPU_ASR=1 GPU_TTS=1 ASR_QUANT=fp8_per_channel TTS_UNIFIED=1 DEPLOY_DEFAULT_BRAIN=qwen38 \
  bash scripts/deploy_standalone.sh start --config configs/pipeline/deploy_v28_proactive_companion.yaml
PYTHONPATH="$PWD/src" .venv/bin/python -m alicization.brain.openai_worker \
  --config configs/pipeline/brains/b2_local_qwen38.yaml \
  --socket ./deploy/s/brains/qwen38/brain.sock \
  --asr-socket ./deploy/s/asr/asr.sock
```

检查 `/api/brains` 中 `qwen38` 是否可用且为默认。关停时，分别用 Ctrl+C 结束两个前台进程，再运行 `bash scripts/deploy_standalone.sh stop`。

## 7. 多卡全精度部署与可选模型

双 80 GB 环境可参考 [desk.yaml](../configs/pipeline/desk.yaml) 和[模块配置指南](../AGENT_GUIDE.md#1-quick-module-map-where-everything-lives)。完整服务峰值约 118.2 GiB，需分别启动各工作进程。沿用第 6.3 节的分卡接法时，可将 vLLM 的模型换成 `Qwen/Qwen3.8-27B`，保留端口 `18882` 和服务名 `qwen3.8-27b`。

- 多语情绪打标器 [`kkcc-x/Alice-Live:style-tagger`](https://huggingface.co/kkcc-x/Alice-Live/tree/main/style-tagger)（Apache-2.0，CPU 运行，不占显存，免申请直接下载）已默认启用并在首次启动时自动下载；离线部署可提前运行 `bash scripts/fetch_aux_models.sh style-tagger` 或通过 `ALICE_STYLE_TAGGER_DIR` 指定本地目录。
- 需要 VoxTurn 时，设置 `START_VOXTURN=1`（`PROFILE=local` 与 `PROFILE=hybrid` 均支持）。可用 `bash scripts/fetch_aux_models.sh voxturn` 预下载，或用 `VOXTURN_MODEL_DIR` 指定本地目录。请先确认 CC BY-NC 4.0 许可适用。
- 如需其他辅助模型，下载脚本也支持 `style-tagger`、`campplus`、`sherpa-en` 和 `smart-turn`。
- 电话客服请参阅 [customer-service 分支](https://github.com/kkcc-1/Alicization/tree/customer-service)。
