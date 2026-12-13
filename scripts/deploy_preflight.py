#!/usr/bin/env python3
"""Zero-dependency deployment preflight & hardware advisor for Project Alicization.

Designed for both humans and AI coding agents (Claude Code, Codex, Cursor,
Antigravity, Aider) to run immediately after `git clone` — before creating a
venv or loading any model onto a GPU.

Checks:
  - OS / platform (Linux required for server; macOS/Windows connect as clients)
  - Python 3.12 & `.venv` / installed `torch` & `vllm` status
  - NVIDIA GPUs via `nvidia-smi` (index, name, total/free MiB) & CUDA driver
  - Free disk space for model weights & compile caches
  - `.env` & environment credentials (`DEEPSEEK_API_KEY`, `HF_TOKEN` / HF auth,
    `ALICIZATION_ACCESS_PASSWORD` + `HOST` safety) — NEVER prints secret values
  - Local Hugging Face cache snapshots already present on disk
  - Hardware-matched deployment recommendation, alternatives, and explicit
    warnings for model changes, memory pressure and missing credentials

Usage:
  python3 scripts/deploy_preflight.py
  python3 scripts/deploy_preflight.py --json
  python3 scripts/deploy_preflight.py --lang en
  python3 scripts/deploy_preflight.py --json --strict
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

COMPANION = "configs/pipeline/deploy_v28_proactive_companion.yaml"
ASR = "Qwen/Qwen3-ASR-1.7B"
# Measured peaks, not reservations. Recheck free memory before starting.
SMART_MIB, VOX_MIB = 23552, 26112

KEY_MODELS = (
    ASR,
    "fishaudio/s2-pro",
    "kkcc-x/Alice-Live",
    "AustinXiao/voxturn",
    "Qwen/Qwen3-ASR-0.6B-hf",
    "Qwen/Qwen3-4B-Instruct-2507-FP8",
    "cyankiwi/Qwen3.8-27B-AWQ-INT4",
    "unsloth/Qwen3.8-27B-NVFP4",
    "Qwen/Qwen3.8-27B-FP8",
)


def parse_dotenv(env_path: Path) -> dict[str, str]:
    """Match scripts/lib/deploy_common.sh `load_repo_dotenv` parsing rules."""
    out: dict[str, str] = {}
    if not env_path.is_file():
        return out
    try:
        lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for raw in lines:
        line = raw.rstrip("\r")
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        val = val.lstrip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].rstrip()
        out.setdefault(key, val)
    return out


def merged_env(repo_root: Path, base_env: dict[str, str] | None = None) -> tuple[dict[str, str], bool]:
    env_file = repo_root / ".env"
    dotenv_vals = parse_dotenv(env_file)
    merged = dict(dotenv_vals)
    # Process environment overrides .env (matching load_repo_dotenv)
    source = os.environ if base_env is None else base_env
    merged.update(source)
    return merged, env_file.is_file()


def resolve_hf_home(env: dict[str, str]) -> Path:
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]).expanduser()
    if env.get("XDG_CACHE_HOME"):
        return Path(env["XDG_CACHE_HOME"]).expanduser() / "huggingface"
    home = env.get("HOME") or str(Path.home())
    return Path(home) / ".cache" / "huggingface"


def resolve_hf_hub_cache(env: dict[str, str]) -> Path:
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(var):
            return Path(env[var]).expanduser()
    return resolve_hf_home(env) / "hub"


def has_hf_auth(env: dict[str, str]) -> tuple[bool, str]:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if env.get(var, "").strip():
            return True, f"env:{var}"
    hf_home = resolve_hf_home(env)
    token_path = Path(env.get("HF_TOKEN_PATH") or hf_home / "token").expanduser()
    try:
        if token_path.is_file() and token_path.read_text(encoding="utf-8", errors="ignore").strip():
            return True, "file:active_token"
    except OSError:
        pass
    return False, "missing"


def is_hf_offline(env: dict[str, str]) -> bool:
    raw = env.get("HF_HUB_OFFLINE") or env.get("TRANSFORMERS_OFFLINE") or ""
    return raw.strip().lower() in ("1", "on", "yes", "true")


def detect_cached_models(env: dict[str, str]) -> dict[str, bool]:
    hub = resolve_hf_hub_cache(env)
    res: dict[str, bool] = {}
    for repo_id in KEY_MODELS:
        snaps = hub / ("models--" + repo_id.replace("/", "--")) / "snapshots"
        found = False
        if snaps.is_dir():
            try:
                found = any(p.is_dir() for p in snaps.iterdir())
            except OSError:
                found = False
        res[repo_id] = found
    return res


def parse_mock_gpus(spec: str) -> list[dict[str, Any]]:
    """Parse `name:total_mib[:free_mib];...` for deterministic testing."""
    gpus: list[dict[str, Any]] = []
    if not spec or spec.strip().lower() in ("none", "0", "empty"):
        return gpus
    for idx, entry in enumerate(spec.split(";")):
        entry = entry.strip()
        if not entry:
            continue
        parts = [p.strip() for p in entry.split(":")]
        name = parts[0]
        total_mib = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        free_mib = int(parts[2]) if len(parts) > 2 and parts[2] else total_mib
        gpus.append({
            "index": idx,
            "name": name,
            "total_mib": total_mib,
            "free_mib": free_mib,
            "total_gib": round(total_mib / 1024.0, 1),
            "free_gib": round(free_mib / 1024.0, 1),
        })
    return gpus


def detect_gpus(mock_spec: str | None = None) -> tuple[list[dict[str, Any]], str | None]:
    if mock_spec is not None:
        return parse_mock_gpus(mock_spec), "13.0 (mock)" if mock_spec.strip().lower() not in ("", "none", "0", "empty") else None

    if not shutil.which("nvidia-smi"):
        return [], None

    cuda_ver: str | None = None
    try:
        hdr = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10, check=False)
        m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", hdr.stdout)
        if m:
            cuda_ver = m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    gpus: list[dict[str, Any]] = []
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
)
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                try:
                    idx = int(parts[0])
                    total_mib = int(float(parts[2]))
                    free_mib = int(float(parts[3]))
                except ValueError:
                    continue
                gpus.append({
                    "index": idx,
                    "name": parts[1],
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "total_gib": round(total_mib / 1024.0, 1),
                    "free_gib": round(free_mib / 1024.0, 1),
                })
    except (OSError, subprocess.SubprocessError):
        pass

    return gpus, cuda_ver


def detect_python_and_venv(repo_root: Path) -> dict[str, Any]:
    py312 = shutil.which("python3.12")
    if not py312 and sys.version_info[:2] == (3, 12):
        py312 = sys.executable

    venv_py = repo_root / ".venv" / "bin" / "python"
    venv_exists = venv_py.is_file() and os.access(venv_py, os.X_OK)
    venv_pkgs: dict[str, str | None] = {"torch": None, "vllm": None, "alicization": None}
    venv_version = None
    if venv_exists:
        probe = (
            "import importlib.metadata as m, json; "
            "import sys; out = {}\n"
            "for p in ('torch', 'vllm', 'alicization'):\n"
            "  try: out[p] = m.version(p)\n"
            "  except Exception: out[p] = None\n"
            "print(json.dumps([sys.version_info[:2], out]))"
)
        try:
            r = subprocess.run([str(venv_py), "-c", probe], capture_output=True, text=True, timeout=15, check=False)
            if r.returncode == 0 and r.stdout.strip():
                venv_version, venv_pkgs = json.loads(r.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            pass

    return {
        "current_python": platform.python_version(),
        "python312_path": py312,
        "venv_exists": venv_exists,
        "venv_version": venv_version,
        "venv_packages": venv_pkgs,
    }


def detect_disk_free_gib(path: Path) -> float | None:
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        usage = shutil.disk_usage(target)
        return round(usage.free / (1024 ** 3), 1)
    except OSError:
        return None


def eligible_gpus(gpus: list[dict[str, Any]], env: dict[str, str]) -> list[dict[str, Any]]:
    """The launcher assigns CUDA_VISIBLE_DEVICES from a physical GPU index."""
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        ids = [item.strip() for item in visible.split(",")]
        if not all(item.isdecimal() for item in ids):
            return []  # UUID, MIG or disabled mask: don't guess a physical device.
        gpus = [g for g in gpus if str(g["index"]) in ids]
    if env.get("GPU"):
        gpus = [g for g in gpus if str(g["index"]) == env["GPU"]]
    return gpus


def classify_hardware(os_name: str, gpus: list[dict[str, Any]], *, voxturn: bool = False) -> dict[str, Any]:
    if os_name != "Linux":
        return {
            "tier": "non_linux",
            "supported_server": False,
            "summary_zh": f"当前系统为 {os_name}，服务端运行需要 Linux（依赖 Unix Socket IPC 与 vLLM）。",
            "summary_en": f"Detected {os_name}; the Alicization server requires Linux (UDS IPC + vLLM).",
            "recommended": None,
            "alternatives": [],
            "deepseek_required": False,
            "local_fallback_is_4b": False,
        }

    if not gpus:
        return {
            "tier": "no_gpu",
            "supported_server": False,
            "summary_zh": "未检测到 NVIDIA GPU（nvidia-smi 无可用显卡），无法在本机运行 ASR + Alice-TTS 服务栈。",
            "summary_en": "No NVIDIA GPU detected via nvidia-smi; cannot host local ASR + Alice-TTS stack.",
            "recommended": None,
            "alternatives": [],
            "deepseek_required": False,
            "local_fallback_is_4b": False,
        }

    required = VOX_MIB if voxturn else SMART_MIB
    # Pick a usable card before considering its nominal tier. Never sum GPUs.
    gpu = max(gpus, key=lambda g: (g["total_mib"] >= SMART_MIB, g["free_mib"], g["total_mib"]))
    index, total, free = gpu["index"], gpu["total_mib"], gpu["free_mib"]
    if total < SMART_MIB:
        return {
            "tier": "under_24gb", "supported_server": False,
            "summary_zh": "单卡容量不足。混合模式需要 24 GB 级别的显卡，峰值约 23 GiB。",
            "summary_en": "Hybrid needs a 24 GB class GPU with about 23 GiB free on one card.",
            "recommended": None, "alternatives": [], "deepseek_required": True,
            "local_fallback_is_4b": False,
        }

    count80 = sum(g["total_mib"] >= 75000 for g in gpus)
    count32 = sum(30000 <= g["total_mib"] < 48000 for g in gpus)
    if total >= 75000:
        tier = "multi_80gb" if count80 >= 2 else "single_80gb"
    elif total >= 48000:
        tier = "single_48gb"
    elif total >= 30000:
        tier = "dual_32gb_5090" if count32 >= 2 else "single_32gb_5090"
    else:
        tier = "single_24gb"

    prefix = f"GPU={index} HOST=127.0.0.1 ASR_MODEL={ASR} ASR_QUANT=fp8_per_channel"
    turn = "VoxTurn" if voxturn else "CPU Smart Turn"
    use_local_27b = total >= 48000
    if use_local_27b:
        if total >= 96000:
            q_model, q_peak, q_id = "Qwen/Qwen3.8-27B", 92.0, "local_27b_full_blood_bf16"
            asr_quant_flag = "ASR_QUANT="
            full_label_en = "V28 companion (best quality) · Local Qwen3.8-27B BF16 + BF16 ASR + full-precision trilingual Alice-TTS + Alice-Style-Tagger + VoxTurn + EarFix + CAM++"
            full_label_zh = "满血 V28 陪伴版（默认·体验优先）· 本地 Qwen3.8-27B BF16 + 原精度 ASR/三语 Alice-TTS + Alice-Style-Tagger + VoxTurn + EarFix + CAM++"
        elif total >= 75000 and "A100" not in gpu["name"]:
            q_model, q_peak, q_id = "Qwen/Qwen3.8-27B-FP8", 64.0, "local_27b_full_fp8"
            asr_quant_flag = "ASR_QUANT="
            full_label_en = "V28 companion (quantized) · Local Qwen3.8-27B-FP8 + BF16 ASR + trilingual Alice-TTS + Alice-Style-Tagger + VoxTurn + EarFix + CAM++"
            full_label_zh = "满血 V28 陪伴版（默认·体验优先）· 本地 Qwen3.8-27B-FP8 + BF16 ASR + 三语 Alice-TTS + Alice-Style-Tagger + VoxTurn + EarFix + CAM++"
        else:
            q_model, q_peak, q_id = "cyankiwi/Qwen3.8-27B-AWQ-INT4", 46.1, "local_27b_awq"
            asr_quant_flag = "ASR_QUANT=fp8_per_channel"
            full_label_en = f"V28 companion (quantized) · Local {q_model} + ASR 1.7B + trilingual Alice-TTS + Alice-Style-Tagger + EarFix + CAM++ · {turn}"
            full_label_zh = f"V28 陪伴版（默认）· 本地 {q_model} + ASR 1.7B + 三语 Alice-TTS + Alice-Style-Tagger + EarFix + CAM++ · {turn}"
        default_vox = 1 if total >= 75000 else int(voxturn)
        req_mib = int(q_peak * 1024)
        recommended = {
            "id": q_id,
            "label_en": full_label_en,
            "label_zh": full_label_zh,
            "gpu_index": index, "minimum_free_mib": req_mib,
            "vram_est": f"~{req_mib / 1024:.1f} GiB peak",
            "command": (f"GPU={index} HOST=127.0.0.1 ASR_MODEL={ASR} {asr_quant_flag} PROFILE=local "
                        f"LOCAL_LLM_MODEL={q_model} DEPLOY_DEFAULT_BRAIN=qwen38 "
                        f"START_VOXTURN={default_vox} START_EARFIX=1 START_CAMPPLUS=1 "
                        f"bash scripts/deploy_rtx5090.sh start --config {COMPANION}"),
            "requires_deepseek": False, "web_search": True,
        }
        alternatives = [{
            "id": "rtx5090_hybrid_v28",
            "label_en": f"Optional hybrid API · DeepSeek Flash + web search · ASR 1.7B · Alice-TTS BF16 · {turn}",
            "label_zh": f"可选混合 API · DeepSeek Flash + 联网搜索 · ASR 1.7B · Alice-TTS BF16 · {turn}",
            "vram_est": f"~{required / 1024:g} GiB peak", "fits_free_vram": free >= required,
            "command": (f"{prefix} PROFILE=hybrid DEPLOY_DEFAULT_BRAIN=flash START_VOXTURN={int(voxturn)} "
                        f"bash scripts/deploy_rtx5090.sh start --config configs/pipeline/deploy_rtx5090_hybrid.yaml")
                       if free >= required else None,
            "requires_deepseek": True, "web_search": True,
        }]
    else:
        recommended = {
            "id": "rtx5090_hybrid_24gb" if tier == "single_24gb" else "rtx5090_hybrid",
            "label_en": f"V28 hybrid (24–32 GB fallback) · DeepSeek Flash + web search · ASR 1.7B · Alice-TTS BF16 · {turn}",
            "label_zh": f"V28 混合档（24–32 GB 显存适配）· DeepSeek Flash + 联网搜索 · ASR 1.7B · Alice-TTS BF16 · {turn}",
            "gpu_index": index, "minimum_free_mib": required,
            "vram_est": f"~{required / 1024:g} GiB peak",
            "command": (f"{prefix} PROFILE=hybrid DEPLOY_DEFAULT_BRAIN=flash START_VOXTURN={int(voxturn)} "
                        f"bash scripts/deploy_rtx5090.sh start --config configs/pipeline/deploy_rtx5090_hybrid.yaml"),
            "requires_deepseek": True, "web_search": True,
        }
        alternatives = []
        if total >= 30000:
            alternatives.append({
                "id": "rtx5090_local_4b",
                "label_zh": "纯本地 Qwen/Qwen3-4B-Instruct-2507-FP8（32 GB 单卡）",
                "label_en": "Local Qwen/Qwen3-4B-Instruct-2507-FP8 (single 32 GB GPU)",
                "vram_est": "~30.7 GiB peak", "fits_free_vram": free >= 30.7 * 1024,
                "command": (f"{prefix} PROFILE=local LOCAL_LLM_MODEL=Qwen/Qwen3-4B-Instruct-2507-FP8 "
                            "LOCAL_LLM_SERVED_NAME=qwen3-4b bash scripts/deploy_rtx5090.sh start "
                            "--config configs/pipeline/deploy_rtx5090_local.yaml")
                           if free >= 30.7 * 1024 else None,
                "requires_deepseek": False, "web_search": False,
                "tradeoff_warning_zh": "默认大脑为 Qwen3.8-27B（需 ≥48 GB 显存）；单卡 32 GB 改用 4B 复杂推理可能变弱，且无联网搜索。",
                "tradeoff_warning_en": "Default brain is Qwen3.8-27B (>=48 GB); 4B on 32 GB can weaken reasoning and disables web search.",
            })
    if tier in ("dual_32gb_5090", "multi_80gb"):
        split = tier == "dual_32gb_5090"
        alternatives.append({
            "id": "dual_5090_split_27b" if split else "full_bf16_desk",
            "label_zh": "双 5090 拆分运行本地 Qwen3.8-27B NVFP4" if split else "多卡研究配置",
            "label_en": "Dual 5090 split for local Qwen3.8-27B NVFP4" if split else "Research stack",
            "vram_est": "26.8 + ~23.6 GiB" if split else "~118.2 GiB peak",
            "command": "See docs/DEPLOY.md §4.B" if split else "See docs/DEPLOY_ZH.md §7 (configs/pipeline/desk.yaml)",
            "requires_deepseek": False, "web_search": False,
        })
    summary = f"GPU {index} · {gpu['name']} · {gpu['free_gib']} / {gpu['total_gib']} GiB"
    return {
        "tier": tier, "supported_server": True,
        "summary_zh": (f"{summary} 可用 / 总量。推荐默认本地 Qwen3.8-27B。" if use_local_27b
                       else f"{summary} 可用 / 总量。单卡不足 48 GB，推荐混合档（DeepSeek Flash）或双卡分跑 Qwen3.8-27B。"),
        "summary_en": (f"{summary} free / total. Recommended default: local Qwen3.8-27B." if use_local_27b
                       else f"{summary} free / total. Under 48 GB on one card; use hybrid (DeepSeek Flash) or split 27B across 2 GPUs."),
        "recommended": recommended, "alternatives": alternatives,
        "deepseek_required": not use_local_27b, "local_fallback_is_4b": 30000 <= total < 48000,
        "voxturn_headroom": total >= 30000 and free >= VOX_MIB,
        "blackwell_alternative": "unsloth/Qwen3.8-27B-NVFP4" if total >= 75000 or tier == "dual_32gb_5090" else None,
    }


def check_companion_settings(env, hw, repo_root, warnings, missing):
    """Flag deviations from the recommended single-card plan without echoing user values."""
    def issue(code, zh, en, *, blocker=False):
        item = {"id": code, "title_zh": "检查陪伴配置", "title_en": "Review companion settings",
                "detail_zh": zh, "detail_en": en}
        if blocker:
            missing.append(dict(item, severity="blocker_for_recommended"))
        else:
            warnings.append(item)

    plan = hw.get("recommended")
    if plan and plan["gpu_index"] != 0 and not env.get("GPU"):
        index = plan["gpu_index"]
        issue("gpu_not_pinned", f"请先设置 GPU={index}。启动脚本未指定时使用 0 号卡。",
              f"Set GPU={index} before launch. Without it the launcher selects GPU 0.", blocker=True)
    if env.get("START_VOXTURN") not in (None, "", "0", "1"):
        issue("invalid_voxturn", "START_VOXTURN 仅接受 0 或 1，其他值不会启动 VoxTurn。",
              "Set START_VOXTURN to 0 or 1. Other values do not start VoxTurn.", blocker=True)
    if env.get("CUDA_DEVICE_ORDER") not in (None, "", "PCI_BUS_ID"):
        issue("gpu_order", "请先核对物理卡号与 CUDA_DEVICE_ORDER=PCI_BUS_ID。",
              "Use CUDA_DEVICE_ORDER=PCI_BUS_ID to match the physical GPU index.", blocker=True)
    if (env.get("HOST") or "127.0.0.1") != "127.0.0.1":
        issue("host_override", "请将陪伴服务绑定到 HOST=127.0.0.1。", "Set HOST=127.0.0.1.", blocker=True)
    if env.get("ASR_MODEL") and env["ASR_MODEL"] != ASR:
        issue("asr_override", f"请核对 ASR_MODEL 是否为 {ASR} 的同版快照。小模型可能误听人名、数字和指令。",
              f"Verify ASR_MODEL against {ASR}. Smaller checkpoints can mishear names, numbers and commands.",
              blocker=True)
    expected_profile = "hybrid" if hw.get("deepseek_required") else "local"
    expected_brain = "flash" if expected_profile == "hybrid" else "qwen38"
    if env.get("PROFILE") and env["PROFILE"] != expected_profile:
        issue("brain_override",
              f"当前显卡推荐 PROFILE={expected_profile}（默认大脑 {expected_brain}）；请核对显存与对话后端是否符合预期。",
              f"Recommended PROFILE={expected_profile} (default brain {expected_brain}) for this GPU; verify your override.",
              blocker=False)
    if env.get("DEPLOY_DEFAULT_BRAIN") and env["DEPLOY_DEFAULT_BRAIN"] not in ("qwen38", "flash"):
        issue("brain_unknown",
              f"未知的 DEPLOY_DEFAULT_BRAIN={env['DEPLOY_DEFAULT_BRAIN']!r}，仅支持 qwen38（默认）或 flash。",
              f"Unknown DEPLOY_DEFAULT_BRAIN={env['DEPLOY_DEFAULT_BRAIN']!r}; supported values are qwen38 (default) or flash.",
              blocker=True)
    cfg = env.get("DEPLOY_CONFIG")
    if cfg and (repo_root / cfg).resolve() != (repo_root / COMPANION).resolve():
        issue("pipeline_override", "请核对 V28 主动陪伴配置，其他配置的功能可能不同。",
              "A different pipeline may omit proactive features. Check the V28 companion YAML.", blocker=True)
    if env.get("ALICIZATION_BENCH", "").strip().lower() in ("1", "true", "yes"):
        issue("benchmark_mode", "启动陪伴版前请取消 ALICIZATION_BENCH=1。",
              "Unset ALICIZATION_BENCH=1 before launching the companion.", blocker=True)
    if env.get("ASR_QUANT") not in (None, "", "fp8_per_channel") or env.get("TTS_FAST_JA_DTYPE") not in (None, "", "bf16"):
        issue("precision_override", "自定义精度可能改变显存峰值。请检查 ASR_QUANT 和 TTS_FAST_JA_DTYPE。",
              "Custom precision changes memory estimates. Review ASR_QUANT and TTS_FAST_JA_DTYPE.", blocker=True)
    if hw.get("voxturn_headroom") and env.get("START_VOXTURN") != "1":
        issue("voxturn_optional", "目前使用 Smart Turn。若模型许可及访问条件允许，可设 START_VOXTURN=1 启用 VoxTurn。",
              "Smart Turn selected. Consider START_VOXTURN=1 for VoxTurn if access and noncommercial terms permit.")
    extra_loras = env.get("ALICE_TTS_EXTRA_LORAS") or env.get("ALICIZATION_TTS_EXTRA_LORAS", "")
    if extra_loras.lower() in ("0", "false", "no", "off"):
        issue("tts_adapters_off", "已禁用中文和英文附加音色。请核对所需语言。",
              "Extra Chinese and English voice adapters disabled. Check requested languages.")


def build_report(
    repo_root: Path = REPO_ROOT,
    *,
    base_env: dict[str, str] | None = None,
    mock_gpu: str | None = None,
    mock_os: str | None = None,
) -> dict[str, Any]:
    os_name = mock_os or platform.system()
    env, dotenv_exists = merged_env(repo_root, base_env=base_env)
    gpus, cuda_ver = detect_gpus(mock_spec=mock_gpu)
    py_info = detect_python_and_venv(repo_root)
    hf_home = resolve_hf_home(env)
    disk_free_gib = detect_disk_free_gib(hf_home)
    cached_models = detect_cached_models(env)

    has_deepseek = bool(env.get("DEEPSEEK_API_KEY", "").strip())
    hf_auth_ok, hf_auth_source = has_hf_auth(env)
    hf_offline = is_hf_offline(env)
    host_bind = (env.get("HOST") or "127.0.0.1").strip()
    has_access_password = bool(env.get("ALICIZATION_ACCESS_PASSWORD", "").strip())

    eligible = eligible_gpus(gpus, env)
    hw = classify_hardware(os_name, eligible, voxturn=env.get("START_VOXTURN") == "1")
    if os_name == "Linux" and gpus and not eligible:
        hw.update(tier="gpu_selection", summary_en="Check GPU and CUDA_VISIBLE_DEVICES. No safe numeric GPU selection.",
                  summary_zh="请检查 GPU 和 CUDA_VISIBLE_DEVICES。无法确定允许使用的物理卡号。")

    missing: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    check_companion_settings(env, hw, repo_root, warnings, missing)
    if hw["supported_server"]:
        plan = hw["recommended"]
        gpu = next(g for g in eligible if g["index"] == plan["gpu_index"])
        if gpu["free_mib"] < plan["minimum_free_mib"]:
            missing.append({
                "id": "free_vram", "severity": "blocker",
                "title_en": "Insufficient free VRAM", "title_zh": "空闲显存不足",
                "detail_en": f"Allow {plan['minimum_free_mib']} MiB free on one card. Wait or select another GPU.",
                "detail_zh": f"单卡需预留约 {plan['minimum_free_mib']} MiB。请等待或换卡，保留完整模型。",
            })
    if not hw["supported_server"]:
        missing.append({
            "id": hw["tier"],
            "severity": "blocker",
            "title_zh": "硬件/系统不满足服务端最低要求",
            "title_en": "Host does not meet minimum server requirements",
            "detail_zh": hw["summary_zh"],
            "detail_en": hw["summary_en"],
        })

    if not py_info["python312_path"] and py_info["venv_version"] != [3, 12]:
        missing.append({
            "id": "python3.12",
            "severity": "blocker",
            "title_zh": "缺少 Python 3.12",
            "title_en": "Python 3.12 not found",
            "detail_zh": f"当前 python3 为 {py_info['current_python']}，项目要求 Python 3.12（>=3.12,<3.13）。",
            "detail_en": f"Current python3 is {py_info['current_python']}; project requires Python 3.12 (>=3.12,<3.13).",
        })

    if py_info["venv_version"] != [3, 12] or not all(py_info["venv_packages"].values()):
        missing.append({
            "id": "venv_deps",
            "severity": "setup_needed",
            "title_zh": "请检查 .venv 的 Python 3.12 和 torch、vllm、alicization 安装情况",
            "title_en": "Check .venv Python 3.12 and the torch, vllm and alicization packages",
            "detail_zh": "需要先创建 Python 3.12 `.venv` 并安装 `pip install -e '.[tts,serve,gpu]'`（CUDA 13.0 加 `--extra-index-url https://download.pytorch.org/whl/cu130 -c constraints-v28.txt`）。",
            "detail_en": "Create Python 3.12 `.venv` and install `pip install -e '.[tts,serve,gpu]'` (add cu130 index + `-c constraints-v28.txt` on CUDA 13.0).",
        })

    if not dotenv_exists:
        missing.append({
            "id": "dotenv_file",
            "severity": "setup_needed",
            "title_zh": "尚未创建 .env 配置文件",
            "title_en": ".env file not created yet",
            "detail_zh": "请先 `(umask 077 && cp -n .env.example .env)` 并填入所需密钥。",
            "detail_en": "Run `(umask 077 && cp -n .env.example .env)` and fill in the required keys.",
        })

    deepseek_warning_zh = ""
    deepseek_warning_en = ""
    if not has_deepseek and hw["supported_server"] and hw.get("deepseek_required"):
        deepseek_warning_zh = "24–32 GB 单卡运行混合模式（DeepSeek Flash）需要 DEEPSEEK_API_KEY。"
        deepseek_warning_en = "Hybrid mode (DeepSeek Flash) on 24–32 GB GPUs requires DEEPSEEK_API_KEY."
        if hw["local_fallback_is_4b"]:
            deepseek_warning_zh += "若改用单卡 32 GB 本地 4B，复杂推理能力可能下降且无联网搜索。"
            deepseek_warning_en += " Switching to local 4B on 32 GB can weaken reasoning and disables web search."
        elif not hw["alternatives"]:
            deepseek_warning_zh += "24 GB 单卡不支持本地大模型与语音栈同时运行。"
            deepseek_warning_en += " The 24 GB profile needs a remote dialogue model."

        missing.append({
            "id": "DEEPSEEK_API_KEY",
            "severity": "blocker_for_recommended",
            "title_zh": "缺少 DEEPSEEK_API_KEY",
            "title_en": "Missing DEEPSEEK_API_KEY",
            "detail_zh": deepseek_warning_zh,
            "detail_en": deepseek_warning_en,
        })

    if hf_offline and hw["supported_server"]:
        # A snapshot is only a necessary condition. Dry-run and startup must
        # still verify the actual files and the pinned revisions.
        required = [ASR]
        if not env.get("FISH_S2PRO_DIR"):
            required.append("fishaudio/s2-pro")
        if not (env.get("ALICE_TTS_MODEL_DIR") or env.get("ALICIZATION_TTS_MODEL_DIR")):
            required.append("kkcc-x/Alice-Live")
        if (env.get("STYLE_DIRECTOR_TYPE") or "model").strip().lower() == "model":
            tagger_ref = (env.get("ALICE_STYLE_TAGGER_DIR") or "kkcc-x/Alice-Live:style-tagger").strip()
            if tagger_ref.startswith("kkcc-x/Alice-Live") and "kkcc-x/Alice-Live" not in required:
                required.append("kkcc-x/Alice-Live")
        for lang in ("ZH", "EN"):
            adapter = env.get(f"ALICE_TTS_{lang}_MODEL_DIR") or env.get(f"ALICIZATION_TTS_{lang}_MODEL_DIR")
            if adapter and adapter.startswith("kkcc-x/Alice-Live") and "kkcc-x/Alice-Live" not in required:
                required.append("kkcc-x/Alice-Live")
        if env.get("START_VOXTURN") == "1":
            if not env.get("VOXTURN_MODEL_DIR"):
                required.append("AustinXiao/voxturn")
            required.append("Qwen/Qwen3-ASR-0.6B-hf")
        for model in required:
            if not cached_models[model]:
                missing.append({
                    "id": "offline_asr" if model == ASR else model, "severity": "blocker_for_recommended",
                    "title_en": "Offline speech weights missing", "title_zh": "缺少离线语音权重",
                    "detail_en": f"Cache {model} and verify local weights before launching offline.",
                    "detail_zh": f"请先缓存 {model} 并核对离线模型目录。",
                })

    if not hf_auth_ok and not hf_offline and hw["supported_server"]:
        missing.append({
            "id": "HF_TOKEN",
            "severity": "blocker",
            "title_zh": "缺少 Hugging Face 访问令牌（HF_TOKEN 或 hf auth login）",
            "title_en": "Missing Hugging Face credentials (HF_TOKEN or `hf auth login`)",
            "detail_zh": (
                "首次启动需从 Hugging Face 拉取公开模型 kkcc-x/Alice-Live 与 fishaudio/s2-pro / Qwen3-ASR-1.7B 等权重。"
                "请在 .env 填入 HF_TOKEN（或执行 `hf auth login`）以避免匿名限速，并确保已在 Hugging Face 页面同意 fishaudio/s2-pro 的许可协议。"
),
            "detail_en": (
                "First startup downloads kkcc-x/Alice-Live, fishaudio/s2-pro, and Qwen3-ASR-1.7B from Hugging Face. "
                "Set HF_TOKEN in .env (or run `hf auth login`) for reliable downloads and accept any gated license terms on fishaudio/s2-pro."
),
        })

    if host_bind not in ("127.0.0.1", "localhost", "::1") and not has_access_password:
        warnings.append({
            "id": "unauthenticated_bind",
            "title_zh": f"HOST={host_bind} 对外暴露但未设置 ALICIZATION_ACCESS_PASSWORD",
            "title_en": f"HOST={host_bind} exposes the server without ALICIZATION_ACCESS_PASSWORD",
            "detail_zh": "请务必在 .env 设置高强度 ALICIZATION_ACCESS_PASSWORD，并保持 HOST=127.0.0.1。",
            "detail_en": "Set a strong ALICIZATION_ACCESS_PASSWORD in .env and keep HOST=127.0.0.1.",
        })

    if disk_free_gib is not None and disk_free_gib < 45.0:
        warnings.append({
            "id": "low_disk",
            "title_zh": f"模型缓存盘剩余空间偏低（{disk_free_gib} GiB）",
            "title_en": f"Low disk space on model cache filesystem ({disk_free_gib} GiB free)",
            "detail_zh": "建议至少预留 45–60 GiB 空间用于存放语音/ASR/LLM 权重与编译缓存。",
            "detail_en": "Recommend at least 45–60 GiB free for model weights and vLLM/Torch compile caches.",
        })

    agent_instructions = [
        "Read AGENT_GUIDE.md first. Confirm allowed GPUs, languages, model access and cloud use. Never print secrets.",
        "Resolve missing_requirements and report warnings. Never silently downsize ASR or replace DeepSeek with local Qwen.",
        "Use the same GPU, environment and explicit V28 config for print-config, start --dry-run and start.",
        "Check status, /health, /api/brains, live ASR arguments, TTS lora_modes and a spoken turn before reporting success.",
    ]

    return {
        "os": os_name,
        "cuda_driver": cuda_ver,
        "python": py_info,
        "gpus": gpus,
        "disk_free_gib": disk_free_gib,
        "dotenv_exists": dotenv_exists,
        "credentials": {
            "DEEPSEEK_API_KEY": "set" if has_deepseek else "missing",
            "HF_AUTH": "set" if hf_auth_ok else "missing",
            "HF_AUTH_SOURCE": hf_auth_source,
            "HF_HUB_OFFLINE": hf_offline,
            "ALICIZATION_ACCESS_PASSWORD": "set" if has_access_password else "unset",
            "HOST": host_bind,
        },
        "hf_hub_cache": str(resolve_hf_hub_cache(env)),
        "cached_models": cached_models,
        "hardware_plan": hw,
        "missing_requirements": missing,
        "warnings": warnings,
        "deepseek_warning": {
            "zh": deepseek_warning_zh,
            "en": deepseek_warning_en,
        },
        "ready_for_recommended_launch": hw["supported_server"] and not missing,
        "agent_instructions": agent_instructions,
    }


def format_human(report: dict[str, Any], lang: str = "zh") -> str:
    zh = lang != "en"
    lines: list[str] = []
    title = "=== Project Alicization 部署前环境与硬件预检 ===" if zh else "=== Project Alicization Deployment Preflight ==="
    lines.append(title)

    # 1. Host & GPU
    gpus = report["gpus"]
    if gpus:
        gpu_desc = ", ".join(f"GPU {g['index']}: {g['name']} ({g['total_gib']} GiB total / {g['free_gib']} GiB free)" for g in gpus)
    else:
        gpu_desc = "未检测到 NVIDIA GPU" if zh else "No NVIDIA GPU detected"

    py = report["python"]
    if py["venv_exists"]:
        version = ".".join(map(str, py["venv_version"] or [])) or "unknown"
        packages = ", ".join(f"{name}={value or 'missing'}" for name, value in py["venv_packages"].items())
        venv_status = f".venv Python {version} ({packages})"
    else:
        venv_status = "未创建 .venv" if zh else ".venv not created"
    lines.append(f"OS: {report['os']} | CUDA Driver: {report['cuda_driver'] or 'n/a'} | Disk Free: {report['disk_free_gib']} GiB")
    lines.append(f"Python: {py['current_python']} (python3.12={py['python312_path'] or 'missing'}) | {venv_status}")
    lines.append(f"GPUs: {gpu_desc}")

    # 2. Credentials
    cred = report["credentials"]
    lines.append(
        f"Config: .env={'found' if report['dotenv_exists'] else 'missing'} | "
        f"DEEPSEEK_API_KEY={cred['DEEPSEEK_API_KEY']} | "
        f"HF_AUTH={cred['HF_AUTH']} ({cred['HF_AUTH_SOURCE']}) | "
        f"HOST={cred['HOST']}"
)

    # 3. Hardware Recommendation
    hw = report["hardware_plan"]
    lines.append("")
    lines.append(f"[{'硬件评估与推荐方案' if zh else 'Hardware Assessment & Recommendation'}]")
    lines.append(f"  {hw['summary_zh' if zh else 'summary_en']}")
    if hw["recommended"]:
        rec = hw["recommended"]
        lines.append(f"  * {'推荐配置' if zh else 'Recommended'}: {rec['label_zh' if zh else 'label_en']}")
        lines.append(f"    {'预计显存' if zh else 'Est. VRAM'}: {rec['vram_est']}")
        label = ("配置预览，先处理缺失项" if zh else "Preview only, resolve blockers first") if report["missing_requirements"] else ("启动命令" if zh else "Command")
        lines.append(f"    {label}: {rec['command']}")
    for alt in hw["alternatives"]:
        lines.append(f"  * {'备选方案' if zh else 'Alternative'}: {alt['label_zh' if zh else 'label_en']}")
        lines.append(f"    {'预计显存' if zh else 'Est. VRAM'}: {alt['vram_est']}")
        if alt["command"]:
            lines.append(f"    {'启动命令' if zh else 'Command'}: {alt['command']}")
        else:
            lines.append("    当前可用显存不足。" if zh else "    Insufficient free VRAM.")
        warn_key = "tradeoff_warning_zh" if zh else "tradeoff_warning_en"
        if alt.get(warn_key):
            lines.append(f"    ! {alt[warn_key]}")

    # 4. Missing requirements & warnings
    missing = report["missing_requirements"]
    if missing:
        lines.append("")
        lines.append(f"[{'当前缺少项 / 需要用户确认' if zh else 'Missing Items / Action Needed'}]")
        for item in missing:
            lines.append(f"  - [{item['severity']}] {item['title_zh' if zh else 'title_en']}")
            lines.append(f"    {item['detail_zh' if zh else 'detail_en']}")
    else:
        lines.append("")
        lines.append("[状态] 静态预检通过。仍需核对模型权限、干跑结果和实际语音。" if zh else "[Status] Static checks passed. Verify model access, dry-run and a live turn.")

    if report["warnings"]:
        lines.append("")
        lines.append(f"[{'额外提醒' if zh else 'Additional Warnings'}]")
        for w in report["warnings"]:
            lines.append(f"  ! {w['title_zh' if zh else 'title_en']}: {w['detail_zh' if zh else 'detail_en']}")

    # 5. Cached models summary
    cached = [k for k, v in report["cached_models"].items() if v]
    lines.append("")
    if cached:
        lines.append(f"[{'本地已缓存模型' if zh else 'Cached HF Models'} ({report['hf_hub_cache']})]: {', '.join(cached)}")
    else:
        lines.append(f"[{'本地已缓存模型' if zh else 'Cached HF Models'} ({report['hf_hub_cache']})]: {'无（首次启动将自动从 Hugging Face 下载）' if zh else 'none (will auto-download on first start)'}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Alicization deployment preflight & hardware advisor")
    parser.add_argument("--json", action="store_true", help="Output structured JSON (recommended for AI Agents)")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Human-readable language (default: zh)")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root containing .env")
    parser.add_argument(
        "--mock-gpu",
        default=os.environ.get("PREFLIGHT_MOCK_GPU"),
        help="Override GPU detection for testing: 'name:total_mib[:free_mib];...' or 'none'",
)
    parser.add_argument(
        "--mock-os",
        default=os.environ.get("PREFLIGHT_MOCK_OS"),
        help="Override OS detection for testing (e.g., Linux, Darwin, Windows)",
)
    parser.add_argument("--strict", action="store_true", help="Exit 2 if the recommended companion plan is blocked")
    args = parser.parse_args(argv)

    report = build_report(args.repo_root, mock_gpu=args.mock_gpu, mock_os=args.mock_os)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_human(report, lang=args.lang))
    return 2 if args.strict and not report["ready_for_recommended_launch"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
