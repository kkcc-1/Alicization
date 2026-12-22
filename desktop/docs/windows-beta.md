# ALICE Desktop for Windows x64

[Windows Beta downloads](https://github.com/kkcc-1/Alicization/releases/tag/v0.3.7-beta.1) · [中文说明](../README.md)

For research and non-commercial evaluation. Built with Fish Audio. This beta is unsigned. Compare the EXE or ZIP with SHA256SUMS.txt using PowerShell Get-FileHash before opening it. Install the EXE or fully extract the ZIP, then start ALICE.exe. The model files are separate. The separate macOS 15+ beta for Apple Silicon is ad hoc signed and not notarized. Verify with `shasum -a 256`. The Mac version uses SenseVoice and Qwen3-TTS on MLX. On either platform, choose **Start with preset voices** to opt in to downloading and using the three test references. Offline preview and text chat do not require these downloads.

## Talk to ALICE

Choose English, Chinese or Japanese at first launch. Offline preview needs no account. For Windows Live, use a CUDA 13 compatible NVIDIA GPU with BF16 and 24 GB of VRAM, reserve 45 GB of disk space, and enter your own DeepSeek API key. The initial download includes around 18.4 GB of models. Local recognition uses Qwen3-ASR and local speech uses Alice-TTS with separate Chinese, Japanese and English reference clips downloaded and verified on first use for non-commercial testing. DeepSeek Flash receives transcripts, conversation and relevant memories, and may charge for usage. API text chat works without these GPU models.

## Delegate a task

Sign in to your chosen CLI separately. In Local agents, add a dedicated test folder, authorize local Live, enable the agent and refresh detection. Try asking it to read a small test invoice and add the amounts. The folder limits the starting location only. Agent permissions determine what else they can access. A trusted server may receive workspace paths, task progress and results. Keep sensitive files and unrelated applications out of view.

| Agent | Installed command | Access |
|---|---|---|
| Codex | codex | ChatGPT sign-in, read-only task sessions by default |
| Claude Code | claude | Claude subscription, read-only tools |
| Antigravity | agy acp --stdio | Local account |
| DeepSeek Harness | dsh acp | Experimental ACP, separate CLI login |
| WorkBuddy Code | codebuddy --acp or cbc --acp | Experimental ACP, separate CLI login |
| Custom ACP | Set agents.backends.custom.command and args locally | Experimental ACP over stdio |

[DeepSeek CLI](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cli-help.md) and [WorkBuddy Code CLI](https://www-sg.tencentcloud.com/document/product/1316/84434) are optional. Install them separately using the vendor's supported Node version. Detection checks only the executable. A CLI can still require setup, a supported permission mode and an account. No model keys are passed from ALICE to a CLI. Keep billing restrictions on. For custom ACP, use an absolute executable path and an array of arguments in the local config, then explicitly enable the agent. Never put tokens into arguments. Only use trusted executables. ALICE rejects unknown permission modes.

## Control an app

Sign in to Codex, check that codex queue --help works and enable Computer Use. Desktop tasks use your existing Codex sandbox settings with shell tools disabled. Check your permissions before enabling the separate voice desktop control switch in local Live. Ask ALICE to open Calculator, click seven times eight, press equals and read the screen. Inspect the task and app approval prompts. You can decline either. A screen can contain sensitive data and your provider may receive screenshots. Pause other desktop control sessions including Skydive. Installing Skydive does not by itself provide a callable Skydive API.

## Privacy and support

Use a fresh test workspace. Never attach real config files, secrets, private screenshots, logs, memory databases or voice recordings to public issues. Report the desktop version, OS, CLI name and a short sanitized reproduction instead.
