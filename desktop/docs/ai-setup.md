# ALICE 配置与诊断

建议先使用设置窗口。首次启动使用独立的 ALICE 数据目录，不导入旧应用的账号、缓存或代理权限。Windows 默认目录为 `%APPDATA%\ALICE`，macOS 为 `$HOME/Library/Application Support/ALICE`（用户主目录下的 Library）。自动验收可在启动前将 `ALICE_USER_DATA` 指向已创建的空目录。Windows 操作步骤见同目录 `ALICE-Windows-Computer-Use.md`。

## 配置

退出托盘程序后可编辑 `config.json`。字段以随包的 `config.schema.json` 为准，示例见 `config.example.server.json` 和 `config.example.full.json`。不要照抄示例中的密码占位符。建议本人在界面输入访问密码，不把密钥写入脚本、命令行、截图或报告。导入现有 `secrets` 字段会修改配置，应先备份自己的文件。

```json
{
  "mode": "server",
  "setupComplete": true,
  "server": { "url": "http://127.0.0.1:18880" },
  "conversation": { "replyLanguage": "zh", "inputLanguage": "zh", "ttsEmotion": true },
  "logging": { "logTranscript": false, "uploadToServer": false },
  "agents": { "enabled": false, "workspaces": [] }
}
```

只有设置了真实服务地址且已完成验证时，才适合将 `setupComplete` 写成 `true`。语音协议为 `alicization.v0`，单声道上行 PCM16，16 kHz，80 ms 一帧，播放 44.1 kHz。保持默认采样参数。

## 代理

在「连接」测试服务，在「本机代理」添加专用目录、只保留要用的适配器、允许当前服务器，再点「重新检测」。服务器须在实际会话声明 `client_agents`。仅提供 `client_tools` 的服务器没有这项能力。本仓库的 `configs/pipeline/desk_v28_proactive_companion_acp.yaml` 和 `deploy_v28_proactive_companion_acp.yaml` 提供服务端配置参考。此客户端不会改动服务器。

支持 `codex-acp`、`claude-agent-acp` 或 `claude-code-acp`，以及 `agy acp --stdio`。先安装并按适配器要求登录。仅安装桌面聊天界面或 CLI 不保证有 ACP 适配器。Windows 支持原生可执行文件以及标准 npm 全局启动文件指向的 JS 或 EXE 入口。JS 入口需要 PATH 中的 `node.exe`。若自动检测失败，可在退出程序后设置 `agents.backends.codex.command` 为已核准的 `node.exe` 绝对路径，`args` 为只含适配器 JS 入口绝对路径的数组。请勿配置批处理文件或把凭据放进参数。

`agents.trustedServer` 必须与 `server.url` 一致。只授权可信 HTTPS 根地址或本机环回地址。更改服务器地址后需重新授权。关闭授权、更换代理配置或退出程序会停止代理。默认 `requireSubscription` 拒绝明确报告按 API Key 计费的适配器。未报告计费方式的适配器需自行确认。服务器可经语音转发单次授权。对敏感操作保留人工确认。

## 诊断

完全退出后，在相同数据目录环境下执行 `ALICE.exe --check-config`。程序可能导入本地配置里的凭据、检查连接并写 `logs/config-status.json`。退出码 0 表示检查无错误，1 表示存在错误，2 表示应用已运行。此命令不验证实际收音、扬声器、表情或 ACP 登录。分享结果时只提供错误码、步骤与脱敏截图。
