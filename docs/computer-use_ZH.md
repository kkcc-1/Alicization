# 电脑操作（`cua_runner`）

<p align="right">
  <a href="../README_ZH.md">← 返回 README</a> · <a href="computer-use.md">English</a>
</p>

`cua_runner` 是 ALICE 自己的电脑操作执行器。它盯着一个窗口，每次让视觉模型给出一步操作，先判断这一步要不要你点头，再去执行，然后重新看屏幕。模型说任务完成以后，执行器会再看一次屏幕核对，核对通过才算完成。

这个分支里有两部分：

- 执行器本身，能在脚本化的屏幕上运行（回放事先录好的页面）。
- 通过 [Cua Driver](https://github.com/trycua/cua/tree/main/libs/cua-driver) 连接真实 macOS 窗口的链路，外加一个只读探测命令，供第一次连接时使用。

这个分支是从 `codex/alice-desktop-beta` 切出来的，所以也带着那个分支相对 `main` 多出来的改动。

**它现在还做不到的事。** 它是一条开发用命令，还算不上产品功能。服务端没有任何配置会启用它，对话模型调用不到它，语音也还没接上。连接真实 Mac 的那部分代码只在模拟驱动上测过，模拟驱动是照着 Cua Driver 的源码写的。**它还没有在真实的 Mac 或真实的 Cua Driver 上运行过。**详见[已知局限](#已知局限)。

## 分支里有什么

| 部分 | 文件 | 状态 |
|------|------|------|
| 数据结构和 `Computer` 协议（`observe`、`act`、`status`、`close`） | `src/alicization/harness/cua/types.py` | 有测试 |
| 模型可以要求的操作，以及回答怎样变成一个决定 | `actions.py` | 有测试 |
| 两次模型调用（决定、核对）和按接口区分的 `Profile` | `model.py` | 有测试，另有两个真实模型在两个脚本化任务上各跑过一次 |
| 哪些操作需要确认 | `risk.py` | 有测试 |
| 步骤循环：会话、确认、预算、停止 | `runner.py` | 有测试 |
| 开发用的脚本化机器 | `replay.py`、`tests/fixtures/cua/` | 有测试 |
| 在一对字节流上跑的 MCP | `wire.py` | 在模拟驱动上测过 |
| 把真实 macOS 窗口包装成 `Computer` | `driver.py` | 在模拟驱动上测过，没在 Mac 上跑过 |
| 命令行：回放、真实窗口、探测 | `__main__.py` | 同上 |
| 链路在 Mac 这一侧的脚本 | `scripts/cua_mac_link.sh` | 在模拟驱动上测过，没在 Mac 上跑过 |

## 在脚本化屏幕上试用

一个场景包含一组录好的页面，以及页面之间怎么跳转的规则。测试里带了两个：`settings_dark_mode` 和 `feedback_send`。

```bash
export OPENROUTER_API_KEY=...        # 也可以换成任何 OpenAI 兼容接口的密钥
PYTHONPATH=src python -m alicization.harness.cua \
    --scenario tests/fixtures/cua/settings_dark_mode \
    --base-url https://openrouter.ai/api/v1 --model anthropic/claude-sonnet-5.6 \
    --api-key-env OPENROUTER_API_KEY --allow-api-key-billing --tool-choice auto --out trace.json
```

带密钥调用的接口按量计费，所以命令要求显式加上 `--allow-api-key-billing`。密钥从你指定的环境变量里读取，不会打印出来。

运行记录（trace）逐步列出每一步的类型、目标和说明，还有它的风险类别和结果，以及模型耗时和 token 用量。记录里另有两个不能混为一谈的结论。`verified` 是模型和它自己的核对得出的结论，`goal_reached` 是场景的目标状态有没有真的达到。退出码跟随后者。达到目标为 0，没达到为 1，无法启动或记录写不出来为 2。

命令行旁边没有人可以问，所以确认请求由命令自己回答。不加 `--auto-allow` 时一律回答“拒绝”。`feedback_send` 的最后一步是点“发送”按钮，所以不加 `--auto-allow` 时运行会停在那里并以 1 退出。这说明门禁在起作用。

## 连接真实的 Mac

模型调用和执行器跑在 ALICE 代码所在的机器上（比如一台服务器），桌面在另一台机器上。连接由 Mac 主动发起，服务器不需要能访问到 Mac：

```
 Mac                                               服务器
 cua-driver mcp --legacy-mcp  ⇄  ssh -T  ⇄  python -m alicization.harness.cua --driver-stdio ...
 （负责看和点）                                （模型调用、门禁、运行记录）
```

`scripts/cua_mac_link.sh` 把两边的标准输入输出接在一起。标准输出只传协议数据。给人看的内容都写到标准错误，也就是 Mac 上的终端：连上了什么，在桌面上做的每一件事（打字只显示字符数），每一次确认和它的回答，以及最后怎么结束的。

### Mac 上需要准备

- macOS 14 或更高版本。
- Cua Driver。按它自己的文档安装，并授予“辅助功能”和“屏幕录制”两项权限。`cua-driver doctor` 会报告缺了什么。
- 这个分支里的 `scripts/cua_mac_link.sh`（POSIX `sh`，没有其他依赖）。
- 一个能 `ssh` 登录的账号，登录的是检出了这个分支的那台机器。

### 第一步：只看不动

探测命令只看一个应用的一个窗口，不发送任何输入，也不调用模型。先打开应用，然后运行：

```bash
sh cua_mac_link.sh ssh -T you@server \
  'cd /path/to/Alicization && PYTHONPATH=src python -m alicization.harness.cua \
     --driver-stdio --app com.apple.calculator --probe /path/to/probes/first'
```

它会写出 `probe.json` 和 `window.png`。前者记录驱动提供了哪些工具，窗口是怎么选中的，以及窗口坐标和截图怎样对应。两个文件放在只有属主可读的目录里，已有的文件不会被覆盖。应用用 bundle id 或者准确的名称来指定。

### 第二步：执行任务

```bash
sh cua_mac_link.sh ssh -T you@server \
  'cd /path/to/Alicization && PYTHONPATH=src python -m alicization.harness.cua \
     --driver-stdio --app com.apple.calculator --task-file /path/to/task.txt --out /path/to/trace.json \
     --base-url https://openrouter.ai/api/v1 --model anthropic/claude-sonnet-5.6 \
     --api-key-env OPENROUTER_API_KEY --allow-api-key-billing --tool-choice auto'
```

密钥放在服务器的环境变量里，比如用一个小的包装脚本从文件里读出来，不要写在命令行上。真实桌面没有脚本化的目标，所以退出码跟随执行器自己的结论。任务完成且核对通过为 0，其他情况为 1，无法启动为 2。

任何一边结束，链路脚本都会让另一边也结束，按 Ctrl-C 则两边一起结束。`CUA_LINK_DRIVER` 可以更换驱动命令（默认是 `cua-driver mcp --legacy-mcp`）。

## 工作方式

**一次一步。** 模型能调用五个函数：`click`、`type_text`、`wait` 作用于屏幕，`done` 和 `fail` 结束本轮。模型的一次回答只产生一个决定，取第一个调用。同一次回答里多出来的调用会被丢弃，并告诉模型。没法照原样执行的回答不会被猜着修补，比如没有调用或函数不认识，元素不在列表里，坐标落在截图之外，文字为空或过长。连续两次这样的回答就结束本轮。

**目标。** 目标可以是随截图一起给出的列表里的元素（`e1`、`e2`……），也可以是一个坐标点。坐标有两种写法，因为不同模型擅长的不一样：`norm1000` 和 `pixel`（用 `--coords` 选择）。

**说完成要核对。** 模型调用 `done` 以后，执行器会重新看屏幕，再让模型判断一次任务在这个屏幕上是否已经完成。回答“是”才算完成。被否决两次，本轮按失败结束。

**预算。** 每一轮有步数上限和一个总的截止时间。模型调用和核对的时间算在里面，等待确认和暂停的时间也算。在没有变化的屏幕上重复同一个操作，第三次会提醒模型，第五次结束本轮。

**只操作一个窗口。** 在真实桌面上，应用由发起连接的人指定。它的进程和最前面的窗口在第一次观察时固定下来，之后不会更换。窗口没了，工作就结束。输入以后台方式投递给这个窗口。文字不会打到“键盘焦点碰巧所在的地方”。

## 哪些操作要你点头

每个操作执行之前都要经过一道确定性的门禁。门禁读取操作所触及控件的角色和名称。模型自己的判断只能让门禁更严，不能放宽。

| 类别 | 处理方式 | 例子 |
|------|----------|------|
| `navigate` | 直接执行 | 打开菜单，在搜索框里打字 |
| `commit` | 每次都问 | 名称里带发送、支付、删除、安装、提交、发布、退出登录、允许、确认的控件（中文、英文、日文都认）；在搜索框和地址栏以外的地方打完字按回车；点击一个不知道下面是什么控件的坐标 |
| `refused` | 谁要求都不做 | 往要求输入密码的地方打字，按输入框的系统标记或名称判断 |
| `rejected` | 不做，也不问 | 被禁用的控件；执行器没有的操作类型 |

一次批准只对一个屏幕上的一个操作有效。得到批准以后，执行器会重新看一次屏幕，原来的控件还在才执行。如果变了，就什么都不做，并告诉模型。如果一个操作有没有生效无从得知（比如执行途中链路断了），执行器会如实告诉模型，自己不会重试，模型再次要求同一个操作时会被标记为“重复”。

## 停止

在真实桌面上的运行可以由三种情况停下来：按 Ctrl-C 或收到信号，链路断开，或者 Mac 上的终端没了。终端上的那些行是你了解桌面上发生了什么的途径，所以只要有一行写不出去，就不再做任何事。这三种情况下，从那一刻起都不会再向桌面发出任何请求，之后才到的确认请求一律回答“拒绝”，运行记录里会写明停止的原因。

有一个限制去不掉：停止到来时已经在路上的那一次请求已经发出去了。它是最后一次。

你自己在用 Mac 或者屏幕锁定的时候，驱动会拒绝输入，运行会等待，最长等 `pause_timeout_s`。

## 哪些数据会离开这台机器

- 执行任务时，每一步都会把该窗口的截图和控件列表（角色和名称）发给你选择的模型接口。窗口以外的内容不会被截取。
- 运行记录里不保存截图、任务原文和打过的任何文字（只保存长度）。
- 探测不调用模型。探测记录和窗口截图留在你指定的目录里。
- 驱动写给人看的文字（摘要、提示）不会转给模型，转过去的只有代码和执行器自己的句子。

## 配置

命令行选项：`--coords norm1000|pixel`、`--tool-choice required|auto`、`--max-elements`、`--hide-elements`、`--max-steps`、`--max-seconds`、`--settle-s`、`--timeout-s`、`--extra-body`、`--llm-preset`。

一轮的各项上限（`RunnerSettings`），下面都是默认值：

| 键 | 默认值 | 含义 |
|----|--------|------|
| `max_steps` | 40 | 每轮的模型决定次数，不管可不可用 |
| `max_seconds` | 600 | 每轮一个截止时间 |
| `pause_timeout_s` | 120 | 你在用机器时，一轮最多等多久 |
| `verify_rejections` | 2 | “已完成”最多可以被核对否决几次 |
| `permission_timeout_s` | 300 | 一次确认最多等多久 |
| `settle_s` | 0.4（真实桌面为 0.5） | 操作之后等多久再看屏幕 |
| `invalid_decisions` | 2 | 连续几次不可用的模型回答 |
| `action_errors` | 3 | 连续几次操作失败 |
| `stuck_hint` / `stuck_fail` | 3 / 5 | 在没变化的屏幕上重复同一操作 |

不认识的键和超出范围的值会被拒绝。

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua.py'          # 执行器，100 项
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua_driver.py'   # 链路和适配层，93 项
```

测试用的是脚本化的模型接口、脚本化的屏幕和模拟驱动，不需要联网，也不需要 Mac。

用真实模型跑过的只有那两个脚本化场景：`anthropic/claude-sonnet-5.6`（经 OpenRouter）和 `deepseek-flash`，显示和隐藏元素列表两种配置各跑一次。每一次都达到了目标，用了 2 到 3 个操作、4 到 5 次模型调用。这只是 8 次简单的运行，不能当作成功率。

## 已知局限

- **还没有碰过真实的 Mac。** 适配层和链路是照着 Cua Driver 的源码写的，测试用的模拟驱动也出自同一次阅读。代码审查中发现过一个任何测试都抓不到的问题，因为模拟驱动里没有那种情况（一个已有内容、只靠占位提示来命名的输入框）。第一次真实连接多半需要修改。
- **还没有接入 ALICE。** 服务端没有配置会启用这个后端，对话模型和语音都发起不了任务。确认请求由命令行回答，还没有交给人来回答。
- **只有三种操作。** 点击、打字和等待。不能滚动，不能拖拽，除了打字后的回车以外没有键盘快捷键。需要这些操作的任务做不了。
- **只能操作一个应用的一个窗口。** 不能在应用之间切换，不能操作第二个窗口，也处理不了以独立窗口弹出的对话框。
- **真实桌面只支持 macOS**，走的是 Cua Driver 的单项工具（`--legacy-mcp`）。
- **门禁靠名称判断。** 名称说明不了用途的控件（比如没有标签的图标）只能凭仅有的信息判断。点击没有控件信息的坐标则每次都会问。输入框有标题时以标题为名，所以只有占位提示写着“密码”的情况读不到。被 macOS 标记为安全输入的框不管叫什么都会拒绝。
- **效果没有量化。** 没有基准测试结果，没有真实应用上的成功率，也没有测过真实屏幕上的小目标。
- **截图会发给模型服务商。** 只在内容可以外发的窗口上使用。
