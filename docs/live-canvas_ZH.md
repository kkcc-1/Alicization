# 实时画布（Live Canvas）

<p align="right">
  <a href="../README_ZH.md">← 返回 README</a> · <a href="live-canvas.md">English</a>
</p>

打开画布后，ALICE 可以一边说话，一边把页面放到角色旁边的屏幕上，可以是幻灯片、示意图，也可以是一张对比表。页面由后台 Agent 来写，写完一页就出现一页。对话安静下来时她会说一句进展，也可以带你逐页讲解。工作还在进行时，你就能用语音翻页、叫停她或者提修改。

画布默认关闭。关闭时它的任何内容都不会进入回复模型。工具列表、规则和每轮提醒与没有这项功能的版本逐字节相同。

逻辑部分由单元测试覆盖，测试中的 Agent 和模型端点都由脚本模拟。面板由一个浏览器测试覆盖。真机运行目前只有短会话，用的是一种合成音色、一套部署，详见[已知局限](#已知局限)。

## 开启方法

用 [`configs/pipeline/deploy_v28_proactive_companion_canvas.yaml`](../configs/pipeline/deploy_v28_proactive_companion_canvas.yaml) 启动服务。它继承 `deploy_v28_proactive_companion_acp.yaml`，只多了 `controller.harness.canvas` 这一块。写进自己的配置时，最少只需要：

```yaml
controller:
  harness:
    background_agents:
      enabled: true          # 画布依赖后台 Agent
    canvas:
      enabled: true
```

如果设了 `ALICIZATION_BENCH=1`，或未开启 `background_agents`，启用画布的服务会拒绝启动。这一块里出现未知的键或超出范围的值，同样无法启动。

## 使用方法

开口要一个能看的东西就行，比如 "make me a few slides on photosynthesis"、「光合作用を図で説明して」。她把活交给后台 Agent，自己马上回话。面板随即打开，页面一页页填进来。

| 你说 | 结果 |
| :--- | :--- |
| "next page"、「下一页」、「次のページ」、"go to page 3"、「回到第一页」 | 立刻翻页，不等回复模型。 |
| "delete this page"、「把第三页删掉」 | 等待一小段静默时间（`commands.write_hold_ms`）后才删除，所以说「把第三页删掉……不，等等」时什么都不会删。 |
| "walk me through it"、「讲一下」 | 她会逐个要点讲解，面板同步跟进，并标出当前要点对应的元素。 |
| 讲解中说 "stop"、「停」、「等一下」、「ストップ」 | 讲解暂停，还在做的页面继续做。暂停期间再说一次「停」，指的就是这项工作本身，按 `stale_results.stop_agent` 的设置处理。 |
| "continue"、「继续」、「続けて」 | 从被打断的那个要点接着讲。 |
| 讲解中途提问 | 她先回答。安静 `lecture.resume_quiet_ms` 之后讲解继续。设了 `auto_resume: false` 时，她会先问要不要继续。 |
| "make the titles bigger"、"skip the history part" | 这是改动请求，见[边做边改页面](#边做边改页面)。 |
| "stop, go to page 3" | 讲解暂停，并执行这句话的后半句。 |

语音命令只有在单独作为整句话说出时才会被识别。"What is on the next page?" 是提问，照常交给回复模型。面板上有同样功能的按钮。你在页面上点了什么、选了什么，会随你的下一句话一起交给回复模型，所以说「讲讲这个」是管用的。

## 工作原理

- **一个画布就是一个目录。** 每个画布任务有自己的工作目录。Agent 负责维护 `manifest.json`，每页写一个自包含的 HTML 文件（设计尺寸 1280×720）。它要遵守的规则会附在给它的指令后面，内容在 [`harness/canvas/artifacts.py`](../src/alicization/harness/canvas/artifacts.py)。
- **一页是否写完由服务端判断。** Agent 自己说写完了不算。监视器每隔 `scan_ms` 查看一次目录。文件是闭合的文档且不再变化时，这一页就发布。Agent 这一轮结束后的最后一次查看则直接发布。已发布的页面按内容哈希保存，所以即使工作目录没了，面板照样能显示这个画布。
- **回复模型通过两个工具操作画布。** 原有的 `handoff` 工具多了两种用法：传 `deliverable: "canvas"` 新开一个画布，传 `task_id` 修改已有的画布。另有一个新工具 `canvas_control`（`show`、`hide`、`goto`、`next`、`prev`、`present`、`pause`、`resume`），用来控制屏幕上显示什么。每一轮，模型还会收到一行文字，说明用户正在看什么。
- **进度播报** 只在不打扰的时候说：你已经安静了 `progress.quiet_ms`，她上一句回复播完已过 `progress.gap_ms`，任务开始超过 `progress.first_after_s`，并且确实有新进展。每个任务最多说 `progress.max_per_task` 句。超过 `progress.absent_after_s` 没人说话也没人碰页面，就不再说。免打扰和危机保护会让它静音。
- **讲解** 由服务端驱动，每次回复讲一个要点。被你打断的要点之后会接着讲。讲解期间被改过的页面，会从头重新讲。

### 边做边改页面

Agent 正在写的时候提修改，它写到一半的那一页不会被丢掉。默认模式下（`steer.mode: boundary`），改动请求会等这一页写完，最多等 `steer.boundary_wait_s`，然后用一条新指令替换正在运行的这一轮。指令里列出已完成的页面，并说明与请求无关的部分不要动。这期间提的多个请求会合并成一条指令。`steer.mode: now` 则立刻替换当前这一轮。Agent 还没开始就提的请求，会并入它的第一条指令。工作结束之后再提修改，就在同一个 Agent 会话里多跑一轮。

只要还没产生结果，修改就可以收回。设了 `stale_results.stop_agent: previous_turn` 时，在提出请求的下一轮说「停」，如果请求还在等那一页写完，或者内置页面生成器还没读到它，这个请求就被丢弃，正在做的页面继续做。如果请求已经替换了当前一轮，它就算作那一轮的任务，这时说「停」会停掉那个任务。页面生成器已经读到的请求则会保留。

页面到底改没改，不以 Agent 的说法为准。只有字节不同的文件才会发布新版本。内置页面生成器更进一步。如果要求修改的页面逐字节原样返回，它会再请求一次，这次只给这一页的备注，不给旧页面。还是一样的话，这一页上报的是「没有变化」，不报「已写好」。回复模型被要求原样转述，并问你看到了什么。

明确针对说话的叫停（「别说了」「闭嘴」「黙って」"stop talking"、"be quiet"）只让她停下声音，并撤回那些结果仅用于语音播报的搜索。后台工作继续：正在做的页面照常完成，会话日志中的 `harness.stop` 会记录 `speech_only: true` 及被保留的任务。没有提到说话的叫停（「停」「算了」"stop"、「别查了」）保持原来的作用范围，两者都提到的（「别说了，取消吧」「别说了，停止任务」）也一样。一次叫停确实结束了后台工作时，回复模型读到的历史里会多一条 `stopped_by_user` 记录，列出这些任务，免得之后的回答还说它们在运行。只要叫停被识别出来，这条记录就紧跟在叫停那句话后面、排在对它的回复之前。叫停当轮的回复读不到它，之后的每一轮回复都能读到。画布上已经没有任务在做时，每轮的屏幕状态行会把一直没出来的页面报告为「未生成」，不会说「还在生成」。

### 内置页面生成器

编码 Agent 出第一页要等一阵，它得先把进程启动起来，再规划、读资料，然后才动笔。普通页面可以直接由服务端调用对话模型来生成。按如下方式配置时：

```yaml
    canvas:
      runner:
        enabled: true
        llm: {base_url: "http://127.0.0.1:18882/v1", model: "<served model name>"}
        concurrency: 3
```

系统会多出一个名为 `canvas_runner` 的后端。它会先调用一次模型拿到页面清单，再逐页调用生成，同时最多并行 `concurrency` 页，且最先生成第一页。`extra_body` 会随每个请求发送，默认用于关闭模型的思考模式。新画布默认交给这个生成器，除非回复模型点名了别的 Agent。它只接画布任务。改动请求会在开始下一页之前被读到：还没写的页面按新要求写，已经写好的只重写与要求有关的那几页。

一个请求给几页，在动笔之前就定了。请求里说了数字，就给那么多页。明确要一套幻灯片或演示稿但没说数字的，给 3 到 5 页。其余情况（「讲讲 X」「给我看看 X 是怎么工作的」）只给一页，把整件事放在这一页里。你马上就能看到，想要下一页时再说。

#### 草稿

还没人看过的页面，模型会边写边显示（`runner.stream`，默认开启）。生成器以流式方式读取回答，把已生成的部分作为 `canvas.draft` 发出去，最多每 0.25 秒一次。草稿是不可交互的静态文档，脚本已被移除，但会像正式页面一样套用样式表排版。面板先显示草稿，正式页面到了再换上。已经在屏幕上的页面被修改时不出草稿：新页面完整之前它保持原样。流中断时，这一页会整页重新请求一次。在一次语音会话中，任务被接受后 1.7 秒出了第一份草稿，正式页面在其后 1.9 到 3.0 秒出来（仅实测过一次）。

对一套页面的修改，回答里只写要变的东西：`add`（新页面，各自注明排在哪个文件之后）、`change`（要重写的页面）、`remove`、`order`，以及新的 `title` 或 `style`。与请求无关的页面不在回答里，也就不会被动到。「第二页再加两个要点」是对那一页的修改。没说主题的「下一页」是新页面，主题由生成器根据这套页面讲到哪里来定。如果回答无法按 JSON 解析，生成器会重新请求一次。仍然失败的话，这一轮会以一句与页面同语言的提示结束，显示在任务列表里，异常原文则写入事件的 `detail`。

#### 内容单

使用内置样式表（`theme_css: default`）时，页面通常不直接写成 HTML。模型写的是一份内容单，几行纯文本：

```
page: content
kicker: 原神故事
title: 提瓦特的七国
lead: 七位神明，七种元素。
[cards]
蒙德 | 自由之城，风神巴巴托斯守护的牧歌之地。 | 风
璃月 | 契约之港，岩神摩拉克斯治下的商贸之都。 | 岩
[note]
旅途从蒙德开始。
```

`harness/canvas/blocks.py` 读取内容单，用固定版式生成页面（`themes/blocks.css`，类名以 `bk-` 开头）：卡片（cards）、要点（bullets）、数据（stats）、条形图（bars）、步骤（steps）、时间线（timeline）、表格（table）、对比（compare）、引言（quote）、正文（text）、标签（tags）和结尾注记（note）。区块每行排一个或两个，字号从五档（32 到 20 px）里选一档让页面放得下，列表会撑满剩余空间。模型从不写颜色、尺寸或标签，所以不会出现文字跑出页面或压在装饰下面的情况。行或区块以 ` @k` 结尾，表示它对应讲解备注 `k`。每套页面从五种装饰（`MOTIFS`）里取一种，各页相同。

内容单会保存在页面里（`<meta name="alice-sheet">`）。你要求修改时，给模型看的是这份内容单，不传页面标记，从而缩短请求。页面还在写的时候，只要已到的几行读起来像内容单，草稿就按这些行排版（图前面如果有一句说明或一个标签，就不出草稿）。要图的请求（示意图、地图或剖面图）仍然用一整页 HTML 来回答，遵守样式表说明里的规则。如果回答中没有任何一行开启 HTML 文档（即行首是 `<!doctype html>` 或 `<html>`，且后面只有标记），无论各行提到什么，都会当作内容单来解析。只要存在这样一行，就按 HTML 文档处理，前面带有一句说明或一个标签也一样，除非内容毫无疑问以内容单开头（第一行是区块名，或者前两行是字段和区块名）。自定义样式表没有这些版式，用它时每页仍然是 HTML。

每页上限：6 个区块；9 张卡片、8 个要点、6 项数据、10 根条、6 个步骤、7 个时间点、12 行表格、8 行对比。超出的部分会被丢弃。这样还放不下的页面由页面桥接脚本缩小，最多缩到 0.7。

#### 说了要做却没派活

回复模型有时嘴上说「我来做这一页」，却没有调用 `handoff`，在边想边说的两档里尤其常见，因为那时它是先说后想。你听到的是已经开工，等来的却什么都没有。如果你请求的是页面工作，而她在回复的第一轮口头表示正在做却没发起调用，控制器就会用你的原话作为指令代为发起调用：屏幕上已有画布就交给它，没有则新开一个。会话日志会记录一条 `harness.promised_call`。判定时，双方的话都按分句解析（`harness/canvas/promise.py`）。你的话里需要包含表示「做」的动词（「做」「加」「改」「作って」"add"），且该分句既没有把它收回，也不是在问做完没有（「别改了」「取消第二页的生成」「做好了吗」）。她的回复里也需要有一个分句用这类动词表示现在就做，且这个分句不能带有收回、仅作提议或已经做完的意思（「我先不改了」「无法帮你生成」「我可以帮你加一页」「已经给你做好了」）。回复或你的话里还要出现表示页面的词，反过来问你问题的回复不算承诺。所以只是听起来像承诺的回复不会触发任何动作，比如对「帮我总结一下这几页」回答「我来给你做个总结」，不会生成页面。语音页面命令已经生效的那一轮不补调用（「删掉这一页」已经把页面删了，她那句「好的，这就删掉」只是确认），只有一句叫停的那一轮也不补。规则拿不准时宁可放行。漏掉一次承诺，结果只是和没有这项检查时一样；误判一次，却会启动你并不想要的工作。因超出回复模型的 token 上限而被截断的工具调用同样不会执行。日志会记录 `harness.tool_call_cut`，并在对话历史中补一条「什么都没启动」的记录，除非这次调用随后由控制器代为发起了。

`llm` 可以是任何兼容 OpenAI 的对话端点（设置项见 `harness/llm.py`）。没有 `base_url` 和 `model` 时，不提供这个生成器。开了 `background_agents.require_subscription` 时，需要 API 密钥的端点（`llm.api_key_env`）也不提供。

`configs/pipeline/deploy_v28_proactive_companion_canvas_deepseek.yaml` 是开启了这个生成器的画布叠加配置，背后用 `deepseek-flash`，密钥从 `CANVAS_LLM_API_KEY` 读取。同一个请求（三页光合作用）做过一次语音测试：走 ACP 的编码 Agent 在请求后 86 秒出第一页、193 秒出第三页，中间有六次权限询问；生成器在任务被接受后约 15 秒出第一页、约 17 秒三页出齐，没有询问。两边各只跑了一次。

## 配置

所有键都在 `controller.harness.canvas` 下。表中是默认值。

| 键 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `enabled` | `false` | 以下所有功能的总开关。 |
| `root` | `<background_agents.default_cwd>/canvas` | 画布工作目录创建在哪里。设了 `background_agents.allowed_cwd_roots` 时，必须在其范围内。 |
| `store` | 与 `background_agents.state_path` 同级 | 已完成页面的快照。不能是 `root` 或它的上级目录。放在 `root` 下面时，只能是紧挨 `root` 的下一级目录，且名字以点开头（那里其他名字都是用户目录）。设成别的值服务不会启动。什么都没设、状态文件旁边又恰好是放画布的地方时，使用 `<root>/.store`。 |
| `auto_allow_scoped_writes` | `false` | 见[安全](#安全)。 |
| `max_pages` | `30` | 每个画布的页数上限，超出的忽略。 |
| `max_page_bytes` | `1500000` | 超过这个大小的页面文件会被忽略。 |
| `scan_ms` | `400` | 多久查看一次画布目录（最小 50）。 |
| `progress.enabled` | `true` | 她主动说的进度播报。 |
| `progress.first_after_s` | `15` | 开始不到这么久的任务只报结果。 |
| `progress.min_gap_s` | `25` | 两次进度播报的间隔。 |
| `progress.quiet_ms` | `3000` | 你上次说话之后的静默时长。 |
| `progress.gap_ms` | `2000` | 她上一句回复播完之后的间隔。 |
| `progress.max_per_task` | `4` | 每段工作最多说几句。 |
| `progress.visible_gap_factor` | `2.0` | 你正看着画布时，间隔乘以这个系数。 |
| `progress.stall_s` | `90` | 这么久没有新进展：最多说一次「还在做」。 |
| `progress.absent_after_s` | `180` | 这么久没人说话也没人碰页面：什么都不说。 |
| `commands.enabled` | `true` | 不经回复模型直接生效的语音页面命令。讲解中的「停」无论这个开关怎么设都会暂停讲解。 |
| `commands.write_hold_ms` | `1200` | 删除类命令生效前要等的静默时长。 |
| `steer.mode` | `boundary` | `boundary` 或 `now`。 |
| `steer.boundary_wait_s` | `12` | 一次改动最多等多久让当前页写完。 |
| `lecture.page_gap_ms` | `1200` | 讲解时两页之间留出的空档。 |
| `lecture.resume_quiet_ms` | `2500` | 答完插话之后，安静多久再继续讲解。 |
| `lecture.auto_resume` | `true` | `false`：先问一次要不要继续。 |
| `lecture.revision_wait_s` | `20` | 提出改动后，正在讲的那一页最多等多久。 |
| `theme_css` | 未设置 | `default`（内置样式表）、某个 `.css` 文件的绝对路径，或不设置：页面自带样式。见[页面外观](#页面外观)。 |
| `theme_guide` | 未设置 | 一个文本文件的绝对路径，告诉写页面的模型样式表里有哪些类名（最多 6000 个字符）。内置样式表自带一份。 |
| `theme_palette` | `theme_css: default` 时为 `anime/nilou` | 页面用的配色，写成 `category/id`。仅内置样式表可用。 |
| `runner.enabled` | `false` | 内置页面生成器。 |
| `runner.stream` | `true` | 还没人看过的页面边写边显示。见[草稿](#草稿)。 |
| `runner.llm` | 无 | 预设名，或 `{base_url, model, api_key_env, ...}`。直接写在配置里的 `api_key` 会被拒绝。 |
| `runner.concurrency` | `3` | 同时请求的页数。 |
| `runner.extra_body` | 未设置 | 随每个请求发送，叠加在 `llm` 的 `extra_body` 之上。它没设、`llm` 也没有自己的 `extra_body` 时，发送 `{chat_template_kwargs: {enable_thinking: false}}`，本地 vLLM 端点靠这个关闭思考。端点需要别的参数时自行设置。`{}` 表示不额外发送任何内容。 |

把 `NAME.min.js` 放进 `web/vendor/canvas-libs/`，就能给页面提供图表库。页面用 `<script data-alice-lib="NAME"></script>` 引用，服务端会把它内联进去。仓库本身不带任何图表库。

### 页面外观

不设 `theme_css` 时，每页自带样式，写成什么样由写页面的模型决定。设 `theme_css: default` 时，内置样式表（`harness/canvas/themes/default.css`）会被放进每一页，排在页面自己的样式之前：一张 1280x720 的版面，从不滚动，没有动画，颜色一律通过变量引用。写页面的模型会拿到样式表的组成说明（`themes/default.txt`），自己不写颜色。区块高度超出版面的页面由页面桥接脚本缩小，最多缩到 0.7。

变量的值来自配色。共有 20 套，分四类：动漫（8 套，默认 `anime/nilou`）、博物馆名画（5 套）、期刊（4 套）和传统色（3 套）。每套有一个满分 5 分的推荐度，显示在面板上。`theme_palette` 决定页面默认用哪一套。在面板里先选类别再选配色：已显示的页面立刻换色，不用重新加载，选择保存在浏览器里。服务端每个会话发送一次列表，事件名为 `canvas.themes`。

自定义样式表（`theme_css: /abs/path/x.css`，并用 `theme_guide` 把类名告诉写页面的模型）用法相同，只是没有配色，也没有内容单版式。仓库里的画布配置通过 `ALICIZATION_CANVAS_THEME_CSS`、`ALICIZATION_CANVAS_THEME_GUIDE` 和 `ALICIZATION_CANVAS_THEME_PALETTE` 设置这三个键。设为 `off` 即关闭主题。

### 后台 Agent 的会话选项

ACP Agent 可以为一个会话上报可选项：用哪个模型、思考多深。它启动时用的是自己的默认值，有些 Agent 的默认值恰好是最慢的那档。`config_options` 用来设置这些选项：

```yaml
    background_agents:
      config_options:
        agy: {model: gemini-helium, thought_level: medium}
```

同一个键也可以写在后端注册配置的条目里（`backends: [{name: agy, ..., config_options: {...}}]`）。`background_agents` 下的那份会按后端覆盖在它上面。无论新建还是恢复会话，这些选项都会在选定审批模式之后，按书写顺序通过 `session/set_config_option` 逐一设置。如果填了 Agent 不提供的 id 或取值，或者请求被拒绝、应答返回了另一个值，会话都会失败并附上可选项清单。任务不会退回到 Agent 的默认值上去跑。审批模式不用这种方式设置（用 `session_mode`）。不写 `config_options` 就什么都不发送，仓库里的配置也都没有写：这些 id 和取值是各 Agent 自己定的，不同 Agent、不同版本都不一样。在一台机器上，带上面两项的 `agy` 会话在发起后 1.1 秒就绪，一个单词的回答用了 1.5 秒。只跑过一次。

## 协议

画布在现有的 `/ws` 连接上新增六种事件。页面没有 HTTP 路由。

| 方向 | 事件 | 字段 |
| :--- | :--- | :--- |
| 服务端 → 网页 | `canvas.boards` | `boards: [{canvas_id, revision, status, title, pages: [{index, id, title, rev, ready}], plan, steers, ...}]`。画布有变化时发送。第一次发送是在会话报出用户（`session.update.user_id`）或用户开口说话之后，刚连上的 socket 收不到列表。 |
| 网页 → 服务端 | `canvas.fetch` | `canvas_id, page, rev, id` |
| 服务端 → 网页 | `canvas.page` | `canvas_id, page, rev, id, html`，或 `canvas_id, page, rev, id, missing: true` |
| 服务端 → 网页 | `canvas.view` | `canvas_id, page?, step?, visible?, reason, seq`。`reason` 取 `lecture`、`tool` 或 `command`。`seq` 是一个会话内视图的计数。 |
| 网页 → 服务端 | `canvas.state` | `canvas_id, page, rev, title, headings, selection, focus, mode, visible, view, interacted, turned, seq`。`view` 是网页在本会话中收到的最新一条 `canvas.view` 的 `seq`，收到第一条之前为 `0`。最新一条到达之前发出的上报，不会被当作用户当前所在的位置。`turned` 只在用户用面板自带按钮翻页时才设置。 |
| 网页 → 服务端 | `canvas.action` | `action, canvas_id, page?`。由面板自带的按钮发出。 |

`page` 是位置（从 0 开始），删页或调整顺序后会变。`id` 指页面本身，始终不变，所以请求某个位置时，如果那里已经换成了别的页面，回答是 `missing`。

在页面内部，Agent 用 `data-step="N"`（从 1 开始，manifest 里每条备注对应一个）标出讲解说到的地方，用 `data-alice-id="slug"` 标出你可能会指的东西。服务端给每页加一小段脚本，通过 `postMessage` 与面板通信：面板发来的 `alice-canvas:cue` 标出某一步并滚动到那里，页面发出的 `alice-canvas:state` 上报标题、你选中的内容和你点击的元素。

## 安全

页面由模型写成，所以浏览器把它们当作不可信内容。

- 页面加载在 `<iframe sandbox="allow-scripts" srcdoc>` 里：源是不透明的，没有 cookie，没有存储，也访问不到外层应用。
- 文档开头是一条 `default-src 'none'` 的 Content-Security-Policy，只允许内联脚本和样式，以及 `data:` / `blob:` 媒体。页面无法通过网络加载或发送任何东西。
- 从页面传回来的文字（标题、小标题、你选中的内容、你点击的元素）都当数据处理：先截短，去掉控制字符和括号字符，加上引号，然后才给回复模型看。页面正文从不进入回复模型。`manifest.json` 里的讲解备注会在讲解时进入，方式和 Agent 的结果一样。
- 监视器只读画布目录里的普通文件。符号链接、其他类型的文件，以及不是普通页面名的文件名，一律跳过。
- 后台 Agent 写入文件前照样要先请求许可，和执行其他任务时一样。设了 `auto_allow_scoped_writes: true` 后，会对一类请求直接放行：所有路径都解析到该任务所属画布目录之内的文件写入或编辑。相对路径只有在工具调用运行于该目录、且路径由普通名字（字母、数字、`.`、`_`、`-`）组成时才算数。`~/.bashrc` 或 `$HOME/x` 仍要询问。如果调用中自行指定了工作目录，无论路径如何都要询问，除非指定的正是画布目录本身、只出现一次，且是完整路径。工具输入必须是单个文件的形式：一个文件名、它的文本或替换内容，此外别无他物。补丁、文件或改动列表，以及未知的键，即使旁边附带了画布目录里的文件也要询问，因为这类输入可能写到其他位置。Shell 命令、网络访问和其他位置的路径照旧询问。一页的内容通常会超过权限记录为工具输入保留的 16,000 个字符，因此这项检查直接读取 Agent 发来的原始请求，逐一核对每个键和每条路径。关闭时，每次写页面都会用语音问你：在一次真实会话中，三页的内容约三分钟里问了六次。仓库里的画布叠加配置默认把它打开。设为 `false` 则每次写入都询问。
- 用语音回答权限询问，必须有用户自己的话。什么时候调用 `respond_permission` 由回复模型决定，但只有当用户刚说那句话的语音转写中，有一个分句以相应的「是」或「否」开头时，该调用才会被接受（`harness/consent.py`）。一句提问，或者一句对被询问的抱怨，都不算回答：请求保持待定，面板上的按钮也还在。
- 用面板按钮回答的权限，回复模型是听不到的，所以以前它会继续追问你已经给过的答案。设 `background_agents.tell_panel_answers: true` 后，答案会留给回复模型：对那条请求调用 `respond_permission` 会返回 `already_answered` 和当时的决定，你下一轮的提醒里也会说一次「已在页面上回答」。默认关闭。
- 内置页面生成器不运行任何工具。它只往给定的画布目录里写 `manifest.json` 和页面文件。

## 与边想边说搭配

`configs/pipeline/deploy_v28_proactive_companion_canvas_tws.yaml` 把画布和 `deploy_v28_tws.yaml` 的边想边说（TWS）回复 worker 配在一起。它继承画布配置，在普通 worker 之外加上本地 Qwen3.8-27B 的两档 TWS，并把 Speak-First 档设为默认。画布那一块没有变化。启动时带上拉起 TWS worker 的开关：

```bash
START_TWS=1 bash scripts/deploy_rtx5090.sh start --config configs/pipeline/deploy_v28_proactive_companion_canvas_tws.yaml
```

这些 worker 跑在 `qwen38` 已经在用的本地 vLLM 服务上，所以不会再加载第二个模型。网页顶部的「并列思考」（Parallel Mind）开关可以在会话中途在普通 worker 和两档之间切换。不带 `START_TWS=1` 时，用 `deploy_v28_proactive_companion_canvas.yaml`，它和以前一样，只有 `qwen38`。

`harness/canvas/` 里没有任何代码导入回复模型或控制器的代码。画布只通过工具 schema、工具结果、通知信封和每轮提醒接触模型，所以 TWS worker 不需要为画布做任何改动。

这个组合在真机上做过一次冒烟测试（2026-12-31，Speak-First 档，真实语音）：一句语音请求触发了一次 `handoff` 调用并生成了一页；让她收起画布、再重新打开，各触发一次 `canvas_control` 调用；思考内容和工具标记都没有进入说出来的回复。在开关处切换之后，Think-First 档和普通 worker 各回答了一轮。讲解、改动请求和页面命令还没有在 TWS 下跑过。

## 已知局限

- 测试使用的是由脚本模拟的 Agent、模型端点和话轮状态。真机运行目前只有短会话，用的是一种合成音色、一套部署，所以回复模型的措辞、时机和工具选择只能说见过它们能用，没有做过测量。
- 语音命令是照着例句写的，没有用真实的 ASR（自动语音识别）输出校准。听错的命令会落到回复模型那里，它仍然可以调用 `canvas_control`。
- 内置页面生成器只接过一个真实模型（`deepseek-flash`），跑过几次简短的语音会话。其中一次（边想边说档，四次页面请求）里，页面在请求说完后 5.8 到 6.5 秒就绪。不经语音端直接请求时，内容单页面用了 2.2 到 2.5 秒，画图的页面用了 5.1 秒。各只跑了一次，页面质量没有测量。图仍然是自由的 HTML，上面的标签可能重叠。被移出的页面，生成器不会删除它的文件，只是不再列出，文件名也不会复用给其他页面。
- 内容单版式只在一台机器的字体环境下，用无头 Chrome 以 1280x720 看过。高度按字符数估算，换一种字体可能差几个百分点。放不下的部分由页面桥接脚本的缩放处理。
- 「说了要做却没派活」的检查是一套中日英三种语言的词语规则，词语规则总会漏掉一些说法：请求或承诺用了它不认识的词，就不会补调用（「再来一页」里没有表示「做」的动词）。它有单元测试，在几次真机会话里触发过。
- 桌面端托管的 Agent（Electron 客户端）做不了画布：它们的文件在你的电脑上，服务端看不到。画布会交给服务端的 Agent。
- 面板只在当前版本的 Chrome 里测过。
- 回复 worker 用固定话术回应单独一句「停」时，「可以说继续」的提示不会说出来（它写在模型本该读到的提醒里）。
- 同一时间只显示一个画布。讲解时页面不滚动，一个画布最多容纳 `max_pages` 页。
