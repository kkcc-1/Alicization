# Live Canvas

<p align="right">
  <a href="../README.md">← Back to README</a> · <a href="live-canvas_ZH.md">中文版</a>
</p>

With the canvas on, ALICE can put pages on the screen next to her character while she talks: slides, a
diagram, or a comparison table. A background agent writes the pages, and they appear one at a time as each
finishes. When the conversation is quiet, she tells you how the work is going; she can also walk you through
the pages. While the work is still running, you can turn pages, stop her, or ask for changes by voice.

The canvas is off by default. When it is off, nothing from it reaches the reply model: the tool list, the
rules, and the per-turn reminder are byte-identical to a build without the feature.

The logic is covered by unit tests using scripted agents and a scripted model endpoint, and the panel is
covered by a browser test. Live runs so far have been short sessions with one synthetic voice on one
deployment; see [Known limits](#known-limits).

## Turning it on

Start the server with
[`configs/pipeline/deploy_v28_proactive_companion_canvas.yaml`](../configs/pipeline/deploy_v28_proactive_companion_canvas.yaml).
It extends `deploy_v28_proactive_companion_acp.yaml` and adds one block, `controller.harness.canvas`. In your
own config, the minimal form is:

```yaml
controller:
  harness:
    background_agents:
      enabled: true          # the canvas needs background agents
    canvas:
      enabled: true
```

The server refuses to start with the canvas on when `ALICIZATION_BENCH=1` is set or when `background_agents`
is off. Unknown keys and out-of-range values in the block also prevent startup.

## Using it

Ask for something to look at: "make me a few slides on photosynthesis", 「光合作用を図で説明して」. She hands the work to a
background agent and answers at once. The panel opens and fills in page by page.

| You say | What happens |
| :--- | :--- |
| "next page", 「下一页」, 「次のページ」, "go to page 3", 「回到第一页」 | The page turns at once, without waiting for the reply model. |
| "delete this page", 「把第三页删掉」 | The page is removed after a short silence (`commands.write_hold_ms`), so that "delete page three... no, wait" removes nothing. |
| "walk me through it", 「讲一下」 | She walks through the pages one point at a time. The panel follows along and marks the element each point refers to. |
| "stop", 「停」, 「等一下」, 「ストップ」 during a walkthrough | The walkthrough pauses, while any pages still being made continue. Said again while paused, "stop" applies to the background work itself and is handled according to `stale_results.stop_agent`. |
| "continue", 「继续」, 「続けて」 | The walkthrough resumes from the point where it was interrupted. |
| A question in the middle of a walkthrough | She answers it. After `lecture.resume_quiet_ms` of silence, the walkthrough resumes (or she asks whether to continue when `auto_resume: false`). |
| "make the titles bigger", "skip the history part" | A change request. See [Changing pages while they are made](#changing-pages-while-they-are-made). |
| "stop, go to page 3" | The walkthrough pauses, and the rest of the sentence is carried out. |

A spoken command is only recognised when it is the whole utterance. "What is on the next page?" is a question
and goes to the reply model as usual. The panel has its own buttons for the same actions; whatever you click
or select on a page is passed to the reply model with your next sentence, so "explain this one" works.

## How it works

- **A canvas is a directory.** Each canvas task gets its own working directory. The agent keeps
  `manifest.json` up to date and writes one self-contained HTML file per page (1280×720 design size). The
  rules it follows are appended to its instructions; they live in
  [`harness/canvas/artifacts.py`](../src/alicization/harness/canvas/artifacts.py).
- **The server decides when a page is finished**, not the agent. A watcher checks the directory every
  `scan_ms`. A page is published once its file is a closed document and has stopped changing, or right away in
  the final scan after the agent's turn ends. A published page is stored by content hash, so the panel can
  still show a canvas after its directory is gone.
- **The reply model has two handles.** The existing `handoff` tool takes `deliverable: "canvas"` to start a
  canvas and `task_id` to change one. One new tool, `canvas_control` (`show`, `hide`, `goto`, `next`, `prev`,
  `present`, `pause`, `resume`), controls what is on screen. Every turn, the model also receives one line
  describing what the user is looking at.
- **Progress** is spoken only when it would not be in the way: you have been quiet for `progress.quiet_ms`,
  her last reply ended `progress.gap_ms` ago, the task is older than `progress.first_after_s`, and there is
  news. Updates stop after `progress.max_per_task` lines, or when nobody has spoken or touched the page for
  `progress.absent_after_s`. Do-not-disturb and the crisis guard also silence them.
- **The walkthrough** is driven by the server, one point per reply. Any point you interrupt is resumed, and a
  page that changed in the meantime is presented again from the top.

### Changing pages while they are made

A change requested while the agent is writing does not discard the page currently in progress. By default
(`steer.mode: boundary`), the request waits until that page finishes, at most `steer.boundary_wait_s`, and
then replaces the running turn with a new instruction that lists the finished pages and tells the agent to
leave untouched whatever the request is not about. Multiple requests made while waiting are combined into one
instruction. Setting `steer.mode: now` replaces the turn at once. A request made before the agent has even
started is folded into its first instruction. Once the work has ended, a change runs as one more turn in the
same agent session.

A change can be cancelled as long as it has not taken effect yet. With
`stale_results.stop_agent: previous_turn`, saying "stop" in the turn right after the request drops it if it is
still waiting for a page to finish, or if the built-in page builder has not read it yet; the pages already
being made continue. A request that has already replaced the running turn is a task of that turn, so "stop"
stops that task. A request the page builder has already read stays in effect.

Whether a page actually changed is not taken on the agent's word: a new revision is published only for a file
whose bytes differ. The built-in page builder goes one step further. When a page it was asked to change comes
back byte-for-byte identical, it retries once from the page's notes without showing the old page; if the
result is identical again, it reports "nothing changed" for that page instead of "written". The reply model is
instructed to pass that on as it is and ask what you see.

A stop that specifically targets speech ("别说了", "闭嘴", "黙って", "stop talking", "be quiet") stops her voice and
withdraws any search whose result would only be read aloud. Background work continues: the pages being made
finish, and the session log's `harness.stop` carries `speech_only: true` along with the tasks it kept. A stop
that does not target speech ("停", "算了", "stop", "别查了") keeps its old scope, as does one that names both
("别说了，取消吧", "别说了，停止任务"). When a stop does end background work, the history the reply model reads gets a
`stopped_by_user` note listing those tasks, so later answers do not claim they are still running. Whenever the
stop is recognised, this note is placed right after the stop utterance and before the reply to it; the reply
to the stop's own turn does not read it, while every later reply does. On a canvas with no active task, the
per-turn screen line reports pages that never arrived as not made, rather than still being made.

### The built-in page builder

A coding agent takes a while to produce its first page: it starts a process, plans, and reads before it
writes. For plain pages, the server can ask a chat model directly instead. With

```yaml
    canvas:
      runner:
        enabled: true
        llm: {base_url: "http://127.0.0.1:18882/v1", model: "<served model name>"}
        concurrency: 3
```

a backend named `canvas_runner` is added. It makes one call to plan the list of pages, then one call per page,
`concurrency` at a time, starting with the first page. `extra_body` is sent with every request and turns
thinking off by default. New canvases go to this builder unless the reply model names another agent, and it
handles canvases only. A change request is read before the next page begins: unwritten pages follow the new
request, and among already-written pages, only those affected by the request are rewritten.

The page count is decided before anything is written. A request that names a number gets that number. One that
explicitly asks for a deck, slides, or a presentation without naming a count gets 3 to 5 pages. Anything else
("tell me about X", "show me how X works") gets one page covering the whole topic; you see it at once and can
ask for the next page when you want one.

#### Drafts

A page nobody has seen yet is shown while the model writes it (`runner.stream`, on by default). The builder
reads the response as a stream and sends the partial page as `canvas.draft`, at most every 0.25 seconds. A
draft is inert: its scripts are stripped out, and it is styled with the stylesheet just as the finished page
will be. The panel displays the draft until the page itself arrives. A page already on screen is not streamed
as a draft when it is changed; it stays as it is until the new version is complete. If the stream breaks off,
the page is requested once more as a whole. In one spoken session (one run), the first draft arrived 1.7
seconds after the task was accepted, and the finished page arrived 1.9 to 3.0 seconds after it.

A change to a deck returns only what needs to change: `add` (new pages, each naming the file it comes after),
`change` (pages to rewrite), `remove`, `order`, and a new `title` or `style`. Any page the request is not
about is omitted from the response and cannot be touched by it. "Two more points on page 2" edits that page;
"the next page" with no topic adds a new page whose topic the builder picks based on where the deck stands. If
the response cannot be parsed as JSON, the builder retries once. A turn that still fails ends with one
sentence in the deck's language for the task list, while the exception text goes to the event's `detail`.

#### Content sheets

With the built-in stylesheet (`theme_css: default`), a page is normally not written as HTML. Instead, the
model writes a content sheet, a few plain-text lines:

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

`harness/canvas/blocks.py` reads the sheet and builds the page from fixed layouts (`themes/blocks.css`, with
class names starting with `bk-`): cards, bullets, stats, bars, steps, timeline, table, compare, quote, text,
tags, and a closing note. Blocks are arranged in rows of one or two, the type size is chosen from five steps
(32 to 20 px) so that the page fits, and lists expand to fill the remaining space. Because the model never
writes a colour, a size, or a tag, a page cannot come out with its text off the sheet or hidden under a
decoration. A line or block ending in ` @k` is tied to presenter note `k`. Each deck gets one of five
decorations (`MOTIFS`), the same on all its pages.

The sheet is stored inside the page (`<meta name="alice-sheet">`). When you ask for a change, the model is
shown that sheet instead of the markup, which keeps the request short. While a page is being written, drafts
are rendered from the lines received so far once those lines parse as a sheet (a remark or label before a
drawing produces no draft). A request for a picture (a diagram, a map, or a cross-section) is still answered
with a full HTML page under the rules of the stylesheet's guide. Any response with no line starting an HTML
document (`<!doctype html>` or `<html>` at the start of a line, followed only by markup) is parsed as a sheet,
regardless of what its lines mention. If a line does start an HTML document, the response is treated as HTML
(even with a remark or label in front), unless it unmistakably begins as a sheet (a block name on its first
line, or fields and block names on its first two lines). A custom stylesheet has no such layouts, so with one,
every page stays HTML.

Limits per page: 6 blocks; 9 cards, 8 bullets, 6 stats, 10 bars, 6 steps, 7 timeline points, 12 table rows,
and 8 compare rows. Anything over the limit is dropped. A page that still does not fit is scaled down by the
page bridge, to 0.7 at most.

#### A reply that says it will, and calls nothing

The reply model sometimes says "I'll make that page" without making a `handoff` call, especially in the
think-while-speaking tiers, where it speaks before it thinks. You would hear that work has begun and wait for
nothing. When you asked for page work, the first round of her reply verbally commits to doing it, and no call
was made, the controller makes the call itself using your own words as the instruction: targeting the canvas
on screen if there is one, or creating a new canvas otherwise. The session log records
`harness.promised_call`. Both sides are checked clause by clause (`harness/canvas/promise.py`). Your words
have to include a making verb ("做", "加", "改", "作って", "add") in a clause that does not take it back or ask
whether it is done ("别改了", "取消第二页的生成", "做好了吗"). One clause of her reply has to state that she is doing it now
with a making verb, and nothing in that clause may take it back, merely offer it, or put it in the past
("我先不改了", "无法帮你生成", "我可以帮你加一页", "已经给你做好了"). A page word has to appear in either the reply or what you said,
and a reply that asks you a question is not treated as a commitment. So a reply that only sounds like one
starts nothing: "我来给你做个总结" in reply to "帮我总结一下这几页" makes no page. No call is made in a turn where a spoken
page command already acted ("删掉这一页" already removed the page, and her "好的，这就删掉" confirms that), nor in a turn
that was a stop and nothing else. Where the pattern cannot tell, it lets the reply pass: a missed commitment
leaves you where you were without the check, while a false one would start work you did not ask for. A tool
call cut off at the reply model's token limit is not run either; the log records `harness.tool_call_cut` and
the history gets a note that nothing was started, unless the controller then made the call in her place.

`llm` can be any OpenAI-compatible chat endpoint (using the settings in `harness/llm.py`). Without `base_url`
and `model`, the builder is not offered. When `background_agents.require_subscription` is on, an endpoint that
needs an API key (`llm.api_key_env`) is not offered either.

`configs/pipeline/deploy_v28_proactive_companion_canvas_deepseek.yaml` is the canvas overlay with this builder
on and `deepseek-flash` behind it; the API key is read from `CANVAS_LLM_API_KEY`. In one spoken test of the
same request (three pages about photosynthesis), a coding agent behind ACP showed its first page 86 seconds
after the request and the third after 193 seconds, with six permission prompts. The builder showed the first
page about 15 seconds after the task was accepted and all three after about 17 seconds, with no prompts (one
run each).

## Configuration

All keys live under `controller.harness.canvas`. The values shown are the defaults.

| Key | Default | Meaning |
| :--- | :--- | :--- |
| `enabled` | `false` | The switch for everything below. |
| `root` | `<background_agents.default_cwd>/canvas` | Where canvas working directories are created. Must be inside `background_agents.allowed_cwd_roots` when that is set. |
| `store` | next to `background_agents.state_path` | Snapshots of finished pages. It cannot be `root` or a directory above it, and under `root` it can only be a direct child directory whose name begins with a dot (other names there are user directories); the server refuses to start with any other value. When unset and the location next to the state file is where the canvases live, `<root>/.store` is used. |
| `auto_allow_scoped_writes` | `false` | See [Safety](#safety). |
| `max_pages` | `30` | Pages per canvas. Further ones are ignored. |
| `max_page_bytes` | `1500000` | Any larger page file is ignored. |
| `scan_ms` | `400` | How often a canvas directory is scanned (at least 50). |
| `progress.enabled` | `true` | Progress lines she speaks on her own. |
| `progress.first_after_s` | `15` | A task younger than this only reports its result. |
| `progress.min_gap_s` | `25` | Gap between two progress lines. |
| `progress.quiet_ms` | `3000` | Silence since you last spoke. |
| `progress.gap_ms` | `2000` | Time since her previous reply finished playing. |
| `progress.max_per_task` | `4` | Progress lines per run of work. |
| `progress.visible_gap_factor` | `2.0` | Multiplier applied to the gap while you are looking at the canvas. |
| `progress.stall_s` | `90` | After this long with nothing new, say at most one "still working" update. |
| `progress.absent_after_s` | `180` | After this long with no speech and no page interaction, say nothing. |
| `commands.enabled` | `true` | Spoken page commands that act without the reply model. Saying "stop" during a walkthrough pauses it either way. |
| `commands.write_hold_ms` | `1200` | Silence after a delete command before it takes effect. |
| `steer.mode` | `boundary` | `boundary` or `now`. |
| `steer.boundary_wait_s` | `12` | Longest time a change waits for a page to finish. |
| `lecture.page_gap_ms` | `1200` | Quiet gap between two pages of a walkthrough. |
| `lecture.resume_quiet_ms` | `2500` | Quiet time after an interruption is answered before the walkthrough resumes. |
| `lecture.auto_resume` | `true` | When `false`, ask once whether to continue. |
| `lecture.revision_wait_s` | `20` | After a change request, how long to wait for the page being presented. |
| `theme_css` | not set | `default` (the built-in stylesheet), the absolute path of a `.css` file, or unset (pages bring their own look). See [The look of pages](#the-look-of-pages). |
| `theme_guide` | not set | Absolute path of a text file describing the stylesheet's class names for the page writer (at most 6000 characters). The built-in stylesheet includes its own. |
| `theme_palette` | `anime/nilou` with `theme_css: default` | Colour palette for pages, formatted as `category/id`. Used only with the built-in stylesheet. |
| `runner.enabled` | `false` | The built-in page builder. |
| `runner.stream` | `true` | Show an unseen page while it is being written. See [Drafts](#drafts). |
| `runner.llm` | none | Preset name or `{base_url, model, api_key_env, ...}`. An inline `api_key` is rejected. |
| `runner.concurrency` | `3` | Number of pages requested at the same time. |
| `runner.extra_body` | not set | Sent with every request on top of `llm`'s `extra_body`. When unset and `llm` has no `extra_body` of its own, `{chat_template_kwargs: {enable_thinking: false}}` is sent, which tells a local vLLM endpoint not to think. Set this for an endpoint that expects something else; `{}` sends nothing extra. |

You can make a chart library available to pages by placing `NAME.min.js` in `web/vendor/canvas-libs/`. A page
requests it with `<script data-alice-lib="NAME"></script>`, and the server inlines it. None ships with the
repository.

### The look of pages

Without `theme_css`, every page brings its own styles, as the writer sees fit. With `theme_css: default`, the
built-in stylesheet (`harness/canvas/themes/default.css`) is injected into every page ahead of the page's own
styles: a single 1280x720 sheet that never scrolls, has no animations, and defines colours only through
variables. The writer is given a guide to the stylesheet's parts (`themes/default.txt`) and writes no colours
of its own. A page whose blocks are taller than the sheet is scaled down by the page bridge, to 0.7 at most.

The variables come from a palette. There are 20 palettes in four categories: anime (8, including the default
`anime/nilou`), museum paintings (5), journals (4), and traditional colours (3). Each has a rating out of 5
shown in the panel. `theme_palette` picks the initial palette for pages. In the panel, you pick a category and
then a palette: pages already on screen recolour immediately without reloading, and your choice is saved in
the browser. The server sends the list once per session as `canvas.themes`.

A custom stylesheet (`theme_css: /abs/path/x.css`, paired with `theme_guide` naming its classes for the
writer) works the same way, without palettes or content-sheet layouts. `ALICIZATION_CANVAS_THEME_CSS`,
`ALICIZATION_CANVAS_THEME_GUIDE`, and `ALICIZATION_CANVAS_THEME_PALETTE` set these three keys in the
repository's canvas configs; `off` turns the theme off.

### Session options of a background agent

An ACP agent may expose per-session options, such as its model or how hard it thinks. By default it starts
with its own settings, which for some agents are the slowest choice. `config_options` overrides them:

```yaml
    background_agents:
      config_options:
        agy: {model: gemini-helium, thought_level: medium}
```

The same key can appear in a backend registry config entry
(`backends: [{name: agy, ..., config_options: {...}}]`); the block under `background_agents` overrides it per
backend. Options are applied with `session/set_config_option` on every session, new or resumed, in the order
written, after the approval mode has been picked. An ID or value the agent does not offer, a refused request,
or a response returning a different value fails the session and lists what the agent offers; the task does not
fall back to the agent's defaults. The approval mode is not set this way (`session_mode`). Without
`config_options`, nothing is sent, and none of the configs in the repository sets any: option IDs and values
belong to each agent and differ between agents and versions. On one machine (one run), an `agy` session with
the two options above was ready 1.1 seconds after it was requested, and a one-word answer took 1.5 seconds.

## Protocol

The canvas adds six event types to the existing `/ws` connection. There is no HTTP route for pages.

| Direction | Event | Fields |
| :--- | :--- | :--- |
| server → page | `canvas.boards` | `boards: [{canvas_id, revision, status, title, pages: [{index, id, title, rev, ready}], plan, steers, ...}]`. Sent whenever a board changes, and initially once the session has named its user (`session.update.user_id`) or the user has begun to talk; a freshly connected socket receives no list. |
| page → server | `canvas.fetch` | `canvas_id, page, rev, id` |
| server → page | `canvas.page` | `canvas_id, page, rev, id, html`, or `canvas_id, page, rev, id, missing: true` |
| server → page | `canvas.view` | `canvas_id, page?, step?, visible?, reason, seq`. `reason` is `lecture`, `tool`, or `command`. `seq` counts the view updates in a session. |
| page → server | `canvas.state` | `canvas_id, page, rev, title, headings, selection, focus, mode, visible, view, interacted, turned, seq`. `view` is the `seq` of the newest `canvas.view` the page had received in this session (`0` before the first); a report sent before the newest view arrived is not used to determine where the user is. `turned` is set only when the user turned the page with the panel's own buttons. |
| page → server | `canvas.action` | `action, canvas_id, page?`. Sent by the panel's own buttons. |

`page` is a 0-based position that changes when pages are removed or reordered. `id` identifies the page itself
and stays the same, so a request for a position that now holds a different page is answered with `missing`.

Inside a page, the agent marks each narrated element with `data-step="N"` (1-based, one per note in the
manifest) and anything you might point at with `data-alice-id="slug"`. A small script injected by the server
communicates with the panel via `postMessage`: `alice-canvas:cue` from the panel marks and scrolls to a step,
while `alice-canvas:state` from the page reports headings, your selection, and the element you clicked.

## Safety

Pages are written by a model, so the browser treats them as untrusted.

- A page is loaded into `<iframe sandbox="allow-scripts" srcdoc>`: an opaque origin with no cookies, no
  storage, and no access to the surrounding app.
- The document starts with a Content-Security-Policy of `default-src 'none'` that allows inline script and
  style and `data:` / `blob:` media only. A page cannot load or send anything over the network.
- Text coming back from a page (titles, headings, your selection, and the element you clicked) is treated as
  data: it is truncated, stripped of control and bracket characters, and quoted before the reply model sees
  it. The page's body text never goes to the reply model. Presenter notes in `manifest.json` do, during a
  walkthrough, the same way an agent's result does.
- The watcher reads regular files inside the canvas directory only. Symlinks, other file types, and filenames
  that are not plain page names are skipped.
- A background agent still asks before it writes, as it does for any task. Setting
  `auto_allow_scoped_writes: true` approves one kind of request without asking: a file write or edit where
  every path resolves inside the task's own canvas directory. A relative path counts only when the tool call
  runs in that directory and the path consists of plain names (letters, digits, `.`, `_`, `-`); paths like
  `~/.bashrc` or `$HOME/x` still prompt. A call that specifies its own working directory still prompts
  regardless of its path, unless it names the canvas directory itself, once and as a full path. The tool's
  input has to target a single file: one filename, its text or replacements, and nothing else. A patch, a list
  of files or changes, or an unrecognised key still prompts even when a file in the canvas directory is named
  alongside it, because such an input can write elsewhere. Shell commands, network access, and paths elsewhere
  still prompt. Because a page is usually longer than the 16,000 characters that the permission record retains
  from a tool's input, this check inspects the full request as the agent sent it, every key and every path.
  With this option off, each page write prompts by voice (in one real session, six prompts in about three
  minutes for a deck of three pages). The overlay ships with it on; set it to `false` to be asked about every
  write.
- A permission answered by voice requires the user's own words. The reply model decides when to call
  `respond_permission`, and the call is refused unless the transcript of what the user just said has a clause
  beginning with a matching yes or no (`harness/consent.py`). A question or a complaint about being asked
  answers nothing: the request stays pending and the panel's buttons remain available.
- Because the reply model does not hear permissions answered via the panel's buttons, it used to keep asking
  for an answer you had already given. With `background_agents.tell_panel_answers: true`, that answer is
  recorded for the reply model: calling `respond_permission` for that request returns `already_answered` with
  the decision, and the next turn's reminder notes once that it was answered on the page. Off by default.
- The built-in page builder runs no tools. It writes only `manifest.json` and page files into the canvas
  directory it was given.

## Think-while-speaking

`configs/pipeline/deploy_v28_proactive_companion_canvas_tws.yaml` pairs the canvas with the
think-while-speaking (TWS) reply workers from `deploy_v28_tws.yaml`. It extends the canvas config, adds the
two TWS tiers of the local Qwen3.8-27B next to the plain worker, and makes the Speak-First tier the default.
The canvas block is unchanged. Start it with the switch that launches the TWS workers:

```bash
START_TWS=1 bash scripts/deploy_rtx5090.sh start --config configs/pipeline/deploy_v28_proactive_companion_canvas_tws.yaml
```

The workers run on the same local vLLM server that `qwen38` already uses, so no second model is loaded. The
Parallel Mind switch at the top of the web page switches between the plain worker and the two tiers during a
session. Without `START_TWS=1`, use `deploy_v28_proactive_companion_canvas.yaml`, which runs `qwen38` only as
before.

Nothing in `harness/canvas/` imports the reply model's code or the controller. The canvas interacts with the
model only through tool schemas, tool results, notification envelopes, and the per-turn reminder, so the TWS
workers needed no canvas changes.

This pairing has had one smoke run on a live stack (2026-12-31, Speak-First tier, real voice): a spoken
request triggered one `handoff` call and produced a page, "put the canvas away" and "bring it back" each
triggered one `canvas_control` call, and no thinking or tool markup reached the spoken reply. The Think-First
tier and the plain worker each answered one turn after the switch was changed. Walkthroughs, steering, and
page commands have not been run under TWS yet.

## Known limits

- The tests use scripted agents, a scripted model endpoint, and a scripted floor. Live runs so far have been
  short sessions with one synthetic voice on one deployment, so the reply model's wording, timing, and tool
  choices have been observed to work but have not been measured.
- Spoken commands were written from examples, not calibrated on real ASR (speech recognition) output. Misheard
  commands fall through to the reply model, which can still call `canvas_control`.
- The built-in page builder has been run with one real model (`deepseek-flash`) in a few short spoken
  sessions. In one session (think-while-speaking tier, four page requests), a page was ready 5.8 to 6.5
  seconds after the request ended. Called directly without the voice side, a sheet page took 2.2 to 2.5
  seconds and a drawn page took 5.1 seconds (one run each; page quality has not been measured). Drawn pages
  are still free-form HTML, so labels on them can overlap. The builder does not delete the file of a page
  dropped from the deck; the page simply stops being listed, and its filename is not reused for another page.
- The content-sheet layouts were looked at in headless Chrome at 1280x720 using one machine's fonts. Heights
  are estimated from character counts, so a different font can be off by some percent; the page bridge's
  scaling catches anything that does not fit.
- The check for a reply that promises page work without making a call relies on word patterns for Chinese,
  Japanese, and English, which can miss phrasings: a request or commitment in words it does not recognise gets
  no call ("再来一页" contains no making verb). It is unit-tested and has fired in a few live sessions.
- Desktop-hosted agents (the Electron client) cannot create a canvas because their files live on your
  computer, where the server cannot watch them. Canvas tasks go to an agent on the server instead.
- The panel was tested in current Chrome only.
- When the reply worker answers a bare "stop" with its fixed line, the hint that you can say "continue" is not
  spoken (it is in the reminder the model would have read).
- One canvas is shown at a time. Pages are not scrolled while presented, and a canvas holds at most
  `max_pages` pages.
