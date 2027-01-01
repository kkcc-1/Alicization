# Live Canvas

<p align="right">
  <a href="../README.md">← Back to README</a>
</p>

With the canvas on, ALICE can put pages on the screen next to her character while she talks: slides, a diagram,
a comparison table. A background agent writes the pages. They appear one at a time as each is finished, she says
how the work is going when the conversation is quiet, she can walk you through them, and you can turn pages,
stop her, or ask for changes by voice while the work is still running.

The canvas is off by default. Turned off, nothing of it reaches the reply model: the tool list, the rules and
the per-turn reminder are byte-identical to a build without the feature.

The logic is covered by unit tests with scripted agents and a scripted model endpoint, and the panel by a
browser test. Live runs so far are short sessions with one synthetic voice on one deployment; see
[Known limits](#known-limits).

## Turning it on

Start the server with [`configs/pipeline/deploy_v28_proactive_companion_canvas.yaml`](../configs/pipeline/deploy_v28_proactive_companion_canvas.yaml).
It extends `deploy_v28_proactive_companion_acp.yaml` and adds one block, `controller.harness.canvas`. In your
own config, the smallest form is:

```yaml
controller:
  harness:
    background_agents:
      enabled: true          # the canvas needs background agents
    canvas:
      enabled: true
```

The server refuses to start with the canvas on when `ALICIZATION_BENCH=1` is set, and when
`background_agents` is off. Unknown keys and out-of-range values in the block stop the start as well.

## Using it

Ask for something to look at: "make me a few slides on photosynthesis", 「光合作用を図で説明して」. She
hands the work to a background agent and answers at once. The panel opens and fills in page by page.

| You say | What happens |
| :--- | :--- |
| "next page", 「下一页」, 「次のページ」, "go to page 3", 「回到第一页」 | The page turns at once, without waiting for the reply model. |
| "delete this page", 「把第三页删掉」 | The page is removed after a short silence (`commands.write_hold_ms`), so that "delete page three... no, wait" removes nothing. |
| "walk me through it", 「讲一下」 | She tells the pages one point at a time. The panel follows and marks the element each point is about. |
| "stop", 「停」, 「等一下」, 「ストップ」 during a walkthrough | The walkthrough is put on hold. The pages still being made keep being made. Said again while it is on hold, "stop" is about the work itself and is handled as `stale_results.stop_agent` says. |
| "continue", 「继续」, 「続けて」 | The walkthrough goes on from the point that was cut short. |
| A question in the middle of a walkthrough | She answers it. After `lecture.resume_quiet_ms` of quiet the walkthrough goes on (or she asks whether to go on, with `auto_resume: false`). |
| "make the titles bigger", "skip the history part" | A change request. See [Changing pages while they are made](#changing-pages-while-they-are-made). |
| "stop, go to page 3" | The walkthrough is put on hold and the rest of the sentence is carried out. |

A spoken command is only recognised when it is the whole utterance. "What is on the next page?" is a question
and goes to the reply model as usual. The panel has its own buttons for the same actions; whatever you click or
select on a page is passed to the reply model with your next sentence, so "explain this one" works.

## How it works

- **A canvas is a directory.** Each canvas task gets its own working directory. The agent keeps
  `manifest.json` up to date and writes one self-contained HTML file per page (1280×720 design size). The
  rules it works by are appended to its instruction; they are in
  [`harness/canvas/artifacts.py`](../src/alicization/harness/canvas/artifacts.py).
- **The server decides when a page is finished**, not the agent. A watcher looks at the directory every
  `scan_ms`. A page is published once its file is a closed document and has stopped changing, or right away in
  the last look after the agent's turn ends. A published page is stored by content hash, so the panel can still
  show a canvas after its directory is gone.
- **The reply model has two handles.** The existing `handoff` tool takes `deliverable: "canvas"` to start a
  canvas and `task_id` to change one. One new tool, `canvas_control` (`show`, `hide`, `goto`, `next`, `prev`,
  `present`, `pause`, `resume`), moves what is on screen. Every turn the model also gets one line saying what
  the user is looking at.
- **Progress** is said only when it would not be in the way: you have been quiet for `progress.quiet_ms`, her
  last reply ended `progress.gap_ms` ago, the task is older than `progress.first_after_s`, and there is news.
  It stops after `progress.max_per_task` lines and when nobody has spoken or touched the page for
  `progress.absent_after_s`. Do-not-disturb and the crisis guard silence it.
- **The walkthrough** is driven by the server, one point per reply. A point that you interrupt is picked up
  again, and a page that was changed in the meantime is told again from its top.

### Changing pages while they are made

A change asked for while the agent is writing does not throw away the page it is in the middle of. By default
(`steer.mode: boundary`) the request waits until that page is finished, at most `steer.boundary_wait_s`, and
then replaces the running turn with an instruction that lists the finished pages and says to leave alone
whatever the request is not about. Several requests made in the meantime go into one instruction.
`steer.mode: now` replaces the turn at once. A request made before the agent has even started goes in with its
first instruction. After the work has ended, a change is one more turn in the same agent session.

A change can be taken back as long as nothing has come of it. With `stale_results.stop_agent: previous_turn`,
saying "stop" in the turn right after the request drops it if it is still waiting for its page, or if the
built-in page builder has not read it yet. The pages being made go on. A request that has already replaced the
running turn is a task of that turn, and the stop stops that task. One the page builder has read stays.

Whether a page really changed is not taken on the agent's word. A new revision is published only for a file
whose bytes differ. The built-in page builder goes one step further: when a page it was asked to change comes
back byte for byte the same, it asks once more from the page's notes without showing the old page, and if
that is the same again it reports "nothing changed" for that page instead of "written". The reply model is
told to pass that on as it is and ask what you see.

A stop that names the talking ("别说了", "闭嘴", "黙って", "stop talking", "be quiet") stops her voice and
withdraws a search whose result would only be read out. Background work goes on: the pages being made are
finished, and the session log's `harness.stop` carries `speech_only: true` with the tasks it kept. A stop that
names no talking ("停", "算了", "stop", "别查了") keeps its old scope, and so does one that names both ("别说了，
取消吧", "别说了，停止任务"). When a stop does end background work, the history the reply model reads gets a
`stopped_by_user` note listing those tasks, so that a later answer does not say they are still running. The
note stands right after the words of the stop, before the reply to them, whenever the stop was recognised; the
reply to the stop's own turn does not read it, every later reply does. On
a canvas no task is working on any more, the screen line of a turn reports pages that never came as not made,
not as still being made.

### The built-in page builder

A coding agent takes a while to produce its first page: it starts a process, plans and reads before it writes.
For plain pages the server can ask a chat model directly instead. With

```yaml
    canvas:
      runner:
        enabled: true
        llm: {base_url: "http://127.0.0.1:18882/v1", model: "<served model name>"}
        concurrency: 3
```

a backend named `canvas_runner` is added. It makes one call for the list of pages, then one call per page,
`concurrency` at a time, the first page first. `extra_body` is sent with every request and by default turns
thinking off. New canvases go to this builder unless the reply model names another agent; it takes canvases
only. A change request is read before the next page is begun: pages not written yet follow the new wish, and of
the written ones only those the wish is about are written again.

How many pages a request gets is decided before anything is written. A request that names a number gets
that number. One that asks in so many words for a deck, slides or a presentation and names none gets 3 to 5.
Anything else ("tell me about X", "show me how X works") gets one page that shows the whole thing; you see it
at once and ask for the next page when you want one.

#### Drafts

A page nobody has seen yet is shown while the model writes it (`runner.stream`, on by default). The builder
reads the answer as a stream and sends what there is of the page as `canvas.draft`, at most every 0.25
seconds. A draft is a document that can do nothing: its scripts are taken out, and it is laid out with the
stylesheet like the page will be. The panel shows it until the page itself is there. A page that is already on
the screen is not drafted when it is changed: it stays as it is until the new one is whole. If the stream
breaks off, the page is asked for once more in one piece. In one spoken session the first draft came 1.7
seconds after the task was accepted and the page 1.9 to 3.0 seconds after it; one run.

A change to a deck is answered with what changes and nothing else: `add` (new pages, each with the file it
comes after), `change` (pages to write again), `remove`, `order`, and a new `title` or `style`. A page the
request is not about is not in the answer and cannot be touched by it. "Two more points on page 2" is a change
of that page; "the next page" with no topic is a new page whose topic the builder picks from where the deck
stands. An answer that cannot be read as JSON is asked for once more. A turn that still fails ends with one
sentence in the deck's language for the task list; the exception text goes to the event's `detail`.

#### Content sheets

With the built-in stylesheet (`theme_css: default`) a page is normally not written as HTML. The model writes a
content sheet, a few plain lines:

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

`harness/canvas/blocks.py` reads the sheet and writes the page from fixed layouts (`themes/blocks.css`, class
names starting with `bk-`): cards, bullets, stats, bars, steps, timeline, table, compare, quote, text, tags and
a closing note. Blocks are put in rows of one or two, the type size is one of five steps (32 to 20 px) picked
so that the page fits, and lists stretch to the room that is left. The model never writes a colour, a size or a
tag, so a page cannot come out with its text off the sheet or under a decoration. A line or block that ends in
` @k` is tied to presenter note `k`. Each deck gets one of five decorations (`MOTIFS`), the same on all its
pages.

The sheet is kept in the page (`<meta name="alice-sheet">`). When you ask for a change, the model is shown
that sheet and not the markup, which keeps the request short. While a page is being written, drafts are laid
out from the lines that have arrived, once those lines read as a sheet (a remark or a label in front of a
drawing gives no draft). A request for a picture (a diagram, a map, a cross-section) is still
answered with a whole HTML page, under the rules of the stylesheet's guide. An answer in which no line opens an
HTML document (`<!doctype html>` or `<html>` at the start of a line, with only markup after it) is read as a
sheet, whatever its lines mention. One in which a line does is that document, also with a remark or a label in
front, unless it begins as a sheet beyond doubt (the name of a block on its first line, or fields and block
names on its first two). A stylesheet of your own has no such layouts, so with one every page stays HTML.

Limits per page: 6 blocks; 9 cards, 8 bullets, 6 stats, 10 bars, 6 steps, 7 timeline points, 12 table rows,
8 compare rows. What is over the limit is dropped. A page that still does not fit is scaled down by the page
bridge, to 0.7 at most.

#### A reply that says it will, and calls nothing

The reply model sometimes says "I'll make that page" and makes no `handoff` call, above all in the
think-while-speaking tiers, where it speaks before it thinks. You would hear that work has begun and wait for
nothing. When you asked for page work, the first round of her reply says in words that she is doing it, and
no call was made, the controller makes the call itself with your own words as the instruction: to the canvas on
the screen if there is one, else as a new canvas. The session log gets `harness.promised_call`. Both sides are
read clause by clause (`harness/canvas/promise.py`). Your words have to name a making verb ("做", "加", "改",
"作って", "add") in a clause that does not take it back or ask whether it is done ("别改了", "取消第二页的生成",
"做好了吗"). One clause of her reply has to say that she is doing it now with a making verb, and nothing in
that clause may take it back, offer it or put it in the past ("我先不改了", "无法帮你生成", "我可以帮你加一页",
"已经给你做好了"). A page word has to be in the reply or in what you said, and a reply that asks you something is
not a commitment. So a reply that only sounds like one starts nothing: "我来给你做个总结" to "帮我总结一下这几页"
makes no page. No call is made in a turn in which a spoken page command acted ("删掉这一页" took the page out
already; her "好的，这就删掉" confirms that), nor in a turn that was a stop and nothing else. Where the pattern
cannot tell, it lets the reply pass: a missed commitment leaves you where you were without the check, a false
one would start work you did not ask for. A tool call that was cut off at the
reply model's token limit is not run either; the log gets `harness.tool_call_cut` and the history a note that
nothing was started, unless the call was then made in her place.

`llm` is any OpenAI-compatible chat endpoint (the settings of `harness/llm.py`). Without `base_url` and `model`
the builder is not offered. Where `background_agents.require_subscription` is on, an endpoint that needs an API
key (`llm.api_key_env`) is not offered either.

`configs/pipeline/deploy_v28_proactive_companion_canvas_deepseek.yaml` is the canvas overlay with this builder
on and `deepseek-flash` behind it; the key is read from `CANVAS_LLM_API_KEY`. In one spoken test of the same
request (three pages about photosynthesis), a coding agent behind ACP showed its first page 86 seconds after
the request and the third after 193, with six permission prompts. The builder showed the first page about 15
seconds after the task was accepted and all three after about 17, with no prompt. One run each.

## Configuration

All keys live under `controller.harness.canvas`. The values shown are the defaults.

| Key | Default | Meaning |
| :--- | :--- | :--- |
| `enabled` | `false` | The switch for everything below. |
| `root` | `<background_agents.default_cwd>/canvas` | Where canvas working directories are created. Must be inside `background_agents.allowed_cwd_roots` when that is set. |
| `store` | next to `background_agents.state_path` | Snapshots of finished pages. It cannot be `root` or a directory above it, and under `root` it can only be a directory right below it whose name begins with a dot (the other names there are the users' directories): the server does not start with another value. When nothing is set and the place next to the state file is where the canvases are, `<root>/.store` is used. |
| `auto_allow_scoped_writes` | `false` | See [Safety](#safety). |
| `max_pages` | `30` | Pages per canvas. Further ones are ignored. |
| `max_page_bytes` | `1500000` | A larger page file is ignored. |
| `scan_ms` | `400` | How often a canvas directory is looked at (at least 50). |
| `progress.enabled` | `true` | Progress lines said on her own. |
| `progress.first_after_s` | `15` | A task younger than this only reports its result. |
| `progress.min_gap_s` | `25` | Between two progress lines. |
| `progress.quiet_ms` | `3000` | Silence since you last spoke. |
| `progress.gap_ms` | `2000` | Since her previous reply finished playing. |
| `progress.max_per_task` | `4` | Lines per run of work. |
| `progress.visible_gap_factor` | `2.0` | The gap is multiplied by this while you are looking at the canvas. |
| `progress.stall_s` | `90` | Nothing new for this long: at most one "still working". |
| `progress.absent_after_s` | `180` | No word and no touch of the page for this long: nothing is said. |
| `commands.enabled` | `true` | Spoken page commands that act without the reply model. A "stop" during a walkthrough holds it either way. |
| `commands.write_hold_ms` | `1200` | Silence after a deleting command before it acts. |
| `steer.mode` | `boundary` | `boundary` or `now`. |
| `steer.boundary_wait_s` | `12` | The longest a change waits for a page to be finished. |
| `lecture.page_gap_ms` | `1200` | Free floor between two pages of a walkthrough. |
| `lecture.resume_quiet_ms` | `2500` | Quiet after an interruption was answered, before the walkthrough goes on. |
| `lecture.auto_resume` | `true` | `false`: ask once whether to go on. |
| `lecture.revision_wait_s` | `20` | After a change request, how long the page being told is waited for. |
| `theme_css` | not set | `default` (the built-in stylesheet), the absolute path of a `.css` file, or not set: pages bring their own look. See [The look of pages](#the-look-of-pages). |
| `theme_guide` | not set | The absolute path of a text file that tells the page writer the stylesheet's class names (at most 6000 characters). The built-in stylesheet has its own. |
| `theme_palette` | `anime/nilou` with `theme_css: default` | The colours pages come in, `category/id`. Only with the built-in stylesheet. |
| `runner.enabled` | `false` | The built-in page builder. |
| `runner.stream` | `true` | A page nobody has seen yet is shown while it is written. See [Drafts](#drafts). |
| `runner.llm` | none | Preset name or `{base_url, model, api_key_env, ...}`. An inline `api_key` is rejected. |
| `runner.concurrency` | `3` | Pages requested at the same time. |
| `runner.extra_body` | not set | Sent with every request, on top of the `extra_body` of `llm`. When it is not set and `llm` has no `extra_body` of its own, `{chat_template_kwargs: {enable_thinking: false}}` is sent, which is how a local vLLM endpoint is told not to think. Set it for an endpoint that wants something else; `{}` sends nothing extra. |

A chart library can be offered to pages by putting `NAME.min.js` into `web/vendor/canvas-libs/`. A page asks
for it with `<script data-alice-lib="NAME"></script>` and the server inlines it. None ships with the repository.

### The look of pages

Without `theme_css` every page brings its own styles, as the writer saw fit. With `theme_css: default` the
built-in stylesheet (`harness/canvas/themes/default.css`) is put into every page in front of the page's own
styles: one 1280x720 sheet that is never scrolled, nothing animated, and no colour named but through
variables. The writer is told the stylesheet's parts (`themes/default.txt`) and writes no colours of its own.
A page whose blocks are higher than the sheet is scaled down by the page bridge, to 0.7 at most.

The variables come from a palette. There are 20 in four categories: anime (8, the default `anime/nilou`),
museum paintings (5), journals (4) and traditional colours (3); each has a rating out of 5 that the panel
shows. `theme_palette` picks the one pages come in. In the panel you pick a category, then a palette: the pages
already shown change colour at once without being loaded again, and the choice is kept in the browser. The
server sends the list once per session as `canvas.themes`.

A stylesheet of your own (`theme_css: /abs/path/x.css`, with `theme_guide` naming its classes for the writer)
is used the same way, without palettes and without the content-sheet layouts. `ALICIZATION_CANVAS_THEME_CSS`,
`ALICIZATION_CANVAS_THEME_GUIDE` and `ALICIZATION_CANVAS_THEME_PALETTE` set the three keys in the canvas
configs of the repository; `off` turns the theme off.

### Session options of a background agent

An ACP agent may report options for a session: its model, how hard it thinks. Whatever it starts with is its
own default, which for some agents is the slowest choice. `config_options` sets them:

```yaml
    background_agents:
      config_options:
        agy: {model: gemini-helium, thought_level: medium}
```

The same key can stand in an entry of a backend registry config (`backends: [{name: agy, ..., config_options:
{...}}]`); the one under `background_agents` is laid over it per backend. The options are set with
`session/set_config_option` on every session, new or resumed, in the order written, after the approval mode has
been picked. An id or a value the agent does not offer, a refused request, or an answer that shows another
value fails the session with the list of what is offered; the task is not run on the agent's defaults. The
approval mode is not set this way (`session_mode`). With no `config_options` nothing is sent, and none of the
configs in the repository sets any: the ids and values are the agent's own and differ between agents and
versions. On one machine a session of `agy` with the two above was ready 1.1 seconds after it was asked for,
and a one-word answer took 1.5 seconds; one run.

## Protocol

The canvas adds six event types to the existing `/ws` connection. There is no HTTP route for pages.

| Direction | Event | Fields |
| :--- | :--- | :--- |
| server → page | `canvas.boards` | `boards: [{canvas_id, revision, status, title, pages: [{index, id, title, rev, ready}], plan, steers, ...}]`. Sent whenever a board changes, and first when the session has named its user (`session.update.user_id`) or the user has begun to talk; a socket that has only just connected gets no list. |
| page → server | `canvas.fetch` | `canvas_id, page, rev, id` |
| server → page | `canvas.page` | `canvas_id, page, rev, id, html`, or `canvas_id, page, rev, id, missing: true` |
| server → page | `canvas.view` | `canvas_id, page?, step?, visible?, reason, seq`. `reason` is `lecture`, `tool` or `command`. `seq` counts the views of a session. |
| page → server | `canvas.state` | `canvas_id, page, rev, title, headings, selection, focus, mode, visible, view, interacted, turned, seq`. `view` is the `seq` of the newest `canvas.view` the page had received in this session, `0` before the first; a report made before the newest one arrived is not taken for where the user is. `turned` is set only when the user turned the page with the panel's own buttons. |
| page → server | `canvas.action` | `action, canvas_id, page?`. Sent by the panel's own buttons. |

`page` is a position (0-based) and changes when pages are removed or reordered. `id` names the page itself and
stays the same, so a request for a position that holds another page by now is answered with `missing`.

Inside a page, the agent marks what the narration is about with `data-step="N"` (1-based, one per note in the
manifest) and anything you might point at with `data-alice-id="slug"`. A small script the server adds to each
page talks to the panel by `postMessage`: `alice-canvas:cue` from the panel marks and scrolls to a step,
`alice-canvas:state` from the page reports headings, your selection and the element you clicked.

## Safety

Pages are written by a model, so the browser treats them as untrusted.

- A page is loaded into `<iframe sandbox="allow-scripts" srcdoc>`: an opaque origin with no cookies, no
  storage and no access to the app around it.
- The document starts with a Content-Security-Policy of `default-src 'none'` that allows inline script and
  style and `data:` / `blob:` media only. A page cannot load or send anything over the network.
- Text that comes back from a page (titles, headings, your selection, the element you clicked) is treated as
  data: it is cut short, stripped of control and bracket characters and quoted before the reply model sees it.
  The page's body text never goes to the reply model. The presenter notes in `manifest.json` do, during a
  walkthrough, the way an agent's result does.
- The watcher reads regular files inside the canvas directory only. Symlinks, other file types and names that
  are not plain page names are skipped.
- A background agent still asks before it writes, as it does for any task. `auto_allow_scoped_writes: true`
  answers one kind of request without asking: a file write or edit whose every path resolves inside the task's
  own canvas directory. A relative path counts only when the tool call runs in that directory and the path is
  made of plain names (letters, digits, `.`, `_`, `-`); `~/.bashrc` or `$HOME/x` is asked about. A call that
  names a working directory of its own is asked about whatever its path, unless what it names is the canvas
  directory itself, once and as a full path. The tool's input has to be that of one file: one file
  name, its text or replacements, and nothing else. A patch, a list of files or changes, or a key that is not
  known is asked about even when a file in the canvas directory is named beside it, because such an input can
  write elsewhere. Shell commands, network access and paths elsewhere still ask. A page is usually longer than
  the 16,000 characters the permission record keeps of a tool's input, so this check reads the request as the
  agent sent it, every key and every path. With it off, each page write is asked about by voice: in one real
  session that was six prompts in about three minutes for a deck of three pages. The overlay ships with it on;
  set it to `false` to be asked about every write.
- A permission answered by voice needs the user's own words. The reply model decides when to call
  `respond_permission`, and the call is refused unless the transcript of what the user just said has a clause
  that begins with a matching yes or no (`harness/consent.py`). A question, or a complaint about being asked,
  answers nothing: the request stays pending and the panel's buttons are still there.
- A permission answered with the panel's buttons is not something the reply model hears, so it used to go on
  asking for an answer you had already given. With `background_agents.tell_panel_answers: true` the answer is
  kept for the reply model: `respond_permission` for that request returns `already_answered` with the
  decision, and the reminder of your next turn says once that it was answered on the page. Off by default.
- The built-in page builder runs no tools. It writes only `manifest.json` and page files into the canvas
  directory it was given.

## Think-while-speaking

`configs/pipeline/deploy_v28_proactive_companion_canvas_tws.yaml` pairs the canvas with the think-while-speaking
(TWS) reply workers of `deploy_v28_tws.yaml`. It extends the canvas config, adds the two TWS tiers of the local
Qwen3.8-27B next to the plain worker, and makes the Speak-First tier the default. The canvas block is unchanged.
Start it with the switch that launches the TWS workers:

```bash
START_TWS=1 bash scripts/deploy_rtx5090.sh start --config configs/pipeline/deploy_v28_proactive_companion_canvas_tws.yaml
```

The workers run on the local vLLM server that `qwen38` already uses, so no second model is loaded. The Parallel
Mind switch at the top of the web page changes between the plain worker and the two tiers during a session.
Without `START_TWS=1`, use `deploy_v28_proactive_companion_canvas.yaml`, which is as before: `qwen38` only.

Nothing in `harness/canvas/` imports the reply model's code or the controller. The canvas reaches the model
only through tool schemas, tool results, notification envelopes and the per-turn reminder, so the TWS workers
needed no canvas change.

The pairing has had one smoke run on a live stack (2026-12-31, Speak-First tier, real voice): a spoken request
made one `handoff` call and a page, "put the canvas away" and "bring it back" each made one `canvas_control`
call, and no thinking or tool markup reached the spoken reply. The Think-First tier and the plain worker each
answered one turn after a change at the switch. Walkthroughs, steering and page commands have not been run
under TWS yet.

## Known limits

- The tests use scripted agents, a scripted model endpoint and a scripted floor. Live runs so far are short
  sessions with one synthetic voice on one deployment, so wording, timing and tool choice by the reply model
  have been seen to work but are not measured.
- Spoken commands were written from examples, not calibrated on real ASR output. Misheard commands fall
  through to the reply model, which can still call `canvas_control`.
- The built-in page builder has met one real model (`deepseek-flash`) in a few short spoken sessions. In one
  of them (think-while-speaking tier, four page requests) a page was ready 5.8 to 6.5 seconds after the end of
  the request. Asked directly, without the voice side, a sheet page took 2.2 to 2.5 seconds and a drawn page
  5.1. One run each; page quality is not measured. A drawing is still free HTML, and labels on it can overlap.
  The builder does not delete the file of a page that was dropped from the deck; the page simply stops being
  listed, and its file name is not given to another page.
- The content-sheet layouts were looked at in headless Chrome at 1280x720 with one machine's fonts. Heights
  are reckoned from character counts, so another font can be off by some percent; the page bridge's scaling
  catches what does not fit.
- The check for a reply that promises page work and calls nothing is a word pattern for Chinese, Japanese and
  English, and a word pattern misses phrasings: a request or a commitment in words it does not know gets no
  call ("再来一页" names no making verb). It is unit-tested and has fired in a few live sessions.
- Desktop-hosted agents (Electron client) cannot make a canvas: their files are on your computer, where
  the server cannot watch them. A canvas goes to an agent on the server instead.
- The panel was tested in current Chrome only.
- When the reply worker answers a bare "stop" with its fixed line, the hint that you can say "continue" is not
  spoken (it is in the reminder the model would have read).
- One canvas is shown at a time. Pages are not scrolled while presented, and a canvas holds at most
  `max_pages` pages.
