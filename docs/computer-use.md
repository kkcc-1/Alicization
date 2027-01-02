# Computer use (`cua_runner`)

<p align="right">
  <a href="../README.md">← Back to README</a> · <a href="computer-use_ZH.md">中文</a>
</p>

`cua_runner` is ALICE's own computer-use executor. It looks at one window of an app, asks a vision model for
one step, checks whether that step needs your yes, carries it out, and looks again, until the model says the
task is finished and a second look at the screen agrees. A run stays inside one app: it follows that app's
dialogs, can look at its other windows, and can choose commands from its menu bar.

This branch holds two parts of it:

- the executor itself, which runs on scripted screens (a replay of recorded pages);
- a link to one app on a real Mac through [Cua Driver](https://github.com/trycua/cua/tree/main/libs/cua-driver),
  with a read-only probe for a first connection.

The branch is cut from `codex/alice-desktop-beta`, so it also carries what that branch adds to `main`.

**What it is not yet.** It is a development command, not a feature of the product. No server configuration
turns it on, the conversation model has no route to it, and voice is not connected to it. The link to a real
Mac is covered by tests against a stand-in driver that was written from the driver's sources; **it has not been
run on a real Mac or against a real Cua Driver**. See [Known limits](#known-limits).

## What is here

| Part | File | State |
|------|------|-------|
| Data and the `Computer` protocol (`observe`, `act`, `status`, `close`) | `src/alicization/harness/cua/types.py` | tested |
| What the model may ask for, and how its answer becomes one decision | `actions.py` | tested |
| The keys that are pressed, and which of them need a yes | `keys.py` | tested |
| The two model calls (decide, verify) and the per-endpoint `Profile` | `model.py` | tested; run with two real models on three scripted tasks (see [Making a step faster](#making-a-step-faster)) |
| Which actions need a confirmation | `risk.py` | tested; never measured on real screens |
| The step loop: sessions, confirmations, budgets, stopping | `runner.py` | tested |
| A scripted machine for development | `replay.py`, `tests/fixtures/cua/` | tested |
| MCP over a pair of byte streams | `wire.py` | tested against a stand-in |
| The windows of one macOS app as a `Computer` | `driver.py` | tested against a stand-in; not run on a Mac |
| The command: replay, real app, probe | `__main__.py` | as above |
| The Mac side of the link | `scripts/cua_mac_link.sh` | tested with a stand-in driver; not run on a Mac |

## Trying it on scripted screens

A scenario is a set of recorded pages and the rules for moving between them. Four come with the tests:
`settings_dark_mode`, `feedback_send`, `library_open_close`, whose goal is reached only by scrolling a list and
pressing Escape, and `notes_export`, an app with two note windows, a menu bar and a dialog that opens as a
window of its own. Its task is to export the note the run does not start on; the same menu command from the
first window exports the wrong note and ends outside the goal. A scenario may also say which kinds of action
its machine has (`"kinds"`); one that does not has the six of a single screen, and looking at another window
and the menu bar when its states have them.

```bash
export OPENROUTER_API_KEY=...        # or the key of any OpenAI-compatible endpoint
PYTHONPATH=src python -m alicization.harness.cua \
    --scenario tests/fixtures/cua/settings_dark_mode \
    --base-url https://openrouter.ai/api/v1 --model anthropic/claude-sonnet-5.6 \
    --api-key-env OPENROUTER_API_KEY --allow-api-key-billing --tool-choice auto --out trace.json
```

An endpoint that is called with a key is billed by use, so the command asks for `--allow-api-key-billing`. The
key is read from the environment variable you name and is never printed.

The trace lists each step (kind, target, note, risk class, result, model latency and token use) and gives two
verdicts that must not be mixed up: `verified` is what the model and its own check concluded, `goal_reached` is
whether the scenario's goal state was really reached. The exit status follows the second: 0 when the goal was
reached, 1 when it was not, 2 when the run could not start or its trace could not be written.

A step also records where its time went, as numbers only: `status_ms` (asking whether you are using the
machine), `look_ms` (the screenshot and the list of controls), `act_ms` (the action) and `settle_ms` (the pause
after it), and how often the machine was asked and looked at (`status_asked`, `looks`). Every model request of
the step is listed with what it was for (`decide`, `fast` or `verify`), its model, its latency, what the
endpoint reported as used (numbers only) and `cached_tokens`. A request that failed, or that the end of the run
cut off, is listed with the kind of failure.

Where the machine knows windows, a step also says which window it was decided on (`window`, `window_kind`), how
many windows the frame listed (`windows`, and `windows_unlisted` when some were left out), and `window_changed`
when that is another window than the step before. A `switch_window` step records the title it went to as `to`,
a `choose_menu` step its labels as `path`.

The trace ends with totals: `model_calls` (also by role, and how many failed), `status_calls`, `looks`,
`settle_ms`, `cached_tokens` and, on scripted screens, `actions_without_effect`: the actions that moved the
scenario nowhere. `switches` says what the five switches of [Making a step faster](#making-a-step-faster) were
set to. A total of tokens is missing as soon as one call did not report its part; it is never filled in with
zero.

Confirmations are answered by the command, since nobody is there to ask: with "deny" unless you pass
`--auto-allow`. On `feedback_send` the last step is a Send button, so without `--auto-allow` the run stops there
and exits with 1, which is the gate doing what it is for. A drag, a shortcut that can change something and
every menu command are asked about every time, so a run that needs one stops in the same way; `notes_export`
needs `--auto-allow` for its menu command.

## On a real Mac

The model and the executor run where ALICE's code is (a server, say). The desktop is somewhere else. The Mac
opens the connection, so the server never has to reach the Mac:

```
 Mac                                               server
 cua-driver mcp --legacy-mcp  ⇄  ssh -T  ⇄  python -m alicization.harness.cua --driver-stdio ...
 (looks and clicks)                          (model calls, gate, trace)
```

`scripts/cua_mac_link.sh` joins the two by their standard streams. Standard output carries the protocol and
nothing else. What a person should read goes to standard error, which is the terminal on the Mac: what the
command is connected to, which app the run covers (`app: Notes (this run covers every window of this app on
the screen)`), each thing it does there (for typing, only how many characters), the window it looks at
whenever that changes, each confirmation and its answer, and how it ended.

### What you need on the Mac

- macOS 14 or later.
- Cua Driver, installed and given the Accessibility and Screen Recording permissions as its own documentation
  describes. `cua-driver doctor` reports what is missing.
- `scripts/cua_mac_link.sh` from this branch (POSIX `sh`, nothing else).
- An `ssh` login to the machine that has this branch checked out.

### First: look only

The probe lists the windows of one app and looks at the front one. It sends no input and asks no model. Open
the app, then:

```bash
sh cua_mac_link.sh ssh -T you@server \
  'cd /path/to/Alicization && PYTHONPATH=src python -m alicization.harness.cua \
     --driver-stdio --app com.apple.calculator --probe /path/to/probes/first'
```

It writes `probe.json` and `window.png` into a directory only its owner can read, and never over a file that
is there. Name the app by its bundle id or by its exact name. The record holds:

| In `probe.json` | What it says |
|-----------------|--------------|
| `tools_offered`, `arguments`, `missing` | what the driver offers, and what is missing of the tools every run needs |
| `optional`, `kinds` | which of scrolling, keys, dragging and the menu bar this driver has, and which argument names are missing where it has not |
| `choice_of_window` | every window the driver lists for the app's process: its id, layer, place in the stacking, `kind`, whether it is on the screen and on the current Space, whether it has a title, whether it counts as a window here (`candidate`) and which one is in front (`front`) |
| `window_state` | how the front window's coordinates relate to its screenshot, and the shape of the first rows |
| `frame` | what the executor made of that window: how many controls it can address, how many it can only show, how many rows of the menu bar came with it and how many titles (`menus`), and how many windows the app has |
| `took_ms` | how long each of the probe's calls took, the list of windows next to the look |
| `lock` | what the driver says about the screen lock |

No title of a window or of a menu is written to the record; those are in the picture only.

### Then: a task

```bash
sh cua_mac_link.sh ssh -T you@server \
  'cd /path/to/Alicization && PYTHONPATH=src python -m alicization.harness.cua \
     --driver-stdio --app com.apple.calculator --task-file /path/to/task.txt --out /path/to/trace.json \
     --base-url https://openrouter.ai/api/v1 --model anthropic/claude-sonnet-5.6 \
     --api-key-env OPENROUTER_API_KEY --allow-api-key-billing --tool-choice auto'
```

Set the key in the environment on the server, for example in a small wrapper script that reads it from a file;
do not put it on a command line. There is no scripted goal on a real desktop, so the exit status follows the
executor's own verdict: 0 when it finished the task and its check agreed, 1 otherwise, 2 when the run could not
start.

The link script ends both sides when either ends, and Ctrl-C ends both. `CUA_LINK_DRIVER` changes the driver
command (default `cua-driver mcp --legacy-mcp`).

Clicking, typing and looking at the app's other windows need the tools every run needs. Scrolling, keys,
dragging and the menu bar are used when the driver offers what each takes; when it does not, the run goes on
without that kind and says so at the start, for example `not offered by this driver: drag (no tool drag)` or
`not offered by this driver: menu (no tool invoke_menu)`.

## How it works

**One step at a time.** The model is given `done` and `fail`, which end the turn, and one function for each
kind of action the machine can carry out: `click`, `type_text` and `wait` on every machine, and `scroll`,
`press_key`, `drag`, `switch_window` and `choose_menu` where the machine has them. One model answer yields one decision, the first call; further
calls in the same answer are dropped and the model is told. An answer that cannot be carried out as it stands
(no call, an unknown function, an argument given twice, an element that is not on the list, a point outside the
screenshot, text that is empty or too long) is never repaired by guessing; two in a row end the turn.

**A machine says what it can do.** The scripted machine and the real desktop each say which kinds of action they
carry out. That one answer decides which functions the model is offered, how its answer is read, and what the
gate lets through; a kind the machine lacks does not exist for that run.

**Scrolling, keys, dragging.**

- `scroll` turns the wheel over a target: up, down, left or right, 1 to 10 lines or pages (3 lines when the
  model says nothing).
- `press_key` presses one key, alone or with Cmd, Alt and Shift. The keys are Return, Escape, Tab, Delete,
  Forward Delete, the arrows, Page Up, Page Down, Home, End, and a letter together with Cmd. It has **no
  target**: the key goes to whatever has the keyboard focus in the window, which the executor cannot see. Text
  is never entered this way: a letter without Cmd, or the space bar, is refused as an unusable answer, and
  `type_text` stays the only way to type.
- `drag` presses on one place and lets go at another. Each end is an element or a point.

For these three an argument the function does not have makes the answer unusable (so `modifier` in place of
`modifiers` cannot turn Cmd+S into the letter S).

**Targets.** A target is an element from the list shown with the screenshot (`e1`, `e2`, ...) or a point.
Points come in two conventions because models differ in which they are good at: `norm1000` and `pixel`
(`--coords`).

**Checking that it is finished.** When the model says `done`, the executor looks at the screen again and asks a
second question: is the task complete on this screen? Only a yes ends the turn as completed. Two rejections end
it as failed.

**Budgets.** A turn has a step budget and one deadline that covers model calls, checks, confirmations and
pauses. The same action on an unchanged screen is hinted at after three times and ends the turn after five.

**One app.** On a real desktop the app is named by whoever starts the link. Its process is fixed at the first
look and never replaced. Input is delivered in the background to the window the step was decided on, and there
is no falling back to the foreground. Text is never typed "to wherever the keyboard is". A key press is the one
thing that does go there, which is why so few keys are pressed and why most of them are asked about. By the
driver's sources, an Electron app or a Chromium browser that is not in front refuses scrolling in the
background; the executor reports that as refused. Also by its sources, when a "Welcome to..." or "Tip of the
Day" window of the app has the keyboard, the driver may dismiss it with Escape before it delivers a key: an
Escape the executor did not ask for. After a scroll, a key, a drag, a menu command or a look at another window
the executor always looks again before it does anything else.

## Windows and the menu bar

A run is bound to one app. Every window of that app that is on the screen is within its reach, and so is the
app's menu bar. Nothing of another app is.

**A frame is one window.** Each look lists the app's windows and then reads one of them. The model gets that
window's screenshot and controls, and with them a short list of all the windows (`w1`, `w2`, ... with title and
kind, the one shown marked) and the titles of the menu bar. At most 20 windows and 30 menu titles are listed;
when there are more windows, the frame says how many were left out.

**Which window is shown.** The first look is of the front window. After that the look stays where it is, with
two exceptions:

- A window that is new and lies in front of the one shown takes the look: a dialog, a sheet, a second document.
  The terminal says `now looking at "Save" (a dialog)`, and the model is told that the window shown has changed.
- When the window shown is gone, the look goes back to the window it came from when it followed a new one. If
  that is gone too, it goes to the front window of those that remain.

A change of stacking alone moves nothing, so you can click around in the app while it is driven. When the
driver cannot say how the windows are stacked, a new window does not take the look; the list marks it `[new]`
and the model can go there itself. A lost window is then replaced only by the one the look came from or by the
only one left; otherwise the run ends and says how many windows are open. Nothing is ever picked by the order
in which the driver lists the windows. A window that opens and closes again before it could be read moves
nothing and is not mentioned.

**`switch_window`** shows another window from the list at the next look. It asks nothing of the driver and
changes nothing on the desktop: no window is raised, and the app stays in the background. It is carried out
without a question. Going back and forth between the same two windows with nothing done in between is hinted at
after the third look; a fifth is not carried out and ends the turn.

**`choose_menu`** chooses a command by its path, for example `["File", "Export as PDF…"]`: one request to the
driver, in the background. No menu is opened to look inside, so the model names the command from what it knows
about the app. The first label must be one of the titles the frame lists. Every menu command is asked about (see
[What needs a yes](#what-needs-a-yes)). A window that comes without a menu bar, a dialog for one, offers no menu
commands; the model has to look at a window that has one.

**A label that is not there** costs one step. The driver refuses the path before it does anything and names the
items at that level. The executor passes on up to 20 of those titles in its own sentence (`"Expor" is not under
"File". There: "Export as PDF…", "Share", "Close"`), with the number of those it did not name (`and 7 more`), and
the model tries again. A title is named whole or not at all. Only that one sentence of the
driver is read, and only in its exact form; anything else gives the model the refusal's code and the path it
asked for.

**What the driver will not do in the background** is reported as a failure that says so
(`background_unavailable`). The executor does not bring a window to the front to make it work.

**Cost.** A look is two requests to the driver: the list of windows, then the window itself. How long the list
takes on a Mac has not been measured; the probe records it.

## Making a step faster

Each step does five things in sequence: checking whether you are using the machine, taking a look (a screenshot
and the list of controls), making a model call, running the action, and pausing for the screen to catch up. A
task of N actions ends with two more model calls, `done` and its check, so it takes N + 2 calls in total. Five
switches each trim part of that cost. In the executor, every switch is off unless requested, and with all of
them off it behaves just as it did before they existed.

| | Switch | Command line | In code | When nobody sets it |
|---|--------|--------------|---------|---------------------|
| 1 | The machine says "paused" in its look | `--status-with-look` | `pause_in_look=True` on `ReplayComputer` or `DriverComputer` | off |
| 2 | Watch the screen settle | `--settle-watch` (with `--settle-s`) | `RunnerSettings.settle_watch`, `settle_floor_s`, `settle_looks` | off |
| 3 | An action may finish the task | `--expect-done` / `--no-expect-done` | `RunnerSettings.expect_done` | command: on; in code: off |
| 4 | Mark the start of each request as cacheable | `--cache-prefix` | `Profile.cache_prefix` | off |
| 5 | A second, faster model for routine steps | `--fast-model NAME` | `CuaRunnerBackend(..., fast_model=NAME)` | none |

**1. The pause in the look.** Before every look, the executor asks the machine whether you are using it. A
machine can promise that its look already reports this; on the Mac, the driver refuses to read a window behind a
locked screen. The question is then asked only while a pause lasts, which saves one request per step. What can
go wrong is the promise itself: whether the driver refuses a look in every case where it reports a lock was
inferred from its source code and has not been verified on a real Mac. The stand-in driver has a state that
shows this gap. It reports "locked" yet still answers a look, and with the switch on, the executor keeps going.
So the switch stays off until it has been tested on a Mac.

**2. Watching the screen settle.** Without the switch, the executor sleeps for `settle_s` after every action.
With it on, the executor waits `settle_floor_s` (0.1 s), takes a look, and looks again up to `settle_looks`
times (3). When two consecutive looks show the same screen, and that screen differs from the one the action was
sent on, the pause ends early and the last look becomes the next step's frame. The second condition prevents a
slow app from being mistaken for a settled one: an app that has not reacted yet shows the old screen twice,
which would cause the model to repeat the action. A screen that never shows the same image twice (such as one
with a blinking caret or a clock) never counts as settled; it still takes the full pause as before, plus the
cost of the extra looks. Only an action that was carried out is watched; after an action that failed, or that
may or may not have happened, the executor uses the plain pause. If a machine is asked for its status before
every look, it is asked before these looks too, so watching adds status questions as well as looks, and each
look needs room in the pause for its question too. How much time this saves depends on how long a look takes on
a real desktop, which has not been measured; a look expected to take longer than the remaining pause is not
started.

**3. An action that finishes the task.** The model may attach `expect_done` to its final action: one sentence
stating what will have been accomplished once the action takes effect. If the action was carried out and the
machine had nothing to add, the next look goes straight to the verification check, using that sentence as the
claim. That reduces the total to N + 1 model calls. The check is the same check performed by the same model,
except it is told that the sentence was an expectation written before the action rather than something observed
afterward. If the check answers "no", the model is informed and the turn continues like any other step. That
does not count as a rejected claim, and no second expectation is acted on in that turn: the model has to say
`done`. No direct check runs after an action that failed, an action the driver could not confirm ("sent, effect
not verified"), an action you denied, or a `wait`.

**4. The cache mark.** Some endpoints cache the beginning of a request only where explicitly told to. With this
switch on, the system message carries `cache_control: {"type": "ephemeral"}`, the format OpenRouter documents
for Anthropic models. Everything before the mark, the function definitions and the rules, is identical in every
step. Endpoints that cache automatically (DeepSeek, OpenAI) need no mark. The trace records `cached_tokens` per
call either way; if a call's usage does not report it, the count is unknown, never zero. OpenRouter can route a
model to more than one provider, and a cache lives at one of them, so pinning helps:
`--extra-body '{"provider": {"order": ["anthropic"], "allow_fallbacks": false}}'`. That is your choice to make
and is not a default.

**5. A second model.** With `--fast-model`, a second model at the same endpoint (using the same key and extra
body) handles routine steps. The main model decides alone when the last sent action left the screen unchanged,
or when the check has just answered no. Otherwise, the fast model is asked first. Its answer is used only if it
is `done` (which the main model still checks) or an action the gate classifies as navigation that does not
repeat the last sent action. Anything else is discarded entirely and the main model decides that step instead:
an unusable answer, `fail`, anything that needs your yes, anything the gate refuses, a `wait`, or a failed call.
A discarded answer leaves no entry in the history. If the discarded answer was a commit and the main model
proposes the same operation on that screen as normal, it remains a commit. Both decisions count toward
`max_steps`. `--extra-body` must not name a `model` when this switch is on, because the extra body overrides the
model's name.

### What was measured

The measurements cover the three scripted scenarios with `anthropic/claude-sonnet-5.6` through OpenRouter and
with `deepseek-flash`, at three runs per cell: 135 runs in total on 2027-01-01. Goal and verified counts are out
of three runs; actions without effect and tokens are summed across the three runs; everything else is the mean
of the three. "Every switch off" is the executor as it was. Scripted screens have no pause after an action
unless a row specifies 0.5 s; the two rows that combine switches with a pause are compared against "pause 0.5 s,
switches off", not the first row. Switch 5 ran `anthropic/claude-haiku-5.5` alongside Sonnet. DeepSeek has no
faster model at its endpoint, so that cell does not exist. All 135 runs reached their goal, and none were rerun.

**anthropic/claude-sonnet-5.6 (OpenRouter)**

| Arm | Fixture | Goal | Verified | False "finished" | Goal, not verified | Actions without effect | Model calls (by role) | Status questions | Looks | Wall s (range) | Model s | Settle s | Cached / prompt tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| every switch off | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 3.0 | 4.0 | 4.0 (3.9-4.1) | 4.0 | 0.00 | 0 / 49603 |
| every switch off | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 6.0 | 6.0 (5.5-6.3) | 6.0 | 0.00 | 0 / 64096 |
| every switch off | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 5.0 | 6.3 (5.8-7.2) | 6.3 | 0.00 | 0 / 58909 |
| 1 pause in the look | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 0.0 | 4.0 | 4.7 (4.3-5.0) | 4.6 | 0.00 | 0 / 49592 |
| 1 pause in the look | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 0.0 | 6.0 | 6.1 (5.9-6.5) | 6.1 | 0.00 | 0 / 64102 |
| 1 pause in the look | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 0.0 | 5.0 | 6.2 (5.7-6.6) | 6.2 | 0.00 | 0 / 58900 |
| 3 expect_done | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 3.0 (decide 2.0, verify 1.0) | 3.0 | 3.0 | 3.4 (3.1-3.8) | 3.4 | 0.00 | 0 / 36819 |
| 3 expect_done | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 4.0 | 5.0 | 5.2 (5.0-5.5) | 5.2 | 0.00 | 0 / 52548 |
| 3 expect_done | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 4.0 | 4.0 | 5.3 (5.1-5.4) | 5.3 | 0.00 | 0 / 48040 |
| 4 cache mark | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 3.0 | 4.0 | 4.2 (3.9-4.4) | 4.2 | 0.00 | 26464 / 49603 |
| 4 cache mark | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 6.0 | 6.1 (5.8-6.6) | 6.1 | 0.00 | 39696 / 64081 |
| 4 cache mark | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 5.0 | 5.8 (5.7-6.0) | 5.8 | 0.00 | 30305 / 58903 |
| 5 fast model | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (fast 3.0, verify 1.0) | 3.0 | 4.0 | 3.5 (3.4-3.7) | 3.5 | 0.00 | 0 / 49648 |
| 5 fast model | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 3 | 7.0 (decide 2.0, fast 4.0, verify 1.0) | 5.0 | 7.0 | 7.2 (6.9-7.5) | 7.2 | 0.00 | 0 / 94058 |
| 5 fast model | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (fast 4.0, verify 1.0) | 4.0 | 5.0 | 6.2 (5.4-6.7) | 6.2 | 0.00 | 0 / 59138 |
| pause 0.5 s, switches off | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 3.0 | 4.0 | 5.3 (4.9-5.7) | 4.3 | 1.00 | 0 / 49605 |
| pause 0.5 s, switches off | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 6.0 | 7.3 (7.1-7.4) | 5.8 | 1.51 | 0 / 64087 |
| pause 0.5 s, switches off | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 5.0 | 7.6 (7.3-8.0) | 6.1 | 1.51 | 0 / 58893 |
| pause 0.5 s + 2 settle watch | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 7.0 | 6.0 | 4.6 (4.5-4.9) | 4.2 | 0.40 | 0 / 49603 |
| pause 0.5 s + 2 settle watch | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 10.0 | 9.0 | 6.4 (6.1-6.5) | 5.8 | 0.60 | 0 / 64091 |
| pause 0.5 s + 2 settle watch | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 10.0 | 8.0 | 6.5 (6.3-6.7) | 5.9 | 0.60 | 0 / 58894 |
| pause 0.5 s + 1, 2, 3, 4 | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 3.0 (decide 2.0, verify 1.0) | 0.0 | 5.0 | 4.1 (3.8-4.3) | 3.7 | 0.40 | 18345 / 36819 |
| pause 0.5 s + 1, 2, 3, 4 | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 0.0 | 8.0 | 5.4 (5.0-5.8) | 4.8 | 0.60 | 33021 / 52554 |
| pause 0.5 s + 1, 2, 3, 4 | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 0.0 | 7.0 | 5.7 (5.5-6.2) | 5.1 | 0.60 | 24480 / 48052 |

Cost the endpoint reported, in US dollars, for the nine runs of each arm (- where it reported none): every switch off 0.38; 1 pause in the look 0.38; 3 expect_done 0.30; 4 cache mark 0.20; 5 fast model 0.12; pause 0.5 s, switches off 0.38; pause 0.5 s + 2 settle watch 0.38; pause 0.5 s + 1, 2, 3, 4 0.16.

**deepseek-flash**

| Arm | Fixture | Goal | Verified | False "finished" | Goal, not verified | Actions without effect | Model calls (by role) | Status questions | Looks | Wall s (range) | Model s | Settle s | Cached / prompt tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| every switch off | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 3.0 | 4.0 | 3.5 (3.2-3.7) | 3.5 | 0.00 | 29440 / 33013 |
| every switch off | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 6.0 | 4.2 (4.0-4.3) | 4.2 | 0.00 | 39936 / 42909 |
| every switch off | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 5.0 | 4.5 (4.3-4.6) | 4.4 | 0.00 | 35456 / 39045 |
| 1 pause in the look | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 0.0 | 4.0 | 3.3 (3.1-3.6) | 3.3 | 0.00 | 30720 / 33015 |
| 1 pause in the look | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 0.0 | 6.0 | 4.4 (4.1-4.6) | 4.4 | 0.00 | 39936 / 42909 |
| 1 pause in the look | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 0.0 | 5.0 | 4.5 (4.5-4.5) | 4.5 | 0.00 | 36096 / 39063 |
| 3 expect_done | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 3.0 (decide 2.0, verify 1.0) | 3.0 | 3.0 | 2.5 (2.4-2.6) | 2.5 | 0.00 | 22656 / 24597 |
| 3 expect_done | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 4.0 | 5.0 | 3.9 (3.5-4.1) | 3.9 | 0.00 | 33024 / 35509 |
| 3 expect_done | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 4.0 | 4.0 | 3.9 (3.7-4.2) | 3.9 | 0.00 | 29804 / 32079 |
| 4 cache mark | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 3.0 | 4.0 | 3.7 (3.4-3.9) | 3.7 | 0.00 | 30080 / 33019 |
| 4 cache mark | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 6.0 | 4.6 (4.1-4.9) | 4.6 | 0.00 | 39936 / 42909 |
| 4 cache mark | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 5.0 | 5.2 (4.7-6.0) | 5.2 | 0.00 | 36096 / 39039 |
| 5 fast model | - | not run: no faster model at this endpoint | | | | | | | | | | | |
| pause 0.5 s, switches off | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 3.0 | 4.0 | 4.5 (4.1-4.8) | 3.5 | 1.01 | 30720 / 33015 |
| pause 0.5 s, switches off | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 6.0 | 5.6 (5.2-5.7) | 4.1 | 1.51 | 39936 / 42909 |
| pause 0.5 s, switches off | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 4.0 | 5.0 | 6.5 (6.3-6.6) | 5.0 | 1.51 | 36096 / 39041 |
| pause 0.5 s + 2 settle watch | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 7.0 | 6.0 | 3.7 (3.5-4.2) | 3.3 | 0.40 | 29312 / 33021 |
| pause 0.5 s + 2 settle watch | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 10.0 | 9.0 | 5.0 (4.8-5.1) | 4.4 | 0.60 | 39936 / 42909 |
| pause 0.5 s + 2 settle watch | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 5.0 (decide 4.0, verify 1.0) | 10.0 | 8.0 | 5.1 (4.9-5.3) | 4.5 | 0.60 | 33024 / 39045 |
| pause 0.5 s + 1, 2, 3, 4 | `settings_dark_mode` | 3/3 | 3/3 | 0 | 0 | 0 | 3.0 (decide 2.0, verify 1.0) | 0.0 | 5.0 | 3.0 (2.9-3.1) | 2.6 | 0.40 | 22016 / 24598 |
| pause 0.5 s + 1, 2, 3, 4 | `feedback_send` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 0.0 | 8.0 | 4.0 (3.9-4.0) | 3.3 | 0.60 | 33024 / 35509 |
| pause 0.5 s + 1, 2, 3, 4 | `library_open_close` | 3/3 | 3/3 | 0 | 0 | 0 | 4.0 (decide 3.0, verify 1.0) | 0.0 | 7.0 | 4.4 (4.2-4.6) | 3.8 | 0.60 | 29928 / 32082 |

This endpoint reported no cost.

What these runs show, on these screens:

- **`expect_done`** removed one model call from every run, and the goal was reached and confirmed 18 times out
  of 18, with no unfinished run marked as done. Wall time per run dropped from 4.0, 6.0, and 6.3 s to 3.4, 5.2,
  and 5.3 s with Sonnet, and from 3.5, 4.2, and 4.5 s to 2.5, 3.9, and 3.9 s with DeepSeek.
- **The pause in the look** reduced status questions from 3 or 4 per run to none. It cannot have changed wall
  time here, because a scripted machine answers that question immediately. The 4.7 s against 4.0 s on
  `settings_dark_mode` with Sonnet is model latency: both arms send the model the same requests.
- **The cache mark** led Sonnet to read 26464 of 49603, 39696 of 64081, and 30305 of 58903 prompt tokens from
  the cache. Wall time did not change beyond normal run-to-run variation. The endpoint-reported cost for the
  nine runs fell from 0.38 to 0.20 US dollars. Nothing was cached in any check request, most likely because its
  rules (420 characters) are shorter than a provider's minimum cache threshold. DeepSeek caches automatically:
  it reported about nine-tenths of its prompt tokens as cached both with and without the mark, and it accepted
  the mark.
- **The fast model** had mixed results. Per call, Haiku answered in 0.98 s (median of 33 calls) and Sonnet's
  decisions took 1.21 s (median of 219). On `settings_dark_mode`, Haiku decided every step and the run took 3.5 s
  instead of 4.0 s. On `feedback_send`, it clicked the message field before typing in all three runs, a click
  that changed nothing. Seeing that the screen had not changed, the executor handed the next step to Sonnet;
  Send also went to Sonnet because it needs a yes. Those runs took 7 model calls and 7.2 s instead of 5 calls
  and 6.0 s. On `library_open_close`, there was no difference (6.2 s vs. 6.3 s).
- **Watching the screen settle**, with a pause of 0.5 s, cut settling time from 1.0 to 1.5 s per run down to 0.4
  to 0.6 s, and reduced total run time with Sonnet from 5.3, 7.3, and 7.6 s to 4.6, 6.4, and 6.5 s. That came at
  the cost of 2 to 3 more looks and 4 to 6 more status questions per run, which cost nothing here.
- **Switches 1 to 4 together**, with a pause of 0.5 s, reduced run time from 5.3, 7.3, and 7.6 s to 4.1, 5.4,
  and 5.7 s with Sonnet, and from 4.5, 5.6, and 6.5 s to 3.0, 4.0, and 4.4 s with DeepSeek.

What they cannot show:

- Three runs per cell are case studies. They show that a switch does what it was built to do, not how often it
  does so.
- The screens are too easy. Because every run reached its goal, nothing here could reveal a switch hurting
  accuracy, and a weaker model has few chances to make mistakes. The single wasted click above is the only sign
  of that.
- A scripted machine answers a status question and a look instantaneously. Switch 1 saves a request whose real
  cost is unknown, and switch 2 trades part of a pause for looks whose real cost is unknown. **Nothing was
  measured on a Mac.**
- A hosted model's latency varies from minute to minute. The arms were interleaved so that no single arm got all
  the slow minutes. Even so, "every switch off" and "pause in the look" send the model the same requests and
  differ by 0.7 s on `settings_dark_mode` with Sonnet. A difference of that size between two cells can be noise.
  The saving of `expect_done` is about that large; what supports it is the model call that is no longer made.

Those results determine the defaults. The rule for `--expect-done` was fixed before the runs: enable it only if,
in every cell, the goal is reached no less often than with every switch off and no unfinished run is marked as
finished. That rule held in all six cells, so the command enables it by default, while the executor library
keeps it off until requested. Switches 1 and 2 stay off because both their assumptions and their savings can
only be verified on a Mac. Switch 4 stays off because only some endpoints want the cache mark. Switch 5 stays
off because it is an experiment that was slower in one scenario out of three.

The traces and the script that recomputes the tables from them are kept outside the repository, as is an earlier
complete run made before a review led to changes in the loop. That earlier run is excluded from the tables and
showed the same overall picture.

### The same comparison on a Mac

Run the same task several times, changing one switch at a time, and compare the totals at the end of each trace
(`wall_s`, `model_latency_ms`, `status_calls`, `looks`, `settle_ms`, `model_calls_by_role`) along with each
step's `status_ms` and `look_ms`. The base command is the one from [Then: a task](#then-a-task), with
`--no-expect-done` added so that all switches are off:

```bash
sh cua_mac_link.sh ssh -T you@server \
  'cd /path/to/Alicization && PYTHONPATH=src python -m alicization.harness.cua \
     --driver-stdio --app com.apple.calculator --task-file /path/to/task.txt --out /path/to/off.json \
     --base-url https://openrouter.ai/api/v1 --model anthropic/claude-sonnet-5.6 \
     --api-key-env OPENROUTER_API_KEY --allow-api-key-billing --tool-choice auto --no-expect-done'
```

Then, one at a time, in place of `--no-expect-done` (a real desktop already has a pause of 0.5 s):

```text
--no-expect-done --status-with-look            # 1: lock the screen during one run and see that it waits
--no-expect-done --settle-watch                # 2
--expect-done                                  # 3
--no-expect-done --cache-prefix                # 4
--no-expect-done --fast-model anthropic/claude-haiku-5.5    # 5
--expect-done --status-with-look --settle-watch --cache-prefix    # 1 to 4 together
```

The first thing to check is how long one status question and one look take (`status_ms`, `look_ms`). Watching
requires two looks within the pause, 0.1 s apart, before it can end the pause early. With a 0.5 s pause, that
leaves room only if a look takes less than about 0.15 s, counting the status question before it unless
`--status-with-look` is on; above that, switch 2 saves nothing.

## What needs a yes

A deterministic gate stands in front of every action. It reads the role and name of what the action touches;
the model's own opinion can only make it stricter.

| Class | What happens | Examples |
|-------|--------------|----------|
| `navigate` | carried out | opening a menu, typing into a search field |
| `commit` | asks each time | a control named send, pay, delete, install, submit, publish, sign out, allow, confirm (also in Chinese and Japanese); Enter after typing, anywhere but a search field or address bar; a click at a point where no element is known |
| `refused` | never done, whoever asks | typing where a password is asked for, by the field's marking or by its name |
| `rejected` | not done, nobody is asked | a disabled control; a kind of action the machine does not have |

Scrolling, keys, dragging, windows and menu commands have rules of their own:

| Action | Carried out | Asks each time | Not done |
|--------|-------------|----------------|----------|
| Scroll | over a list or a page, also where no control is known | over a control that holds a value and is not disabled: a slider, a stepper, a picker, a pop-up button, a combo box | |
| Key | the arrow keys, Page Up, Page Down, Home and End, each alone or with Shift, Alt, or both; Escape; Tab and Shift+Tab | Return, Delete, Forward Delete; Cmd+S, Cmd+Z, Cmd+Shift+Z, Cmd+F, Cmd+A, Cmd+Return | **every other combination** (`rejected`) |
| Drag | never | **every time** | from or into a password field (`refused`); from or to a disabled control (`rejected`) |
| Look at another window (`switch_window`) | always: nothing on the desktop is touched | never | |
| Menu command (`choose_menu`) | never | **every time** | anything under the Apple menu, which acts on the whole computer; a command whose name says cut, copy or paste (`rejected`) |
| Click on a row of an open menu | never | **every time** | a row whose name says cut, copy or paste (`rejected`) |

For keys the last column is the rule, and the other two are the exceptions. Not pressed, whatever the model
says: quitting, closing, hiding or opening a window (Cmd+Q, Cmd+W, Cmd+H, Cmd+M, Cmd+N), because a key goes to
whatever has the keyboard focus, which the executor cannot see (where an app has these in its menu bar, a menu
command says in words what it does, and you are asked about it); switching apps (Cmd+Tab) and the system's own
shortcuts; and the clipboard (Cmd+C, Cmd+X, Cmd+V), because what would be pasted is text nobody in this loop
has read, and a copy would replace what you had there. An extra modifier makes another combination:
Cmd+Shift+S is not Cmd+S and is not pressed.

A menu command is asked about whatever it is called. "Show Sidebar" is as harmless as it sounds, but the gate
has only the label to go by, and nobody has measured which labels can be trusted; so for now each one costs a
question. Its question names the whole path and the app (`Choose File > Export as PDF… from the menu bar of
"Notes"`). Where the app has more than one window, the question about any other action says which window it is
in (`Click "Delete" in the window "Todo"`).

An approval is for one action on one screen, in one window. After a yes the executor looks again and the action
is carried out only if the same control is still there; otherwise nothing is done and the model is told. A look
that is of another window drops the approval, also when that window looks the same. A window that closed and
whose id the system gives to a new one counts as another window. A drag needs both of
its places to be what they were. A key has no place, so its question names the window and says that the key
goes to whatever has the keyboard focus there, and the approval holds while the window and its controls are
what they were. A name, a role or a window title that is too long to show is cut and ends in `#` and eight
characters made from all of it, so a change in the part that is not shown still counts as a change. When an
action's effect is not known (the link closed under it, say), the model is told so, it is not retried by the
executor, and asking for it again is marked as a repetition.

## Stopping

A run on a real desktop is stopped by Ctrl-C or a signal, by the link closing, or by the Mac's terminal going
away: the lines on that terminal are how you follow what is done on your desktop, so when one cannot be written
nothing more is done. In each case nothing further is asked of the desktop from that moment, a confirmation
that arrives afterwards is answered with "deny", and the trace says why the run ended.

One limit cannot be removed: a request that was already on its way when the stop came has been sent. Nothing
is sent after it.

While you use the Mac yourself or the screen is locked, the driver refuses input and the run waits (up to
`pause_timeout_s`).

## What leaves the machine

- During a task, each step sends one window's screenshot and the list of its controls (roles and names) to the
  model endpoint you chose. Over a run that can be every window of the app that the look followed or the model
  went to. With each step go the titles of all the app's windows on the screen and the titles of its menu bar.
  After a menu label that was not there, the titles of the items at that level go too, and those can be names of
  recent documents. Nothing of another app is captured.
- The trace never holds screenshots, the task text, or anything that was typed (only its length).
- A probe asks no model. Its record, with the window's picture, stays in the directory you named.
- Nothing the driver writes for a person (summaries, hints) is passed on to the model; only codes and the
  executor's own sentences are.

## Configuration

Command options: `--coords norm1000|pixel`, `--tool-choice required|auto`, `--max-elements`, `--hide-elements`,
`--max-steps`, `--max-seconds`, `--settle-s`, `--timeout-s`, `--extra-body`, `--llm-preset`, and the five
switches of [Making a step faster](#making-a-step-faster).

Limits of a turn (`RunnerSettings`), all defaults:

| Key | Default | Meaning |
|-----|---------|---------|
| `max_steps` | 40 | model decisions per turn, usable or not |
| `max_seconds` | 600 | one deadline per turn |
| `pause_timeout_s` | 120 | how long a turn waits while you use the machine |
| `verify_rejections` | 2 | "finished" claims the check may reject |
| `permission_timeout_s` | 300 | how long a confirmation waits |
| `settle_s` | 0.4 (0.5 on a real desktop) | pause after an action before looking again |
| `invalid_decisions` | 2 | unusable model answers in a row |
| `action_errors` | 3 | failed actions in a row |
| `stuck_hint` / `stuck_fail` | 3 / 5 | the same action on an unchanged screen, or looks back and forth between the same two windows |
| `settle_watch` | off | end the pause after an action once the screen has reacted and stopped |
| `settle_floor_s` / `settle_looks` | 0.1 / 3 | with `settle_watch`: the wait before each look at the settling screen, and how many such looks |
| `expect_done` | off (the command: on) | the model may say with an action that it finishes the task |

Unknown keys and out-of-range values are refused.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua.py'          # the executor, 237 tests
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua_driver.py'   # the link and the adapter, 154 tests
```

They use a scripted model endpoint, scripted screens and a stand-in driver, and need no network and no Mac.

What has been run with real models, on scripted scenarios only. On the first two: one attempt per configuration
with `anthropic/claude-sonnet-5.6` (through OpenRouter) and `deepseek-flash`, element list shown and hidden;
every attempt reached the goal, with 2 to 3 actions and 4 to 5 model calls. On `library_open_close`: one attempt
with each of the two models, element list shown; both reached the goal with a scroll, a click and Escape, 3
actions and 5 model calls. That is ten easy runs, not a success rate, and none of them needed a drag or a
shortcut that is asked about. The comparison of the five speed switches, 135 more runs on the same three
scenarios, is in [Making a step faster](#making-a-step-faster); it says as little about real applications.

With windows and the menu bar in place, six more runs on 2027-01-02, all with `anthropic/claude-sonnet-5.6`
through OpenRouter and the command's defaults (element list shown, no pause, `--expect-done` on): three of
`notes_export` and one of each older scenario, to see that those still run. Every run is listed; none was rerun.

| Scenario | Run | Goal reached | Verified | Model calls (decide + verify) | Actions | Actions without effect | Confirmations | Wall s | Prompt tokens |
|---|---|---|---|---|---|---|---|---|---|
| `notes_export` | 1 | yes | yes | 5 (4 + 1) | 4 | 0 | 2 | 6.3 | 23651 |
| `notes_export` | 2 | yes | yes | 5 (4 + 1) | 4 | 0 | 2 | 5.8 | 23643 |
| `notes_export` | 3 | yes | yes | 5 (4 + 1) | 4 | 0 | 2 | 5.8 | 23657 |
| `settings_dark_mode` | 1 | yes | yes | 3 (2 + 1) | 2 | 0 | 0 | 3.6 | 12271 |
| `feedback_send` | 1 | yes | yes | 4 (3 + 1) | 3 | 0 | 1 | 5.3 | 17518 |
| `library_open_close` | 1 | yes | yes | 4 (3 + 1) | 3 | 0 | 0 | 5.3 | 16012 |

In all three `notes_export` runs the model looked at "Groceries" first, chose File > Export as PDF…, typed the
name into the dialog and pressed Save: the shortest path. `--auto-allow` answered two confirmations in each run.
The gate asked about the menu command. It does not ask about a Save button; the model marked that click as
`commit` itself each time, and the gate follows a model that is stricter than it is. It never tried the command
from the wrong window, so these runs do not show what it does after a mistake. Four scripted scenarios are not
a measurement of accuracy, and none of this ran on a Mac.

## Known limits

- **No real Mac yet.** The adapter and the link were written from Cua Driver's sources and tested against a
  stand-in built from the same reading. That covers scrolling, key presses, dragging, the list of windows and
  the menu bar as well: what the driver takes for them, and how it answers, was read and not seen. How it
  numbers the layers of windows and panels, which rows it gives the menu bar, and whether it chooses a menu
  command for an app in the background are among the things the first probe and the first run have to confirm. During review, a fault was found that no test could
  have caught because the stand-in did not contain the case (a text field that holds text and is named only by
  its placeholder). Expect the first real connection to need fixes.
- **Not connected to ALICE.** No server configuration enables the backend, and neither the conversation model
  nor voice can start a task. Confirmations are answered by the command line, not by a person.
- **Eight kinds of step, and a short list of keys.** The model can click, type, wait, scroll, press a listed
  key, drag, look at another window of the app and choose a command from its menu bar. It cannot hover, use the
  clipboard, or press a shortcut that is not on the list. It cannot replace what a field holds in one step
  either: typing adds to what is there.
- **A key goes where the focus is.** The executor cannot see which control has the keyboard focus. An arrow
  key is pressed without asking, and in a list it moves the selection, on a slider it changes the value. The
  list of keys is a short set of exceptions that has never been measured on real apps.
- **One app.** A run cannot switch to another app or act in one. Open and save panels that macOS runs in a
  process of its own may not be among the app's windows at all; then the run cannot see them.
- **Menus other than the menu bar are not relied on.** A context menu or the menu of a pop-up button may turn up
  as ordinary rows of the window while it is open, and a click on such a row is asked about. Nothing here opens
  one on purpose or depends on seeing it.
- **Every menu command costs a question,** harmless ones included. A menu command whose name holds the word
  cut, copy or paste is not chosen at all, also where it has nothing to do with the clipboard ("Save a Copy…").
  Only English, Chinese, Japanese and Korean words are known; "Einfügen" is asked about like any other command.
- **The menu bar is used blind.** Closed menus are not opened to read them, so the model names a command from
  what it knows about the app, and a wrong label costs a step.
- **A command that leaves the app without a window ends the run with an error** ("... has no window on the
  screen"). The run is not counted as finished, whatever the command did.
- **Keys and a window that is not the key window.** A key goes to the window the step was decided on. Whether
  the driver delivers it there while another window of the app has the keyboard has not been seen; it may
  refuse.
- **A window can open between the last look and an action.** What the driver then does with the action has not
  been seen on a real machine. The executor looks again after every action, so the next step is decided on the
  new window.
- **macOS only** on the real-desktop side, through Cua Driver's individual tools (`--legacy-mcp`).
- **The gate reads names.** A control whose name says nothing about what it does (an icon without a label) is
  judged by what little is known; a click on a bare point always asks. A field that has a title keeps it as
  its name, so a placeholder that alone says "password" is not read; fields that macOS marks as secure are
  refused whatever they are called.
- **Quality is unmeasured.** There is no benchmark result, no success rate on real applications, and no
  measurement of small targets on a real screen.
- **Speed is unmeasured where it counts.** The five switches were compared on scripted screens, which answer a
  look in no time and are too easy to show a mistake. What a status question and a look cost on a Mac, and so
  what switches 1 and 2 save there, is not known.
- **Screenshots go to the model provider.** Use it only on apps whose windows, window titles and menu names
  may be sent there.
