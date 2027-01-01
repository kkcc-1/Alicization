# Computer use (`cua_runner`)

<p align="right">
  <a href="../README.md">← Back to README</a> · <a href="computer-use_ZH.md">中文</a>
</p>

`cua_runner` is ALICE's own computer-use executor. It looks at one window, asks a vision model for one step,
checks whether that step needs your yes, carries it out, and looks again, until the model says the task is
finished and a second look at the screen agrees.

This branch holds two parts of it:

- the executor itself, which runs on scripted screens (a replay of recorded pages);
- a link to a real macOS window through [Cua Driver](https://github.com/trycua/cua/tree/main/libs/cua-driver),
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
| The two model calls (decide, verify) and the per-endpoint `Profile` | `model.py` | tested; one run each with two real models on three scripted tasks |
| Which actions need a confirmation | `risk.py` | tested; never measured on real screens |
| The step loop: sessions, confirmations, budgets, stopping | `runner.py` | tested |
| A scripted machine for development | `replay.py`, `tests/fixtures/cua/` | tested |
| MCP over a pair of byte streams | `wire.py` | tested against a stand-in |
| A real macOS window as a `Computer` | `driver.py` | tested against a stand-in; not run on a Mac |
| The command: replay, real window, probe | `__main__.py` | as above |
| The Mac side of the link | `scripts/cua_mac_link.sh` | tested with a stand-in driver; not run on a Mac |

## Trying it on scripted screens

A scenario is a set of recorded pages and the rules for moving between them. Three come with the tests:
`settings_dark_mode`, `feedback_send`, and `library_open_close`, whose goal is reached only by scrolling a list
and pressing Escape. A scenario may also say which kinds of action its machine has (`"kinds"`); one that does
not has all of them.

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
machine), `look_ms` (the screenshot and the list of controls), `act_ms` (the action), next to the model call's
latency.

Confirmations are answered by the command, since nobody is there to ask: with "deny" unless you pass
`--auto-allow`. On `feedback_send` the last step is a Send button, so without `--auto-allow` the run stops there
and exits with 1, which is the gate doing what it is for. A drag, and a shortcut that can change something, are
asked about every time, so a run that needs one stops in the same way.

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
command is connected to, each thing it does there (for typing, only how many characters), each confirmation
and its answer, and how it ended.

### What you need on the Mac

- macOS 14 or later.
- Cua Driver, installed and given the Accessibility and Screen Recording permissions as its own documentation
  describes. `cua-driver doctor` reports what is missing.
- `scripts/cua_mac_link.sh` from this branch (POSIX `sh`, nothing else).
- An `ssh` login to the machine that has this branch checked out.

### First: look only

The probe looks at one window of one app, sends no input and asks no model. Open the app, then:

```bash
sh cua_mac_link.sh ssh -T you@server \
  'cd /path/to/Alicization && PYTHONPATH=src python -m alicization.harness.cua \
     --driver-stdio --app com.apple.calculator --probe /path/to/probes/first'
```

It writes `probe.json` (what the driver offers, how the window was picked, how its coordinates relate to the
screenshot, which of scrolling, keys and dragging this driver has, and how long each of the probe's calls took)
and `window.png` into a directory only its owner can read, and never over a file that is there. Name the app by
its bundle id or by its exact name.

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

Clicking and typing need the same tools of the driver as before. Scrolling, keys and dragging are used when the
driver offers what each takes; when it does not, the run goes on without that kind and says so at the start, for
example `not offered by this driver: drag (no tool drag)`.

## How it works

**One step at a time.** The model is given `done` and `fail`, which end the turn, and one function for each
kind of action the machine can carry out: `click`, `type_text` and `wait` on every machine, and `scroll`,
`press_key` and `drag` where the machine has them. One model answer yields one decision, the first call; further
calls in the same answer are dropped and the model is told. An answer that cannot be carried out as it stands
(no call, an unknown function, an argument given twice, an element that is not on the list, a point outside the
screenshot, text that is empty or too long) is never repaired by guessing; two in a row end the turn.

**A machine says what it can do.** The scripted machine and the real window each say which kinds of action they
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

**One window.** On a real desktop the app is named by whoever starts the link. Its process and front window
are fixed at the first look and never replaced: a window that is gone ends the work. Input is delivered in the
background to that window, and there is no falling back to the foreground. Text is never typed "to wherever the
keyboard is". A key press is the one thing that does go there, which is why so few keys are pressed and why
most of them are asked about. By the driver's sources, an Electron app or a Chromium browser that is not in
front refuses scrolling in the background; the executor reports that as refused. Also by its sources, when a
"Welcome to..." or "Tip of the Day" window of the app has the keyboard, the driver may dismiss it with Escape
before it delivers a key: an Escape the executor did not ask for. After a scroll, a key or a
drag the executor always looks again before it does anything else.

## What needs a yes

A deterministic gate stands in front of every action. It reads the role and name of what the action touches;
the model's own opinion can only make it stricter.

| Class | What happens | Examples |
|-------|--------------|----------|
| `navigate` | carried out | opening a menu, typing into a search field |
| `commit` | asks each time | a control named send, pay, delete, install, submit, publish, sign out, allow, confirm (also in Chinese and Japanese); Enter after typing, anywhere but a search field or address bar; a click at a point where no element is known |
| `refused` | never done, whoever asks | typing where a password is asked for, by the field's marking or by its name |
| `rejected` | not done, nobody is asked | a disabled control; a kind of action the machine does not have |

Scrolling, keys and dragging have rules of their own:

| Action | Carried out | Asks each time | Not done |
|--------|-------------|----------------|----------|
| Scroll | over a list or a page, also where no control is known | over a control that holds a value and is not disabled: a slider, a stepper, a picker, a pop-up button, a combo box | |
| Key | the arrow keys, Page Up, Page Down, Home and End, each alone or with Shift, Alt, or both; Escape; Tab and Shift+Tab | Return, Delete, Forward Delete; Cmd+S, Cmd+Z, Cmd+Shift+Z, Cmd+F, Cmd+A, Cmd+Return | **every other combination** (`rejected`) |
| Drag | never | **every time** | from or into a password field (`refused`); from or to a disabled control (`rejected`) |

For keys the last column is the rule, and the other two are the exceptions. Not pressed, whatever the model
says: quitting, closing, hiding or opening a window (Cmd+Q, Cmd+W, Cmd+H, Cmd+M, Cmd+N), because a run is bound
to the one window it has; switching apps (Cmd+Tab) and the system's own shortcuts; and the clipboard (Cmd+C,
Cmd+X, Cmd+V), because what would be pasted is text nobody in this loop has read, and a copy would replace what
you had there. An extra modifier makes another combination: Cmd+Shift+S is not Cmd+S and is not pressed.

An approval is for one action on one screen. After a yes the executor looks again and the action is carried out
only if the same control is still there; otherwise nothing is done and the model is told. A drag needs both of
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

- During a task, each step sends the window's screenshot and the list of its controls (roles and names) to the
  model endpoint you chose. Nothing outside that window is captured.
- The trace never holds screenshots, the task text, or anything that was typed (only its length).
- A probe asks no model. Its record, with the window's picture, stays in the directory you named.
- Nothing the driver writes for a person (summaries, hints) is passed on to the model; only codes and the
  executor's own sentences are.

## Configuration

Command options: `--coords norm1000|pixel`, `--tool-choice required|auto`, `--max-elements`, `--hide-elements`,
`--max-steps`, `--max-seconds`, `--settle-s`, `--timeout-s`, `--extra-body`, `--llm-preset`.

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
| `stuck_hint` / `stuck_fail` | 3 / 5 | the same action on an unchanged screen |

Unknown keys and out-of-range values are refused.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua.py'          # the executor, 119 tests
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua_driver.py'   # the link and the adapter, 117 tests
```

They use a scripted model endpoint, scripted screens and a stand-in driver, and need no network and no Mac.

What has been run with real models, on scripted scenarios only. On the first two: one attempt per configuration
with `anthropic/claude-sonnet-5.6` (through OpenRouter) and `deepseek-flash`, element list shown and hidden;
every attempt reached the goal, with 2 to 3 actions and 4 to 5 model calls. On `library_open_close`: one attempt
with each of the two models, element list shown; both reached the goal with a scroll, a click and Escape, 3
actions and 5 model calls. That is ten easy runs, not a success rate, and none of them needed a drag or a
shortcut that is asked about.

## Known limits

- **No real Mac yet.** The adapter and the link were written from Cua Driver's sources and tested against a
  stand-in built from the same reading. That covers scrolling, key presses and dragging as well: what the driver
  takes for them, and how it answers, was read and not seen. During review, a fault was found that no test could
  have caught because the stand-in did not contain the case (a text field that holds text and is named only by
  its placeholder). Expect the first real connection to need fixes.
- **Not connected to ALICE.** No server configuration enables the backend, and neither the conversation model
  nor voice can start a task. Confirmations are answered by the command line, not by a person.
- **Six actions, and a short list of keys.** The model can click, type, wait, scroll, press a listed key and
  drag. It cannot hover, open a menu from the menu bar, use the clipboard, or press a shortcut that is not on
  the list. It cannot replace what a field holds in one step either: typing adds to what is there.
- **A key goes where the focus is.** The executor cannot see which control has the keyboard focus. An arrow
  key is pressed without asking, and in a list it moves the selection, on a slider it changes the value. The
  list of keys is a short set of exceptions that has never been measured on real apps.
- **One window of one app.** It cannot switch between apps, work in a second window, or handle a dialog or a
  menu that opens as a separate window.
- **macOS only** on the real-desktop side, through Cua Driver's individual tools (`--legacy-mcp`).
- **The gate reads names.** A control whose name says nothing about what it does (an icon without a label) is
  judged by what little is known; a click on a bare point always asks. A field that has a title keeps it as
  its name, so a placeholder that alone says "password" is not read; fields that macOS marks as secure are
  refused whatever they are called.
- **Quality is unmeasured.** There is no benchmark result, no success rate on real applications, and no
  measurement of small targets on a real screen.
- **Screenshots go to the model provider.** Use it only on windows whose content may be sent there.
