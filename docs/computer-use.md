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
| The two model calls (decide, verify) and the per-endpoint `Profile` | `model.py` | tested; one run each with two real models on two scripted tasks |
| Which actions need a confirmation | `risk.py` | tested |
| The step loop: sessions, confirmations, budgets, stopping | `runner.py` | tested |
| A scripted machine for development | `replay.py`, `tests/fixtures/cua/` | tested |
| MCP over a pair of byte streams | `wire.py` | tested against a stand-in |
| A real macOS window as a `Computer` | `driver.py` | tested against a stand-in; not run on a Mac |
| The command: replay, real window, probe | `__main__.py` | as above |
| The Mac side of the link | `scripts/cua_mac_link.sh` | tested with a stand-in driver; not run on a Mac |

## Trying it on scripted screens

A scenario is a set of recorded pages and the rules for moving between them. Two come with the tests:
`settings_dark_mode` and `feedback_send`.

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

Confirmations are answered by the command, since nobody is there to ask: with "deny" unless you pass
`--auto-allow`. On `feedback_send` the last step is a Send button, so without `--auto-allow` the run stops there
and exits with 1, which is the gate doing what it is for.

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
screenshot) and `window.png` into a directory only its owner can read, and never over a file that is there.
Name the app by its bundle id or by its exact name.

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

## How it works

**One step at a time.** The model is given five functions: `click`, `type_text` and `wait` act on the screen,
`done` and `fail` end the turn. One model answer yields one decision, the first call; further calls in the same
answer are dropped and the model is told. An answer that cannot be carried out as it stands (no call, an unknown
function, an element that is not on the list, a point outside the screenshot, text that is empty or too long)
is never repaired by guessing; two in a row end the turn.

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
background to that window. Text is never typed "to wherever the keyboard is".

## What needs a yes

A deterministic gate stands in front of every action. It reads the role and name of what the action touches;
the model's own opinion can only make it stricter.

| Class | What happens | Examples |
|-------|--------------|----------|
| `navigate` | carried out | opening a menu, typing into a search field |
| `commit` | asks each time | a control named send, pay, delete, install, submit, publish, sign out, allow, confirm (also in Chinese and Japanese); Enter after typing, anywhere but a search field or address bar; a click at a point where no element is known |
| `refused` | never done, whoever asks | typing where a password is asked for, by the field's marking or by its name |
| `rejected` | not done, nobody is asked | a disabled control; an action kind the executor does not have |

An approval is for one action on one screen. After a yes the executor looks again and the action is carried out
only if the same control is still there; otherwise nothing is done and the model is told. When an action's
effect is not known (the link closed under it, say), the model is told so, it is not retried by the executor,
and asking for it again is marked as a repetition.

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
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua.py'          # the executor, 100 tests
PYTHONPATH=src python -m unittest discover -s tests -p 'test_cua_driver.py'   # the link and the adapter, 93 tests
```

They use a scripted model endpoint, scripted screens and a stand-in driver, and need no network and no Mac.

What has been run with real models, on the two scripted scenarios only: one attempt per configuration with
`anthropic/claude-sonnet-5.6` (through OpenRouter) and `deepseek-flash`, element list shown and hidden. Every
attempt reached the goal, with 2 to 3 actions and 4 to 5 model calls. That is eight easy runs, not a success
rate.

## Known limits

- **No real Mac yet.** The adapter and the link were written from Cua Driver's sources and tested against a
  stand-in built from the same reading. During review, a fault was found that no test could have caught because
  the stand-in did not contain the case (a text field that holds text and is named only by its placeholder).
  Expect the first real connection to need fixes.
- **Not connected to ALICE.** No server configuration enables the backend, and neither the conversation model
  nor voice can start a task. Confirmations are answered by the command line, not by a person.
- **Three actions.** The model can click, type and wait. It cannot scroll, drag or press keyboard shortcuts
  (Enter after typed text is the one exception), so a task that needs those cannot be done.
- **One window of one app.** It cannot switch between apps, work in a second window, or handle a dialog that
  opens as a separate window.
- **macOS only** on the real-desktop side, through Cua Driver's individual tools (`--legacy-mcp`).
- **The gate reads names.** A control whose name says nothing about what it does (an icon without a label) is
  judged by what little is known; a click on a bare point always asks. A field that has a title keeps it as
  its name, so a placeholder that alone says "password" is not read; fields that macOS marks as secure are
  refused whatever they are called.
- **Quality is unmeasured.** There is no benchmark result, no success rate on real applications, and no
  measurement of small targets on a real screen.
- **Screenshots go to the model provider.** Use it only on windows whose content may be sent there.
