# Learn2Slither

**Four rays. One million lessons.**

A Snake agent that learns by playing, with only four lines of sight and a table
of numbers to guide it. Watch an early checkpoint crash and restart while a
million-game veteran grows to **50 cells** on the same-sized board.

![Two Snake agents playing side by side: 100 training games on the left, one million on the right. The left agent completes 28 short games while the right grows to 50 cells.](docs/assets/comparison.gif)

**28 games vs. 1 game.** Left: `100sess.json`. Right: `1mil.json`.
Both use the original Pygame visualization at **normal speed (8 moves/s)**,
with learning and exploration disabled.
[Watch the MP4](docs/assets/comparison.mp4) ·
[Inspect the final board](docs/assets/comparison-final.png) ·
[Reproduce this demo](#reproduce-the-demo)

## Quick start

Use **Python 3.11+**. Pygame is the only Python runtime dependency.

```sh
git clone https://github.com/lechatpeluche/Learn2Slither.git
cd Learn2Slither
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

# Play the 50-cell game shown above.
python -m learn2slither.main -load models/1mil.json -dontlearn -sessions 1 -seed 4 -visual on -speed normal
```

Run commands from the repository root. The graphical mode needs a desktop;
use `-visual off` to run without a window. On Windows, activate the environment
with `.venv\Scripts\activate` instead.

### Watch, inspect, evaluate

```sh
# Watch the early checkpoint at the same speed as the trained model.
python -m learn2slither.main -load models/100sess.json -dontlearn -sessions 28 -seed 4 -visual on -speed normal

# Inspect the trained agent's sight rays and advance one move at a time.
python -m learn2slither.main -load models/1mil.json -dontlearn -sessions 1 -seed 4 -terminal on -step-by-step

# Evaluate 200 games without opening a window.
python -m learn2slither.main -load models/1mil.json -dontlearn -sessions 200 -visual off -seed 42

# Use the same model on a larger board.
python -m learn2slither.main -load models/1mil.json -dontlearn -sessions 10 -board-size 15
```

In step-by-step mode, press **Space**, **Right arrow** or **Enter** to advance,
including on the opening and results screens. Close the window to stop.
On macOS and Linux, `./snake` is also available as a shortcut for
`python -m learn2slither.main`.

Every game prints its **final length**, peak length, move count and ending
reason. Frozen evaluation also stops a repeated snake configuration with
`reason=cycle`; this is an interrupted game, not a death. There is no fixed move
limit. A seed reproduces a run with the same model and options.

## Command-line options

| Option | What it does | Default |
| --- | --- | --- |
| `-session N`, `-sessions N` | Run `N` additional games; positive integer | **Required** |
| `-load FILE` | Load a checkpoint or a starting configuration | `models/start.json` |
| `-save FILE` | Save the model after all training games finish | No save |
| `-dontlearn` | Freeze the policy: no exploration, updates or counter changes | Off |
| `-visual on\|off` | Show the Pygame window | `on` |
| `-terminal on\|off` | Print sight rays and the selected action before each move | `off` |
| `-step-by-step` | Wait for a key before each graphical move | Off |
| `-speed slow\|normal\|fast` | Graphical playback at 2 / 8 / 30 moves per second | `normal` |
| `-board-size N` | Square board width and height, from 8 to 15 | `10` |
| `-seed INT` | Seed the random streams for reproducible runs | Random |
| `-h`, `--help` | Show help and exit | — |

`-dontlearn` requires an explicit `-load` and cannot be combined with `-save`.
`-step-by-step` requires `-visual on`. A save path without a suffix receives
`.json`. The loaded file is only overwritten if you explicitly use it as the
save path; the starting configuration `models/start.json` is protected.

## How the Q-table works

The snake starts with **3 cells**, **2 green apples** and **1 red apple**.
Green apples grow it by one cell; red apples shrink it by one. Eaten apples
respawn. A wall collision, body collision or zero length ends the game.

The agent sees four straight rays from its head: **up, left, down, right**.
Each ray becomes a token describing its first object and distance. `W` means
wall, `G` green apple, `R` red apple and `S` snake body. Distances are capped at
4, so `4W` means a wall four or more cells away.

```text
State:    ("4W", "2G", "1S", "4W")
Actions:     UP    LEFT    DOWN   RIGHT
Q-values:   0.1    0.8    -1.0     0.2     -> choose LEFT
```

*Illustrative values.* Each state indexes four estimated future rewards.
During training, **epsilon-greedy exploration** sometimes tries a random move;
otherwise the agent picks the largest value. After a move, it updates that
one entry:

```text
target = reward + gamma * max(Q(next_state))
Q(state, action) += alpha * (target - Q(state, action))
```

For a terminal move, `target` is just `reward`. `alpha` controls how quickly the
value changes; `gamma` weights future rewards. Exploration decreases as training
games accumulate. In frozen playback, the agent always chooses a maximum;
ties follow the order `UP`, `LEFT`, `DOWN`, `RIGHT`. Unseen states start with four
zeros.

The policy receives no coordinates, snake length or full-board map. Different
board situations can share the same key, so even a trained snake can crash or
get stuck in a loop.

## Train your own snake

```sh
# Start with an empty table and save a new checkpoint.
python -m learn2slither.main -sessions 10000 -visual off -seed 42 -save models/my-model.json

# Continue from that checkpoint for another 10000 games.
python -m learn2slither.main -sessions 10000 -load models/my-model.json -save models/my-model.json -visual off -seed 43

# Watch what it learned.
python -m learn2slither.main -sessions 10 -load models/my-model.json -dontlearn
```

Without `-save`, learning stays in memory. Saving happens after all requested
games finish, so interrupting a run does not save partial progress.

New runs use the settings in [`models/start.json`](models/start.json):
`alpha=0.1`, `gamma=0.99`, and exploration decreasing from `1.0` to `0.02` over
400,000 completed games. Each action earns `-0.07`, plus `+1` for a green apple,
`-1` for a red apple and `-2` for a fatal collision or zero length.

A checkpoint stores its own settings, rewards, Q-table and training counters
in readable JSON. Loading it resumes that learning progress. Random-generator
state is not saved; `-seed` initializes new random streams.

### Included checkpoints

| Checkpoint | Training games | Use |
| --- | ---: | --- |
| [`start.json`](models/start.json) | 0 | Configuration for an empty table |
| [`1sess.json`](models/1sess.json) / [`10sess.json`](models/10sess.json) | 1 / 10 | First learning steps |
| [`100sess.json`](models/100sess.json) | 100 | Early checkpoint shown on the left |
| [`500k-1.json`](models/500k-1.json) / [`500k-2.json`](models/500k-2.json) | 500,000 | Alternative trained policies |
| [`1mil.json`](models/1mil.json) | 1,000,000 | Recommended starting point; shown on the right |

Additional experiment snapshots are available in [`models/`](models/).

## Project layout

| File | Responsibility |
| --- | --- |
| [`environment.py`](learn2slither/environment.py) | Board, movement, apples, rewards and game endings |
| [`interpreter.py`](learn2slither/interpreter.py) | Four sight rays and the compact state key |
| [`agent.py`](learn2slither/agent.py) | Action selection, Q-learning and JSON checkpoints |
| [`main.py`](learn2slither/main.py) | CLI, session loop and frozen cycle detection |
| [`display.py`](learn2slither/display.py) | Pygame window and terminal sight display |
| [`types.py`](learn2slither/types.py) | Shared immutable game values |

## Reproduce the demo

The animation records the **original Pygame windows** produced by
[`display.py`](learn2slither/display.py). Both models run the unchanged project
CLI with **`-visual on -speed normal`**, or **8 moves per second**. Their captured
windows are placed side by side at their original resolution. The snake, apples,
board, counters, opening screens and results screens all come from the project.

Both checkpoints use CLI seed `4` on a `10 × 10` board and start their first game
from the same board. The right-hand game ends with **50 cells after 381 moves**.
The left-hand model plays **28 games and 155 moves**, reaching a best length of
**4**. Its repeated opening and results screens bring the two recordings to
roughly the same duration: **about 50 seconds**.

Playback follows the captured timestamps without speeding up or slowing down
either model. The shorter recording holds its last results screen until the
other finishes, followed by a three-second final hold. The MP4 contains the same
sequence with player controls.

This is a selected demonstration, not an average-performance benchmark. The
checkpoints also have different training settings. Exact launch arguments,
measured durations, game results and model checksums are recorded in
[`comparison.json`](docs/assets/comparison.json).

To regenerate the GIF, MP4 and final still, install **FFmpeg** separately, then
run this command in the activated Python environment **on a graphical desktop**:

```sh
python scripts/render_demo.py
```

The script opens both real Pygame windows and captures their display surfaces.
It uses the existing Pygame dependency and never trains or saves the models.
FFmpeg is only needed to rebuild the documentation media.
