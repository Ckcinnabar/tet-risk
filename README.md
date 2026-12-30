# Tet-Risk

A self-play reinforcement learning agent for two-player falling-block battles, played under a reproduction of the TETR.IO (TETRA LEAGUE) rules: T-spins, back-to-back (B2B), surge, combos, and garbage.

The question behind the project: **can a value network that learns only from self-play, with no search at decision time, beat a planning opponent?**

![Five training stages of the agent playing against the planner](docs/media/training.gif)

*The same agent (left) at five stages of training, against the same planner (right). Every clip uses one fixed seed and shows the end of the game. [MP4 version](docs/media/training.mp4)*

## Results

### Without search

The strongest network has three layers of 512 units and was trained on 40 million pieces. It took about 71 minutes on a laptop with an RTX 3060.

| Matchup | Wins–losses | Win rate | 95% interval |
| --- | --- | ---: | --- |
| `tetrio4` (large network) vs `planner` | 1206–794 | **60.3%** | 57.3–63.3% |
| `tetrio2` (small network) vs `planner` | 1130–870 | 56.5% | 53.4–59.6% |
| `tetrio4` vs `tetrio2` | 1042–958 | 52.1% | 49.0–55.2% |

Each matchup is 1,000 piece sequences, always played to a decision. The counts include a second game with the seats swapped, which turned out to repeat the first exactly.

- The reward contains only attack and the outcome. T-spins, B2B, and Tetrises get no bonus of their own.
- A larger network, T-spin Triple practice boards, 10 million extra pieces, a view of the opponent's board (`tetrio5`), and practice on dangerous boards (`tetrio6`) gave **no clear improvement**. None of them scored above `tetrio4`'s 60.3% against the planner.

### Looking five pieces ahead

The same `tetrio4` network, with no further training, becomes far stronger when a beam search tries the visible pieces first and the network scores the final boards. A move takes about 61 ms on one CPU thread.

| Matchup | Wins–losses | Win rate |
| --- | --- | ---: |
| `tetrio4`, 5 pieces vs `tetrio4` without search | 1994–6 | **99.7%** |
| `tetrio4`, 5 pieces vs `planner` | 2000–0 | **100%** |
| `tetrio4`, 5 pieces vs 3 pieces | 470–130 | 78.3% |

This is the strongest agent in the project. It is reported separately because the question above is about play without search. Training while looking ahead was also tried, and it made the network much weaker.

All experiments, including those that failed, are in [docs/results.md](docs/results.md).

**Limitations.** Each configuration was trained with a single seed, and the planner's weights are hand-set and untuned, so this does not show that reinforcement learning beats planning in general. The game is turn-based with both sides at equal speed, so the results do not carry over to real-time play or to human opponents. The input features include hand-designed detection of spin opportunities. All numbers come from validation seeds; the final test seeds have not been used.

## Getting started

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 for you. The project was developed on Windows with a CUDA build of PyTorch, which is a large download.

```sh
uv sync
uv run pytest -n 8
```

The first run of each command compiles the engine with Numba and can take a few minutes.

Watch the trained agent play in your browser:

```sh
uv run python -m eval.record net:models/tetrio4.npz planner --seeds 6000000 --open
```

Add look-ahead to any trained model (`search5x16` means five pieces, beam width 16):

```sh
uv run python -m eval.record search5x16:models/tetrio4.npz planner --seeds 6000000 --open
```

Evaluate two agents against each other:

```sh
uv run python -m eval net:models/tetrio4.npz planner --pairs 100
```

Available agents are `random`, `classic`, `attacker`, `beam3`, `planner`, `tetrio8` (the strongest: `search5x32:models/tetrio4.npz`), `net:MODEL_FILE`, and `search5x16:MODEL_FILE`.

Train your own, then build a replay page of its progress:

```sh
uv run python -m train my-run --config big --pieces 40000000   # GPU
uv run python -m train my-run-small --pieces 10000000          # CPU
uv run python -m train.report my-run --open
```

## How it works

1. The engine enumerates every reachable placement, including those that need a rotation into a slot, with and without hold.
2. For each one, a value network scores the state that would result.
3. The agent plays the placement with the highest immediate attack reward plus value.
4. Self-play games provide TD(λ) targets that update the network.

The rules, features, and training setup are described in [docs/design.md](docs/design.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/engine/` | Board, rotation system, placement search, attack rules, matches |
| `src/agents/` | Features, value network, hand-written agents, beam search |
| `src/train/` | Self-play, TD(λ), snapshot pool, progress report |
| `src/eval/` | Paired evaluation, statistics, game recording |
| `configs/` | Rules, agent weights, training settings |
| `models/` | Trained networks |
| `web/` | Browser replay viewer |
| `tests/`, `tools/` | Tests and speed benchmarks |
| `docs/` | Design notes, results, media |
| `paper/` | Paper draft: [PDF](paper/tetris.pdf) and [LaTeX source](paper/paper.txt) |

## Credits

`beam3` is ported from [TetrisAce](https://github.com/realnoob007/TetrisAce), and the rule values and SRS+ kick tables come from [Triangle.js](https://github.com/halp1/triangle). Both use the MIT License; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Tetris and TETR.IO are names belonging to their respective owners; this project is not affiliated with or endorsed by them.
