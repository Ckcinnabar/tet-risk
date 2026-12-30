# Design

## Goal

Win first, and produce the highest output that winning allows. B2B, spins, Tetrises, combos, and perfect clears are all means to that end, and the agent decides which to use. Output is measured as attack per piece (APP) and always reported together with the win rate.

| Decision | Choice | Reason |
| --- | --- | --- |
| Action | One final placement, including whether to hold | One or two hundred decisions per game instead of thousands of key presses |
| Learned quantity | Afterstate value: how good the state is after placing | Works with a varying number of placements |
| Time | Turn-based; both sides place one piece per turn | Separates decision quality from speed |
| Randomness | Same pieces for both sides in evaluation, different seeds per side in training | Lowers evaluation noise; shared seeds in training make self-play mirror itself |

The code in this repository trains and evaluates agents offline. It does not connect to online games, capture the screen, or send key presses to other programs.

## Engine

**Board.** 10 columns, 28 internal rows, 20 visible. Each row is an integer bitmask, and row 0 is the bottom. Pieces are anchored at their rotation center and spawn at (4, 20).

**Placements.** A graph search over (rotation, x, y, spin class) with left, right, down, and rotation moves finds every reachable resting position. There is no gravity or lock delay. A spin class survives only if the last successful move was a rotation. Placements covering the same cells with the same spin are merged. Each turn lists both the direct and the hold option. The preview shows five pieces.

**Rotation.** The main rules use SRS+ with 180-degree turns. The other rule sets use plain SRS. The kick tables are in `src/engine/pieces.py`.

**Spin detection (all-mini+).**

- T with at least three of its four diagonal corners filled: full if both corners on the pointing side are filled, or if the fifth kick turned it upright; otherwise mini.
- T that fails the corner test but cannot move in any direction: mini.
- Any other piece that cannot move in any direction: mini.

### Attack rules (`tetrio`)

The values come from Triangle.js, a community reproduction, not from official documentation.

| Clear | 1 line | 2 lines | 3 lines | 4 lines |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0 | 1 | 2 | 4 |
| Mini (including all non-T spins) | 0 | 1 | 2 | 10 |
| Full T-spin | 2 | 4 | 6 | – |

- **B2B:** +1 from the second consecutive difficult clear (a Tetris or any spin). Pieces that clear nothing do not break the chain.
- **Surge:** the fifth consecutive difficult clear stores 4 lines, and each further one adds 1. A normal clear breaks the chain and releases them in three batches.
- **Combo:** (base + B2B) × (1 + 0.25 × combo), where the second consecutive clear is combo 1. For combo ≥ 2 the result is at least ln(1 + 1.25 × combo). Rounded down.
- **Perfect clear:** 5 extra lines and B2B +1.
- **Garbage clear:** 1 extra line when a Tetris or spin clears garbage.
- **Opener:** during the first 14 pieces, cancelling counts double while incoming garbage is at least the number of lines already sent.

**Differences from TETR.IO.** The match is turn-based, with no gravity, lock delay, garbage travel time, or attack multiplier that grows over time. The board is 28 rows high rather than 40. A blocked spawn loses immediately; there is no clutch spawn after a clear.

### Turn order

Both sides place one piece at the same time, and then:

1. The piece locks, lines clear, and the attack is computed.
2. The attack cancels the player's own incoming garbage, oldest batch first.
3. If no line was cleared, incoming garbage enters, at most 8 rows per turn.
4. Once both sides have finished steps 1–3, the remaining attack joins the opponent's queue, so it can enter on the next turn at the earliest.
5. All rows of a batch share one hole column.
6. A player loses when garbage pushes a cell above the top or the next piece cannot spawn. If both lose on the same turn, the game is a draw.

### Other rule sets

| File | Purpose |
| --- | --- |
| `growing_b2b` | First custom rules, where the B2B bonus grows with the chain (runs `first` and `second`) |
| `all_spin` | Later custom rules with surge, SRS, and strong spins for every piece |
| `flat_b2b`, `no_b2b`, `t_spin_only` | Variants of `all_spin` for planned ablations |

## Agents

| Name | Description |
| --- | --- |
| `random` | Uniform over legal placements |
| `classic` | Linear score of height, lines, holes, and bumpiness; ignores attack |
| `attacker` | Hand-written one-piece heuristic that values attack and spin opportunities |
| `beam3` | TetrisAce's three-piece beam search: hard drops only, no hold, ignores attack |
| `planner` | Main planning opponent: three-piece beam search with width 8 that accounts for attack, cancelling, B2B, combo, hold, and spins |
| `net:FILE` | Trained value network with no search |

`planner` sees exactly what the network sees. No agent may use pieces beyond the preview, garbage hole positions, or the environment's random state.

## Value network

The network scores the state after the agent's own lock, clear, and cancelling, but before garbage enters and before the opponent moves.

- **Basic input (82 features):** column heights, holes, transitions, bumpiness, and wells; lines each piece could clear with a spin; perfect clear parity; B2B, combo, surge, and incoming garbage; the opponent's height and incoming garbage; hold, current, and next pieces; and the kinds left in the bag.
- **Whole-board input (261 more):** every cell of the bottom 24 rows and the order of preview pieces 3–5.
- **Networks:** two layers of 128 (`default`) or three layers of 512 (`big`), with ReLU and a zero-initialized output layer.

The agent plays the placement that maximizes `0.05 × attack + V(resulting state)`.

- **Opponent input (41 more, `versus` and `danger`):** the largest attack the opponent could make this turn, chain, surge, combo, board shape, and pieces.

New features are always appended after the existing ones, so older models keep loading.

**Looking ahead.** `search5x16:MODEL_FILE` places five pieces ahead with a beam of 16 and scores the final states with the same network, adding the discounted attack along the way. It uses only visible information: pieces beyond the preview are treated as probabilities, garbage holes are guessed, and the opponent is assumed to stand still. It works with any trained model.

## Training

**Reward.** 0.05 per attack line, including cancelled lines; +1 for a win, −1 for a loss, 0 for a draw. Nothing else.

**Targets.** `G_t = γ [ r_{t+1} + (1 − λ) V(s_{t+1}) + λ G_{t+1} ]`, or the outcome if the game ends after piece `t`. A game cut off by the turn limit is not treated as a draw: it bootstraps from `V`, and that last state is not trained on.

**Opponents.** In 75% of games the current network plays itself. In 25% it plays one of the 12 most recent snapshots, whose side is not trained on. A snapshot is saved every 20 updates.

**Practice boards.** At first, 25% of games start from random T-spin setups, 40% of them Triples. The share falls linearly to zero halfway through training. Practice boards change only the starting state, and evaluation always starts from an empty board.

**Danger boards** (`configs/train/danger.toml`). Another 25% of games start with one side, or half of the time both sides, on a stack 12–18 rows high made of garbage batches and a few uneven rows, sometimes with more garbage on its way. The aim is to practise digging out and to learn how bad such boards are. The share falls linearly to zero at 80% of training. There is no reward for surviving or clearing lines.

**Look-ahead distillation** (`src/train/distill.py`, `configs/train/distill.toml`). A separate experiment that starts from a finished network. The network with search grades several placements of the same position, and a copy without search learns those grades. It made the network weaker; see [results.md](results.md).

Settings of the self-play runs:

| Parameter | Value |
| --- | --- |
| Parallel games / turns per update | 256 / 32 |
| Epochs / minibatch | 2 / 1,024 |
| Learning rate (Adam) | 1e-3, linear to 1e-4 |
| γ / λ | 0.98 / 0.8 |
| Exploration | 3%, linear to 0 |
| Loss | Smooth L1 with β = 0.5, gradient clipping at 1.0 |
| Training turn limit | 300 |

Games are simulated on the CPU with Numba. The large network runs on the GPU.

## Evaluation

- Every piece sequence is played twice with the seats swapped. In practice the two games of a pair are identical with the sides exchanged, because both sides get the same pieces and garbage holes and no agent depends on its seat, so the second game adds no information.
- A win scores 1, a draw or unfinished game 0.5, and a loss 0. Games are played to a decision; a limit of 100,000 turns only guards against endless games.
- The 95% intervals are bootstrapped over piece sequences, not single games, because the two swapped games are not independent.
- Besides the win rate, evaluation records APP, attack sources, Tetrises and spins per 100 pieces, and the B2B continuation rate.

| Use | First seed | Rule |
| --- | ---: | --- |
| Training | 0 | Must stay below 5,000,000 |
| Validation | 5,000,000 | Tuning and model selection |
| Final test | 10,000,000 | Run once, after everything is fixed; not used yet |

## Planned work

- Tuning `planner` for the current rules
- At least three training seeds per configuration
- Ablations: B2B rules and features, drop-only placements, no snapshots, linear model, attack reward
- Playing against the agent in the browser
