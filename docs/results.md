# Results

All experiments, including those that did not work.

- Every number comes from **validation seeds** (5,000,000 onward). The final test seeds have not been used.
- Each piece sequence is played twice with the seats swapped. We later found that the two games of a pair are identical with the sides exchanged, because both sides get the same pieces and garbage holes and no agent depends on its seat. The number of distinct games is therefore half the number listed. Win rates and intervals do not change. Scores are for the agent on the left; draws and unfinished games count as half. Intervals are 95% bootstrap intervals over sequences.
- Unless stated otherwise, games were cut off at 400 turns. Later evaluations play to a decision.
- Each configuration was trained with **one seed** (0), so differences between runs may include training noise.
- `planner` has hand-set weights that were never tuned.
- APP is attack per piece. Commit hashes refer to the private development history, which is not part of this repository.

## Summary

Played to a decision, 1,000 sequences (2,000 games) each, seeds 5000000–5000999, commit `5d2684c`. There were no draws or unfinished games.

| Matchup | Wins–losses | Win rate | 95% interval | Mean turns |
| --- | --- | ---: | --- | ---: |
| `tetrio4` vs `planner` | 1206–794 | 60.3% | 57.3–63.3% | 186 |
| `tetrio4-50M` vs `planner` | 1138–862 | 56.9% | 53.8–59.9% | 227 |
| `tetrio2` vs `planner` | 1130–870 | 56.5% | 53.4–59.6% | 222 |
| `tetrio4` vs `tetrio2` | 1042–958 | 52.1% | 49.0–55.2% | 143 |
| `tetrio4-50M` vs `tetrio2` | 1048–952 | 52.4% | 49.3–55.6% | 150 |
| `tetrio4-50M` vs `tetrio4` | 990–1010 | 49.5% | 46.3–52.6% | 146 |

- All three models beat the untuned `planner`.
- The large network scores about 52% against the small one. The interval includes 50%, so any advantage is small.
- Training for 10 million more pieces did not help.

`tetrio4-50M` continues `tetrio4` from 40.0M to 50.0M pieces with a fixed learning rate of 1e-4, no exploration, and no practice boards.

## Looking ahead with the trained network

`search5x16` is a beam search that places five pieces (beam width 16) and scores the final states with the unchanged `tetrio4` network. It sees only the preview, treats later pieces as probabilities, guesses garbage holes, and assumes the opponent stands still. A move takes about 61 ms on one CPU thread (95th percentile 76 ms), against 1.2 ms without search. All games were played to a decision on seeds from 5000000.

| Matchup, all with `tetrio4` | Wins–losses | Win rate | 95% interval |
| --- | --- | ---: | --- |
| 5 pieces vs no search | 1994–6 | 99.7% | 99.3–100% |
| 5 pieces vs `planner` | 2000–0 | 100% | 100–100% |
| 5 pieces vs 2 pieces | 586–14 | 97.7% | 95.7–99.3% |
| 5 pieces vs 3 pieces | 470–130 | 78.3% | 73.7–83.0% |
| 5 pieces, beam 32 vs beam 16 | 394–206 | 65.7% | 60.3–71.0% |

`tetrio8` is the name for the strongest setup, `search5x32:models/tetrio4.npz`. It is the unchanged `tetrio4` network with a wider search, not a newly trained model.

**This is by far the largest improvement in the project**, and it needed no training. These results are reported apart from the network without search, which remains the answer to the project's main question. `planner` searches only three pieces and is untuned.

## Against Flex 132 from TetrisAce

Flex 132 is the closed-source agent in the [TetrisAce Offline Duel SDK 1.0.0](https://github.com/realnoob007/TetrisAce/releases/tag/sdk-v1.0.0), run locally as its terms allow. Both sides see five previews and place one piece per turn, so speed does not matter. Swapping seats replays the identical game, so each game uses its own seed (from 5000000). All games were played to a decision, with no draws.

| Agent | Rules | Wins–losses | Win rate | 95% interval |
| --- | --- | --- | ---: | --- |
| `tetrio8` | `tetrio` | 94–6 | 94.0% | 89.0–98.0% |
| `tetrio4`, 5 pieces, beam 16 | `tetrio` | 548–52 | 91.3% | 89.0–93.5% |
| `tetrio7`, 5 pieces, beam 16 | `tetrio` | 501–99 | 83.5% | 80.5–86.5% |
| `tetrio4`, no search | `tetrio` | 13–587 | 2.2% | 1.2–3.5% |
| `tetrio4`, 5 pieces, beam 16 | `tetrisace` | 92–8 | 92.0% | 86.0–97.0% |

- On the 100 seeds that `tetrio8` played, `tetrio4` with beam 16 also won 94. These games do not separate the two.
- Flex was not necessarily built for these rules. It only accepts 20 rows; above that, or when it finds no placement, `planner` moves for it.
- Under `tetrisace`, our kicks could not reach 1.6% of the placements Flex chose, and the nearest one was used instead, which may cost it some games. Under `tetrio` this happened three times in about 210,000 moves.

## `tetrio5`: seeing the opponent (40.0M pieces, commit `a8e0063`)

Same settings as `tetrio4`, plus 41 inputs about the opponent: the largest attack they could make this turn, chain, surge, combo, board shape, and pieces. The reward is unchanged. 2,000 games each, played to a decision, no search:

| Matchup | Wins–losses | Win rate | 95% interval |
| --- | --- | ---: | --- |
| vs `tetrio4` | 946–1054 | 47.3% | 44.2–50.4% |
| vs `planner` | 1202–798 | 60.1% | 57.1–63.1% |

To see whether it reacts to danger, 1,077 positions were given two constructed opponents with the same height and incoming garbage, one harmless and one about to attack. `tetrio4` cannot tell them apart. `tetrio5` changed its move in 29.2% of positions; facing danger it chose less attack (0.46 lines per move instead of 0.59) and rated its position lower (0.86 instead of 1.36).

**It reacts to the opponent, but it is not stronger.**

## `tetrio5` with look-ahead

Beam 16, both sides searching to the same depth. Depth 1 is no look-ahead.

| Matchup | Depth | Games | Wins–losses | Win rate | 95% interval |
| --- | ---: | ---: | --- | ---: | --- |
| `tetrio5` vs `tetrio4` | 1 | 2,000 | 946–1054 | 47.3% | 44.2–50.4% |
| `tetrio5` vs `tetrio4` | 3 | 600 | 264–336 | 44.0% | 38.3–49.7% |
| `tetrio5` vs `tetrio4` | 5 | 600 | 258–342 | 43.0% | 37.3–48.7% |

Against `tetrio5` without look-ahead, 200 games each: depth 3 won 194–6 (97.0%, 93.0–100%) and depth 5 won 200–0.

**`tetrio4` is stronger when both look ahead.** Each network was trained once, so this does not show whether seeing the opponent is itself harmful.

## `tetrio6`: practising on dangerous boards (40.0M pieces, commit `b904491`)

Same settings as `tetrio5`, plus danger boards: at first 25% of games start with one or both sides on a stack 12–18 rows high made mostly of garbage, falling linearly to zero at 80% of training. The reward is unchanged. Training took about 65 minutes. Played to a decision:

| Matchup | Look-ahead | Games | Wins–losses | Win rate | 95% interval |
| --- | --- | ---: | --- | ---: | --- |
| vs `tetrio4` | none | 2,000 | 956–1044 | 47.8% | 44.7–50.9% |
| vs `tetrio5` | none | 2,000 | 986–1014 | 49.3% | 46.2–52.4% |
| vs `planner` | none | 2,000 | 1196–804 | 59.8% | 56.7–62.8% |
| vs `tetrio4` | both 5 pieces | 444 of 600 planned | 204–240 | 45.9% | 39.6–52.7% |

The last match was stopped early by choice, after its running score had been seen, so treat it as provisional.

The boards were added because `tetrio5` seemed slow to clear lines when its stack was high. On the same 500 positions, this is how often each agent cleared a line when it could:

| Own height | `tetrio4` | `tetrio5` | `tetrio6` | `planner` | `tetrio4`, 5 pieces | `tetrio5`, 5 pieces | `tetrio6`, 5 pieces |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–5 | 39% | 32% | 33% | 56% | 27% | 27% | 33% |
| 6–9 | 40% | 40% | 43% | 53% | 37% | 31% | 38% |
| 10–12 | 49% | 51% | 56% | 67% | 43% | 46% | 47% |
| 13–15 | 60% | 54% | 54% | 60% | 46% | 47% | 48% |
| 16 or more | 66% | 55% | 64% | 63% | 52% | 48% | 49% |

Each cell covers 66–91 positions, so small differences mean little. Clearing more often is also not the same as playing better: `tetrio4` with look-ahead clears less often than `planner` and still beat it 2000–0.

**No clear gain.** `tetrio6` may clear more when its stack is high, but it did not win more. `tetrio4`, `tetrio5`, and `tetrio6` all score about 60% against `planner`. `tetrio4` with five-piece look-ahead remains the strongest agent.

## `tetrio7`: learning the look-ahead scores (failed, commit `1227e33`)

An attempt to put look-ahead into the network itself. A fixed teacher, `tetrio4` with five-piece look-ahead (beam 16), graded six placements in each of 60,000 positions: the four `tetrio4` liked best and two random others. The student started from `tetrio4` and learned those grades from 50,000 positions; the other 10,000, from separate games, were held out (all from seeds 3,000,000–3,119,999, not the validation seeds). Grading took 26 minutes and each training run under 20 seconds.

Three learning rates were tried, and the epoch with the lowest held-out loss of grade was kept. The best was `3e-4`, epoch 5. It was chosen before any match was played.

| Held-out measure | `tetrio4` | `tetrio7` |
| --- | ---: | ---: |
| Average grade lost by following the network | 0.0471 | 0.0447 |
| Same choice as the teacher among the six | 48.0% | 48.9% |

Played to a decision, without look-ahead:

| Matchup | Games | Wins–losses | Win rate | 95% interval |
| --- | ---: | --- | ---: | --- |
| `tetrio7` vs `tetrio4` | 2,000 | 596–1404 | 29.8% | 27.0–32.7% |
| Learning rate `3e-5` vs `tetrio4` | 400 | 140–260 | 35.0% | 28.5–42.0% |

**It became weaker**, so the planned match with look-ahead on both sides was not played.

- **It did not learn to choose better.** When all placements were allowed instead of the six graded ones, the teacher scored its choices the same as those of `tetrio4` (difference −0.001 ± 0.005 in 1,104 positions).
- **More training did not help.** Compared with 12 epochs at `3e-4`, 30 epochs at `1e-3` had a lower error in the differences between placements on training positions (0.095 against 0.125) but a higher one on held-out positions (0.145 against 0.137).
- **A likely reason for the losses:** a grade assumes the next four pieces are placed as well as the search would place them. A player that does not search cannot follow such plans, so it overrates risky boards. This explanation has not been tested.

## `tetrio5-s2`: training while looking ahead (failed, commit `f104f4d`)

Continues `tetrio5` for 3.0M pieces with both sides choosing moves by a two-piece search (beam 8), no exploration, and no practice boards. It took 46 minutes. 800 games each, both sides searching two pieces with beam 8:

| Matchup | Wins–losses | Win rate | 95% interval |
| --- | --- | ---: | --- |
| `tetrio5-s2` vs `tetrio5` | 48–752 | 6.0% | 3.8–8.5% |
| `tetrio5-s2` vs `tetrio4` | 46–754 | 5.8% | 3.5–8.0% |

**It became much weaker**, already after 0.5M pieces (8 wins in 60 games) and also without search (8 wins in 60 games). The network had lost much of its ability to tell good boards from bad ones:

| Same positions | `tetrio5` | `tetrio5-s2` |
| --- | ---: | ---: |
| Change in value per extra hole | −0.087 | −0.028 |
| Gap between the best and worst placement | 1.04 | 0.47 |

A likely reason is that the search avoids bad boards, so training no longer contains them, while the search still relies on the network to reject them. This explanation has not been tested.

## Engine

| Check | Result |
| --- | --- |
| Comparison with an independent slow search (seeds 101–106, SRS rules) | 2,400 random boards, 16,800 searches, 3,057 spin placements: all identical |
| Attack rules against cases generated with Triangle.js | 9,984 cases: all identical |
| Placement enumeration, single thread, including hold (commit `5abafba`) | About 16,000 turns per second, 43.1 placements on average |

## Runs under the TETR.IO-style rules

### Baselines (commit `6969974`)

| Matchup | Sequences | Score | 95% interval | Unfinished |
| --- | ---: | ---: | --- | ---: |
| `attacker` vs `classic` | 150 | 65.3% | 58.0–72.7% | 8.0% |
| `planner` vs `attacker` | 150 | 98.7% | 96.7–100% | 0.0% |

### `tetrio1`: first run (10.0M pieces)

Small network, no practice boards, about 13.8 minutes. Over 300 sequences it scored **40.8%** (35.8–45.8%) against `planner`, with 15.7% unfinished.

| Pieces | vs `attacker` | vs `planner` | T-spins per 100 pieces vs `planner` |
| ---: | --- | --- | ---: |
| 0.1M | 11.7% (3.3–20.0) | 0.0% | 0.2 |
| 0.3M | 36.7% (25.0–48.3) | 0.0% | 0.1 |
| 1.0M | 78.3% (66.7–88.3) | 20.8% (12.5–30.0) | 0.1 |
| 3.0M | 96.7% (91.7–100) | 27.5% (17.5–38.3) | 0.0 |
| 6.0M | 95.0% (88.3–100) | 33.3% (22.5–45.0) | 0.2 |
| 10.0M | 96.7% (91.7–100) | 44.2% (32.5–55.8) | 1.3 |

Stages use 60 sequences (120 games). The agent relied on Tetrises (4.6 per 100 pieces), and T-spins appeared only late in training. APP was close to the planner's (0.539 vs 0.543). The B2B continuation rate was 32%, and surge made up 1% of attack.

### `tetrio2`: practice boards and longer training (40.0M pieces)

Differs from `tetrio1` in two ways: 25% of games started from T-spin Double practice boards for the first 18.0M pieces, and the schedule was 40M pieces long. Training was paused at 18.0M, and practice boards were turned off when it resumed.

300 sequences (600 games) each:

| Matchup | Score | 95% interval | Unfinished |
| --- | ---: | --- | ---: |
| 18.0M vs `planner` | 47.2% | 41.8–52.5% | 11.0% |
| 18.0M vs `tetrio1` | 60.2% | 54.5–65.5% | 1.0% |
| 40.0M vs `planner` | 58.7% | 53.5–63.8% | 14.7% |
| 40.0M vs 18.0M | 64.2% | 58.7–69.5% | 1.7% |
| 40.0M vs `tetrio1` | 71.3% | 66.3–76.3% | 4.0% |

At 40.0M against `planner` (agent / planner): APP 0.620 / 0.576, Tetrises per 100 pieces 4.64 / 4.97, spins 6.59 / 2.64, B2B continuation 40% / 24%, mean longest B2B chain 4.3 / 2.4. Surge made up 2% of attack.

- T-spins did not decline after practice boards were turned off, and Tetrises increased.
- B2B continuation barely changed between 18.0M and 40.0M pieces (39% to 40%).
- The number of pieces also differs from `tetrio1`, so the gain cannot be credited to practice boards alone.

### `tetrio3`: fading practice boards with T-spin Triples (40.0M pieces, commit `a8f0e1b`)

The share of practice boards fell linearly from 25% to zero at 20M pieces, and 40% of them were Triples. The network, number of pieces, and seed match `tetrio2`.

| Matchup | Score | 95% interval | Unfinished |
| --- | ---: | --- | ---: |
| vs `tetrio2` | 49.7% | 44.2–55.3% | 4.0% |
| vs `planner` | 50.8% | 45.5–56.2% | 12.3% |

**This change did not make the agent stronger.** It tied with `tetrio2` in direct play. Its score against `planner` is lower, but the intervals overlap.

### `tetrio4`: larger network, whole board, preview order (40.0M pieces, commit `7d1edc3`)

Three layers of 512 instead of two of 128, with every cell of the bottom 24 rows and the order of preview pieces 3–5 as extra input. It took about 71 minutes on the GPU; `tetrio3` took about 84 minutes on the CPU.

| Matchup | Score | 95% interval | Unfinished |
| --- | ---: | --- | ---: |
| vs `planner` | 59.3% | 54.0–64.5% | 10.0% |
| vs `tetrio2` | 49.0% | 43.5–54.7% | 2.7% |
| vs `tetrio3` | 54.5% | 48.8–60.0% | 3.0% |

Against `planner` (agent / planner): APP 0.645 / 0.588, Tetrises per 100 pieces 4.49 / 5.26, spins 7.13 / 2.59, B2B continuation 39% / 24%. Surge made up 2% of attack.

Stage scores against `planner` over 120 games were 25.0% at 10.0M, 35.0% at 20.0M, and 71.7% at 40.0M. The last value is high; the 2,000-game result above is the one to use.

**There is no evidence that the larger network is stronger than `tetrio2`.**

### Play style and T-spin Triples

Against `planner`, 60 sequences (120 games). Holes and height count only the player's own rows, not garbage.

| Model | Mean holes | Max height | Tetrises per 100 | T-spins per 100 | T-spin Single / Double / Triple |
| --- | ---: | ---: | ---: | ---: | --- |
| `tetrio2` | 0.24 | 8.9 | 4.55 | 3.17 | 276 / 468 / 0 |
| `tetrio3` | 0.27 | 9.5 | 4.13 | 3.29 | 306 / 474 / 0 |
| `tetrio4` | 0.27 | 8.6 | 4.48 | 3.96 | 256 / 538 / 0 |

`planner` keeps a cleaner board, with about 0.1 holes on average.

Share of ready-made practice boards on which the agent plays the matching T-spin within 14 pieces (200 boards each):

| Model | Pieces | Triple | Double |
| --- | ---: | ---: | ---: |
| `tetrio2` | 40.0M | 34% | 89% |
| `tetrio3` | 10.0M | 60% | 94% |
| `tetrio3` | 20.0M | 49% | 97% |
| `tetrio3` | 40.0M | 44% | 89% |
| `tetrio4` | 10.0M | 54% | 89% |
| `tetrio4` | 20.0M | 52% | 92% |
| `tetrio4` | 40.0M | 42% | 92% |
| `planner` | – | 44% | 56% |

The agents can execute a Triple once it is set up, but no final model played one in the empty-board games above. The rate also falls as practice boards are phased out.

### Effect of the 400-turn limit (commit `bf27457`)

The same matchups played to a decision, 300 sequences (600 games) each:

| Matchup | Wins–losses | Win rate | 95% interval | Mean turns | Longest | Over 400 turns |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `tetrio4` vs `tetrio2` | 292–308 | 48.7% | 43.0–54.3% | 148 | 1,017 | 16 |
| `tetrio4` vs `planner` | 360–240 | 60.0% | 54.3–65.7% | 193 | 915 | 60 |
| `tetrio2` vs `planner` | 342–258 | 57.0% | 51.3–62.7% | 220 | 1,385 | 88 |

The conclusions match those with the limit.

## Earlier custom rules

These results use different attack rules and **cannot be compared** with those above.

### Baselines, flat +1 B2B

| Matchup | Sequences | Score | 95% interval | Unfinished | APP (left / right) |
| --- | ---: | ---: | --- | ---: | --- |
| `classic` vs `random` | 300 | 100.0% | 100–100% | 0.0% | 0.038 / 0.000 |
| `attacker` vs `random` | 300 | 100.0% | 100–100% | 0.0% | 0.166 / 0.001 |
| `beam3` vs `random` | 300 | 100.0% | 100–100% | 0.0% | 0.022 / 0.000 |
| `attacker` vs `classic` | 1,000 | 66.2% | 63.6–68.8% | 17.1% | 0.268 / 0.166 |
| `beam3` vs `classic` | 1,000 | 48.0% | 47.4–48.6% | 95.9% | 0.073 / 0.082 |
| `beam3` vs `attacker` | 1,000 | 7.9% | 6.3–9.6% | 2.2% | 0.112 / 0.257 |
| `planner` vs `attacker` | 300 | 99.2% | 98.0–100% | 0.3% | 0.403 / 0.287 |
| `planner` vs `beam3` | 300 | 100.0% | 100–100% | 0.0% | 0.321 / 0.107 |

The first six rows use commit `800927b`, the last two `921fc16`.

- When every game is won, the bootstrap interval collapses to 100–100%. That does not mean the true win rate is 100%.
- `beam3` is a faithful port: its features and choices match the original on 120 boards. Its weights were designed for 40-line races and ignore attack, so **beating it does not show that reinforcement learning beats planning**.
- `planner` takes 3.4 ms per move at the median and 4.8 ms at the 95th percentile.

### Baselines, growing B2B (commit `8e0fbe4`)

| Matchup | Sequences | Score | 95% interval | Unfinished |
| --- | ---: | ---: | --- | ---: |
| `attacker` vs `classic` | 300 | 66.2% | 61.3–71.0% | 16.3% |
| `beam3` vs `classic` | 300 | 48.8% | 47.8–49.7% | 97.0% |
| `beam3` vs `attacker` | 300 | 7.8% | 5.2–10.8% | 3.0% |
| `planner` vs `attacker` | 200 | 99.2% | 98.0–100% | 0.5% |
| `planner` vs `beam3` | 200 | 100.0% | 100–100% | 0.0% |

### `first`: a self-play design flaw (10.0M pieces, commit `e6ca273`)

Growing B2B rules, 60 sequences (120 games) per row:

| Pieces | vs `attacker` | vs `planner` | APP vs `planner` (agent / planner) | Spins per 100 (T only) |
| ---: | --- | --- | --- | --- |
| 0 | 0.0% | 0.0% | 0.025 / 0.272 | 0.9 (0.2) |
| 0.1M | 10.0% (3.3–18.3) | 0.0% | 0.196 / 0.355 | 3.5 (1.3) |
| 0.3M | 65.0% (53.3–76.7) | 1.7% (0.0–5.0) | 0.350 / 0.430 | 5.0 (1.0) |
| 1.0M | 95.0% (88.3–100) | 24.2% (14.2–35.0) | 0.559 / 0.484 | 11.1 (0.9) |
| 3.0M | 93.3% (86.7–98.3) | 40.8% (28.3–52.5) | 0.663 / 0.523 | 13.3 (1.6) |
| 6.0M | 96.7% (91.7–100) | 38.3% (26.7–50.0) | 0.666 / 0.533 | 12.5 (1.8) |
| 10.0M | 98.3% (95.0–100) | 40.0% (28.3–51.7) | 0.678 / 0.536 | 13.3 (1.8) |

Both sides shared the network, the pieces, and the garbage holes. Once exploration reached zero they played identical moves: at the end of training, the two boards matched in all 241 self-play games, and about 52% of games hit the turn limit. The outcome signal had almost vanished. This may explain why progress stopped after 3.0M pieces, but no controlled experiment has confirmed it.

### `second`: separate seeds for each side (10.0M pieces, commit `f860a36`)

The only change from `first` is that each side gets its own pieces and garbage holes in training. 300 sequences (600 games) each:

| Matchup | Score | 95% interval | APP (left / right) | Spins per 100 | B2B continuation | Mean longest B2B |
| --- | ---: | --- | --- | --- | --- | --- |
| `second` vs `first` | 68.2% | 62.8–73.3% | 0.994 / 0.657 | 24.5 / 12.3 | 87% / 54% | 9.8 / 3.6 |
| `second` vs `planner` | 70.2% | 64.8–75.3% | 1.031 / 0.524 | 24.9 / 3.2 | 89% / 25% | 10.7 / 1.7 |

| Pieces | vs `attacker` | vs `planner` |
| ---: | --- | --- |
| 0.1M | 8.3% (1.7–16.7) | 0.0% |
| 0.3M | 28.3% (16.7–40.0) | 1.7% (0.0–5.0) |
| 1.0M | 83.3% (73.3–91.7) | 26.7% (16.7–38.3) |
| 3.0M | 86.7% (78.3–95.0) | 45.0% (33.3–58.3) |
| 6.0M | 98.3% (95.0–100) | 56.7% (45.0–68.3) |
| 10.0M | 98.3% (95.0–100) | 70.8% (59.2–81.7) |

Against `planner`, 52% of its attack came from spins and 46% from B2B, with about 1% each from Tetrises and combos. It had found that repeating small spins to keep B2B alive paid best, which says more about the generous custom rules than about good play. This led to the switch to TETR.IO-style rules.

A run named `third`, under custom rules with flat B2B and surge, was stopped early and is not used.
