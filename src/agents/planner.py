"""planner: beam search for versus play.

Uses only what a player can see: current piece, five previews, hold, kinds left in the 7-bag, and incoming garbage.
Assumes no further attack during the search; incoming garbage only adds danger, and hole positions are never guessed.
"""

from collections import namedtuple

import numpy as np
from numba import njit

from engine.board import FULL_ROW, HEIGHT, WIDTH, clear_lines, fits, full_garbage, lock
from engine.match import PREVIEW, bag_rest
from engine.pieces import I, T
from engine.placements import SPAWN_X, SPAWN_Y, enumerate_turn
from engine.rules import B2B, COMBO, OUT, score, settle, stored_surge

from .baselines import _well
from .features import heights, holes_and_cover, spin_lines

PlannerWeights = namedtuple(
    "PlannerWeights",
    "attack wasted_clear holes covered bumpiness height danger danger_from b2b surge ready_rows "
    "spin_slot soon later")
DEAD = -1e6


@njit(cache=True)
def _availability(kind, queue, first, hold, rest, w):
    if hold == kind:
        return 1.0
    for i in range(first, PREVIEW + 1):
        if queue[i] == kind:
            return 1.0
    return w.soon if (rest >> kind) & 1 else w.later


@njit(cache=True)
def _evaluate(b, kept, pending, queue, first, hold, rest, all_spin, w):
    """Score a board at the end of the search. first is the queue index of the next piece to place."""
    if not fits(b, queue[first], 0, SPAWN_X, SPAWN_Y):
        return DEAD
    h = heights(b)
    holes, cover = holes_and_cover(b, h)
    well = _well(h)
    bump, last = 0, -1
    for x in range(WIDTH):
        if x != well:
            if last >= 0:
                bump += abs(h[x] - last)
            last = h[x]
    ready = 0
    for y in range(h[well], min(HEIGHT, h[well] + 4)):
        if b[y] != FULL_ROW & ~(1 << well):
            break
        ready += 1
    over = max(0.0, h.max() + pending - w.danger_from)
    value = (w.holes * holes + w.covered * cover + w.bumpiness * bump
             + w.height * h.sum() / WIDTH + w.danger * over * over + kept)
    if ready:
        value += w.ready_rows * ready * _availability(I, queue, first, hold, rest, w)
    slot = 0.0
    for kind in range(7):
        if all_spin == 2 and kind != T:  # under TETR.IO rules only T-spins send real attack
            continue
        lines = spin_lines(b, kind, all_spin)
        if lines:
            slot = max(slot, lines * _availability(kind, queue, first, hold, rest, w))
    return value + w.spin_slot * slot


@njit(cache=True)
def choose_planner(p, all_spin, params, w, depth, beam):
    queue = p["queue"][:PREVIEW + 1].copy()
    rest = bag_rest(p)
    # Node: the board and [queue index, hold, b2b, combo, incoming, first move index, garbage rows, sent]
    boards = np.empty((beam, HEIGHT), dtype=np.int64)
    nodes = np.zeros((beam, 8), dtype=np.int64)
    gains = np.zeros(beam)
    boards[0] = p["board"]
    nodes[0, 1] = p["hold"]
    nodes[0, 2] = p["b2b"]
    nodes[0, 3] = p["combo"]
    nodes[0, 4] = p["g_amount"].sum()
    nodes[0, 6] = p["g_rows"]
    nodes[0, 7] = p["sent"]
    width = 1
    out = np.zeros(OUT, dtype=np.int64)
    parts = np.zeros(5, dtype=np.int64)
    roots = enumerate_turn(boards[0], queue[0], p["hold"], queue[1], all_spin)
    for ply in range(depth):
        new_boards = np.empty_like(boards)
        new_nodes = np.empty_like(nodes)
        new_gains = np.empty_like(gains)
        values = np.full(beam, -np.inf)
        size = 0
        for n in range(width):
            at, hold, b2b, combo, pending = nodes[n, :5]
            moves = roots if ply == 0 else enumerate_turn(
                boards[n], queue[at], hold, queue[at + 1], all_spin)
            for i in range(len(moves)):
                use, rot, x, y, spin = moves[i]
                kind, new_hold, first = queue[at], hold, at + 1
                if use:
                    new_hold = queue[at]
                    if hold < 0:
                        kind, first = queue[at + 1], at + 2
                    else:
                        kind = hold
                b = boards[n].copy()
                lock(b, kind, rot, x, y)
                garbage_lines = full_garbage(b, nodes[n, 6])
                lines = clear_lines(b)
                score(params, kind, lines, spin, garbage_lines, b2b, combo, lines > 0 and not b.any(), out)
                attack = out[:B2B].sum()
                left = settle(params, out, p["pieces"] + ply, nodes[n, 7], pending, parts)
                gain = gains[n] + w.attack * attack
                if attack == 0:
                    gain += w.wasted_clear * lines
                kept = (w.b2b * params.b2b[min(out[B2B], len(params.b2b) - 1)]
                        + w.surge * stored_surge(params, out[B2B]))
                value = gain + _evaluate(b, kept, left, queue, first, new_hold, rest, all_spin, w)
                if size == beam and value <= values[beam - 1]:
                    continue
                # keep one copy when different orders reach the same state
                same = False
                for j in range(size):
                    if (values[j] == value and new_nodes[j, 1] == new_hold
                            and np.array_equal(new_boards[j], b)):
                        same = True
                        break
                if same:
                    continue
                # insertion sort; on ties the earlier one stays first
                j = min(size, beam - 1)
                while j > 0 and values[j - 1] < value:
                    values[j] = values[j - 1]
                    new_boards[j] = new_boards[j - 1]
                    new_nodes[j] = new_nodes[j - 1]
                    new_gains[j] = new_gains[j - 1]
                    j -= 1
                values[j] = value
                new_boards[j] = b
                new_nodes[j, 0] = first
                new_nodes[j, 1] = new_hold
                new_nodes[j, 2] = out[B2B]
                new_nodes[j, 3] = out[COMBO]
                new_nodes[j, 4] = left
                new_nodes[j, 5] = i if ply == 0 else nodes[n, 5]
                new_nodes[j, 6] = nodes[n, 6] - garbage_lines
                new_nodes[j, 7] = nodes[n, 7] + parts.sum()
                new_gains[j] = gain
                size = min(beam, size + 1)
        if size == 0:  # every line is dead: keep the choice from the previous level
            break
        boards, nodes, gains, width = new_boards, new_nodes, new_gains, size
    return roots[nodes[0, 5]]
