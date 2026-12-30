"""Value network input: the state right after placing a piece.

Taken after line clears and cancelling but before garbage enters. Attack just sent counts as incoming for the opponent.
Uses only what a player can see; the rest of the 7-bag is given as kinds, not order.
"""

import numpy as np
from numba import njit, prange

from engine.board import FULL_ROW, HEIGHT, WIDTH, clear_lines, fits, full_garbage, lock
from engine.match import PREVIEW, bag_rest
from engine.pieces import KINDS, I, T
from engine.placements import SPAWN_X, SPAWN_Y, enumerate_turn
from engine.rules import B2B, COMBO, OUT, score, settle, stored_surge

from .features import heights, holes_and_cover, spin_lines

NAMES = (
    [f"height{x}" for x in range(WIDTH)]
    + ["height_max", "height_sum", "holes", "cover", "hole_rows", "row_changes", "column_changes",
       "bumpiness", "well_depth", "one_gap_rows", "danger", "spawn_blocked",
       "ready_rows", "ready_and_i", "clear_possible", "cells"]
    + [f"spin_{k}" for k in KINDS if k != "O"]
    + ["spin_hold", "spin_current", "spin_next",
       "b2b", "surge", "b2b_bonus", "combo", "combo_active", "combo_bonus", "pending",
       "opp_height", "opp_pending", "hold_empty", "garbage_rows", "opener"]
    + [f"hold_{k}" for k in KINDS] + [f"current_{k}" for k in KINDS] + [f"next_{k}" for k in KINDS]
    + [f"later_{k}" for k in KINDS] + [f"rest_{k}" for k in KINDS]
)
BASE = len(NAMES)  # early models use only these; always append new features so old models still load
ROWS = 24
NAMES += [f"cell{y}_{x}" for y in range(ROWS) for x in range(WIDTH)]
NAMES += [f"later{i}_{k}" for i in range(PREVIEW - 2) for k in KINDS]
WHOLE = len(NAMES)  # models that see the whole board but only the height and incoming garbage of the opponent
RIVAL_NAMES = (
    ["opp_threat", "opp_b2b", "opp_surge", "opp_combo", "opp_holes", "opp_ready_rows", "opp_sees_i",
     "opp_spin_t", "opp_sees_t", "opp_garbage_rows"]
    + [f"opp_height{x}" for x in range(WIDTH)]
    + [f"opp_hold_{k}" for k in KINDS] + [f"opp_current_{k}" for k in KINDS] + [f"opp_next_{k}" for k in KINDS]
)
NAMES += RIVAL_NAMES
COUNT = len(NAMES)
MAX_MOVES = 320


@njit(cache=True)
def _bits(v):
    n = 0
    while v:
        v &= v - 1
        n += 1
    return n


@njit(cache=True)
def _wells(b, h):
    """Depth of the deepest well and rows (up to 4) missing only the well cell."""
    # check every well and keep the best, so mirrored boards agree
    depth = ready = 0
    for x in range(WIDTH):
        left = h[x - 1] if x > 0 else 99
        right = h[x + 1] if x < WIDTH - 1 else 99
        d = min(left, right) - h[x]
        if d <= 0:
            continue
        depth = max(depth, d)
        rows = 0
        for y in range(h[x], min(HEIGHT, h[x] + 4)):
            if b[y] != FULL_ROW & ~(1 << x):
                break
            rows += 1
        ready = max(ready, rows)
    return depth, ready


@njit(cache=True)
def encode(b, hold, queue, first, b2b, combo, pending, rest, opp_height, opp_pending,
           g_rows, opener, params, out):
    """first is the queue index of the next piece to place. opener is how many double-cancelling pieces remain. Writes out[COUNT]."""
    out[:] = 0
    h = heights(b)
    top = h.max()
    for x in range(WIDTH):
        out[x] = h[x] / 20
    n = WIDTH
    holes, cover = holes_and_cover(b, h)
    hole_rows = row_changes = column_changes = cells = one_gap = 0
    above = 0
    for y in range(top - 1, -1, -1):
        row = b[y]
        cells += _bits(row)
        hole_rows += (above & ~row) != 0
        framed = (row << 1) | 1 | (1 << (WIDTH + 1))
        row_changes += _bits((framed ^ (framed >> 1)) & ((1 << (WIDTH + 1)) - 1))
        column_changes += _bits(row ^ (b[y + 1] if y + 1 < HEIGHT else 0))
        gap = FULL_ROW & ~row
        if gap & (gap - 1) == 0 and not above & gap:
            one_gap += 1
        above |= row
    column_changes += _bits(FULL_ROW & ~b[0])
    bump = 0
    for x in range(WIDTH - 1):
        bump += abs(h[x + 1] - h[x])
    depth, ready = _wells(b, h)
    current, following = queue[first], queue[first + 1]
    has_i = hold == I or current == I or following == I
    out[n] = top / 20
    out[n + 1] = h.sum() / 200
    out[n + 2] = min(holes, 40) / 20
    out[n + 3] = min(cover, 60) / 30
    out[n + 4] = hole_rows / 20
    out[n + 5] = row_changes / 100
    out[n + 6] = column_changes / 100
    out[n + 7] = min(bump, 100) / 50
    out[n + 8] = min(depth, 20) / 10
    out[n + 9] = min(one_gap, 8) / 4
    out[n + 10] = min(20, max(0, top + pending - 12)) / 10
    out[n + 11] = not fits(b, current, 0, SPAWN_X, SPAWN_Y)
    out[n + 12] = ready / 4
    out[n + 13] = ready / 4 if has_i else 0
    # Perfect clear: the cells needed to fill up to the top row must be a multiple of 4 (one extra row also counts)
    if top <= 4:
        need = 10 * top - cells
        out[n + 14] = need % 4 == 0 or (need + 10) % 4 == 0
    out[n + 15] = cells / 200
    n += 16
    lines = np.zeros(7, dtype=np.int64)
    for kind in range(7):
        if kind == 1:
            continue
        lines[kind] = spin_lines(b, kind, params.all_spin)
        out[n] = lines[kind] / 3
        n += 1
    out[n] = lines[hold] / 3 if hold >= 0 else 0
    out[n + 1] = lines[current] / 3
    out[n + 2] = lines[following] / 3 if following >= 0 else 0
    out[n + 3] = min(b2b, 12) / 12
    out[n + 4] = min(stored_surge(params, b2b), 40) / 20
    out[n + 5] = params.b2b[min(b2b, len(params.b2b) - 1)] / 3
    out[n + 6] = min(combo, 12) / 12
    out[n + 7] = combo > 0
    out[n + 8] = params.combo[min(combo, len(params.combo) - 1)] / 5
    out[n + 9] = min(pending, 40) / 20
    out[n + 10] = opp_height / 20
    out[n + 11] = min(opp_pending, 40) / 20
    out[n + 12] = hold < 0
    out[n + 13] = g_rows / 20
    out[n + 14] = opener / 14
    n += 15
    if hold >= 0:
        out[n + hold] = 1
    out[n + 7 + current] = 1
    if following >= 0:  # -1 marks a piece beyond the preview (search only)
        out[n + 14 + following] = 1
    for i in range(first + 2, PREVIEW + 1):
        out[n + 21 + queue[i]] += 0.5
    for kind in range(7):
        out[n + 28 + kind] = (rest >> kind) & 1
    n = BASE
    for y in range(min(top, ROWS)):
        for x in range(WIDTH):
            out[n + y * WIDTH + x] = (b[y] >> x) & 1
    n += ROWS * WIDTH
    for i in range(first + 2, PREVIEW + 1):
        out[n + (i - first - 2) * 7 + queue[i]] = 1


def encode_state(board, hold, queue, first, b2b, combo, pending, rest, opp_height, opp_pending, params,
                 g_rows=0, opener=0):
    out = np.zeros(COUNT, dtype=np.float32)
    encode(board, hold, np.array(queue, dtype=np.int64), first, b2b, combo, pending, rest,
           opp_height, opp_pending, g_rows, opener, params, out)
    return out


@njit(cache=True)
def view_rival(p, moves, params):
    """What an opponent facing player p sees of them. moves are all placements p could make now."""
    view = np.zeros(COUNT - WHOLE, dtype=np.float32)
    out = np.zeros(OUT, dtype=np.int64)
    queue, hold = p["queue"], p["hold"]
    threat = 0  # largest attack p could make this turn, before cancelling
    for i in range(len(moves)):
        use, rot, x, y, spin = moves[i]
        kind = queue[0]
        if use:
            kind = queue[1] if hold < 0 else hold
        b = p["board"].copy()
        lock(b, kind, rot, x, y)
        garbage_lines = full_garbage(b, p["g_rows"])
        lines = clear_lines(b)
        if lines:
            score(params, kind, lines, spin, garbage_lines, p["b2b"], p["combo"], not b.any(), out)
            threat = max(threat, out[:B2B].sum())
    h = heights(p["board"])
    view[0] = min(threat, 20) / 10
    view[1] = min(p["b2b"], 12) / 12
    view[2] = min(stored_surge(params, p["b2b"]), 40) / 20
    view[3] = min(p["combo"], 12) / 12
    view[4] = min(holes_and_cover(p["board"], h)[0], 40) / 20
    view[5] = _wells(p["board"], h)[1] / 4
    view[7] = spin_lines(p["board"], T, params.all_spin) / 3
    view[9] = p["g_rows"] / 20
    for i in range(-1, PREVIEW + 1):
        kind = hold if i < 0 else queue[i]
        if kind == I:
            view[6] = 1
        if kind == T:
            view[8] = 1
    for x in range(WIDTH):
        view[10 + x] = h[x] / 20
    n = 10 + WIDTH
    if hold >= 0:
        view[n + hold] = 1
    view[n + 7 + queue[0]] = 1
    view[n + 14 + queue[1]] = 1
    return view


@njit(cache=True)
def _fill(p, rival, moves, seen, params, attacks, features):
    """Attack and features of every candidate for one seat. seen is view_rival of the opponent."""
    rest = bag_rest(p)
    pending = p["g_amount"].sum()
    rival_pending = rival["g_amount"].sum()
    rival_height = heights(rival["board"]).max()
    queue = p["queue"]
    out = np.zeros(OUT, dtype=np.int64)
    parts = np.zeros(5, dtype=np.int64)
    opener = max(0, params.opener - p["pieces"] - 1)
    for i in range(len(moves)):
        use, rot, x, y, spin = moves[i]
        kind, hold, first = queue[0], p["hold"], 1
        if use:
            kind = queue[1] if hold < 0 else hold
            first = 2 if hold < 0 else 1
            hold = queue[0]
        b = p["board"].copy()
        lock(b, kind, rot, x, y)
        garbage_lines = full_garbage(b, p["g_rows"])
        lines = clear_lines(b)
        score(params, kind, lines, spin, garbage_lines, p["b2b"], p["combo"], lines > 0 and not b.any(), out)
        attacks[i] = out[:B2B].sum()
        left = settle(params, out, p["pieces"], p["sent"], pending, parts)
        encode(b, hold, queue, first, out[B2B], out[COMBO], left, rest,
               rival_height, rival_pending + parts.sum(), p["g_rows"] - garbage_lines, opener,
               params, features[i])
        features[i, WHOLE:] = seen


@njit(cache=True, parallel=True)
def expand(players, params):
    """Expand the candidate placements of all seats. Each adjacent pair in players is one game.

    Returns offsets[seats + 1], moves[total, 5], attack[total], features[total, COUNT].
    """
    seats = len(players)
    buffer = np.empty((seats, MAX_MOVES, 5), dtype=np.int64)
    counts = np.zeros(seats, dtype=np.int64)
    for s in prange(seats):
        p = players[s]
        found = enumerate_turn(p["board"], p["queue"][0], p["hold"], p["queue"][1], params.all_spin)
        counts[s] = len(found)
        keep = min(len(found), MAX_MOVES)
        buffer[s, :keep] = found[:keep]
    if counts.max() > MAX_MOVES:
        raise ValueError("more than MAX_MOVES candidate placements")
    offsets = np.zeros(seats + 1, dtype=np.int64)
    for s in range(seats):
        offsets[s + 1] = offsets[s] + counts[s]
    total = offsets[seats]
    moves = np.empty((total, 5), dtype=np.int64)
    attacks = np.empty(total, dtype=np.int64)
    features = np.empty((total, COUNT), dtype=np.float32)
    seen = np.empty((seats, COUNT - WHOLE), dtype=np.float32)
    for s in prange(seats):
        seen[s] = view_rival(players[s], buffer[s, :counts[s]], params)
    for s in prange(seats):
        a, z = offsets[s], offsets[s + 1]
        moves[a:z] = buffer[s, :counts[s]]
        _fill(players[s], players[s ^ 1], moves[a:z], seen[s ^ 1], params, attacks[a:z], features[a:z])
    return offsets, moves, attacks, features


@njit(cache=True)
def look_at(p, params):
    return view_rival(p, enumerate_turn(p["board"], p["queue"][0], p["hold"], p["queue"][1], params.all_spin), params)


@njit(cache=True)
def expand_one(p, rival, params):
    """Single-seat version for evaluation."""
    moves = enumerate_turn(p["board"], p["queue"][0], p["hold"], p["queue"][1], params.all_spin)
    attacks = np.empty(len(moves), dtype=np.int64)
    features = np.empty((len(moves), COUNT), dtype=np.float32)
    _fill(p, rival, moves, look_at(rival, params), params, attacks, features)
    return moves, attacks, features
