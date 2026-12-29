"""Placement choice for random, classic, and attacker."""

from collections import namedtuple

import numpy as np
from numba import njit

from engine.bag import rand_below
from engine.board import WIDTH, clear_lines, full_garbage, lock
from engine.placements import enumerate_turn
from engine.rules import B2B, OUT, score, settle, stored_surge

from .features import heights, holes_and_cover, spin_slot

ClassicWeights = namedtuple("ClassicWeights", "height lines holes bumpiness")
AttackerWeights = namedtuple(
    "AttackerWeights",
    "attack wasted_clear holes covered bumpiness height danger danger_from b2b surge ready_rows spin_slot")


@njit(cache=True)
def _moves(p, all_spin):
    return enumerate_turn(p["board"], p["queue"][0], p["hold"], p["queue"][1], all_spin)


@njit(cache=True)
def _placed_kind(p, use_hold):
    if not use_hold:
        return p["queue"][0]
    return p["queue"][1] if p["hold"] < 0 else p["hold"]


@njit(cache=True)
def choose_random(p, all_spin, state):
    moves = _moves(p, all_spin)
    return moves[rand_below(state, len(moves))]


@njit(cache=True)
def choose_classic(p, all_spin, w):
    moves = _moves(p, all_spin)
    best, best_score = 0, -np.inf
    for i in range(len(moves)):
        m = moves[i]
        b = p["board"].copy()
        lock(b, _placed_kind(p, m[0]), m[1], m[2], m[3])
        lines = clear_lines(b)
        h = heights(b)
        holes, _ = holes_and_cover(b, h)
        bump = np.abs(h[1:] - h[:-1]).sum()
        value = w.height * h.sum() + w.lines * lines + w.holes * holes + w.bumpiness * bump
        if value > best_score:
            best, best_score = i, value
    return moves[best]


@njit(cache=True)
def _well(h):
    """Column of the deepest well, or the lowest column if none is below both neighbors."""
    best, depth = 0, -100
    for x in range(WIDTH):
        left = h[x - 1] if x > 0 else 99
        right = h[x + 1] if x < WIDTH - 1 else 99
        d = min(left, right) - h[x]
        if d > depth:
            best, depth = x, d
    return best


@njit(cache=True)
def choose_attacker(p, all_spin, params, w):
    moves = _moves(p, all_spin)
    pending = p["g_amount"].sum()
    out = np.zeros(OUT, dtype=np.int64)
    parts = np.zeros(5, dtype=np.int64)
    best, best_score = 0, -np.inf
    for i in range(len(moves)):
        m = moves[i]
        b = p["board"].copy()
        lock(b, _placed_kind(p, m[0]), m[1], m[2], m[3])
        garbage_lines = full_garbage(b, p["g_rows"])
        lines = clear_lines(b)
        score(params, _placed_kind(p, m[0]), lines, m[4], garbage_lines, p["b2b"], p["combo"],
              lines > 0 and not b.any(), out)
        attack = out[:B2B].sum()
        left = settle(params, out, p["pieces"], p["sent"], pending, parts)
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
        for y in range(h[well], h[well] + 4):
            if y >= len(b) or b[y] != (1023 & ~(1 << well)):
                break
            ready += 1
        over = max(0, h.max() + left - w.danger_from)
        value = (w.attack * attack + w.holes * holes + w.covered * cover + w.bumpiness * bump
                 + w.height * h.sum() / WIDTH + w.danger * over * over + w.b2b * params.b2b[min(out[B2B], len(params.b2b) - 1)]
                 + w.surge * stored_surge(params, out[B2B])
                 + w.ready_rows * ready)
        if attack == 0:
            value += w.wasted_clear * lines
        # pieces available afterwards: held and next
        if m[0]:
            hold = p["queue"][0]
            nxt = p["queue"][2] if p["hold"] < 0 else p["queue"][1]
        else:
            hold, nxt = p["hold"], p["queue"][1]
        slot = spin_slot(b, nxt, all_spin, h.max())
        if hold >= 0 and hold != nxt:
            slot = max(slot, spin_slot(b, hold, all_spin, h.max()))
        value += w.spin_slot * slot
        if value > best_score:
            best, best_score = i, value
    return moves[best]
