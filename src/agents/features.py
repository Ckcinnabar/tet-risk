"""Board measurements shared by the hand-written agents and the value network."""

import numpy as np
from numba import njit

from engine.board import FULL_ROW, HEIGHT, WIDTH, fits
from engine.pieces import CELLS, O, T
from engine.placements import FULL, NONE, classify


@njit(cache=True)
def heights(b):
    out = np.zeros(WIDTH, dtype=np.int64)
    seen = 0
    for y in range(HEIGHT - 1, -1, -1):
        new = b[y] & ~seen
        if new:
            for x in range(WIDTH):
                if (new >> x) & 1:
                    out[x] = y + 1
            seen |= new
            if seen == FULL_ROW:
                break
    return out


@njit(cache=True)
def holes_and_cover(b, h):
    """Number of holes, and the total filled cells above the highest hole of each column."""
    holes = cover = 0
    for x in range(WIDTH):
        filled = 0
        found = False
        for y in range(h[x] - 1, -1, -1):
            if (b[y] >> x) & 1:
                filled += 1
            else:
                holes += 1
                if not found:
                    cover += filled
                    found = True
    return holes, cover


@njit(cache=True)
def spin_slot(b, kind, all_spin, top):
    """Most lines this piece could clear from an immobile position. Checks shape only, not reachability."""
    if kind == O or (kind != T and all_spin != 1):  # under TETR.IO rules only T-spins send real attack
        return 0
    best = 0
    for rot in range(4):
        for y in range(min(top + 1, HEIGHT)):
            for x in range(WIDTH):
                if (not fits(b, kind, rot, x, y) or fits(b, kind, rot, x, y - 1)
                        or fits(b, kind, rot, x, y + 1) or fits(b, kind, rot, x - 1, y)
                        or fits(b, kind, rot, x + 1, y)):
                    continue
                lines = 0
                for row in range(max(0, y - 2), min(HEIGHT, y + 3)):
                    mask = b[row]
                    for i in range(4):
                        if y + CELLS[kind, rot, i, 1] == row:
                            mask |= 1 << (x + CELLS[kind, rot, i, 0])
                    lines += mask == FULL_ROW
                if lines < 4:
                    best = max(best, lines)
    return best


@njit(cache=True)
def spin_lines(b, kind, all_spin):
    """Most lines this piece could clear with a spin; T counts full spins only. Checks shape only, not reachability."""
    if kind == O or (kind != T and not all_spin):
        return 0
    best = 0
    for row in range(HEIGHT):
        if b[row] == 0:
            break
        gap = FULL_ROW & ~b[row]
        if gap == 0:
            continue
        low = 0
        while not (gap >> low) & 1:
            low += 1
        if gap >> low >= 16:  # gap wider than 4 cells: one piece cannot fill it
            continue
        # clearing this row requires a cell in its leftmost gap
        for rot in range(4):
            for i in range(4):
                x = low - CELLS[kind, rot, i, 0]
                y = row - CELLS[kind, rot, i, 1]
                if not fits(b, kind, rot, x, y) or fits(b, kind, rot, x, y - 1):
                    continue
                spin = classify(b, kind, rot, x, y, 0, all_spin)
                if spin == NONE or (kind == T and spin != FULL):
                    continue
                lines = 0
                for r in range(max(0, y - 2), min(HEIGHT, y + 3)):
                    mask = b[r]
                    for j in range(4):
                        if y + CELLS[kind, rot, j, 1] == r:
                            mask |= 1 << (x + CELLS[kind, rot, j, 0])
                    lines += mask == FULL_ROW
                if lines < 4:
                    best = max(best, lines)
    return best
