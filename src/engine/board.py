"""Board: int64[28]; row 0 is the bottom and bit x is column x."""

import numpy as np
from numba import njit

from .pieces import CELLS

WIDTH, HEIGHT = 10, 28
FULL_ROW = (1 << WIDTH) - 1


def empty():
    return np.zeros(HEIGHT, dtype=np.int64)


def from_rows(rows):
    """Build from strings listed top to bottom; anything but '.' is filled. The last string is row 0."""
    b = empty()
    for y, row in enumerate(reversed(rows)):
        b[y] = sum(1 << x for x, c in enumerate(row) if c != ".")
    return b


@njit(cache=True)
def fits(b, kind, rot, x, y):
    for i in range(4):
        cx = x + CELLS[kind, rot, i, 0]
        cy = y + CELLS[kind, rot, i, 1]
        if cx < 0 or cx >= WIDTH or cy < 0 or cy >= HEIGHT or (b[cy] >> cx) & 1:
            return False
    return True


@njit(cache=True)
def lock(b, kind, rot, x, y):
    for i in range(4):
        b[y + CELLS[kind, rot, i, 1]] |= 1 << (x + CELLS[kind, rot, i, 0])


@njit(cache=True)
def full_garbage(b, g_rows):
    """Full rows among the bottom g_rows (garbage) rows. Garbage is always contiguous at the bottom."""
    n = 0
    for y in range(g_rows):
        n += b[y] == FULL_ROW
    return n


@njit(cache=True)
def clear_lines(b):
    keep = 0
    for y in range(HEIGHT):
        if b[y] != FULL_ROW:
            b[keep] = b[y]
            keep += 1
    b[keep:] = 0
    return HEIGHT - keep


@njit(cache=True)
def add_garbage_row(b, hole):
    """Push a row in from the bottom. Returns True if any cell is pushed off the top."""
    overflow = b[HEIGHT - 1] != 0
    for y in range(HEIGHT - 1, 0, -1):
        b[y] = b[y - 1]
    b[0] = FULL_ROW & ~(1 << hole)
    return overflow


@njit(cache=True)
def cell_count(b):
    n = 0
    for row in b:
        while row:
            row &= row - 1
            n += 1
    return n
