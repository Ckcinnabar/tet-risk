"""Practice boards for training: T-spin Doubles/Triples that are ready or missing a few cells, some with B2B active,
and tall boards full of garbage where one side has to dig itself out.

They change only where a game starts, not the rules or reward. Evaluation always starts from an empty board.
"""

import numpy as np

from engine.board import FULL_ROW, HEIGHT, WIDTH
from engine.match import _receive


def tspin_board(rng, ready):
    """Returns (board, garbage rows at the bottom). With ready=False a few cells are left to fill in."""
    b = np.zeros(HEIGHT, dtype=np.int64)
    under = int(rng.integers(0, 5))
    b[:under] = FULL_ROW & ~(1 << int(rng.integers(WIDTH)))
    slot = int(rng.integers(1, WIDTH - 1))  # column of the T's tip
    side = 1 if rng.random() < 0.5 else -1  # side of the overhang
    b[under] = FULL_ROW & ~(1 << slot)
    b[under + 1] = FULL_ROW & ~(0b111 << (slot - 1))
    # uneven surface elsewhere; the tip and the other side stay open so the T can enter
    level = int(rng.integers(0, 3))
    for x in range(WIDTH):
        level = min(3, max(0, level + int(rng.integers(-1, 2))))
        if x in (slot, slot - side):
            continue
        for y in range(max(1, level) if x == slot + side else level):
            b[under + 2 + y] |= 1 << x
    if not ready:
        far = [x for x in range(WIDTH) if abs(x - slot) > 1]
        start = int(rng.integers(len(far)))
        gone = far[start:start + int(rng.integers(1, 4))]
        if rng.random() < 0.5:  # the overhang is missing too
            gone = gone + [slot + side]
        for x in gone:
            b[under + 1:] &= ~(1 << x)
    return b, under


def triple_board(rng, ready):
    """T-spin Triple version; returns the same as tspin_board. The T enters the shaft with the fifth kick."""
    b = np.zeros(HEIGHT, dtype=np.int64)
    under = int(rng.integers(0, 3))
    b[:under] = FULL_ROW & ~(1 << int(rng.integers(WIDTH)))
    # assume the notch faces right and mirror at random at the end. slot is the shaft, slot + 1 the notch in the middle row
    slot = int(rng.integers(1, 7))
    b[under] = b[under + 2] = FULL_ROW & ~(1 << slot)
    b[under + 1] = FULL_ROW & ~(0b11 << slot)
    wall = (1 << slot) - 1
    b[under + 3] = wall
    b[under + 4] = wall | 1 << slot  # overhang directly above the shaft
    if rng.random() < 0.5:
        b[under + 5] = wall & ((1 << int(rng.integers(1, slot + 1))) - 1)
    for x in range(slot + 4, WIDTH):  # uneven surface far away; the entrance stays open
        for y in range(int(rng.integers(0, 3))):
            b[under + 3 + y] |= 1 << x
    if not ready:
        far = [x for x in range(WIDTH) if x not in (slot, slot + 1)]
        gone = []
        if rng.random() < 0.5:  # the overhang is missing
            gone = [slot]
        if not gone or rng.random() < 0.5:
            start = int(rng.integers(len(far)))
            gone = gone + far[start:start + int(rng.integers(1, 4))]
        for x in gone:
            b[under + 1:] &= ~(1 << x)
    if rng.random() < 0.5:
        b = np.array([sum(1 << (WIDTH - 1 - x) for x in range(WIDTH) if row >> x & 1) for row in b.tolist()],
                     dtype=np.int64)
    return b, under


def prime(player, rng, opener, triple):
    """Give one side of a new game a practice board. triple is the share of T-spin Triples; the rest are Doubles."""
    make = triple_board if rng.random() < triple else tspin_board
    player["board"], player["g_rows"] = make(rng, rng.random() < 0.5)
    if rng.random() < 0.5:
        player["b2b"] = rng.integers(1, 8)
    player["pieces"] = opener  # not an opening, so opener double cancelling does not apply


def danger_board(rng):
    """A stack 12-18 rows high: batches of garbage with a few uneven rows on top. Returns the same as tspin_board."""
    b = np.zeros(HEIGHT, dtype=np.int64)
    top = int(rng.integers(12, 19))
    garbage = top - int(rng.integers(2, 6))
    y = 0
    while y < garbage:
        size = min(garbage - y, int(rng.integers(1, 9)))
        b[y:y + size] = FULL_ROW & ~(1 << int(rng.integers(WIDTH)))
        y += size
    level = int(rng.integers(0, top - garbage + 1))
    levels = []
    for _ in range(WIDTH):
        level = min(top - garbage, max(0, level + int(rng.integers(-1, 2))))
        levels.append(level)
    tallest = int(rng.integers(WIDTH))  # reaches the top without holes, so no row is empty
    levels[tallest] = top - garbage
    for x, level in enumerate(levels):
        for y in range(garbage, garbage + level):
            if x == tallest or rng.random() > 0.05:  # the rest become holes
                b[y] |= 1 << x
    for y in range(garbage, top):
        if b[y] == FULL_ROW:
            b[y] &= ~(1 << ((tallest + int(rng.integers(1, WIDTH))) % WIDTH))
    return b, garbage


def endanger(players, rng, opener):
    """Start a game with one random side in danger. The other side is in danger too half of the time, otherwise empty."""
    first = int(rng.integers(2))
    for side in (first, 1 - first) if rng.random() < 0.5 else (first,):
        player = players[side]
        player["board"], player["g_rows"] = danger_board(rng)
        if rng.random() < 0.5:  # more garbage is on its way
            _receive(player, int(rng.integers(1, 5)))
    for player in players:
        player["pieces"] = opener
