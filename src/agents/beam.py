"""beam3: TetrisAce's three-piece search with linear scoring (MIT, see THIRD_PARTY_NOTICES.md).

Hard drops only, no hold, ignores attack. Sees only the 20 visible rows, like the original.
"""

import numpy as np
from numba import njit

from engine.board import FULL_ROW, HEIGHT, WIDTH, clear_lines
from engine.pieces import CELLS, KINDS
from engine.placements import enumerate_piece

from .features import heights

VISIBLE = 20
MAX_POSES = 34

# Box coordinates of the original (y down); they fix the candidate order
_BOX = {
    "I": ((0, 1), (1, 1), (2, 1), (3, 1)),
    "J": ((0, 0), (0, 1), (1, 1), (2, 1)),
    "L": ((2, 0), (0, 1), (1, 1), (2, 1)),
    "O": ((1, 0), (2, 0), (1, 1), (2, 1)),
    "S": ((1, 0), (2, 0), (0, 1), (1, 1)),
    "T": ((1, 0), (0, 1), (1, 1), (2, 1)),
    "Z": ((0, 0), (1, 0), (1, 1), (2, 1)),
}


def _tables():
    count = np.zeros(7, dtype=np.int64)
    cols = np.zeros((7, MAX_POSES, 4), dtype=np.int64)
    downs = np.zeros((7, MAX_POSES, 4), dtype=np.int64)
    for k, name in enumerate(KINDS):
        cells, seen = _BOX[name], set()
        for _ in range(4):
            left, top = min(x for x, _ in cells), min(y for _, y in cells)
            outline = tuple(sorted((x - left, y - top) for x, y in cells))
            if outline not in seen:
                seen.add(outline)
                for x in range(-left, WIDTH - max(c[0] for c in cells)):
                    cols[k, count[k]] = [x + c[0] for c in cells]
                    downs[k, count[k]] = [c[1] for c in cells]
                    count[k] += 1
            if name != "O":
                d = 3 if name == "I" else 2
                cells = tuple((d - y, x) for x, y in cells)
    return count, cols, downs


POSE_COUNT, POSE_COLS, POSE_DOWNS = _tables()


@njit(cache=True)
def _drop(b, h, kind, pose):
    """Rows from the top of the visible area to the anchor after a drop (the original's y); negative if it does not fit."""
    y = VISIBLE
    for i in range(4):
        y = min(y, VISIBLE - h[POSE_COLS[kind, pose, i]] - POSE_DOWNS[kind, pose, i] - 1)
    return y


@njit(cache=True)
def _child(b, h, kind, pose, feature, child):
    """Write the resulting board and its six features; return whether the placement is legal."""
    y = _drop(b, h, kind, pose)
    child[:] = b
    if y < 0:
        return False
    for i in range(4):
        child[VISIBLE - 1 - y - POSE_DOWNS[kind, pose, i]] |= 1 << POSE_COLS[kind, pose, i]
    feature[0] = clear_lines(child)
    roof = heights(child)
    filled = 0
    for row in range(VISIBLE):
        bits = child[row]
        while bits:
            bits &= bits - 1
            filled += 1
    bump = 0
    for x in range(WIDTH - 1):
        bump += abs(roof[x + 1] - roof[x])
    bottom = 0
    for x in range(WIDTH):
        bottom += (child[0] >> x) & 1
    feature[1] = filled - roof.sum()
    feature[2] = -roof.sum()
    feature[3] = -bump
    feature[4] = -roof.max()
    feature[5] = bottom
    return True


@njit(cache=True)
def landing_features(b, kind):
    n = POSE_COUNT[kind]
    features = np.zeros((n, 6), dtype=np.int64)
    legal = np.zeros(n, dtype=np.bool_)
    child = np.empty(HEIGHT, dtype=np.int64)
    h = heights(b)
    for pose in range(n):
        legal[pose] = _child(b, h, kind, pose, features[pose], child)
    return features, legal


@njit(cache=True)
def select_landing(b, kinds, weights, allowed, beam=5, discount=0.75):
    """Return the candidate index for the first piece. allowed restricts the first step."""
    boards = np.empty((beam, HEIGHT), dtype=np.int64)
    boards[0] = b
    totals = np.zeros(beam)
    origins = np.zeros(beam, dtype=np.int64)
    width, factor = 1, 1.0
    child = np.empty(HEIGHT, dtype=np.int64)
    feature = np.zeros(6, dtype=np.int64)
    for depth in range(len(kinds)):
        kind = kinds[depth]
        n = POSE_COUNT[kind]
        scores = np.full(width * n, -np.inf)
        for parent in range(width):
            h = heights(boards[parent])
            for pose in range(n):
                if depth == 0 and not allowed[pose]:
                    continue
                if _child(boards[parent], h, kind, pose, feature, child):
                    value = 0.0
                    for i in range(6):
                        value += feature[i] * weights[i]
                    scores[parent * n + pose] = totals[parent] + factor * value
        # higher score first; ties go to the smaller index
        size = min(beam, len(scores))
        new_boards = np.empty_like(boards)
        new_totals = np.empty_like(totals)
        new_origins = np.empty_like(origins)
        used = np.zeros(len(scores), dtype=np.bool_)
        for slot in range(size):
            best = -1
            for i in range(len(scores)):
                if not used[i] and (best < 0 or scores[i] > scores[best]):
                    best = i
            used[best] = True
            parent, pose = divmod(best, n)
            _child(boards[parent], heights(boards[parent]), kind, pose, feature, child)
            new_boards[slot] = child
            new_totals[slot] = scores[best]
            new_origins[slot] = pose if depth == 0 else origins[parent]
        boards, totals, origins = new_boards, new_totals, new_origins
        width = size
        factor *= discount
    return origins[0]


@njit(cache=True)
def _cell_key(xs, ys):
    """Order-independent encoding of four cells."""
    cells = np.empty(4, dtype=np.int64)
    for i in range(4):
        cells[i] = ys[i] * WIDTH + xs[i]
    cells.sort()
    return ((cells[0] * 512 + cells[1]) * 512 + cells[2]) * 512 + cells[3]


@njit(cache=True)
def choose_beam(p, all_spin, weights, beam, discount):
    """Map the choice to an engine placement. Unreachable drops are never chosen; if none is reachable, take the first legal placement."""
    kind = p["queue"][0]
    board = p["board"].copy()
    found = enumerate_piece(board, kind, all_spin)
    keys = np.empty(len(found), dtype=np.int64)
    for i in range(len(found)):
        rot, x, y = found[i, 0], found[i, 1], found[i, 2]
        keys[i] = _cell_key(x + CELLS[kind, rot, :, 0], y + CELLS[kind, rot, :, 1])
    board[VISIBLE:] = 0
    h = heights(board)
    n = POSE_COUNT[kind]
    allowed = np.zeros(n, dtype=np.bool_)
    match = np.zeros(n, dtype=np.int64)
    for pose in range(n):
        drop = _drop(board, h, kind, pose)
        if drop < 0:
            continue
        key = _cell_key(POSE_COLS[kind, pose], VISIBLE - 1 - drop - POSE_DOWNS[kind, pose])
        for i in range(len(found)):
            if keys[i] == key:  # the no-spin version of a position comes first
                allowed[pose] = True
                match[pose] = i
                break
    move = np.zeros(5, dtype=np.int64)
    pick = 0
    if allowed.any():
        pick = match[select_landing(board, p["queue"][:3], weights, allowed, beam, discount)]
    move[1:] = found[pick]
    return move
