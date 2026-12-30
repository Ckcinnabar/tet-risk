"""Enumerate every reachable placement and classify spins.

all_spin: 0 = T only; 1 = all pieces, immobile counts as full; 2 = TETR.IO (SRS+, 180-degree turns, all-mini+).
"""

import numpy as np
from numba import njit

from .board import HEIGHT, WIDTH, fits
from .pieces import CELLS, KICKS, TESTS, I, O, S, T, Z

NONE, MINI, FULL = 0, 1, 2
SPAWN_X, SPAWN_Y = 4, 20
_STATES = 4 * HEIGHT * WIDTH


@njit(cache=True)
def _corner(b, x, y):
    # walls and floor count as filled, the ceiling does not
    if x < 0 or x >= WIDTH or y < 0:
        return 1
    return (b[y] >> x) & 1 if y < HEIGHT else 0


@njit(cache=True)
def _stuck(b, kind, rot, x, y):
    return not (fits(b, kind, rot, x - 1, y) or fits(b, kind, rot, x + 1, y)
                or fits(b, kind, rot, x, y - 1) or fits(b, kind, rot, x, y + 1))


@njit(cache=True)
def classify(b, kind, rot, x, y, k, all_spin):
    """Spin class when the last move was a rotation into this position (kick test k; -1 for 180 degrees)."""
    if all_spin == 2:
        if kind == T:
            c = (_corner(b, x - 1, y + 1), _corner(b, x + 1, y + 1),
                 _corner(b, x + 1, y - 1), _corner(b, x - 1, y - 1))
            if c[0] + c[1] + c[2] + c[3] >= 3:
                # the fifth kick forces a full spin only when turning upright
                return FULL if (k == 4 and rot % 2) or (c[rot] and c[(rot + 1) % 4]) else MINI
        return MINI if _stuck(b, kind, rot, x, y) else NONE
    if kind == T:
        # clockwise from the top left; rotation r points at corners r and r+1
        c = (_corner(b, x - 1, y + 1), _corner(b, x + 1, y + 1),
             _corner(b, x + 1, y - 1), _corner(b, x - 1, y - 1))
        if c[0] + c[1] + c[2] + c[3] < 3:
            return NONE
        return FULL if k == 4 or (c[rot] and c[(rot + 1) % 4]) else MINI
    if kind == O or not all_spin:
        return NONE
    return FULL if _stuck(b, kind, rot, x, y) else NONE


@njit(cache=True)
def enumerate_piece(b, kind, all_spin):
    """Returns int64[n, 4]: rotation, x, y, spin, in a fixed order."""
    # Bit s of arrived[state] means the state is reachable with spin class s. Later moves do not
    # depend on spin, so each position is expanded only once.
    plus = 1 if all_spin == 2 else 0
    arrived = np.zeros(_STATES, dtype=np.uint8)
    stack = np.empty(_STATES, dtype=np.int64)
    if not fits(b, kind, 0, SPAWN_X, SPAWN_Y):
        return np.empty((0, 4), dtype=np.int64)
    start = SPAWN_Y * WIDTH + SPAWN_X
    arrived[start] = 1
    stack[0] = start
    top = 1
    while top:
        top -= 1
        state = stack[top]
        rot, rest = divmod(state, HEIGHT * WIDTH)
        y, x = divmod(rest, WIDTH)
        for m in range(3):
            nx = x + (-1 if m == 0 else 1 if m == 1 else 0)
            ny = y - (m == 2)
            if fits(b, kind, rot, nx, ny):
                s = (rot * HEIGHT + ny) * WIDTH + nx
                if not arrived[s]:
                    stack[top] = s
                    top += 1
                arrived[s] |= 1 << NONE
        if kind == O:
            if plus:  # rotation in place
                arrived[state] |= 1 << classify(b, kind, 0, x, y, 0, all_spin)
            continue
        for d in range(1, 4):
            to = (rot + d) % 4
            for k in range(TESTS[plus, kind, rot, to]):
                nx = x + KICKS[plus, kind, rot, to, k, 0]
                ny = y + KICKS[plus, kind, rot, to, k, 1]
                if fits(b, kind, to, nx, ny):
                    s = (to * HEIGHT + ny) * WIDTH + nx
                    if not arrived[s]:
                        stack[top] = s
                        top += 1
                    arrived[s] |= 1 << classify(b, kind, to, nx, ny, -1 if d == 2 else k, all_spin)
                    break

    # Opposite rotations of I, S, Z cover the same shape: deduplicate by shape and lowest-leftmost cell
    out = np.empty((_STATES, 4), dtype=np.int64)
    seen = np.zeros(_STATES, dtype=np.uint8)
    n = 0
    symmetric = kind == I or kind == S or kind == Z
    for state in range(_STATES):
        if not arrived[state]:
            continue
        rot, rest = divmod(state, HEIGHT * WIDTH)
        y, x = divmod(rest, WIDTH)
        if fits(b, kind, rot, x, y - 1):
            continue
        anchor = _STATES
        for i in range(4):
            cell = (y + CELLS[kind, rot, i, 1]) * WIDTH + x + CELLS[kind, rot, i, 0]
            anchor = min(anchor, cell)
        key = (rot & 1 if symmetric else rot) * HEIGHT * WIDTH + anchor
        for spin in range(3):
            if (arrived[state] >> spin) & 1 and not (seen[key] >> spin) & 1:
                seen[key] |= 1 << spin
                out[n, 0], out[n, 1], out[n, 2], out[n, 3] = rot, x, y, spin
                n += 1
    return out[:n].copy()


@njit(cache=True)
def enumerate_turn(b, current, hold, following, all_spin):
    """All choices for a turn, int64[n, 5]: hold, rotation, x, y, spin. hold = -1 means empty."""
    direct = enumerate_piece(b, current, all_spin)
    n = len(direct)
    if hold == current:
        swapped = direct[:0]
    else:
        swapped = enumerate_piece(b, following if hold < 0 else hold, all_spin)
    out = np.empty((n + len(swapped), 5), dtype=np.int64)
    out[:n, 0] = 0
    out[:n, 1:] = direct
    out[n:, 0] = 1
    out[n:, 1:] = swapped
    return out


LEFT, RIGHT, DOWN, CW, CCW, HALF = range(6)


@njit(cache=True)
def _walk(b, kind, all_spin, goal, parent, action, start, sonic):
    """Breadth-first search over (position, spin) from start; writes parent and action. Returns whether goal was reached.

    With sonic, down goes all the way to the floor.
    """
    plus = 1 if all_spin == 2 else 0
    queue = np.empty(_STATES * 3, dtype=np.int64)
    rot, rest = divmod(start // 3, HEIGHT * WIDTH)
    if not fits(b, kind, rot, rest % WIDTH, rest // WIDTH):
        return False
    parent[start] = start
    queue[0] = start
    head, tail = 0, 1
    while head < tail:
        node = queue[head]
        head += 1
        if node == goal:
            return True
        rot, rest = divmod(node // 3, HEIGHT * WIDTH)
        y, x = divmod(rest, WIDTH)
        for key in (LEFT, RIGHT, CW, CCW, HALF, DOWN):  # align before dropping, which looks more human
            to, nx, ny, spin = rot, x, y, NONE
            if key <= DOWN:
                nx = x + (-1 if key == LEFT else 1 if key == RIGHT else 0)
                ny = y - (key == DOWN)
                if not fits(b, kind, rot, nx, ny):
                    continue
                while sonic and key == DOWN and fits(b, kind, rot, nx, ny - 1):
                    ny -= 1
            elif kind == O:
                if not plus:
                    continue
                spin = classify(b, kind, 0, x, y, 0, all_spin)
            else:
                to = (rot + (1 if key == CW else 3 if key == CCW else 2)) % 4
                found = False
                for k in range(TESTS[plus, kind, rot, to]):
                    nx = x + KICKS[plus, kind, rot, to, k, 0]
                    ny = y + KICKS[plus, kind, rot, to, k, 1]
                    if fits(b, kind, to, nx, ny):
                        spin = classify(b, kind, to, nx, ny, -1 if key == HALF else k, all_spin)
                        found = True
                        break
                if not found:
                    continue
            nxt = ((to * HEIGHT + ny) * WIDTH + nx) * 3 + spin
            if parent[nxt] < 0:
                parent[nxt] = node
                action[nxt] = key
                queue[tail] = nxt
                tail += 1
    return False


def find_path(b, kind, move, all_spin, start=(0, SPAWN_X, SPAWN_Y), sonic=False):
    """Shortest key path to a placement (rotation, x, y, spin), int64[n, 4]: key, rotation, x, y.

    The first row is the start position (key -1). Returns an empty array if unreachable. start is (rotation, x, y);
    with sonic, one press of down drops the piece to the floor, as with instant soft drop.
    """
    rot, x, y, spin = (int(v) for v in move)
    goal = ((rot * HEIGHT + y) * WIDTH + x) * 3 + spin
    parent = np.full(_STATES * 3, -1, dtype=np.int64)
    action = np.full(_STATES * 3, -1, dtype=np.int64)
    if not _walk(b, kind, all_spin, goal, parent, action, ((start[0] * HEIGHT + start[2]) * WIDTH + start[1]) * 3, sonic):
        return np.empty((0, 4), dtype=np.int64)
    out, node = [], goal
    while True:
        r, rest = divmod(node // 3, HEIGHT * WIDTH)
        out.append((action[node], r, rest % WIDTH, rest // WIDTH))
        if parent[node] == node:
            return np.array(out[::-1], dtype=np.int64)
        node = int(parent[node])
