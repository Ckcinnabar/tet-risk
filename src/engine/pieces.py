"""Piece shapes and SRS/SRS+ kicks. x points right, y up, anchored at the rotation center."""

import numpy as np

KINDS = "IOTSZJL"
KIND = {name: i for i, name in enumerate(KINDS)}
I, O, T, S, Z, J, L = range(7)

_SPAWN = {
    "I": ((-1, 0), (0, 0), (1, 0), (2, 0)),
    "O": ((0, 0), (1, 0), (0, 1), (1, 1)),
    "T": ((-1, 0), (0, 0), (1, 0), (0, 1)),
    "S": ((-1, 0), (0, 0), (0, 1), (1, 1)),
    "Z": ((-1, 1), (0, 1), (0, 0), (1, 0)),
    "J": ((-1, 1), (-1, 0), (0, 0), (1, 0)),
    "L": ((1, 1), (-1, 0), (0, 0), (1, 0)),
}

# offset[rotation][k]; the shift of test k is offset[old] - offset[new]
_OFFSETS = (
    ((0, 0), (0, 0), (0, 0), (0, 0), (0, 0)),
    ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2)),
    ((0, 0), (0, 0), (0, 0), (0, 0), (0, 0)),
    ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)),
)
_I_OFFSETS = (
    ((0, 0), (-1, 0), (2, 0), (-1, 0), (2, 0)),
    ((-1, 0), (0, 0), (0, 0), (0, 1), (0, -2)),
    ((-1, 1), (1, 1), (-2, 1), (1, 0), (-2, 0)),
    ((0, 1), (0, 1), (0, 1), (0, -1), (0, 2)),
)


def _cells():
    out = np.zeros((7, 4, 4, 2), dtype=np.int64)
    for k, name in enumerate(KINDS):
        cells = _SPAWN[name]
        for r in range(4):
            out[k, r] = cells
            if name != "O":
                cells = tuple((y, -x) for x, y in cells)
    return out


# TETR.IO's SRS+ (from Triangle.js, with y flipped to point up). Entries equal to SRS are omitted.
_HALF = {
    (0, 2): ((0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)),
    (1, 3): ((1, 0), (1, 2), (1, 1), (0, 2), (0, 1)),
    (2, 0): ((0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)),
    (3, 1): ((-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1)),
}
_I_PLUS = {
    (0, 1): ((1, 0), (-2, 0), (-2, -1), (1, 2)),
    (1, 0): ((-1, 0), (2, 0), (-1, -2), (2, 1)),
    (1, 2): ((-1, 0), (2, 0), (-1, 2), (2, -1)),
    (2, 1): ((-2, 0), (1, 0), (-2, 1), (1, -2)),
    (2, 3): ((2, 0), (-1, 0), (2, 1), (-1, -2)),
    (3, 2): ((1, 0), (-2, 0), (1, 2), (-2, -1)),
    (3, 0): ((1, 0), (-2, 0), (1, -2), (-2, 1)),
    (0, 3): ((-1, 0), (2, 0), (2, -1), (-1, 2)),
    (0, 2): ((0, 1),), (1, 3): ((1, 0),), (2, 0): ((0, -1),), (3, 1): ((-1, 0),),
}


def _kicks():
    """kicks[system, piece, old rotation, new rotation, k] and the number of tests. System 0 = SRS, 1 = SRS+."""
    out = np.zeros((2, 7, 4, 4, 6, 2), dtype=np.int64)
    tests = np.zeros((2, 7, 4, 4), dtype=np.int64)
    for k, name in enumerate(KINDS):
        if name == "O":
            continue
        off = np.array(_I_OFFSETS if name == "I" else _OFFSETS)
        for a in range(4):
            for b in range(4):
                if a == b:
                    continue
                if (a - b) % 2:
                    out[:, k, a, b, :5] = off[a] - off[b]
                    tests[:, k, a, b] = 5
                extra = (_I_PLUS if name == "I" else _HALF).get((a, b))
                if extra:  # test 0 rotates in place
                    out[1, k, a, b, 0] = off[a, 0] - off[b, 0]
                    out[1, k, a, b, 1:1 + len(extra)] = np.array(extra) + out[1, k, a, b, 0]
                    tests[1, k, a, b] = 1 + len(extra)
    return out, tests


CELLS = _cells()
KICKS, TESTS = _kicks()
