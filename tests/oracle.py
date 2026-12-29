"""Slow placement search used only by the tests; deliberately shares no code with the engine.

Pieces use box coordinates anchored at the top left (y down) and fully expanded kick tables. The kick data
comes from TetrisAce's tetris_ai/arena.py (MIT License, Copyright (c) 2026 realnoob007),
so this also checks the engine's kick tables independently.
The SRS+ and 180-degree tables are copied verbatim from Triangle.js, src/engine/utils/kicks/data.ts (MIT License).
"""

W, H = 10, 28

BOX = {
    "I": ((0, 1), (1, 1), (2, 1), (3, 1)),
    "J": ((0, 0), (0, 1), (1, 1), (2, 1)),
    "L": ((2, 0), (0, 1), (1, 1), (2, 1)),
    "O": ((1, 0), (2, 0), (1, 1), (2, 1)),
    "S": ((1, 0), (2, 0), (0, 1), (1, 1)),
    "T": ((1, 0), (0, 1), (1, 1), (2, 1)),
    "Z": ((0, 0), (1, 0), (1, 1), (2, 1)),
}
_R = ((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2))
_FR = ((0, 0), (1, 0), (1, 1), (0, -2), (1, -2))
_L = ((0, 0), (1, 0), (1, -1), (0, 2), (1, 2))
_FL = ((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2))
NORMAL = {(0, 1): _R, (2, 1): _R, (1, 0): _FR, (1, 2): _FR,
          (0, 3): _L, (2, 3): _L, (3, 0): _FL, (3, 2): _FL}
_A = ((0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2))
_B = ((0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2))
_C = ((0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1))
_D = ((0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1))
I_KICKS = {(0, 1): _A, (3, 2): _A, (1, 0): _B, (2, 3): _B,
           (1, 2): _C, (0, 3): _C, (2, 1): _D, (3, 0): _D}


# TETR.IO: keys are "old rotation, new rotation"; the first test (in place) is not listed
PLUS = {
    "01": [(-1, 0), (-1, -1), (0, 2), (-1, 2)], "10": [(1, 0), (1, 1), (0, -2), (1, -2)],
    "12": [(1, 0), (1, 1), (0, -2), (1, -2)], "21": [(-1, 0), (-1, -1), (0, 2), (-1, 2)],
    "23": [(1, 0), (1, -1), (0, 2), (1, 2)], "32": [(-1, 0), (-1, 1), (0, -2), (-1, -2)],
    "30": [(-1, 0), (-1, 1), (0, -2), (-1, -2)], "03": [(1, 0), (1, -1), (0, 2), (1, 2)],
    "02": [(0, -1), (1, -1), (-1, -1), (1, 0), (-1, 0)],
    "13": [(1, 0), (1, -2), (1, -1), (0, -2), (0, -1)],
    "20": [(0, 1), (-1, 1), (1, 1), (-1, 0), (1, 0)],
    "31": [(-1, 0), (-1, -2), (-1, -1), (0, -2), (0, -1)],
}
I_PLUS = {
    "01": [(1, 0), (-2, 0), (-2, 1), (1, -2)], "10": [(-1, 0), (2, 0), (-1, 2), (2, -1)],
    "12": [(-1, 0), (2, 0), (-1, -2), (2, 1)], "21": [(-2, 0), (1, 0), (-2, -1), (1, 2)],
    "23": [(2, 0), (-1, 0), (2, -1), (-1, 2)], "32": [(1, 0), (-2, 0), (1, -2), (-2, 1)],
    "30": [(1, 0), (-2, 0), (1, 2), (-2, -1)], "03": [(-1, 0), (2, 0), (2, 1), (-1, -2)],
    "02": [(0, -1)], "13": [(1, 0)], "20": [(0, 1)], "31": [(-1, 0)],
}


def _shapes(kind):
    cells, out = BOX[kind], []
    for _ in range(4):
        out.append(cells)
        if kind != "O":
            d = 3 if kind == "I" else 2
            cells = tuple((d - y, x) for x, y in cells)
    return out


SHAPES = {k: _shapes(k) for k in BOX}


def search(filled, kind, all_spin=True):
    """filled: set of occupied (x, y), y up. Returns {(cells, spin)}."""
    shapes = SHAPES[kind]

    def cells(rot, x, y):
        return [(x + dx, y - dy) for dx, dy in shapes[rot]]

    def ok(rot, x, y):
        return all(0 <= cx < W and 0 <= cy < H and (cx, cy) not in filled
                   for cx, cy in cells(rot, x, y))

    def stuck(rot, x, y):
        return not any(ok(rot, x + a, y + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))

    def spin(rot, x, y, test):
        if all_spin == 2 and kind != "T":
            return int(stuck(rot, x, y))
        if kind == "T":
            def blocked(cx, cy):
                return not 0 <= cx < W or cy < 0 or (cx, cy) in filled
            nw, ne = blocked(x, y), blocked(x + 2, y)
            sw, se = blocked(x, y - 2), blocked(x + 2, y - 2)
            if nw + ne + sw + se < 3:
                return int(all_spin == 2 and stuck(rot, x, y))
            front = [(nw, ne), (ne, se), (sw, se), (nw, sw)][rot]
            if all_spin == 2:  # only the last kick of 01, 21, 03, 23 upgrades the spin
                return 2 if all(front) or test == "fin" else 1
            return 2 if all(front) or test == 4 else 1
        if not all_spin:
            return 0
        moves = ((1, 0), (-1, 0), (0, 1), (0, -1))
        return 0 if any(ok(rot, x + a, y + b) for a, b in moves) else 2

    start = (0, 3, 21, 0)
    if not ok(*start[:3]):
        return set()
    seen, todo, found = {start}, [start], set()
    while todo:
        rot, x, y, s = todo.pop()
        nxt = [(rot, x + a, y + b, 0) for a, b in ((1, 0), (-1, 0), (0, -1)) if ok(rot, x + a, y + b)]
        if all_spin == 2 and kind == "O":
            nxt.append((rot, x, y, spin(rot, x, y, 0)))
        elif all_spin == 2:
            for to in {0, 1, 2, 3} - {rot}:
                name = f"{rot}{to}"
                kicks = [(0, 0)] + (I_PLUS if kind == "I" else PLUS)[name]
                for test, (dx, dy) in enumerate(kicks):
                    if ok(to, x + dx, y - dy):
                        fin = test == 4 and name in ("01", "21", "03", "23")
                        nxt.append((to, x + dx, y - dy, spin(to, x + dx, y - dy, "fin" if fin else test)))
                        break
        elif kind != "O":
            table = I_KICKS if kind == "I" else NORMAL
            for d in (1, 3):
                to = (rot + d) % 4
                for test, (dx, dy) in enumerate(table[rot, to]):
                    if ok(to, x + dx, y - dy):
                        nxt.append((to, x + dx, y - dy, spin(to, x + dx, y - dy, test)))
                        break
        for state in nxt:
            if state not in seen:
                seen.add(state)
                todo.append(state)
        if not ok(rot, x, y - 1):
            found.add((frozenset(cells(rot, x, y)), s))
    return found
