import random

import numpy as np
import pytest

import oracle
from engine import board as B
from engine.pieces import CELLS, KIND
from engine.placements import classify, enumerate_piece, enumerate_turn

NONE, MINI, FULL = 0, 1, 2


def cells(kind, rot, x, y):
    return frozenset((int(x + a), int(y + b)) for a, b in CELLS[KIND[kind], rot])


def result(b, kind, all_spin=True):
    rows = enumerate_piece(b, KIND[kind], all_spin)
    out = [(cells(kind, r, x, y), int(s)) for r, x, y, s in rows]
    assert len(out) == len(set(out)), "duplicate placement"
    return set(out)


def filled(b):
    return {(x, y) for y in range(28) for x in range(10) if int(b[y]) >> x & 1}


def clears(b, kind, spin, all_spin=True):
    """Lines cleared by each placement of the given spin class."""
    out = []
    for r, x, y, s in enumerate_piece(b, KIND[kind], all_spin):
        if s == spin:
            c = b.copy()
            B.lock(c, KIND[kind], r, x, y)
            out.append(B.clear_lines(c))
    return out


@pytest.mark.parametrize("kind,n", list(zip("IOTSZJL", (17, 9, 34, 17, 17, 34, 34))))
def test_empty_board_counts(kind, n):
    found = result(B.empty(), kind)
    assert len(found) == n
    assert all(s == NONE for _, s in found)


TSD = ["####......", "###...####", "####.#####"]


def test_tspin_double():
    b = B.from_rows(TSD)
    assert 2 in clears(b, "T", FULL)


def test_tspin_triple_needs_fifth_kick():
    b = B.from_rows(["#####.....", "####......", "####.#####", "####..####", "####.#####"])
    assert 3 in clears(b, "T", FULL)
    # the first four kick tests are blocked; only k=4 fits
    from engine.pieces import KICKS
    fits = [B.fits(b, KIND["T"], 1, 5 + dx, 3 + dy) for dx, dy in KICKS[0, KIND["T"], 0, 1, :5]]
    assert fits == [False, False, False, False, True]


def test_t_corner_rule():
    t = KIND["T"]
    b = B.from_rows(["#.#", "...", "#.."])  # tip up: both front corners are filled
    assert classify(b, t, 0, 1, 1, 0, True) == FULL
    assert classify(b, t, 2, 1, 1, 0, True) == MINI
    assert classify(b, t, 2, 1, 1, 4, True) == FULL  # upgraded by k=4
    b = B.from_rows(["#.#", "...", "..."])
    assert classify(b, t, 0, 1, 1, 4, True) == NONE  # fewer than three corners: k=4 does not help


def test_straight_drop_t_is_not_full_spin():
    # open above: reachable by dropping, but the last move is a drop
    b = B.from_rows(["###...####", "####.#####"])
    target = cells("T", 2, 4, 1)
    assert (target, NONE) in result(b, "T")
    # rotate in the air first, then drop: filled corners alone must not make it full
    assert classify(b, KIND["T"], 2, 4, 1, 0, True) == NONE


def test_sealed_cavity_is_unreachable():
    b = B.from_rows(["##########", "#....#####", "#....#####"])
    b[2] = 0b0111111111  # keep the row incomplete; the gap on the right is solid below
    cavity = {(x, y) for x in range(1, 5) for y in (0, 1)}
    for kind in "IOTSZJL":
        assert all(not (c & cavity) for c, _ in result(b, kind))


# Positions reachable only by rotation (found by random search, then fixed): piece, lines, board, target cells
SPIN_CASES = [
    ("I", 1, ["......#...", "######...."], [(6, 0), (7, 0), (8, 0), (9, 0)]),
    ("S", 2, [".....#....", "####..####", "###..#####"], [(3, 0), (4, 0), (4, 1), (5, 1)]),
    ("Z", 2, ["##..######", "###..#####"], [(2, 1), (3, 1), (3, 0), (4, 0)]),
    ("J", 2, ["#####.####", "#####...##"], [(5, 1), (5, 0), (6, 0), (7, 0)]),
    ("L", 2, ["........#.", "....##....", "#######.##", "#####...##"],
     [(7, 1), (5, 0), (6, 0), (7, 0)]),
]


@pytest.mark.parametrize("kind,lines,rows,target", SPIN_CASES)
def test_all_spin_clears_are_found(kind, lines, rows, target):
    b, target = B.from_rows(rows), frozenset(target)
    assert {s for c, s in result(b, kind) if c == target} == {FULL}
    assert {s for c, s in result(b, kind, all_spin=False) if c == target} == {NONE}
    for x, y in target:
        b[y] |= 1 << x
    assert B.clear_lines(b) == lines


def test_non_t_that_can_still_move_is_not_a_spin():
    b = B.from_rows(["..........", "..........", "#........#"])
    for kind in "ISZJL":
        assert all(s == NONE for _, s in result(b, kind))


def random_board(rng):
    b = B.empty()
    for y in range(rng.randint(0, 19)):
        density = rng.choice((0.4, 0.7, 0.85))
        row = sum(1 << x for x in range(10) if rng.random() < density)
        b[y] = row if row != 1023 else 1022
    if rng.random() < 0.3:  # occasionally place obstacles near the spawn
        b[rng.randint(19, 27)] |= 1 << rng.choice((0, 1, 2, 8, 9))
    return b


def comparison_boards(all_spin, group):
    rng = random.Random(10 * group + all_spin)
    return [random_board(rng) for _ in range(90 if all_spin == 2 else 30)]


@pytest.mark.parametrize("group", range(5))
@pytest.mark.parametrize("all_spin", (True, False, 2))
def test_matches_independent_search(all_spin, group):
    for b in comparison_boards(all_spin, group):
        for kind in "IOTSZJL":
            expected = oracle.search(filled(b), kind, all_spin)
            assert result(b, kind, all_spin) == expected, (b.tolist(), kind)


@pytest.mark.parametrize("all_spin", (True, False))
def test_comparison_boards_cover_every_spin(all_spin):  # the TETR.IO version is the next test
    """The 150 boards above must really contain spins of every piece, or the comparison proves nothing."""
    boards = [b for g in range(5) for b in comparison_boards(all_spin, g)]
    spins = {k: sum(s > 0 for b in boards for _, s in result(b, k, all_spin)) for k in "IOTSZJL"}
    assert spins["O"] == 0 and spins["T"] > 0
    assert all((spins[k] > 0) == all_spin for k in "ISZJL"), spins


def test_order_is_deterministic():
    b = B.from_rows(TSD)
    a = enumerate_piece(b, KIND["T"], True)
    assert np.array_equal(a, enumerate_piece(b.copy(), KIND["T"], True))


def test_hold_groups():
    b, t, i = B.empty(), KIND["T"], KIND["I"]
    def groups(hold, nxt):
        m = enumerate_turn(b, t, hold, nxt, True)
        return int((m[:, 0] == 0).sum()), int((m[:, 0] == 1).sum())
    assert groups(-1, i) == (34, 17)
    assert groups(-1, t) == (34, 34)  # empty hold: must not be skipped even if the next piece is the same
    assert groups(i, t) == (34, 17)
    assert groups(t, i) == (34, 0)


def test_blocked_spawn_has_no_placements():
    b = B.empty()
    b[20] = 1 << 4
    assert len(enumerate_piece(b, KIND["T"], True)) == 0


def test_tetrio_comparison_boards_use_the_new_moves():
    """The comparison boards must really exercise 180-degree kicks, SRS+, and the immobile check for T."""
    boards = [b for g in range(5) for b in comparison_boards(2, g)]
    new = {k: 0 for k in "ITSZJL"}
    for b in boards:
        for k in new:
            before = {c for c, _ in result(b, k, 1)}
            new[k] += sum(c not in before for c, _ in result(b, k, 2))
    assert all(new.values()), new
    spins = {k: {s for b in boards for _, s in result(b, k, 2)} for k in "ITSZJL"}
    assert spins["T"] == {NONE, MINI, FULL}
    assert all(spins[k] == {NONE, MINI} for k in "ISZJL"), spins


def test_tetrio_spin_kinds():
    z = B.from_rows(["##..######", "###..#####"])
    assert {s for r, x, y, s in enumerate_piece(z, KIND["Z"], 2).tolist() if y == 0} == {MINI}
    t = KIND["T"]
    b = B.from_rows(["#.#", "...", "#.."])
    assert classify(b, t, 2, 1, 1, 4, 2) == MINI  # the fifth kick upgrades only when turning upright
    b = B.from_rows([".#.", "#..", "##."])
    assert classify(b, t, 1, 1, 1, 0, True) == classify(b, t, 1, 1, 1, 0, 2) == NONE
    # O has no kicks: whatever it can enter it can leave, so it is never immobile
    assert all(s == NONE for g in range(5) for b in comparison_boards(2, g) for _, s in result(b, "O", 2))
