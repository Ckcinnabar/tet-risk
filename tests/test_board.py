import numpy as np

from engine import board as B
from engine.pieces import CELLS, KIND, KICKS


def test_clockwise_rotation_formula():
    for name, k in KIND.items():
        for r in range(4):
            here = {tuple(c) for c in CELLS[k, r].tolist()}
            after = {tuple(c) for c in CELLS[k, (r + 1) % 4].tolist()}
            assert after == (here if name == "O" else {(y, -x) for x, y in here})


def test_kick_table_known_values():
    # T: standard SRS shifts for 0->1 (y up)
    assert KICKS[0, KIND["T"], 0, 1, :5].tolist() == [[0, 0], [-1, 0], [-1, 1], [0, -2], [-1, -2]]


def test_clear_lines_drops_rows_above():
    b = B.from_rows(["#.........", "##########", ".#........", "##########"])
    assert B.clear_lines(b) == 2
    assert np.array_equal(b, B.from_rows(["#.........", ".#........"]))


def test_garbage_row_pushes_up_and_reports_overflow():
    b = B.from_rows(["#........."])
    assert not B.add_garbage_row(b, 3)
    assert np.array_equal(b, B.from_rows(["#.........", "###.######"]))
    assert B.cell_count(b) == 10
    b = B.empty()
    b[27] = 1
    assert B.add_garbage_row(b, 0)


def test_fits_respects_walls_floor_and_ceiling():
    b, t = B.empty(), KIND["T"]
    assert B.fits(b, t, 0, 1, 0)
    assert not B.fits(b, t, 0, 0, 0)
    assert not B.fits(b, t, 0, 9, 0)
    assert not B.fits(b, t, 2, 4, 0)
    assert not B.fits(b, t, 0, 4, 27)
