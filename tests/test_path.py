import random

import pytest

from engine import board as B
from engine.pieces import KICKS, TESTS
from engine.placements import classify, enumerate_piece, find_path
from test_placements import random_board


def follow(b, kind, path, all_spin):
    """Replay the keys step by step; return the final position and spin."""
    rot, x, y, spin = 0, 4, 20, 0
    assert path[0].tolist() == [-1, 0, 4, 20]
    for key, *pose in path[1:].tolist():
        if key <= 2:
            x, y, spin = x + (-1, 1, 0)[key], y - (key == 2), 0
            assert B.fits(b, kind, rot, x, y)
        elif kind == 1:
            spin = classify(b, kind, rot, x, y, 0, all_spin)
        else:
            to = (rot + (1, 3, 2)[key - 3]) % 4
            plus = int(all_spin == 2)
            for k, (dx, dy) in enumerate(KICKS[plus, kind, rot, to, :TESTS[plus, kind, rot, to]]):
                if B.fits(b, kind, to, x + dx, y + dy):
                    rot, x, y = to, x + dx, y + dy
                    spin = classify(b, kind, rot, x, y, -1 if key == 5 else k, all_spin)
                    break
        assert pose == [rot, x, y]
    return [rot, x, y, spin]


@pytest.mark.parametrize("all_spin", (True, 2))
@pytest.mark.parametrize("group", range(4))
def test_every_placement_has_a_working_key_path(group, all_spin):
    rng = random.Random(group)
    spins = 0
    for _ in range(12):
        b = random_board(rng)
        for kind in range(7):
            for move in enumerate_piece(b, kind, all_spin):
                assert follow(b, kind, find_path(b, kind, move, all_spin), all_spin) == move.tolist()
                spins += move[3] > 0
    assert spins > 5


def test_unreachable_target_has_no_path():
    assert len(find_path(B.empty(), 2, (0, 4, 10, 2), True)) == 0
