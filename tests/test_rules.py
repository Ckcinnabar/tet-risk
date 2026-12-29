import pytest

from engine.pieces import KIND
from engine.rules import load_rules

RULES = load_rules("all_spin")


def play(rules, *clears):
    """Takes (lines, spin[, cleared]) in order and returns the total attack of each."""
    b2b, combo, out = 0, 0, []
    for lines, spin, *pc in clears:
        r = rules.score(lines, spin, b2b, combo, bool(pc and pc[0]))
        assert sum(r.sources.values()) == r.attack
        b2b, combo = r.b2b, r.combo
        out.append(r.attack)
    return out


@pytest.mark.parametrize("spin,row", [(0, (0, 0, 1, 2, 4)), (1, (0, 0, 1)), (2, (0, 2, 4, 6))])
def test_base_table(spin, row):
    assert [play(RULES, (n, spin))[0] for n in range(len(row))] == list(row)


def test_b2b_sequences():
    tetris, double, none = (4, 0), (2, 0), (0, 0)
    assert play(RULES, tetris, tetris) == [4, 5]
    assert play(RULES, tetris, none, tetris) == [4, 0, 5]
    assert play(RULES, tetris, double, none, tetris) == [4, 1, 0, 4]
    assert play(RULES, tetris, double, tetris) == [4, 1, 5]  # the +1 comes from the combo
    assert RULES.score(4, 0, 0, 2, False).sources["b2b"] == 0


def test_spins_and_minis_keep_b2b():
    assert play(RULES, (2, 2), (0, 0), (2, 2)) == [4, 0, 5]
    assert play(RULES, (4, 0), (0, 0), (1, 1)) == [4, 0, 1]
    # a spin without a clear neither starts nor breaks B2B
    assert play(RULES, (0, 2), (4, 0)) == [0, 4]


def test_b2b_is_flat_and_surge_is_released_on_break():
    tetris, none, single, double = (4, 0), (0, 0), (1, 0), (2, 0)
    for n in range(1, 13):
        out = play(RULES, *[tetris, none] * n, single, none, single)
        assert out[0] == 4 and all(a == 5 for a in out[2:2 * n:2])
        assert out[2 * n] == (n if n >= 4 else 0)  # broken by a normal clear: n lines are stored from the 4th on and released at once
        assert out[-1] == 0  # released only once
    assert play(RULES, *[tetris, none] * 8, double)[-1] == 1 + 8
    r = RULES.score(1, 0, 8, 0, False)
    assert r.sources["surge"] == 8 and r.sources["b2b"] == 0 and r.b2b == 0
    assert RULES.score(0, 0, 8, 0, False).attack == 0  # no clear: nothing is released or broken
    assert RULES.score(0, 0, 8, 0, False).b2b == 8


def test_other_piece_spin_single_only_keeps_b2b():
    z = KIND["Z"]
    assert [RULES.score(n, 2, 0, 0, False, z).attack for n in (1, 2, 3)] == [0, 4, 6]
    first, ninth = RULES.score(1, 2, 0, 0, False, z), RULES.score(1, 2, 8, 0, False, z)
    assert first.b2b == 1 and ninth.attack == 1 and ninth.b2b == 9
    assert RULES.score(1, 2, 8, 0, False).attack == 3
    assert RULES.score(2, 2, 8, 0, False, z).attack == RULES.score(4, 0, 8, 0, False).attack == 5


def test_previous_rules_are_reproducible():
    old = load_rules("growing_b2b")
    assert [a - 4 for a in play(old, *[(4, 0), (0, 0)] * 11)[::2]] == [0, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3]
    assert old.score(1, 2, 8, 0, False, KIND["Z"]).attack == 5
    assert old.score(1, 0, 8, 0, False).attack == 0


def test_combo_table():
    bonus = [0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5]
    assert play(RULES, *[(1, 0)] * 15) == bonus
    assert play(RULES, *[(1, 0)] * 3, (0, 0), (1, 0)) == [0, 0, 1, 0, 0]


def test_four_line_i_spin_is_a_tetris():
    r = RULES.score(4, 2, 0, 0, False)
    assert r.attack == 4 and r.sources["tetris"] == 4 and r.sources["spin"] == 0


def test_perfect_clear():
    assert play(RULES, (4, 0, True)) == [14]
    assert play(RULES, (0, 0, True)) == [0]


def test_control_rules_differ_in_one_factor():
    t_only, no_b2b = load_rules("t_spin_only"), load_rules("no_b2b")
    flat = load_rules("flat_b2b")
    assert [a - 4 for a in play(flat, *[(4, 0), (0, 0)] * 5)[::2]] == [0, 1, 1, 1, 1]
    assert RULES.all_spin and flat.all_spin and no_b2b.all_spin and not t_only.all_spin
    assert play(no_b2b, (4, 0), (4, 0)) == [4, 4]
    for rules in (flat, no_b2b):
        assert rules.score(1, 0, 8, 0, False).attack == 0
    assert play(t_only, (4, 0), (4, 0)) == [4, 5]


def test_unknown_rules():
    with pytest.raises(FileNotFoundError):
        load_rules("nope")
