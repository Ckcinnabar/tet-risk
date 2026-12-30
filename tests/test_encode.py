import numpy as np
import pytest

from agents.encode import BASE, COUNT, NAMES, encode_state, expand, expand_one
from engine import board as B
from engine.match import Match, new_players
from engine.pieces import KIND
from engine.rules import load_rules
from test_match import play_random

PARAMS = load_rules("tetrio").params
QUEUE = [KIND[k] for k in "TISZJL"]


def features(board, **over):
    state = dict(hold=KIND["O"], queue=QUEUE, first=0, b2b=0, combo=0, pending=0, rest=1 << KIND["O"],
                 opp_height=0, opp_pending=0)
    state.update(over)
    return dict(zip(NAMES, encode_state(board, params=PARAMS, **state).tolist()))


def changed(a, b):
    return {k for k in a if a[k] != b[k]}


def test_features_are_finite_and_scaled():
    assert len(NAMES) == len(set(NAMES)) == COUNT
    for seed in range(4):
        import random
        m = play_random(seed, random.Random(seed), turns=60)
        if m.result is not None:
            m.players["dead"] = 0
        offsets, moves, attack, x = expand(m.players.reshape(-1), PARAMS)
        assert len(moves) == len(attack) == len(x) == offsets[-1]
        assert np.isfinite(x).all() and np.abs(x).max() <= 3


def test_mirror_keeps_symmetric_features():
    rows = ["#.........", "##..##.###", "###.######", "#.########"]
    a, b = features(B.from_rows(rows)), features(B.from_rows([r[::-1] for r in rows]))
    for x in range(10):
        assert a[f"height{x}"] == b[f"height{9 - x}"]
    swap = {"spin_S": "spin_Z", "spin_Z": "spin_S", "spin_J": "spin_L", "spin_L": "spin_J"}
    swap |= {f"cell{y}_{x}": f"cell{y}_{9 - x}" for y in range(24) for x in range(10)}
    # with S/Z/J/L in hand or preview, mirroring maps to a different piece, so compare board features only
    skip = {"spin_hold", "spin_current", "spin_next"}
    for name in NAMES:
        if name not in skip and name not in {f"height{x}" for x in range(10)}:
            assert a[name] == b[swap.get(name, name)], name


def test_whole_board_and_preview_order():
    b = B.from_rows(["#........#", ".####.####"])
    f = features(b)
    cells = {(y, x) for y in range(24) for x in range(10) if f[f"cell{y}_{x}"]}
    assert cells == {(1, 0), (1, 9)} | {(0, x) for x in range(10) if x not in (0, 5)}
    # queue is T I S Z J L; with first=1 the order of the last three is visible, and only two remain after the piece brought in by hold
    order = lambda f: [[k for k in "IOTSZJL" if f[f"later{i}_{k}"]] for i in range(3)]
    assert order(features(b, first=1)) == [["Z"], ["J"], ["L"]]
    assert order(features(b, first=2)) == [["J"], ["L"], []]
    # swapping the order affects only the new features; the original ones stay the same (old models see no difference)
    other = features(b, first=1, queue=[KIND[k] for k in "TISJZL"])
    assert changed(features(b, first=1), other) == {"later0_Z", "later0_J", "later1_J", "later1_Z"}
    assert NAMES[BASE:][0] == "cell0_0" and BASE == 82


def test_spin_feature():
    tsd = B.from_rows(["####......", "###...####", "####.#####"])
    f = features(tsd)
    assert f["spin_T"] == pytest.approx(2 / 3) and f["spin_current"] == pytest.approx(2 / 3)
    tsd[0] = 1023 & ~1  # fill the slot
    assert features(tsd)["spin_T"] == 0
    z = features(B.from_rows(["##..######", "###..#####"]))
    assert z["spin_Z"] == pytest.approx(2 / 3)


def test_each_rule_state_changes_features():
    b = B.from_rows(["###......."])
    base = features(b)
    for key, value in (("b2b", 1), ("combo", 1), ("pending", 4), ("opp_pending", 4),
                       ("opp_height", 9), ("hold", -1), ("rest", 5)):
        assert changed(base, features(b, **{key: value})), key
    assert features(b, b2b=1)["b2b_bonus"] > 0 == base["b2b_bonus"]
    assert [features(b, b2b=n)["surge"] for n in (4, 5, 9)] == pytest.approx([0, 0.2, 0.4])
    assert changed(base, features(b, g_rows=3)) == {"garbage_rows"}


def test_no_hidden_information():
    m = Match(8)
    for _ in range(4):
        m.step(m.legal(0)[0], m.legal(1)[0])
    n = m.players.copy()
    size = int(n[0]["q_len"])
    assert size > 7
    n["queue"][:, 6:size] = n["queue"][:, 6:size][:, ::-1].copy()
    n["g_hole"] = 3
    n["piece_rng"] = n["garbage_rng"] = 1
    for a, b in zip(expand(m.players, PARAMS), expand(n, PARAMS)):
        assert np.array_equal(a, b)


def test_expand_describes_state_before_garbage_enters():
    """Incoming garbage has not entered yet, and attack just sent counts as incoming for the opponent."""
    players = new_players(0)
    p = players[0]
    p["board"][:4] = 0b0111111111
    p["board"][4] = 1
    p["queue"][0] = KIND["I"]
    p["g_amount"][0], p["g_count"] = 1, 1
    offsets, moves, attack, x = expand(players, PARAMS)
    best = int(np.argmax(attack[:offsets[1]]))
    f = dict(zip(NAMES, x[best].tolist()))
    assert attack[best] == 4
    assert f["pending"] == 0 and f["opp_pending"] == pytest.approx(3 / 20)
    other = dict(zip(NAMES, x[0].tolist()))
    assert other["pending"] == pytest.approx(1 / 20) and f["b2b"] > 0 == other["b2b"]


def test_opponent_view_shows_the_threat():
    """The network sees the largest attack the opponent could make now, and it matches the engine."""
    players = new_players(0)
    rival = players[1]
    rival["board"][:4] = 0b0111111111
    rival["board"][4] = 1
    rival["queue"][0], rival["queue"][1] = KIND["O"], KIND["S"]
    calm = dict(zip(NAMES, expand(players, PARAMS)[3][0].tolist()))
    assert calm["opp_threat"] == 0 and calm["opp_ready_rows"] == 1
    rival["hold"], rival["b2b"], rival["g_rows"] = KIND["I"], 6, 0
    offsets, _, attack, x = expand(players, PARAMS)
    f = dict(zip(NAMES, x[0].tolist()))
    assert f["opp_threat"] == pytest.approx(attack[offsets[1]:].max() / 10) and f["opp_threat"] >= 0.5
    assert f["opp_hold_I"] == f["opp_sees_i"] == f["opp_current_O"] == f["opp_next_S"] == 1
    assert f["opp_b2b"] == 0.5 and f["opp_surge"] == pytest.approx(5 / 20)
    assert f["opp_height9"] == 0 and f["opp_height0"] == pytest.approx(5 / 20)


def test_single_seat_expansion_matches_the_batch():
    m = Match(4)
    m.players["b2b"] = 3, 7
    offsets, moves, attack, x = expand(m.players, PARAMS)
    for side in (0, 1):
        part = slice(offsets[side], offsets[side + 1])
        one = expand_one(m.players[side], m.players[1 - side], PARAMS)
        assert all(np.array_equal(a, b[part]) for a, b in zip(one, (moves, attack, x)))
