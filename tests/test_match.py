import json
import random

import pytest

from engine import board as B
from engine.bag import garbage_state, piece_state, rand_below
from engine.match import Match
from engine.pieces import KIND

I = KIND["I"]


def flat(m, side):
    """First placement that does not use hold."""
    return m.legal(side)[0]


def pick(m, side, want):
    for move in m.legal(side):
        if want(move):
            return move
    raise AssertionError("placement not found")


def give(m, side, *batches):
    p = m.players[side]
    p["g_count"] = len(batches)
    for i, (amount, hole) in enumerate(batches):
        p["g_amount"][i], p["g_hole"][i] = amount, hole


def pending(m, side):
    p = m.players[side]
    return [(int(p["g_amount"][i]), int(p["g_hole"][i])) for i in range(p["g_count"])]


def tetris_ready(m, side):
    """Four rows missing the rightmost column (one extra cell above avoids a perfect clear), with I as the current piece."""
    p = m.players[side]
    p["board"][:4] = 0b0111111111
    p["board"][4] = 1
    p["queue"][0] = I
    return pick(m, side, lambda v: v[0] == 0 and v[1] % 2 == 1 and v[2] == 9 and v[3] <= 2)


def play_random(seed, rng, turns=400):
    m = Match(seed)
    for _ in range(turns):
        if m.result is not None:
            break
        m.step(*(rng.choice(m.legal(s)) for s in (0, 1)))
    return m


def test_both_sides_get_same_seven_bags():
    m = Match(3)
    assert m.players[0]["queue"].tolist() == m.players[1]["queue"].tolist()
    assert sorted(m.players[0]["queue"][:7].tolist()) == list(range(7))
    assert Match(3).players["queue"].tolist() != Match(4).players["queue"].tolist()


def test_rng_streams():
    s = piece_state(1)
    draws = [rand_below(s, 10) for _ in range(5000)]
    assert set(draws) == set(range(10))
    assert max(draws.count(i) for i in range(10)) < 600
    assert piece_state(1)[0] != garbage_state(1)[0]


def test_attack_cancels_own_garbage_first():
    m = Match(0)
    move = tetris_ready(m, 0)
    give(m, 0, (2, 1), (1, 5))
    info = m.step(move, flat(m, 1))
    assert info[0]["attack"] == 4 and info[0]["sent"] == 1
    assert pending(m, 0) == []
    assert [a for a, _ in pending(m, 1)] == [1]


def test_partial_cancel_starts_from_oldest():
    m = Match(0, "all_spin")  # no opener double cancelling
    move = tetris_ready(m, 0)
    give(m, 0, (3, 1), (4, 5))
    m.step(move, flat(m, 1))
    assert pending(m, 0) == [(3, 5)]
    assert pending(m, 1) == []


def test_new_garbage_enters_next_turn_only():
    m = Match(0)
    m.step(tetris_ready(m, 0), flat(m, 1))
    assert pending(m, 1)[0][0] == 4
    assert m.players[1]["garbage_in"] == 0
    info = m.step(flat(m, 0), flat(m, 1))
    assert info[1]["garbage_in"] == 4 and pending(m, 1) == []


def test_simultaneous_attacks_do_not_cancel_each_other():
    m = Match(0)
    m.step(tetris_ready(m, 0), tetris_ready(m, 1))
    assert [a for a, _ in pending(m, 0)] == [a for a, _ in pending(m, 1)] == [4]


def test_clearing_delays_garbage():
    m = Match(0, "all_spin")
    move = tetris_ready(m, 0)
    give(m, 0, (12, 2))
    info = m.step(move, flat(m, 1))
    assert info[0]["garbage_in"] == 0 and pending(m, 0) == [(8, 2)]


def test_garbage_cap_keeps_hole_across_turns():
    m = Match(0)
    give(m, 0, (11, 6))
    assert m.step(flat(m, 0), flat(m, 1))[0]["garbage_in"] == 8
    assert pending(m, 0) == [(3, 6)]
    assert m.step(flat(m, 0), flat(m, 1))[0]["garbage_in"] == 3
    assert (m.players[0]["board"][:11] == 1023 & ~(1 << 6)).all()


def test_hold_empty_uses_two_pieces_and_keeps_preview():
    m = Match(5)
    q = m.players[0]["queue"][:9].tolist()
    m.step(pick(m, 0, lambda v: v[0] == 1), flat(m, 1))
    v = m.view(0)
    assert v["hold"] == q[0] and v["current"] == q[2] and len(v["preview"]) == 5
    m.step(pick(m, 0, lambda v: v[0] == 1), flat(m, 1))
    assert m.view(0)["hold"] == q[2]


def test_bag_order_survives_holds():
    """No use of hold changes the drawn piece order, and every seven pieces form a bag."""
    rng, m = random.Random(1), Match(9)
    drawn = []
    for _ in range(60):
        if m.result is not None:
            break
        drawn.append(m.view(0)["current"])
        before = m.players[0]["hold"]
        move = rng.choice(m.legal(0))
        if move[0] and before < 0:
            drawn.append(int(m.players[0]["queue"][1]))
        m.step(move, flat(m, 1))
    for i in range(0, len(drawn) - 6, 7):
        assert sorted(drawn[i:i + 7]) == list(range(7))


def test_blocked_spawn_loses_and_double_ko_draws():
    def doomed(m, side):
        m.players[side]["board"][12:16] = 0b0011111000  # blocks the spawn after being pushed up 8 rows
        give(m, side, (8, 0))
        return flat(m, side)
    m = Match(0)
    m.step(doomed(m, 0), flat(m, 1))
    assert m.result == (-1, 1)
    m = Match(0)
    m.step(doomed(m, 0), doomed(m, 1))
    assert m.result == (0, 0)


def test_overflow_out_of_the_top_loses():
    m = Match(0)
    m.players[0]["board"][27] = 1
    give(m, 0, (1, 0))
    m.step(flat(m, 0), flat(m, 1))
    assert m.result == (-1, 1)


def test_illegal_move_rejected_without_side_effects():
    m = Match(0)
    before = m.players.tobytes()
    with pytest.raises(ValueError):
        m.step((0, 0, 4, 15, 0), flat(m, 1))
    with pytest.raises(ValueError):
        m.step(flat(m, 0), (0, 0, 4, 15, 0))
    assert m.players.tobytes() == before and m.moves == []


def test_finished_match_cannot_continue():
    m = play_random(1, random.Random(1))
    assert m.result is not None
    with pytest.raises(ValueError):
        m.step((0, 0, 4, 0, 0), (0, 0, 4, 0, 0))


@pytest.mark.parametrize("seed", (-1, 2**32, 1.5))
def test_bad_seed(seed):
    with pytest.raises(ValueError):
        Match(seed)


@pytest.mark.parametrize("group", range(10))
def test_cell_conservation_and_accounting(group):
    rng = random.Random(group)
    checked = garbage = lines = 0
    for seed in range(4 * group, 4 * group + 4):
        m = Match(seed)
        while m.result is None:
            before = [B.cell_count(p["board"]) for p in m.players]
            # prefer low placements so that lines clear and games last
            moves = [rng.choice(sorted(m.legal(s), key=lambda v: v[3])[:3]) for s in (0, 1)]
            if checked % 7 == 0:  # inject extra garbage
                give(m, 0, (3, rng.randrange(10)))
            info = m.step(*moves)
            for s in (0, 1):
                if m.players[s]["dead"]:
                    continue
                r = info[s]
                assert B.cell_count(m.players[s]["board"]) == \
                    before[s] + 4 - 10 * r["lines"] + 9 * r["garbage_in"]
                assert sum(r["sources"].values()) == r["attack"]
                checked += 1
                garbage += r["garbage_in"]
                lines += r["lines"]
    assert checked > 100 and garbage > 10 and lines > 2, (checked, garbage, lines)


@pytest.mark.parametrize("seed", range(10))
def test_replay_is_bit_identical(seed):
    m = play_random(seed, random.Random(seed))
    again = Match.from_replay(json.loads(json.dumps(m.replay())))
    assert again.players.tobytes() == m.players.tobytes()
    assert again.result == m.result


@pytest.mark.parametrize("seed", range(10))
def test_seats_are_symmetric(seed):
    rng = random.Random(seed)
    a, b = Match(seed), Match(seed)
    while a.result is None:
        x, y = rng.choice(a.legal(0)), rng.choice(a.legal(1))
        a.step(x, y)
        b.step(y, x)
        assert a.players[0].tobytes() == b.players[1].tobytes()
        assert a.players[1].tobytes() == b.players[0].tobytes()
    assert a.result == b.result[::-1]
