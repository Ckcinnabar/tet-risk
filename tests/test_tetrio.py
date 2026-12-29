"""TETR.IO (TETRA LEAGUE) rules. The reference data was generated with Triangle.js's attack formula."""

import json
import random
from pathlib import Path

import numpy as np

from agents import make_agent
from agents.encode import NAMES, expand
from engine import board as B
from engine.match import Match
from engine.pieces import KIND
from engine.rules import OUT, load_rules, settle
from test_match import flat, give, pending, pick, tetris_ready

RULES = load_rules("tetrio")
CASES = json.loads((Path(__file__).parent / "data/tetrio_attack.json").read_text())


def test_attack_matches_reference():
    assert len(CASES) == 4 * 3 * 13 * 16 * 2 * 2
    for lines, spin, b2b, combo, garbage, perfect, after, main, surge, *_ in CASES:
        r = RULES.score(lines, spin, b2b, combo, bool(perfect), garbage_lines=garbage)
        case = (lines, spin, b2b, combo, garbage, perfect)
        assert r.sources["surge"] == surge and r.b2b == after, case
        assert r.sources["perfect_clear"] == 5 * perfect, case
        assert r.attack == main + surge + 5 * perfect, case


def test_surge_starts_at_fifth_clear():
    assert [RULES.score(1, 0, n, 0, False).attack for n in (3, 4, 5, 6, 9)] == [0, 0, 4, 5, 8]
    assert RULES.score(0, 0, 9, 3, False).b2b == 9  # no clear does not break it


def test_small_spins_are_weak_but_keep_b2b():
    z = KIND["Z"]
    assert [RULES.score(n, 1, 0, 0, False, z).attack for n in (1, 2, 3)] == [0, 1, 2]
    assert RULES.score(1, 1, 7, 0, False, z).b2b == 8


def run_settle(attack, surge=0, perfect=0, pieces=50, sent=0, pending=0):
    out, parts = np.zeros(OUT, dtype=np.int64), np.zeros(5, dtype=np.int64)
    out[0], out[6], out[5] = attack, surge, perfect
    left = settle(RULES.params, out, pieces, sent, pending, parts)
    return left, parts.tolist()


def test_attack_is_split_into_batches():
    thirds = {(s, a, b) for *_, s, a, b in CASES}
    assert len(thirds) > 5
    for surge, a, b in thirds:
        assert run_settle(4, surge, 5)[1] == [a, a, b, 4, 5]
    assert run_settle(4, 8, 5, pending=5) == (0, [0, 1, 2, 4, 5])


def test_opener_doubles_cancel():
    assert run_settle(4, pieces=13, pending=10) == (2, [0, 0, 0, 0, 0])
    assert run_settle(4, pieces=14, pending=10) == (6, [0, 0, 0, 0, 0])
    assert run_settle(4, pieces=0, sent=11, pending=10)[0] == 6
    assert run_settle(4, pieces=0, pending=3) == (0, [0, 0, 0, 1, 0])  # the doubled part only cancels and is never sent


def test_surge_arrives_as_separate_batches():
    m = Match(0)
    p = m.players[0]
    p["board"][0], p["board"][1], p["queue"][0], p["b2b"] = 0b1111110000, 1 << 9, KIND["I"], 9
    move = pick(m, 0, lambda v: v[0] == 0 and v[1] == 0 and v[2] == 1 and v[3] == 0)
    info = m.step(move, flat(m, 1))
    assert info[0]["lines"] == 1 and info[0]["sources"]["surge"] == 8
    assert [a for a, _ in pending(m, 1)] == [3, 3, 2]
    assert p["b2b"] == 0 and p["sent"] == 8


def test_garbage_rows_are_tracked_and_give_bonus():
    m = Match(0)
    give(m, 0, (4, 9))
    m.step(flat(m, 0), flat(m, 1))
    p = m.players[0]
    assert p["g_rows"] == 4 and (p["board"][:4] == 0b0111111111).all()
    p["board"][4:] = 0
    p["board"][4] = 1
    p["queue"][0] = KIND["I"]
    move = pick(m, 0, lambda v: v[0] == 0 and v[1] % 2 == 1 and v[2] == 9 and v[3] <= 2)
    info = m.step(move, flat(m, 1))
    assert info[0]["attack"] == 5 and info[0]["sources"]["garbage"] == 1 and p["g_rows"] == 0
    m = Match(0)  # no bonus for rows the player built
    assert m.step(tetris_ready(m, 0), flat(m, 1))[0]["attack"] == 4


def test_garbage_rows_match_a_marked_board():
    """Check the garbage row count against a slow board that labels every row."""
    rng, cleared = random.Random(4), 0
    for seed in range(40):
        m, marks = Match(seed), []
        for _ in range(60):
            if m.result is not None:
                break
            if rng.random() < 0.3:
                give(m, 0, (rng.randint(1, 3), rng.randrange(10)))
            p = m.players[0]
            legal = m.legal(0)

            def after(v):
                b = p["board"].copy()
                kind = p["queue"][0] if not v[0] else p["queue"][1] if p["hold"] < 0 else p["hold"]
                B.lock(b, kind, *v[1:4])
                return b
            move = max(legal, key=lambda v: ((after(v) == 1023).sum(), -v[3], rng.random()))
            full = after(move) == 1023
            marks += [False] * (28 - len(marks))
            cleared += sum(g and f for g, f in zip(marks, full))
            marks = [g for g, f in zip(marks, full) if not f]
            info = m.step(move, flat(m, 1))[0]
            marks = [True] * info["garbage_in"] + marks
            assert sum(marks[:28]) == p["g_rows"]
            assert all(marks[:p["g_rows"]])
    assert cleared > 20


def test_features_agree_with_the_engine():
    """The incoming, opponent incoming, B2B, and garbage rows seen by the network must equal what the engine settles."""
    rng, seen, classic = random.Random(2), 0, make_agent("classic")
    for seed in range(12):
        m = Match(seed)
        for turn in range(40):
            if m.result is not None:
                break
            if rng.random() < 0.4:
                give(m, 0, (rng.randint(1, 6), 2), (2, 5))
            m.players[0]["b2b"] = rng.randint(0, 9)
            offsets, moves, attack, x = expand(m.players, RULES.params)
            rows = range(offsets[1])
            i = max(rows, key=lambda j: attack[j])
            if attack[i] == 0:  # with no attack available, stack well so that the next one can come
                want = classic.choose(m.players, 0)
                i = next(j for j in rows if (moves[j] == want).all())
            f = dict(zip(NAMES, x[i].tolist()))
            before, opponent = m.players[0].copy(), m.players[1]["g_amount"].sum()
            info = m.step(tuple(moves[i].tolist()), flat(m, 1))
            p = m.players[0]
            sent1 = info[1]["sent"]
            seen += attack[i] > 0
            assert attack[i] == info[0]["attack"]
            own = p["g_amount"].sum() - sent1 + info[0]["garbage_in"]
            assert f["pending"] == np.float32(min(own, 40) / 20)
            assert f["opp_pending"] == np.float32(min(opponent + info[0]["sent"], 40) / 20)
            assert f["garbage_rows"] == np.float32((p["g_rows"] - info[0]["garbage_in"]) / 20)
            assert f["b2b"] == np.float32(min(p["b2b"], 12) / 12)
            assert before["pieces"] + 1 == p["pieces"]
    assert seen > 30
