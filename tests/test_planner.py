import numpy as np

from agents import make_agent
from agents.planner import spin_lines
from engine import board as B
from engine.match import Match, bag_rest
from engine.pieces import KIND
from test_agents import choice_cells
from test_match import flat


def test_bag_rest_matches_card_counting():
    """Deduced from the pieces seen so far, it must equal bag_rest."""
    for seed in range(5):
        m = Match(seed)
        seen = m.players[0]["queue"][:6].tolist()
        for turn in range(40):
            if m.result is not None:
                break
            rest = set(range(7)) - set(seen[len(seen) // 7 * 7:])
            assert {k for k in range(7) if int(bag_rest(m.players[0])) >> k & 1} == rest
            hold_first = turn == 3
            move = next(v for v in m.legal(0) if v[0] == hold_first)
            m.step(move, flat(m, 1))
            seen += m.players[0]["queue"][4 if hold_first else 5:6].tolist()


def test_spin_lines():
    z = B.from_rows(["##..######", "###..#####"])
    assert spin_lines(z, KIND["Z"], True) == 2
    assert spin_lines(z, KIND["Z"], False) == 0
    tsd = B.from_rows(["####......", "###...####", "####.#####"])
    assert spin_lines(tsd, KIND["T"], False) == 2
    assert spin_lines(B.empty(), KIND["T"], True) == 0
    tsd[0] |= 1 << 4
    assert spin_lines(tsd, KIND["T"], True) == 0


def test_planner_takes_big_attacks():
    m = Match(0)
    m.players[0]["board"][:4] = 0b0111111111
    m.players[0]["board"][4] = 0b0000011111
    m.players[0]["queue"][0] = KIND["I"]
    m.players[0]["b2b"] = 1
    assert choice_cells("planner", m)[:2] == (0, {(9, y) for y in range(4)})


def test_planner_uses_hold_to_reach_a_perfect_clear():
    """The current piece is O and the next, I, can clear the board: hold first."""
    m = Match(0)
    m.players[0]["board"][:4] = 0b0111111111
    m.players[0]["queue"][:2] = [KIND["O"], KIND["I"]]
    agent = make_agent("planner")
    move = agent.choose(m.players, 0)
    assert move[0] == 1 and move[2] == 9


def test_order_beyond_preview_does_not_matter():
    for seed in range(6):
        a, b = Match(seed), Match(seed)
        for p in b.players:
            n = int(p["q_len"])
            p["queue"][6:n] = p["queue"][6:n][::-1].copy()
        agent = make_agent("planner")
        for _ in range(3):
            x, y = agent.choose(a.players, 0), agent.choose(b.players, 0)
            assert np.array_equal(x, y)
            break
