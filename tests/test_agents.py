import json
from pathlib import Path

import numpy as np
import pytest

from agents import make_agent
from agents.beam import landing_features, select_landing
from engine import board as B
from engine.match import Match, new_players
from engine.pieces import CELLS, KIND

NAMES = ("random", "classic", "attacker", "beam3", "planner")
CASES = json.loads((Path(__file__).parent / "data/beam3.json").read_text())["cases"]


@pytest.mark.parametrize("name", NAMES)
def test_moves_are_always_legal(name):
    """Match.step rejects illegal placements."""
    for seed in (0, 1):
        m, agent, other = Match(seed), make_agent(name), make_agent("random")
        agent.reset(seed)
        other.reset(seed + 1)
        while m.result is None and len(m.moves) < 120:
            m.step(agent.choose(m.players, 0), other.choose(m.players, 1))


@pytest.mark.parametrize("name", NAMES)
def test_choose_is_deterministic_and_pure(name):
    m, a, b = Match(3), make_agent(name), make_agent(name)
    a.reset(3)
    b.reset(3)
    before = m.players.tobytes()
    assert tuple(a.choose(m.players, 0)) == tuple(b.choose(m.players, 1))
    assert m.players.tobytes() == before


def test_unseen_information_does_not_matter():
    """Changing pieces beyond the preview and the RNG state must not change the choice."""
    for name in NAMES:
        m, n = Match(8), Match(8)
        for _ in range(4):  # leave more than one piece beyond the preview
            for g in (m, n):
                g.step(g.legal(0)[0], g.legal(1)[0])
        assert m.players[0]["q_len"] > 7
        size = int(n.players[0]["q_len"])  # change only the order: the remaining kinds can be deduced by counting
        n.players["queue"][:, 6:size] = n.players["queue"][:, 6:size][:, ::-1].copy()
        n.players["piece_rng"] = 1
        n.players["garbage_rng"] = 1
        n.players["g_hole"] = 5
        a, b = make_agent(name), make_agent(name)
        a.reset(0)
        b.reset(0)
        assert tuple(a.choose(m.players, 0)) == tuple(b.choose(n.players, 0))


def test_beam3_matches_tetrisace_source():
    weights = np.array(make_agent("beam3").weights)
    for case in CASES:
        board, kinds = B.from_rows(case["rows"]), np.array([KIND[k] for k in case["kinds"]])
        features, legal = landing_features(board, kinds[0])
        assert legal.tolist() == case["legal"]
        for got, want, ok in zip(features.tolist(), case["features"], case["legal"]):
            assert not ok or got == want
        allowed = np.ones(len(legal), dtype=np.bool_)
        assert select_landing(board, kinds, weights, allowed) == case["choice"]


def choice_cells(name, m):
    agent = make_agent(name, m.rules)
    agent.reset(0)
    hold, rot, x, y, spin = agent.choose(m.players, 0)
    kind = m.players[0]["queue"][0]
    return hold, {(x + a, y + b) for a, b in CELLS[kind, rot].tolist()}, spin


def test_attacker_takes_tetris_and_spin():
    m = Match(0)
    m.players[0]["board"][:4] = 0b0111111111
    m.players[0]["board"][4] = 0b0000011111
    m.players[0]["queue"][0] = KIND["I"]
    assert choice_cells("attacker", m)[:2] == (0, {(9, y) for y in range(4)})
    m = Match(0, "all_spin")  # under TETR.IO rules a Z-spin Double sends only 1 line and may not be worth playing
    m.players[0]["board"][:] = B.from_rows(["##..######", "###..#####"])
    m.players[0]["queue"][0] = KIND["Z"]
    assert choice_cells("attacker", m) == (0, {(2, 1), (3, 1), (3, 0), (4, 0)}, 2)


def test_unknown_agent():
    with pytest.raises(ValueError):
        make_agent("nope")


def test_tetrio8_is_tetrio4_with_a_beam_of_32():
    players = new_players(3)
    named, spelled = make_agent("tetrio8"), make_agent("search5x32:models/tetrio4.npz")
    for agent in (named, spelled):
        agent.reset(3)
    assert named.choose(players, 0).tolist() == spelled.choose(players, 0).tolist()
    assert named.beam == 32 and named.depth == 5
