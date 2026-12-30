import numpy as np
import pytest

from agents import make_agent
from agents.encode import COUNT, NAMES, expand_one, look_at
from agents.features import heights
from agents.net import save_model
from agents.search import _expand, _guess_unseen, grade_many, search_many, start
from engine.match import Match, step_kernel
from engine.pieces import KIND
from engine.rules import INFO_SIZE


@pytest.fixture
def model(tmp_path):
    rng = np.random.default_rng(3)
    layers = [(rng.normal(0, 0.1, (COUNT, 32)), np.zeros(32)), (rng.normal(0, 0.1, (32, 1)), np.zeros(1))]
    save_model(tmp_path / "m.npz", layers, 0.05, {})
    return tmp_path / "m.npz"


@pytest.fixture
def blank(tmp_path):
    """Values every state at 0, so only attack counts."""
    save_model(tmp_path / "z.npz", [(np.zeros((COUNT, 1)), np.zeros(1))], 0.05, {})
    return tmp_path / "z.npz"


def positions(count, seed=0):
    """States from games between fast agents, some with incoming garbage."""
    agent, found = make_agent("attacker"), []
    while len(found) < count:
        m = Match(seed)
        while m.result is None and len(m.moves) < 60 and len(found) < count:
            m.step(agent.choose(m.players, 0), agent.choose(m.players, 1))
            if len(m.moves) % 4 == 0 and m.result is None:
                found.append(m.players.copy())
        seed += 1
    return found


def test_depth_one_equals_the_network(model):
    plain, search = make_agent(f"net:{model}"), make_agent(f"search1x16:{model}")
    for players in positions(60):
        for side in (0, 1):
            assert plain.choose(players, side).tolist() == search.choose(players, side).tolist()


def test_hidden_information_does_not_matter(model):
    a, b = make_agent(f"search5x8:{model}"), make_agent(f"search5x8:{model}")
    rng, checked = np.random.default_rng(1), 0
    for players in positions(25):
        other = players.copy()
        for p in other:
            size = int(p["q_len"])
            p["queue"][6:size] = rng.permutation(p["queue"][6:size])  # order beyond the preview
            p["g_hole"][:] = rng.integers(0, 10, len(p["g_hole"]))
            p["piece_rng"][0], p["garbage_rng"][0] = 11, 12
            checked += int(p["g_count"]) > 0
        before = players.copy()
        assert a.choose(players, 0).tolist() == b.choose(other, 0).tolist()
        assert np.array_equal(before, players)
    assert checked


def test_search_simulates_what_the_engine_does():
    """After a real turn, the second ply must match a fresh look at the new state, garbage included."""
    skip = [i for i, n in enumerate(NAMES)
            if n.startswith(("later", "rest_")) or n.startswith("opp_")]
    params, entered = make_agent("attacker").rules.params, 0
    for players in positions(60):
        players["g_hole"] = 4
        boards, nodes, queue, rest = start(players[0])
        height = int(heights(players[1]["board"]).max())
        common = (int(players[0]["pieces"]), 4, height, 0, int(players[0]["sent"]),
                  look_at(players[1], params), params)
        _, new_boards, new_nodes, _, _ = _expand(boards, nodes, 0, queue, rest, *common)
        root = len(new_nodes) // 2
        moves = expand_one(players[0], players[1], params)[0]
        rival = expand_one(players[1], players[0], params)[0][0]
        after, info = players.copy(), np.zeros((2, INFO_SIZE), dtype=np.int64)
        step_kernel(after, np.stack([moves[root], rival]), params, info)
        arrived = int(info[1][4])  # what the opponent sent this turn is not known to the search
        if after["dead"].any() or arrived:
            continue
        entered += int(info[0][5]) > 0
        _, _, _, attacks, x = _expand(new_boards[root:root + 1], new_nodes[root:root + 1], 1, queue, rest, *common)
        _, real_attacks, real_x = expand_one(after[0], after[1], params)
        assert attacks.tolist() == real_attacks.tolist()
        assert np.allclose(np.delete(x, skip, 1), np.delete(real_x, skip, 1))
    assert entered


def test_unseen_pieces_become_probabilities():
    out = np.zeros(COUNT, dtype=np.float32)
    rest = 1 << KIND["T"] | 1 << KIND["I"]
    out[NAMES.index("ready_rows")], out[NAMES.index("spin_T")] = 1, 1
    _guess_unseen(out, 5, rest)  # current is the last preview piece; four more are unseen
    at = {n: out[i] for i, n in enumerate(NAMES)}
    assert at["next_T"] == at["next_I"] == 0.5 and at["next_O"] == 0
    assert at["ready_and_i"] == 0.5 and at["spin_next"] == 0.5
    assert at["later0_T"] == 0.5 and at["later1_O"] == pytest.approx(1 / 7)
    assert sum(at[f"rest_{k}"] for k in "IOTSZJL") == pytest.approx(5)


def test_search_prepares_an_attack_one_piece_ahead(blank):
    """The well is ready and I comes next: keep it open with O, then clear four lines."""
    m = Match(0)
    p = m.players[0]
    p["board"][:4] = 0b0111111111
    p["board"][4] = 0b0000011111
    p["queue"][:2] = [KIND["O"], KIND["I"]]
    p["hold"] = KIND["O"]
    agent = make_agent(f"search2x64:{blank}")
    move = agent.choose(m.players, 0)
    info = np.zeros((2, INFO_SIZE), dtype=np.int64)
    step_kernel(m.players, np.stack([move, np.array(m.legal(1)[0])]), agent.rules.params, info)
    move = agent.choose(m.players, 0)
    step_kernel(m.players, np.stack([move, np.array(m.legal(1)[0])]), agent.rules.params, info)
    assert info[0][1] == 4


def test_bad_names_are_rejected(model):
    for name in ("search:x", f"search6x8:{model}", f"search0x8:{model}"):
        with pytest.raises(ValueError):
            make_agent(name)


@pytest.mark.parametrize("depth", (1, 2, 5))
def test_batched_search_equals_the_single_agent(model, depth):
    """Training uses the batched version; it must choose exactly what the evaluated agent chooses."""
    agent = make_agent(f"search{depth}x8:{model}")
    players = np.concatenate(positions(20) + [Match(3).players, Match(4).players])
    assert (players["hold"] < 0).any() and (players["g_amount"].sum(axis=1) > 0).any()
    holes = np.random.default_rng(5).integers(0, 10, (len(players), depth))

    class Fixed:
        def integers(self, *_):
            return self.row
    agent.rng = Fixed()
    before = players.copy()

    def value(x, offsets):  # seat by seat, because rounding depends on the batch and can flip near-ties
        return np.concatenate([agent.model.value(x[a:z]) for a, z in zip(offsets, offsets[1:])])
    picks = search_many(players, agent.rules.params, value, 0.05, 0.98, depth, 8, holes)
    assert np.array_equal(before, players)
    for s, pick in enumerate(picks):
        g = s // 2 * 2
        agent.rng.row = holes[s]
        moves = expand_one(players[s], players[s ^ 1], agent.rules.params)[0]
        assert moves[pick].tolist() == agent.choose(players[g:g + 2], s - g).tolist()


def test_grades_rank_placements_like_the_search(model):
    """With a beam wide enough to drop nothing, the best graded placement is the one the search picks."""
    agent = make_agent(f"net:{model}")
    params, net, wide, paired = agent.rules.params, agent.model, 6000, 0
    for players in positions(24):
        moves, attack, _ = expand_one(players[0], players[1], params)
        holes = np.full((2 * len(moves), 2), 3)
        grades = grade_many(np.tile(players, len(moves)), np.arange(len(moves)), params, lambda x, _: net.value(x),
                            0.05, 0.98, 2, wide, holes)
        best = search_many(players, params, lambda x, _: net.value(x), 0.05, 0.98, 2, wide, holes[:2])[0]
        total = 0.05 * attack + grades
        assert total[best] == pytest.approx(total.max(), abs=1e-6)
        paired += int(np.argmax(total) == best)
    assert paired >= 20  # the rest are ties between different orders


def test_grade_of_depth_one_is_the_network(model):
    agent = make_agent(f"net:{model}")
    for players in positions(10):
        moves, _, x = expand_one(players[0], players[1], agent.rules.params)
        grades = grade_many(np.tile(players, len(moves)), np.arange(len(moves)), agent.rules.params,
                            lambda f, _: agent.model.value(f), 0.05, 0.98, 1, 4, np.zeros((2 * len(moves), 1), int))
        assert grades == pytest.approx(agent.model.value(x), abs=1e-6)


def test_grade_of_a_lost_position_is_the_loss(blank):
    agent = make_agent(f"net:{blank}")
    players = positions(1)[0]
    players[0]["board"][:] = 0
    players[0]["board"][:19] = 0b0111111111  # one column open, so twenty more rows push the stack out
    players[0]["g_amount"][:], players[0]["g_count"] = 0, 1
    players[0]["g_amount"][0] = 20
    moves, _, _ = expand_one(players[0], players[1], agent.rules.params)
    grades = grade_many(np.tile(players, len(moves)), np.arange(len(moves)), agent.rules.params,
                        lambda x, _: agent.model.value(x), 0.05, 0.98, 4, 8, np.zeros((2 * len(moves), 4), int))
    assert grades.min() < -0.9 and grades.min() >= -1
