import numpy as np
import pytest

from eval.arena import SPLITS, evaluate, play_game, split_seeds
from eval.stats import bootstrap_interval

QUICK = dict(max_turns=60, workers=1)


@pytest.mark.parametrize("name", ("classic", "attacker", "beam3", "planner"))
def test_deterministic_agent_ties_itself(name):
    r = evaluate(name, name, range(5_000_000, 5_000_003), **QUICK)
    assert r["score"] == 0.5 and (np.array(r["pair_scores"]) == 0.5).all()


@pytest.mark.parametrize("a,b", [("classic", "attacker"), ("random", "beam3"), ("random", "classic")])
def test_swapped_order_sums_to_one(a, b):
    seeds = range(5_000_000, 5_000_004)
    x, y = evaluate(a, b, seeds, **QUICK), evaluate(b, a, seeds, **QUICK)
    assert x["score"] + y["score"] == 1
    assert [p + q for p, q in zip(x["pair_scores"], y["pair_scores"])] == [1] * 4
    assert x["stats"][a] == y["stats"][a] and x["stats"][b] == y["stats"][b]


def test_turn_limit_counts_as_half():
    r = evaluate("beam3", "random", [5_000_000], max_turns=1, workers=1)
    assert r["score"] == 0.5 and r["unfinished"] == 1


def test_attack_sources_add_up():
    g = play_game(5_000_001, "attacker", "beam3", max_turns=200)
    for side in g["sides"]:
        assert sum(side["sources"].values()) == side["attack"]
        assert side["pieces"] == g["turns"]


def test_worker_count_does_not_change_result():
    seeds = range(5_000_000, 5_000_006)
    a = evaluate("classic", "random", seeds, max_turns=60, workers=1)
    b = evaluate("classic", "random", seeds, max_turns=60, workers=3)
    assert a == b


def test_seed_splits():
    assert SPLITS == {"train": 0, "validation": 5_000_000, "final": 10_000_000}
    assert split_seeds("validation", 3) == range(5_000_000, 5_000_003)
    with pytest.raises(ValueError):
        split_seeds("train", 5_000_001)
    with pytest.raises(ValueError):
        split_seeds("final", 10)  # must be confirmed explicitly


def test_bootstrap_uses_pairs():
    assert bootstrap_interval([0.5] * 20) == (0.5, 0.5)
    low, high = bootstrap_interval([0, 1] * 50)
    assert 0.35 < low < 0.45 and 0.55 < high < 0.65
