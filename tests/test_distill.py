import numpy as np
import pytest
import torch

from agents.encode import WHOLE
from agents.net import Model, save_model
from train import distill
from train.trainer import load_train_config

SMALL = {**load_train_config("distill"), "games": 6, "seats": 4, "warm_up": 3, "every": 2, "depth": 3, "beam": 4,
         "danger": 0.5, "epochs": 6, "minibatch": 8, "lr": 1e-3}


@pytest.fixture
def model(tmp_path):
    rng = np.random.default_rng(3)
    layers = [(rng.normal(0, 0.1, (WHOLE, 16)), np.zeros(16)), (rng.normal(0, 0.1, (16, 1)), np.zeros(1))]
    save_model(tmp_path / "m.npz", layers, 0.05, {"rules": "tetrio"})
    return tmp_path / "m.npz"


def test_loaded_network_gives_the_same_values(model):
    net, plain = distill.load_net(model, "cpu")
    x = np.random.default_rng(0).random((20, WHOLE), dtype=np.float32)
    assert net(torch.from_numpy(x))[:, 0].detach().numpy() == pytest.approx(plain.value(x), abs=1e-5)


def test_candidates_are_the_best_and_distinct_others():
    rng, scores = np.random.default_rng(0), np.random.default_rng(1).random(30)
    for _ in range(20):
        found = distill.choose_candidates(scores, 4, 2, rng)
        assert found[:4].tolist() == np.argsort(-scores)[:4].tolist() and len(set(found.tolist())) == 6


def test_labels_can_be_resumed_and_shards_differ(tmp_path, model):
    distill.label(tmp_path / "a", model, SMALL, 2, 12, "cpu")
    distill.label(tmp_path / "b", model, SMALL, 1, 12, "cpu")
    distill.label(tmp_path / "b", model, SMALL, 2, 12, "cpu")
    a, b = (distill.load_shards(sorted((tmp_path / d).glob("0*.npz"))) for d in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert a["x"].shape == (24, 6, WHOLE) and not torch.equal(a["x"][:12], a["x"][12:])
    values = Model(model).value(a["x"].numpy().reshape(-1, WHOLE)).reshape(24, 6)
    assert a["before"].numpy() == pytest.approx(values, abs=1e-5)
    with pytest.raises(ValueError):
        distill.label(tmp_path / "a", model, {**SMALL, "beam": 5}, 2, 12, "cpu")


def test_fit_learns_the_grades_and_keeps_the_best_epoch(tmp_path, model):
    distill.label(tmp_path / "d", model, SMALL, 3, 60, "cpu")
    rows = distill.fit(tmp_path / "d", model, tmp_path / "out.npz", {**SMALL, "epochs": 15}, 0, "cpu")
    assert rows[-1]["loss"] < rows[1]["loss"]
    best = min(rows, key=lambda r: r["regret"])
    if best["epoch"]:
        assert Model(tmp_path / "out.npz").meta["epoch"] == best["epoch"]
    else:
        assert not (tmp_path / "out.npz").exists()
