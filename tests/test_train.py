import json
from collections import Counter

import numpy as np
import pytest
import torch

from agents import make_agent
from agents.encode import BASE, COUNT, expand
from engine.board import FULL_ROW
from engine.match import new_players
from engine.pieces import CELLS, T
from engine.placements import FULL, enumerate_piece
from train.starts import triple_board, tspin_board
from train.targets import FINISHED, RUNNING, TRUNCATED, td_targets
from train.trainer import Trainer, load_train_config, run

SMALL = {**load_train_config("default"), "games": 6, "rollout": 12, "hidden": [16], "minibatch": 32,
         "snapshot_every": 2, "snapshot_pool": 2, "snapshot_games": 0.5, "max_turns": 30}


GPU = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))


def one(values):
    return np.array(values, dtype=np.float32).reshape(-1, 1, 1).repeat(2, axis=2)


def test_targets_by_hand():
    g, lam = 0.9, 0.5
    r, v = one([9, 1, 2]), one([10, 20, 30])
    status = np.array([[RUNNING], [RUNNING], [FINISHED]])
    out = np.zeros((3, 1, 2), dtype=np.float32)
    out[2] = [1, -1]
    y, ok = td_targets(r, v, status, out, g, lam)
    assert ok.all()
    for side, end in ((0, 1), (1, -1)):
        g1 = g * (2 + 0.5 * 30 + 0.5 * end)
        g0 = g * (1 + 0.5 * 20 + 0.5 * g1)
        assert y[:, 0, side] == pytest.approx([g0, g1, end])


def test_truncation_and_rollout_end_are_not_trained():
    r, v = one([0, 0, 5, 0]), one([1, 2, 3, 4])
    status = np.array([[RUNNING], [TRUNCATED], [RUNNING], [RUNNING]])
    y, ok = td_targets(r, v, status, np.zeros((4, 1, 2), np.float32), 1.0, 1.0)
    assert ok[:, 0, 0].tolist() == [True, False, True, False]
    assert y[0, 0, 0] == 2  # bootstraps with V at the truncation; the next game's 5 must not leak back
    assert y[2, 0, 0] == 4


def test_initial_value_is_zero():
    t = Trainer(SMALL, 0)
    assert (t.net(torch.randn(5, t.net[0].in_features)) == 0).all()


def test_seed_range_is_guarded():
    with pytest.raises(ValueError):
        Trainer(SMALL, 5)


@pytest.mark.parametrize("device", ("cpu", GPU))
def test_resume_is_bit_identical(tmp_path, device):
    SMALL = {**globals()["SMALL"], "device": device, "whole_board": device == "cuda"}
    total = 6 * 2 * 12 * 6
    a = run(tmp_path / "a", SMALL, 1, total, quiet=True)
    run(tmp_path / "b", SMALL, 1, total, stop_after=3, quiet=True)
    b = run(tmp_path / "b", resume=True, quiet=True)
    assert a.pieces == b.pieces == total
    for x, y in zip(a.net.parameters(), b.net.parameters()):
        assert torch.equal(x, y)
    assert a.players.tobytes() == b.players.tobytes()
    assert (tmp_path / "a/log.jsonl").read_text() == (tmp_path / "b/log.jsonl").read_text()
    saved = json.loads((tmp_path / "a/config.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 1 and saved["config"] == SMALL and saved["commit"]
    with pytest.raises(FileExistsError):
        run(tmp_path / "a", SMALL, 1, total)


def test_extend_continues_with_final_schedule(tmp_path):
    batch = 6 * 2 * 12
    first = run(tmp_path / "a", SMALL, 1, 4 * batch, quiet=True)
    run(tmp_path / "a", resume=True, extend=3 * batch, stop_after=5, quiet=True)
    done = run(tmp_path / "a", resume=True, quiet=True)  # an interrupted extension can be resumed too
    assert first.pieces == 4 * batch and done.pieces == 7 * batch
    rows = [json.loads(r) for r in (tmp_path / "a/log.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == list(range(1, 8))
    assert all(r["lr"] == pytest.approx(SMALL["lr_end"]) and r["primed_share"] == 0 for r in rows[4:])
    assert {f"{4 * batch:010d}.npz", f"{7 * batch:010d}.npz"} <= {p.name for p in (tmp_path / "a/models").iterdir()}
    with pytest.raises(ValueError):
        run(tmp_path / "b", SMALL, 1, batch, extend=batch, quiet=True)


@pytest.mark.parametrize("whole_board", (False, True))
@pytest.mark.parametrize("device", ("cpu", GPU))
def test_exported_agent_matches_training_network(tmp_path, whole_board, device):
    t = Trainer({**SMALL, "whole_board": whole_board, "device": device, "snapshot_every": 1}, 2)
    assert t.net[0].in_features == (COUNT if whole_board else BASE)
    for _ in range(3):
        t.update(10_000)
    t.save_model(tmp_path / "m.npz")
    agent = make_agent(f"net:{tmp_path / 'm.npz'}")
    for seed in range(5):
        players = new_players(seed)
        offsets, moves, attack, x = expand(players, t.rules.params)
        with torch.no_grad():
            x = torch.from_numpy(x[:, :t.inputs]).to(device)
            scores = 0.05 * attack + t.net(x)[:, 0].cpu().numpy()
        assert agent.choose(players, 0).tolist() == moves[np.argmax(scores[:offsets[1]])].tolist()


def test_self_play_sides_do_not_mirror_each_other():
    def mirrored(separate):
        t = Trainer({**SMALL, "separate_seeds": separate, "explore_start": 0.0, "primed_start": 0}, 0)
        for _ in range(3):
            t.update(10_000)
        assert t.started < 1_000_000
        return (t.players["board"][:, 0] == t.players["board"][:, 1]).all()

    assert mirrored(False)  # without exploration and with shared seeds, both sides are identical
    assert not mirrored(True)


def test_snapshot_side_is_not_trained():
    def samples(fraction):
        t = Trainer({**SMALL, "snapshot_games": fraction}, 3)
        t._snapshot()
        for g in range(6):
            t._new_game(g)
        assert ((t.rival >= 0) == (fraction == 1)).all()
        return len(t.collect(10_000, Counter())[0])

    # each seat's last step is not trained, every other step gives one sample; the snapshot's side gives none
    assert samples(0) == 2 * samples(1) > 0


def tspin_lines(b):
    """Most lines cleared by any reachable full T-spin."""
    best = 0
    for rot, x, y, spin in enumerate_piece(b, T, 2).tolist():
        c = b.copy()
        for dx, dy in CELLS[T, rot].tolist():
            c[y + dy] |= 1 << (x + dx)
        if spin == FULL:
            best = max(best, int((c == FULL_ROW).sum()))
    return best


@pytest.mark.parametrize("make,lines", ((tspin_board, 2), (triple_board, 3)))
def test_practice_boards(make, lines):
    rng = np.random.default_rng(0)
    for _ in range(300):
        b, g_rows = make(rng, True)
        assert tspin_lines(b) == lines and not (b == FULL_ROW).any()
        assert b[9:].sum() == 0  # must not start close to topping out
    unready = [make(rng, False)[0] for _ in range(300)]
    assert not any((b == FULL_ROW).any() for b in unready)
    assert all(tspin_lines(b) < lines for b in unready)


def test_primed_games_are_used_but_not_counted():
    t = Trainer({**SMALL, "primed_start": 1.0}, 0)
    assert t.primed.all() and (t.players["board"][:, :, 0] != 0).all()
    assert (t.players["pieces"] == t.rules.params.opener).all() and len(set(t.players["b2b"].ravel())) > 2
    stats = Counter()
    x, _ = t.collect(10_000, stats)
    assert len(x) and stats["pieces"] == stats["games"] == 0
    t = Trainer({**SMALL, "primed_start": 0}, 0)
    assert not t.primed.any() and (t.players["board"] == 0).all()


def test_practice_boards_fade_out(tmp_path):
    total = 6 * 2 * 12 * 10
    t = Trainer({**SMALL, "primed_start": 0.8}, 0)
    shares = [t.update(total)["primed_share"] for _ in range(10)]
    assert shares == pytest.approx([0.8 * max(0, 1 - i / 5) for i in range(10)])
    for g in range(6):
        t._new_game(g)
    assert not t.primed.any()
