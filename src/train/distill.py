"""Teach a value network what the same network finds by looking ahead.

A fixed teacher, the starting network with search, grades several placements of the same position, bad ones included.
The student starts from the same network and learns to give those grades without searching.

Usage:
  uv run python -m train.distill label DATA MODEL --shards 6     grade positions; finished shards are kept and skipped
  uv run python -m train.distill fit DATA MODEL OUTPUT --lr 1e-4 train on all shards but the last, which is held out
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from agents.encode import expand
from agents.net import Model, save_model
from agents.search import grade_many
from engine.board import WIDTH
from engine.match import PLAYER, new_players
from engine.rules import INFO_SIZE, load_rules

from .starts import endanger
from .trainer import _best, _step_all, git_commit, load_train_config, make_net, net_layers

FIRST_SEED = 3_000_000  # self-play training uses 0-999,999 and validation starts at 5,000,000
SEEDS_PER_SHARD = 20_000


def load_net(path, device):
    model = Model(path)
    net = make_net(model.inputs, [len(b) for _, b in model.layers[:-1]])
    with torch.no_grad():
        for layer, (w, b) in zip([m for m in net if isinstance(m, nn.Linear)], model.layers):
            layer.weight.copy_(torch.from_numpy(w.T.copy()))
            layer.bias.copy_(torch.from_numpy(b.copy()))
    return net.to(device), model


def choose_candidates(scores, top, other, rng):
    """The best placements and some random others. Needs at least top + other scores."""
    order = np.argsort(-scores, kind="stable")
    return np.concatenate([order[:top], rng.choice(order[top:], other, replace=False)])


class Examiner:
    """Plays games with the starting network and grades placements from them."""

    def __init__(self, config, path, shard, device):
        self.config, self.rules = config, load_rules(config["rules"])
        self.device = torch.device(device)
        self.net, self.model = load_net(path, self.device)
        self.reward, self.gamma = self.model.meta["attack_reward"], self.model.meta.get("gamma", 0.98)
        self.rng = np.random.default_rng([7, shard])
        self.seed, self.last_seed = FIRST_SEED + shard * SEEDS_PER_SHARD, FIRST_SEED + (shard + 1) * SEEDS_PER_SHARD
        if self.last_seed > 5_000_000:
            raise ValueError("the shard would reach the validation seeds")
        self.players = np.zeros((config["games"], 2), dtype=PLAYER)
        self.turns = np.zeros(config["games"], dtype=np.int64)
        self.danger = np.zeros(config["games"], dtype=bool)
        for g in range(config["games"]):
            self._new_game(g)

    def _new_game(self, g):
        if self.seed + 2 > self.last_seed:
            raise RuntimeError("this shard has used up its seeds")
        self.players[g] = new_players(self.seed)
        self.players[g, 1] = new_players(self.seed + 1)[1]  # its own pieces and garbage holes
        self.seed += 2
        self.turns[g] = 0
        self.danger[g] = self.rng.random() < self.config["danger"]
        if self.danger[g]:
            endanger(self.players[g], self.rng, self.rules.params.opener)

    @torch.no_grad()
    def value(self, x, _=None):
        parts = [self.net(torch.from_numpy(part).to(self.device))[:, 0].cpu().numpy()
                 for part in np.array_split(x[:, :self.model.inputs], len(x) // 100_000 + 1)]
        return np.concatenate(parts)

    def turn(self, ask):
        """Play one turn everywhere. With ask, first grade placements of some players and return the answers."""
        c, seats = self.config, 2 * len(self.players)
        flat = self.players.reshape(-1)
        offsets, moves, attack, x = expand(flat, self.rules.params)
        v = self.value(x)
        scores = self.reward * attack + v
        answer = self._grade(flat, offsets, attack, x, v, scores) if ask else None
        pick = _best(scores.astype(np.float64), offsets)
        for s in np.flatnonzero(self.rng.random(seats) < c["explore"]):
            pick[s] = self.rng.integers(offsets[s], offsets[s + 1])
        info = np.zeros((len(self.players), 2, INFO_SIZE), dtype=np.int64)
        _step_all(self.players, moves[pick].reshape(-1, 2, 5), self.rules.params, info)
        self.turns += 1
        for g in np.flatnonzero(self.players["dead"].any(axis=1) | (self.turns >= c["max_turns"])):
            self._new_game(g)
        return answer

    def _grade(self, flat, offsets, attack, x, v, scores):
        c = self.config
        count = c["top"] + c["other"]
        able = np.flatnonzero(np.diff(offsets) >= count)
        asked = self.rng.choice(able, min(c["seats"], len(able)), replace=False)
        picks = np.stack([choose_candidates(scores[offsets[s]:offsets[s + 1]], c["top"], c["other"], self.rng)
                          for s in asked])
        pairs = np.repeat(np.stack([asked, asked ^ 1], axis=1), count, axis=0).reshape(-1)
        # placements of one position share the guessed garbage holes, so their grades can be compared
        holes = np.repeat(self.rng.integers(0, WIDTH, (len(asked), c["depth"])), 2 * count, axis=0)
        grades = grade_many(flat[pairs], picks.reshape(-1), self.rules.params, self.value, self.reward, self.gamma,
                            c["depth"], c["beam"], holes)
        at = offsets[asked][:, None] + picks
        return {"x": x[at][:, :, :self.model.inputs], "reward": (self.reward * attack[at]).astype(np.float32),
                "before": v[at].astype(np.float32), "grade": grades.reshape(at.shape).astype(np.float32),
                "danger": self.danger[asked // 2]}


def label(directory, path, config, shards, positions, device):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    note = {"config": config, "teacher": str(path), "positions": positions}
    if (directory / "config.json").exists():
        old = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if {k: old[k] for k in note} != note:
            raise ValueError(f"{directory} was made with other settings")
    else:
        (directory / "config.json").write_text(json.dumps(note | {"commit": git_commit()}, indent=1), encoding="utf-8")
    for shard in range(shards):
        target = directory / f"{shard:03d}.npz"
        if target.exists():
            continue
        start, examiner = time.perf_counter(), Examiner(config, path, shard, device)
        for _ in range(config["warm_up"]):
            examiner.turn(False)
        answers, done, t = [], 0, 0
        while done < positions:
            answer = examiner.turn(t % config["every"] == 0)
            t += 1
            if answer:
                answers.append(answer)
                done += len(answer["x"])
        temporary = directory / "unfinished.tmp"
        with open(temporary, "wb") as f:
            np.savez_compressed(f, **{k: np.concatenate([a[k] for a in answers])[:positions] for k in answers[0]})
        temporary.replace(target)
        print(f"shard {shard}: {positions:,} positions in {time.perf_counter() - start:.0f} s", flush=True)


def load_shards(paths):
    data = [np.load(p) for p in paths]
    return {k: torch.from_numpy(np.concatenate([d[k] for d in data])) for k in data[0].files}


def loss_of(values, grades, ranking, beta):
    """Error of the values plus the error of their differences within a position, which decide the placement."""
    error = values - grades
    zero = torch.zeros_like(error)
    centered = error - error.mean(dim=1, keepdim=True)
    return (nn.functional.smooth_l1_loss(error, zero, beta=beta)
            + ranking * nn.functional.smooth_l1_loss(centered, zero, beta=beta))


@torch.no_grad()
def examine(net, data, device, chunk=4096):
    """Held-out measures. regret is how much grade is lost by following the network instead of the teacher."""
    v = torch.cat([net(x.to(device))[..., 0].cpu() for x in data["x"].split(chunk)])
    truth, score = data["reward"] + data["grade"], data["reward"] + v
    regret = truth.max(dim=1).values - truth.gather(1, score.argmax(dim=1, keepdim=True))[:, 0]
    error = v - data["grade"]
    centered = error - error.mean(dim=1, keepdim=True)
    danger = data["danger"]
    return {"regret": regret.mean().item(), "regret_danger": regret[danger].mean().item() if danger.any() else 0.0,
            "agree": (regret <= 1e-6).float().mean().item(), "error": error.square().mean().sqrt().item(),
            "difference_error": centered.square().mean().sqrt().item()}


def fit(directory, path, output, config, seed, device):
    """Train and save the epoch with the lowest held-out regret. Returns the rows of the log, epoch 0 = before training."""
    torch.manual_seed(seed)
    device, shards = torch.device(device), sorted(Path(directory).glob("[0-9]*.npz"))
    if len(shards) < 2:
        raise ValueError("needs at least two shards: the last one is held out")
    train, held = load_shards(shards[:-1]), load_shards(shards[-1:])
    net, model = load_net(path, device)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"epoch": 0, **examine(net, held, device)}]
    with torch.no_grad():  # looking ahead raises every grade by about the same amount; start from there
        net[-1].bias += (train["grade"] - train["before"]).mean().item()
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    size, batch = len(train["x"]), config["minibatch"]
    total, step = config["epochs"] * -(-size // batch), 0
    best = rows[0]["regret"]
    for epoch in range(1, config["epochs"] + 1):
        losses = []
        for index in torch.randperm(size).split(batch):
            for group in optimizer.param_groups:
                group["lr"] = config["lr"] + (config["lr_end"] - config["lr"]) * step / total
            values = net(train["x"][index].to(device))[..., 0]
            loss = loss_of(values, train["grade"][index].to(device), config["ranking"], config["huber_beta"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), config["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
            step += 1
        rows.append({"epoch": epoch, "loss": torch.stack(losses).mean().item(), **examine(net, held, device)})
        if rows[-1]["regret"] < best:
            best = rows[-1]["regret"]
            save_model(output, net_layers(net), model.meta["attack_reward"],
                       {**{k: v for k, v in model.meta.items() if k not in ("attack_reward", "features")},
                        "teacher": str(path), "epoch": epoch})
    output.with_suffix(".json").write_text(
        json.dumps({"config": config, "seed": seed, "data": str(directory), "start": str(path),
                    "commit": git_commit(), "positions": size, "log": rows}, indent=1), encoding="utf-8")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="distill")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    commands = p.add_subparsers(dest="command", required=True)
    a = commands.add_parser("label")
    a.add_argument("data")
    a.add_argument("model")
    a.add_argument("--shards", type=int, default=6)
    a.add_argument("--positions", type=int, default=10_000, help="positions per shard")
    b = commands.add_parser("fit")
    b.add_argument("data")
    b.add_argument("model")
    b.add_argument("output")
    b.add_argument("--lr", type=float)
    b.add_argument("--epochs", type=int)
    b.add_argument("--ranking", type=float)
    b.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    config = load_train_config(args.config)
    if args.command == "label":
        label(args.data, args.model, config, args.shards, args.positions, args.device)
        return
    config |= {k: getattr(args, k) for k in ("lr", "epochs", "ranking") if getattr(args, k) is not None}
    for row in fit(args.data, args.model, args.output, config, args.seed, args.device):
        print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
