"""Self-play training: afterstate values with TD(lambda)."""

import copy
import json
import subprocess
import time
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from numba import njit, prange
from torch import nn

from agents.encode import BASE, COUNT, WHOLE, expand
from agents.net import save_model
from agents.search import search_many
from engine.board import WIDTH
from engine.match import PLAYER, new_players, step_kernel
from engine.rules import INFO_SIZE, load_rules

from .starts import endanger, prime
from .targets import FINISHED, RUNNING, TRUNCATED, td_targets

ROOT = Path(__file__).resolve().parents[2]
SEEDS_PER_RUN = 1_000_000  # training seeds must stay below 5,000,000


def load_train_config(name):
    with open(ROOT / "configs" / "train" / f"{name}.toml", "rb") as f:
        return tomllib.load(f)


def make_net(inputs, hidden):
    sizes, layers = [inputs, *hidden], []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    last = nn.Linear(sizes[-1], 1)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


def net_layers(net):
    return [(m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy()) for m in net if isinstance(m, nn.Linear)]


@njit(cache=True)
def _best(scores, offsets):
    out = np.empty(len(offsets) - 1, dtype=np.int64)
    for s in range(len(out)):
        best = offsets[s]
        for i in range(offsets[s] + 1, offsets[s + 1]):
            if scores[i] > scores[best]:
                best = i
        out[s] = best
    return out


@njit(cache=True, parallel=True)
def _step_all(players, moves, params, info):
    for g in prange(len(players)):
        step_kernel(players[g], moves[g], params, info[g])


class Trainer:
    def __init__(self, config, seed):
        if not 0 <= seed < 5:
            raise ValueError("the training seed must be 0-4, otherwise it would reach the validation seeds")
        self.config, self.seed = config, seed
        self.rules = load_rules(config["rules"])
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(config.get("device", "cpu"))
        self.inputs = WHOLE if config.get("whole_board", False) else BASE
        if config.get("see_opponent", False):
            self.inputs = COUNT  # includes the whole board
        self.net = make_net(self.inputs, config["hidden"]).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config["lr_start"])
        self.loss = nn.SmoothL1Loss(beta=config["huber_beta"])
        self.pool = []
        self.pieces = self.updates = self.started = 0
        n = config["games"]
        self.players = np.zeros((n, 2), dtype=PLAYER)
        self.turns = np.zeros(n, dtype=np.int64)
        # rival[g]: -1 for self-play, otherwise the snapshot index; guest[g] is the snapshot's seat
        self.rival = np.full(n, -1)
        self.guest = np.zeros(n, dtype=np.int64)
        self.primed = np.zeros(n, dtype=bool)  # games started from a practice board; excluded from statistics
        self.primed_share = config.get("primed_start", 0)
        self.danger_share = config.get("danger_start", 0)
        for g in range(n):
            self._new_game(g)

    def _next_seed(self):
        if self.started >= SEEDS_PER_RUN:
            raise RuntimeError("this run has used up its seeds")
        self.started += 1
        return self.seed * SEEDS_PER_RUN + self.started - 1

    def _new_game(self, g):
        self.players[g] = new_players(self._next_seed())
        if self.config.get("separate_seeds", False):
            self.players[g, 1] = new_players(self._next_seed())[1]
        self.primed[g] = self.rng.random() < self.primed_share
        if self.primed[g]:
            for player in self.players[g]:
                prime(player, self.rng, self.rules.params.opener, self.config["primed_triple"])
        elif self.danger_share and self.rng.random() < self.danger_share / (1 - self.primed_share):
            self.primed[g] = True
            endanger(self.players[g], self.rng, self.rules.params.opener)
        self.turns[g] = 0
        self.rival[g] = -1
        if self.pool and self.rng.random() < self.config["snapshot_games"]:
            self.rival[g] = self.rng.integers(len(self.pool))
            self.guest[g] = self.rng.integers(2)

    def _progress(self, total):
        return min(1.0, self.pieces / total)

    def _between(self, name, total):
        a, b = self.config[name + "_start"], self.config[name + "_end"]
        return a + (b - a) * self._progress(total)

    @torch.no_grad()
    def _values(self, features, offsets):
        """Score each seat with its own network."""
        owner = np.full(2 * len(self.rival), -1)
        games = np.flatnonzero(self.rival >= 0)
        owner[2 * games + self.guest[games]] = self.rival[games]
        x = torch.from_numpy(features).to(self.device)
        if (owner < 0).all():
            return self.net(x)[:, 0].cpu().numpy(), owner
        per_move = np.repeat(owner, np.diff(offsets))
        values = np.empty(len(features), dtype=np.float32)
        for who in np.unique(owner):
            index = np.flatnonzero(per_move == who)
            net = self.net if who < 0 else self.pool[who]
            values[index] = net(x[torch.from_numpy(index).to(self.device)])[:, 0].cpu().numpy()
        return values, owner

    def collect(self, total, stats):
        c = self.config
        n, length = c["games"], c["rollout"]
        kept = np.empty((length, n, 2, self.inputs), dtype=np.float32)
        values = np.empty((length, n, 2), dtype=np.float32)
        rewards = np.empty((length, n, 2), dtype=np.float32)
        outcomes = np.zeros((length, n, 2), dtype=np.float32)
        status = np.full((length, n), RUNNING)
        mine = np.empty((length, n, 2), dtype=bool)
        info = np.zeros((n, 2, INFO_SIZE), dtype=np.int64)
        explore = self._between("explore", total)
        if self.primed_share:  # practice boards fade linearly, reaching zero at primed_until
            self.primed_share = max(0.0, c["primed_start"] * (1 - self._progress(total) / c["primed_until"]))
        if self.danger_share:
            self.danger_share = max(0.0, c["danger_start"] * (1 - self._progress(total) / c["danger_until"]))
        for t in range(length):
            offsets, moves, attack, features = expand(self.players.reshape(-1), self.rules.params)
            features = features[:, :self.inputs]
            v, owner = self._values(features, offsets)
            if c.get("search_depth", 1) > 1:
                holes = self.rng.integers(0, WIDTH, (2 * n, c["search_depth"]))
                pick = offsets[:-1] + search_many(
                    self.players.reshape(-1), self.rules.params, lambda x, at: self._values(x[:, :self.inputs], at)[0],
                    c["attack_reward"], c["gamma"], c["search_depth"], c["search_beam"], holes)
            else:
                pick = _best(c["attack_reward"] * attack + v, offsets)
            wander = (self.rng.random(2 * n) < explore) & (owner < 0)
            for s in np.flatnonzero(wander):
                pick[s] = self.rng.integers(offsets[s], offsets[s + 1])
            kept[t] = features[pick].reshape(n, 2, self.inputs)
            values[t] = v[pick].reshape(n, 2)
            mine[t] = (owner < 0).reshape(n, 2)
            streak = self.players["b2b"].copy()
            _step_all(self.players, moves[pick].reshape(n, 2, 5), self.rules.params, info)
            rewards[t] = c["attack_reward"] * info[:, :, 3]
            self.turns += 1
            self.pieces += 2 * n
            counted = mine[t] & ~self.primed[:, None]
            self._count(stats, info[counted], streak[counted])
            dead = self.players["dead"]
            finished = dead.any(axis=1)
            status[t][self.turns >= c["max_turns"]] = TRUNCATED
            status[t][finished] = FINISHED
            outcomes[t] = c["win_reward"] * (dead[:, ::-1] - dead)
            for g in np.flatnonzero(status[t] != RUNNING):
                if not self.primed[g]:
                    stats["games"] += 1
                    stats["turns"] += int(self.turns[g])
                    stats["truncated"] += int(status[t][g] == TRUNCATED)
                self._new_game(g)
        targets, usable = td_targets(rewards, values, status, outcomes, c["gamma"], c["lam"])
        usable &= mine
        return kept[usable], targets[usable]

    @staticmethod
    def _count(stats, info, streak):
        lines, spin = info[:, 1], info[:, 2]
        tricky = (lines == 4) | ((lines > 0) & (spin > 0))
        stats["pieces"] += len(info)
        stats["attack"] += int(info[:, 3].sum())
        stats["lines"] += int(lines.sum())
        stats["tetris"] += int((lines == 4).sum())
        spun = (lines > 0) & (lines < 4) & (spin > 0)
        stats["spin"] += int(spun.sum())
        stats["tspin"] += int((spun & (info[:, 0] == 2) & (spin == 2)).sum())
        stats["tricky_lines"] += int(lines[tricky].sum())
        stats["tricky"] += int(tricky.sum())
        stats["b2b_kept"] += int((streak[tricky] > 0).sum())
        if tricky.any():
            stats["b2b_longest"] = max(stats["b2b_longest"], int(streak[tricky].max()) + 1)

    def update(self, total):
        """Collect one batch, update the network, and return statistics."""
        c = self.config
        stats = Counter()
        x, y = self.collect(total, stats)
        lr = self._between("lr", total)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        x, y = torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)
        losses = []
        for _ in range(c["epochs"]):
            for index in torch.from_numpy(self.rng.permutation(len(x))).to(self.device).split(c["minibatch"]):
                loss = self.loss(self.net(x[index])[:, 0], y[index])
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c["grad_clip"], error_if_nonfinite=True)
                self.optimizer.step()
                losses.append(loss.detach())
        self.updates += 1
        if self.updates % c["snapshot_every"] == 0:
            self._snapshot()
        n = max(1, stats["pieces"])
        return {
            "update": self.updates, "pieces": self.pieces, "loss": float(np.mean(torch.stack(losses).tolist())), "lr": lr,
            "app": stats["attack"] / n, "tetris_per_100": 100 * stats["tetris"] / n,
            "spins_per_100": 100 * stats["spin"] / n, "tspins_per_100": 100 * stats["tspin"] / n,
            "tricky_line_share": stats["tricky_lines"] / max(1, stats["lines"]),
            "b2b_rate": stats["b2b_kept"] / max(1, stats["tricky"]),
            "b2b_longest": stats["b2b_longest"], "games": stats["games"],
            "mean_turns": stats["turns"] / max(1, stats["games"]),
            "truncated": stats["truncated"] / max(1, stats["games"]),
            "primed_share": self.primed_share, "danger_share": self.danger_share,
        }

    def _snapshot(self):
        frozen = copy.deepcopy(self.net).requires_grad_(False)
        if len(self.pool) < self.config["snapshot_pool"]:
            self.pool.append(frozen)
        else:  # replace the oldest; its running games continue with the new snapshot
            self.pool[(self.updates // self.config["snapshot_every"] - 1) % len(self.pool)] = frozen

    def save_model(self, path):
        save_model(path, net_layers(self.net), self.config["attack_reward"],
                   {"pieces": self.pieces, "seed": self.seed, "rules": self.rules.name})

    def state(self):
        return {
            "net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
            "pool": [m.state_dict() for m in self.pool],
            "rng": self.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "pieces": self.pieces, "updates": self.updates, "started": self.started,
            "players": self.players.tobytes(), "turns": self.turns.tolist(),
            "rival": self.rival.tolist(), "guest": self.guest.tolist(),
            "primed": self.primed.tolist(), "primed_share": self.primed_share,
            "danger_share": self.danger_share,
        }

    def restore(self, state):
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.pool = []
        for weights in state["pool"]:
            net = make_net(self.inputs, self.config["hidden"]).to(self.device).requires_grad_(False)
            net.load_state_dict(weights)
            self.pool.append(net)
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        self.primed_share = state["primed_share"]
        self.danger_share = state.get("danger_share", 0)
        self.pieces, self.updates, self.started = state["pieces"], state["updates"], state["started"]
        self.players = np.frombuffer(state["players"], dtype=PLAYER).reshape(-1, 2).copy()
        self.turns, self.rival, self.guest = (np.array(state[k]) for k in ("turns", "rival", "guest"))
        self.primed = np.array(state["primed"], dtype=bool)


def git_commit():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain") else "")


def run(directory, config=None, seed=0, total=3_000_000, resume=False, stop_after=None, quiet=False,
        extend=0, parent=None):
    """Train up to total pieces. Writes config.json, log.jsonl, state.pt, and models/.

    extend: extra pieces when resuming. Schedules such as the learning rate still use the original total and then stay at their final value.
    parent: run directory whose network and optimizer to start from. Its pieces are not counted.
    """
    directory = Path(directory)
    if resume:
        saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        config, seed, total = saved["config"], saved["seed"], saved["pieces"]
        schedule = saved.get("schedule", total)
        if extend:
            total += extend
            saved |= {"pieces": total, "schedule": schedule}
            saved["extended"] = saved.get("extended", []) + [{"pieces": extend, "commit": git_commit()}]
            (directory / "config.json").write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
        trainer = Trainer(config, seed)
        trainer.restore(torch.load(directory / "state.pt", weights_only=True, map_location="cpu"))
        log = (directory / "log.jsonl").read_text(encoding="utf-8").splitlines()
        kept = [row for row in log if json.loads(row)["update"] <= trainer.updates]
        (directory / "log.jsonl").write_text("".join(r + "\n" for r in kept), encoding="utf-8")
    else:
        if extend:
            raise ValueError("extend requires resume")
        schedule = total
        if (directory / "config.json").exists():
            raise FileExistsError(f"{directory} already holds a run; choose another name or use --resume")
        (directory / "models").mkdir(parents=True, exist_ok=True)
        info = {"config": config, "seed": seed, "pieces": total, "commit": git_commit()}
        if parent:
            info["parent"] = str(parent)
        (directory / "config.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
        trainer = Trainer(config, seed)
        if parent:
            state = torch.load(Path(parent) / "state.pt", weights_only=True, map_location="cpu")
            trainer.net.load_state_dict(state["net"])
            trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.save_model(directory / "models" / f"{0:010d}.npz")
    marks = [m for m in config["milestones"] if trainer.pieces < m < total]
    start, begin = time.perf_counter(), trainer.pieces
    with open(directory / "log.jsonl", "a", encoding="utf-8") as log:
        while trainer.pieces < total:
            row = trainer.update(schedule)
            log.write(json.dumps(row) + "\n")
            log.flush()
            while marks and trainer.pieces >= marks[0]:
                marks.pop(0)
                trainer.save_model(directory / "models" / f"{trainer.pieces:010d}.npz")
            stopping = stop_after is not None and trainer.updates >= stop_after
            if trainer.updates % 50 == 0 or trainer.pieces >= total or stopping:
                temporary = directory / "state.tmp"
                torch.save(trainer.state(), temporary)
                temporary.replace(directory / "state.pt")
                if not quiet:
                    speed = (trainer.pieces - begin) / (time.perf_counter() - start) * 60
                    print(f"{trainer.pieces:>11,} pieces  APP {row['app']:.3f}  Tetris {row['tetris_per_100']:.1f}  "
                          f"spin {row['spins_per_100']:.1f}  difficult lines {row['tricky_line_share']:.0%}  "
                          f"longest B2B {row['b2b_longest']}  turns {row['mean_turns']:.0f}  "
                          f"{speed:,.0f} pieces/min", flush=True)
            if stopping:
                return trainer
    trainer.save_model(directory / "models" / f"{trainer.pieces:010d}.npz")
    return trainer
