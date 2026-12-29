"""Paired evaluation: each piece sequence is played twice with the seats swapped."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from agents import make_agent
from engine.match import new_players, step_kernel
from engine.pieces import KINDS
from engine.rules import INFO_SIZE, SOURCES, load_rules

from .stats import bootstrap_interval

MAX_TURNS = 100_000  # only guards against endless games; matches normally play to a decision
SPLITS = {"train": 0, "validation": 5_000_000, "final": 10_000_000}


def split_seeds(split, count, confirm_final=False):
    start = SPLITS[split]
    if split == "final" and not confirm_final:
        raise ValueError("the final test seeds may be used only once; confirm explicitly")
    if split != "final" and start + count > start + 5_000_000:
        raise ValueError(f"{split}: seeds out of range")
    return range(start, start + count)


def play_game(seed, first, second, rules="tetrio", max_turns=MAX_TURNS):
    """Play one game and return both sides' scores and statistics."""
    rules = load_rules(rules)
    agents = [make_agent(name, rules) for name in (first, second)]
    for agent in agents:
        agent.reset(seed)
    players = new_players(seed)
    info = np.zeros((2, INFO_SIZE), dtype=np.int64)
    counts = [Counter(), Counter()]
    turns = 0
    while turns < max_turns and not players["dead"].any():
        b2b = players["b2b"].tolist()
        moves = np.stack([agents[s].choose(players, s) for s in (0, 1)])
        step_kernel(players, moves, rules.params, info)
        turns += 1
        for s, (kind, lines, spin, attack, sent, _, *sources) in enumerate(info.tolist()):
            c = counts[s]
            c["attack"] += attack
            c["sent"] += sent
            for name, amount in zip(SOURCES, sources):
                c["source_" + name] += amount
            if lines == 4:
                c["tetris"] += 1
            elif lines and spin:
                c[f"spin_{KINDS[kind]}{'mini' if spin == 1 else ''}{lines}"] += 1
            if lines == 4 or lines and spin:
                c["difficult"] += 1
                c["b2b_kept"] += b2b[s] > 0
                c["b2b_longest"] = max(c["b2b_longest"], b2b[s] + 1)
    dead = players["dead"].tolist()
    finished = any(dead)
    sides = []
    for s in (0, 1):
        c = counts[s]
        sides.append({
            "score": 0.5 + 0.5 * (dead[1 - s] - dead[s]),
            "pieces": int(players[s]["pieces"]),
            "lines": int(players[s]["lines"]),
            "attack": c["attack"],
            "sent": c["sent"],
            "sources": {n: c["source_" + n] for n in SOURCES},
            "tetris": c["tetris"],
            "spins": {k[5:]: v for k, v in sorted(c.items()) if k.startswith("spin_")},
            "difficult": c["difficult"],
            "b2b_kept": c["b2b_kept"],
            "b2b_longest": c["b2b_longest"],
        })
    return {"turns": turns, "finished": finished, "sides": sides}


def _pair(job):
    seed, a, b, rules, max_turns = job
    one = play_game(seed, a, b, rules, max_turns)
    two = play_game(seed, b, a, rules, max_turns)
    return one, two


def _summary(sides):
    pieces = max(1, sum(s["pieces"] for s in sides))
    attack = sum(s["attack"] for s in sides)
    spins = Counter()
    for s in sides:
        spins.update(s["spins"])
    difficult = sum(s["difficult"] for s in sides)
    return {
        "app": attack / pieces,
        "source_share": {n: sum(s["sources"][n] for s in sides) / max(1, attack) for n in SOURCES},
        "tetris_per_100": 100 * sum(s["tetris"] for s in sides) / pieces,
        "spins_per_100": {k: 100 * v / pieces for k, v in sorted(spins.items())},
        "spin_clears_per_100": 100 * sum(spins.values()) / pieces,
        "b2b_rate": sum(s["b2b_kept"] for s in sides) / max(1, difficult),
        "b2b_longest_mean": sum(s["b2b_longest"] for s in sides) / max(1, len(sides)),
        "b2b_longest_max": max(s["b2b_longest"] for s in sides),
    }


def evaluate(a, b, seeds, rules="tetrio", max_turns=MAX_TURNS, workers=1):
    """Score of a against b, its 95% interval, and statistics for both sides."""
    seeds = list(seeds)
    jobs = [(seed, a, b, rules, max_turns) for seed in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            pairs = list(pool.map(_pair, jobs, chunksize=max(1, len(jobs) // (workers * 4))))
    else:
        pairs = [_pair(job) for job in jobs]
    scores = [(one["sides"][0]["score"] + two["sides"][1]["score"]) / 2 for one, two in pairs]
    games = [g for pair in pairs for g in pair]
    return {
        "a": a, "b": b, "rules": rules, "max_turns": max_turns,
        "seeds": [seeds[0], seeds[-1]], "pairs": len(seeds), "games": len(games),
        "score": sum(scores) / len(scores),
        "interval": bootstrap_interval(scores),
        "unfinished": sum(not g["finished"] for g in games) / len(games),
        "mean_turns": sum(g["turns"] for g in games) / len(games),
        "stats": {
            a: _summary([one["sides"][0] for one, _ in pairs] + [two["sides"][1] for _, two in pairs]),
            b: _summary([one["sides"][1] for one, _ in pairs] + [two["sides"][0] for _, two in pairs]),
        },
        "pair_scores": scores,
    }
