"""Measure batch expansion speed (enumeration + features). Usage: uv run python tools/bench_expand.py"""

import time

import numpy as np

from agents.encode import COUNT, expand
from engine.match import new_players, step_kernel
from engine.rules import INFO_SIZE, load_rules


def main():
    params = load_rules("tetrio").params
    games = np.concatenate([new_players(s) for s in range(256)]).reshape(256, 2)
    rng, info = np.random.default_rng(0), np.zeros((2, INFO_SIZE), dtype=np.int64)
    spent = moves_seen = 0
    for turn in range(16):
        start = time.perf_counter()
        offsets, moves, _, _ = expand(games.reshape(-1), params)
        if turn:
            spent += time.perf_counter() - start
            moves_seen += len(moves)
        for g in range(256):
            pick = [offsets[2 * g + s] + rng.integers(offsets[2 * g + s + 1] - offsets[2 * g + s]) for s in (0, 1)]
            if not games[g]["dead"].any():
                step_kernel(games[g], moves[pick], params, info)
                if games[g]["dead"].any():
                    games[g] = new_players(1000 + g + 256 * turn)
    print(f"{COUNT} features, {15 * 512 / spent:,.0f} pieces/s, {moves_seen / spent:,.0f} candidates/s")


if __name__ == "__main__":
    main()
