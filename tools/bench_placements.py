"""Measure placement enumeration speed (single thread). Usage: uv run python tools/bench_placements.py"""

import random
import time

from engine.match import Match
from engine.placements import enumerate_turn


def main():
    rng, states = random.Random(0), []
    for seed in range(60):
        m = Match(seed)
        while m.result is None and len(m.moves) < 60:
            for s in (0, 1):
                p = m.players[s]
                states.append((p["board"].copy(), int(p["queue"][0]), int(p["hold"]), int(p["queue"][1])))
            m.step(*(rng.choice(sorted(m.legal(s), key=lambda v: v[3])[:3]) for s in (0, 1)))
    start, n, total = time.perf_counter(), 0, 0
    while time.perf_counter() - start < 5:
        for state in states:
            total += len(enumerate_turn(*state, True))
        n += len(states)
    rate = n / (time.perf_counter() - start)
    print(f"{len(states)} states, {rate:,.0f} turns/s, {total / n:.1f} placements on average")


if __name__ == "__main__":
    main()
