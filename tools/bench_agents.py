"""Measure each agent's time per move. Usage: uv run python tools/bench_agents.py"""

import time

import numpy as np

from agents import AGENTS, make_agent
from engine.match import Match


def main():
    for name in AGENTS:
        agent, other, times = make_agent(name), make_agent("attacker"), []
        for seed in range(5_000_000, 5_000_004):
            m = Match(seed)
            agent.reset(seed)
            while m.result is None and len(m.moves) < 100:
                start = time.perf_counter()
                move = agent.choose(m.players, 0)
                times.append(time.perf_counter() - start)
                m.step(move, other.choose(m.players, 1))
        ms = np.array(times[1:]) * 1000
        print(f"{name}: median {np.median(ms):.2f} ms, p95 {np.percentile(ms, 95):.2f} ms")


if __name__ == "__main__":
    main()
