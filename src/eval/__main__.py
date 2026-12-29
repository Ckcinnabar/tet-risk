"""Usage: uv run python -m eval A B --pairs 100 [--split validation] [--workers 8]"""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from .arena import MAX_TURNS, SPLITS, evaluate, split_seeds

ROOT = Path(__file__).resolve().parents[2]


def commit():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("+uncommitted" if git("status", "--porcelain") else "")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--split", choices=SPLITS, default="validation")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--rules", default="tetrio")
    p.add_argument("--max-turns", type=int, default=MAX_TURNS)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    start = time.perf_counter()
    seeds = split_seeds(args.split, args.pairs, args.confirm_final)
    r = evaluate(args.a, args.b, seeds, args.rules, args.max_turns, args.workers)
    r["commit"], r["split"] = commit(), args.split
    names = [re.sub(r"[^\w.-]+", "_", n) for n in (args.a, args.b)]
    out = ROOT / "runs" / "eval" / f"{names[0]}-vs-{names[1]}-{args.rules}-{args.split}-{args.pairs}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    low, high = r["interval"]
    print(f"{args.a} vs {args.b}: {r['score']:.1%} (95% interval {low:.1%}-{high:.1%}), "
          f"{r['pairs']} pairs, {r['games']} games, {r['unfinished']:.1%} unfinished, {r['mean_turns']:.0f} turns on average, "
          f"commit {r['commit']}, seeds {r['seeds'][0]}-{r['seeds'][1]}, {time.perf_counter() - start:.0f} s")
    for name, s in r["stats"].items():
        share = ", ".join(f"{k} {v:.0%}" for k, v in s["source_share"].items() if v >= 0.005)
        print(f"  {name}: APP {s['app']:.3f}, per 100 pieces: Tetrises {s['tetris_per_100']:.2f}, "
              f"spin clears {s['spin_clears_per_100']:.2f}; B2B kept {s['b2b_rate']:.0%}, "
              f"longest chain mean {s['b2b_longest_mean']:.1f} max {s['b2b_longest_max']}; sources: {share}")


if __name__ == "__main__":
    main()
