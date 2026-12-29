"""Evaluate the model at each training stage and build a replay page of its progress.

Usage: uv run python -m train.report first [--pairs 50] [--workers 12] [--open]
"""

import argparse
import json
import webbrowser
from concurrent.futures import ProcessPoolExecutor

from eval.arena import evaluate, split_seeds
from eval.record import record_game, write_page

from .trainer import ROOT, git_commit

OPPONENTS = ("attacker", "planner")
DEMO_SEED = 6_000_000  # fixed demo game, outside both the training range and the validation seeds used for evaluation


def label(pieces):
    if pieces == 0:
        return "RL untrained"
    return f"RL {pieces / 1e6:.1f}M pieces"


def _score(job):
    model, opponent, seeds = job
    return evaluate(model, opponent, seeds)


def _demo(job):
    name, model, opponent = job
    game = record_game(DEMO_SEED, model, opponent)
    game["names"][0] = name
    return game


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("name")
    p.add_argument("--pairs", type=int, default=50)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--open", action="store_true")
    args = p.parse_args()
    directory = ROOT / "runs" / "train" / args.name
    models = sorted((directory / "models").glob("*.npz"))
    names = {str(m): label(int(m.stem)) for m in models}
    seeds = list(split_seeds("validation", args.pairs))
    paths = [f"net:{m}" for m in models]
    with ProcessPoolExecutor(args.workers) as pool:
        chunk = max(1, args.pairs // 5)
        jobs = [(m, o, seeds[i:i + chunk]) for o in reversed(OPPONENTS) for m in paths
                for i in range(0, len(seeds), chunk)]
        parts = list(pool.map(_score, jobs))
        last = paths[-1]
        demos = [(names[last[4:]], last, o) for o in ("planner", "attacker", "beam3")]
        demos += [(names[m[4:]], m, "attacker") for m in reversed(paths[:-1])]
        games = list(pool.map(_demo, demos))

    results = []
    for model in paths:
        for opponent in OPPONENTS:
            rows = [r for (m, o, _), r in zip(jobs, parts) if (m, o) == (model, opponent)]
            results.append(merge(rows, names[model[4:]], int(model[4:].split("/")[-1].split("\\")[-1][:-4])))
    log = [json.loads(x) for x in (directory / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    out = {"commit": git_commit(), "pairs": args.pairs, "seeds": [seeds[0], seeds[-1]], "results": results}
    (directory / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    page = write_page(games, directory / "watch.html", {"log": thin(log), "results": results})
    for r in results:
        print(f"{r['model']:<12} vs {r['b']:<9} {r['score']:6.1%} ({r['interval'][0]:.1%}-{r['interval'][1]:.1%}) "
              f"APP {r['app']:.3f}  Tetris {r['tetris']:.1f}  spin {r['spins']:.1f} (T {r['tspins']:.1f})  "
              f"B2B kept {r['b2b_rate']:.0%} mean longest {r['b2b_longest']:.1f}  unfinished {r['unfinished']:.0%}")
    print(page)
    if args.open:
        webbrowser.open(page.as_uri())


def merge(rows, model, pieces):
    """Merge the partial results of one matchup, weighting each statistic by games or turns."""
    from eval.stats import bootstrap_interval
    scores = [s for r in rows for s in r["pair_scores"]]
    total = sum(r["games"] for r in rows)
    plays = [r["games"] * r["mean_turns"] for r in rows]

    def average(get, weights):
        return sum(get(r) * w for r, w in zip(rows, weights)) / sum(weights)

    def mine(r):
        return r["stats"][r["a"]]
    games = [r["games"] for r in rows]
    return {
        "model": model, "pieces": pieces, "b": rows[0]["b"], "games": total,
        "score": sum(scores) / len(scores), "interval": bootstrap_interval(scores),
        "unfinished": average(lambda r: r["unfinished"], games),
        "app": average(lambda r: mine(r)["app"], plays),
        "rival_app": average(lambda r: r["stats"][r["b"]]["app"], plays),
        "tetris": average(lambda r: mine(r)["tetris_per_100"], plays),
        "spins": average(lambda r: mine(r)["spin_clears_per_100"], plays),
        "tspins": average(lambda r: sum(v for k, v in mine(r)["spins_per_100"].items() if k[0] == "T" and "mini" not in k), plays),
        "spin_kinds": {k: average(lambda r: mine(r)["spins_per_100"].get(k, 0), plays)
                       for k in sorted({k for r in rows for k in mine(r)["spins_per_100"]})},
        "b2b_rate": average(lambda r: mine(r)["b2b_rate"], plays),
        "b2b_longest": average(lambda r: mine(r)["b2b_longest_mean"], games),
        "b2b_max": max(mine(r)["b2b_longest_max"] for r in rows),
    }


def thin(log, points=150):
    """Average the training log down to about 150 points so the curves stay readable."""
    size, out = max(1, len(log) // points), []
    for i in range(0, len(log), size):
        part = log[i:i + size]
        row = {k: sum(r[k] for r in part) / len(part)
               for k in ("app", "tetris_per_100", "spins_per_100", "tspins_per_100", "b2b_rate", "b2b_longest")}
        out.append({"pieces": part[-1]["pieces"], **{k: round(v, 4) for k, v in row.items()}})
    return out


if __name__ == "__main__":
    main()
