"""Usage: uv run python -m train NAME [--seed 0] [--pieces 3000000] [--config default] [--resume [--extend 10000000]]"""

import argparse
import json

import numba
import torch

from .trainer import ROOT, load_train_config, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--config", default="default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pieces", type=int, default=3_000_000)
    p.add_argument("--threads", type=int, help="CPU threads (default: all)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--extend", type=int, default=0, help="with --resume, train this many more pieces")
    p.add_argument("--parent", help="start from the network of this finished run; --config then holds only overrides")
    args = p.parse_args()
    if args.threads:
        numba.set_num_threads(args.threads)
        torch.set_num_threads(args.threads)
    runs, config = ROOT / "runs" / "train", load_train_config(args.config)
    parent = runs / args.parent if args.parent else None
    if parent:
        config = json.loads((parent / "config.json").read_text(encoding="utf-8"))["config"] | config
    run(runs / args.name, config, args.seed, args.pieces, args.resume, extend=args.extend, parent=parent)


if __name__ == "__main__":
    main()
