"""Command-line interface for the energy forecasting pipeline."""

import argparse
import json
import polars as pl
from .config import DATASET_PATH
from .features import run_anti_leakage_checks
from .train import train_and_select


def main(argv=None):
    parser = argparse.ArgumentParser(prog="energy-forecast")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    tp = sub.add_parser("train")
    tp.add_argument("--n-iter", type=int, default=12)
    args = parser.parse_args(argv)
    if args.command == "check":
        res = run_anti_leakage_checks(pl.read_parquet(DATASET_PATH))
        print(json.dumps(res, indent=2))
        if not all(res.values()): raise SystemExit(1)
    elif args.command == "train":
        print(json.dumps(train_and_select(n_iter=args.n_iter)["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
