"""Command-line interface for the energy forecasting pipeline."""

from __future__ import annotations

import argparse
import json

import polars as pl

from .config import DATASET_PATH
from .evaluate import export_web_bundle
from .features import run_anti_leakage_checks
from .train import train_and_select


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="energy-forecast", description="Energy demand forecasting CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Run anti-leakage checks on dataset_ml.parquet")
    train_p = sub.add_parser("train", help="Run CV tuning, validation selection, and blind TEST evaluation")
    train_p.add_argument("--n-iter", type=int, default=12, help="RandomizedSearchCV iterations per model")
    sub.add_parser("export-web", help="Export compact JSONs and GeoJSON to docs/data/ for GitHub Pages")

    args = parser.parse_args(argv)

    if args.command == "check":
        df = pl.read_parquet(DATASET_PATH)
        results = run_anti_leakage_checks(df)
        print(json.dumps(results, indent=2))
        if not all(results.values()):
            raise SystemExit(1)
    elif args.command == "train":
        manifest = train_and_select(n_iter=args.n_iter)
        print(json.dumps(manifest["test_metrics"], indent=2))
    elif args.command == "export-web":
        out = export_web_bundle()
        print(f"Exported web bundle to {out}")


if __name__ == "__main__":
    main()

