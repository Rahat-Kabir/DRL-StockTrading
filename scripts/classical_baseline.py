#!/usr/bin/env python
"""Train and evaluate classical supervised baselines on one ticker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classical.dataset import build_binary_classification_dataset
from src.classical.evaluation import run_baseline_experiment
from src.data.source import DataSource
from src.utils.config import load_config
from src.utils.helpers import seed_everything
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run classical ML baselines")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to experiment YAML (merged on top of configs/default.yaml)",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Ticker symbol to evaluate. Defaults to the first configured ticker.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Positive-return threshold for the up/down label",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="key=value overrides, e.g. --override data.train_ratio=0.7",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.override or [])
    log = setup_logging()

    seed_everything(cfg["seed"])
    ticker = args.ticker or cfg["data"]["tickers"][0]
    cfg["data"]["tickers"] = [ticker]

    output_root = Path(cfg.get("paths", {}).get("output_dir", "./outputs")) / "classical"
    output_root.mkdir(parents=True, exist_ok=True)

    log.info("Loading supervised baseline dataset for %s", ticker)
    ds = DataSource(cfg)
    dataset = build_binary_classification_dataset(
        ds.data.copy(),
        ticker=ticker,
        cfg=cfg,
        threshold=args.threshold,
    )

    summary, detailed = run_baseline_experiment(dataset, random_state=cfg["seed"])

    summary_path = output_root / f"{ticker}_classification_metrics.csv"
    details_path = output_root / f"{ticker}_classification_details.json"
    summary.to_csv(summary_path, index=False)
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    log.info("Saved summary metrics -> %s", summary_path)
    log.info("Saved detailed results -> %s", details_path)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
