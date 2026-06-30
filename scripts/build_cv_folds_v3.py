from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline.v3 import build_fold_balance, ensure_dir, read_table, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build frozen well-level CV folds for v3.")
    parser.add_argument("--safe-data", type=Path, default=PROJECT_ROOT / "processed" / "safe_data_v3")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "processed" / "audited_data_v3" / "cv")
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def assign_round_robin(well_stats: pd.DataFrame, folds: int, sort_columns: list[str]) -> pd.DataFrame:
    ordered = well_stats.sort_values(sort_columns).reset_index(drop=True).copy()
    ordered["fold"] = ordered.index % folds
    return ordered[["well_name", "fold"]]


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    train_rows = read_table(args.safe_data / "train_rows.parquet")
    train_targets = read_table(args.safe_data / "train_targets.parquet")

    merged = train_rows.merge(train_targets, on=["id", "well_name", "row_index"], how="left")
    well_stats = (
        merged.groupby("well_name", as_index=False)
        .agg(
            n_rows=("id", "size"),
            target_mean=("target_tvt", "mean"),
            target_range=("target_tvt", lambda x: float(x.max() - x.min())),
            hidden_count=("hidden_count", "first"),
            prefix_count=("prefix_count", "first"),
            gr_missingness=("gr_missing", "mean"),
        )
        .reset_index(drop=True)
    )

    strict = assign_round_robin(well_stats, args.folds, ["well_name"])
    strict.insert(0, "cv_mode", "cv_strict_unseen_well_v3")
    stratified = assign_round_robin(
        well_stats,
        args.folds,
        ["target_mean", "target_range", "hidden_count", "prefix_count", "well_name"],
    )
    stratified.insert(0, "cv_mode", "cv_stratified_well_v3")
    diagnostic = assign_round_robin(well_stats, args.folds, ["hidden_count", "well_name"])
    diagnostic.insert(0, "cv_mode", "cv_leaderboard_like_v3")

    strict.to_csv(output_dir / "strict_unseen_well_folds.csv", index=False)
    stratified.to_csv(output_dir / "stratified_well_folds.csv", index=False)
    diagnostic.to_csv(output_dir / "leaderboard_like_diagnostic_folds.csv", index=False)

    balance_report = {
        "folds": int(args.folds),
        "strict_unseen_well": build_fold_balance(train_targets, train_rows, strict),
        "stratified_well": build_fold_balance(train_targets, train_rows, stratified),
        "leaderboard_like_diagnostic": build_fold_balance(train_targets, train_rows, diagnostic),
    }
    write_json(balance_report, output_dir / "fold_balance_report.json")
    print(f"CV folds finished: {output_dir}")


if __name__ == "__main__":
    main()
