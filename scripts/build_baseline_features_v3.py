from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline.v3 import (  # noqa: E402
    ensure_dir,
    make_feature_matrix,
    numeric_drift_report,
    per_well_baseline_candidates,
    project_root_from_safe_data,
    raw_path_from_root,
    read_table,
    rmse,
    write_json,
    write_table,
)


BASELINE_COLUMNS = [
    "baseline_0_last_known",
    "baseline_1_prefix_slope",
    "baseline_2_prefix_robust_slope",
    "baseline_3_typewell_projection",
    "baseline_4_gr_alignment_projection",
    "baseline_5_blend_baseline",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build baseline v3 features and non-ML metrics.")
    parser.add_argument("--safe-data", type=Path, default=PROJECT_ROOT / "processed" / "safe_data_v3")
    parser.add_argument(
        "--cv",
        type=Path,
        default=PROJECT_ROOT / "processed" / "audited_data_v3" / "cv" / "stratified_well_folds.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "processed" / "model_features" / "baseline_v3",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    project_root = project_root_from_safe_data(args.safe_data)
    raw_path = raw_path_from_root(project_root)

    train_rows = read_table(args.safe_data / "train_rows.parquet")
    train_targets = read_table(args.safe_data / "train_targets.parquet")
    test_rows = read_table(args.safe_data / "test_rows.parquet")
    folds = pd.read_csv(args.cv)

    train_candidates = per_well_baseline_candidates(raw_path, train_rows, "train")
    test_candidates = per_well_baseline_candidates(raw_path, test_rows, "test")

    train_features, test_features, feature_columns, fill_values = make_feature_matrix(
        train_rows,
        test_rows,
        extra_train=train_candidates,
        extra_test=test_candidates,
    )

    train_eval = train_targets.merge(train_candidates, on=["id", "well_name", "row_index"], how="left")
    train_eval = train_eval.merge(folds[["well_name", "fold"]], on="well_name", how="left")

    metrics: dict[str, object] = {"overall_rmse": {}, "fold_rmse": {}, "notes": []}
    for column in BASELINE_COLUMNS:
        metrics["overall_rmse"][column] = rmse(train_eval["target_tvt"], train_eval[column])
        fold_scores = {}
        for fold, fold_rows in train_eval.groupby("fold"):
            fold_scores[str(int(fold))] = rmse(fold_rows["target_tvt"], fold_rows[column])
        metrics["fold_rmse"][column] = fold_scores

    best_column = min(metrics["overall_rmse"], key=lambda name: metrics["overall_rmse"][name])
    metrics["best_baseline"] = best_column
    metrics["best_rmse"] = metrics["overall_rmse"][best_column]
    metrics["notes"].append("Baseline predictions are generated per well and do not use hidden target TVT.")
    metrics["notes"].append("CV folds are attached for OOF reporting, but these deterministic baselines do not train across folds.")

    per_well = (
        train_eval.assign(error=train_eval[best_column] - train_eval["target_tvt"])
        .groupby("well_name", as_index=False)
        .agg(
            rmse=("error", lambda x: float((x.pow(2).mean()) ** 0.5)),
            bias=("error", "mean"),
            abs_bias=("error", lambda x: float(abs(x.mean()))),
            target_min=("target_tvt", "min"),
            target_max=("target_tvt", "max"),
            hidden_length=("id", "size"),
        )
        .sort_values("rmse", ascending=False)
    )
    per_well.to_csv(output_dir / "per_well_rmse.csv", index=False)

    oof = train_eval[
        ["id", "well_name", "row_index", "fold", "target_tvt"]
        + BASELINE_COLUMNS
        + ["alignment_best_offset", "alignment_best_corr", "alignment_confidence"]
    ].copy()

    test_ids = test_rows[["id", "well_name", "row_index"]].copy()
    write_table(train_features, output_dir / "train_features.parquet")
    write_table(train_targets, output_dir / "train_targets.parquet")
    write_table(test_features, output_dir / "test_features.parquet")
    write_table(test_ids, output_dir / "test_ids.parquet")
    write_table(oof, output_dir / "baseline_predictions_oof.parquet")

    drift = numeric_drift_report(train_features, test_features, feature_columns)
    drift.to_csv(output_dir / "feature_drift_report.csv", index=False)

    write_json(
        {
            "feature_columns": feature_columns,
            "fill_values": fill_values,
            "for_model_training": "Use these columns from train_features/test_features. Identity columns are retained for joins only.",
        },
        output_dir / "feature_columns.json",
    )
    write_json(metrics, output_dir / "baseline_metrics.json")
    print(f"Baseline features finished: {output_dir}")


if __name__ == "__main__":
    main()
