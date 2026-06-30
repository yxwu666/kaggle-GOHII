from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline.v3 import (  # noqa: E402
    FORBIDDEN_MODEL_COLUMNS,
    ensure_dir,
    numeric_drift_report,
    read_json,
    read_table,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate v3 pipeline artifacts.")
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=PROJECT_ROOT / "processed" / "model_features" / "baseline_v3",
    )
    parser.add_argument("--safe-data", type=Path, default=PROJECT_ROOT / "processed" / "safe_data_v3")
    parser.add_argument(
        "--cv",
        type=Path,
        default=PROJECT_ROOT / "processed" / "audited_data_v3" / "cv" / "stratified_well_folds.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "data_pipeline_v3")
    return parser.parse_args()


def hidden_rows_are_continuous(rows: pd.DataFrame) -> bool:
    for _, well_rows in rows.groupby("well_name"):
        idx = well_rows["row_index"].sort_values().to_numpy()
        if len(idx) and not np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)):
            return False
    return True


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    train_features = read_table(args.feature_cache / "train_features.parquet")
    test_features = read_table(args.feature_cache / "test_features.parquet")
    train_rows = read_table(args.safe_data / "train_rows.parquet")
    test_rows = read_table(args.safe_data / "test_rows.parquet")
    sample = read_table(args.safe_data / "sample_submission.parquet")
    folds = pd.read_csv(args.cv)
    feature_config = read_json(args.feature_cache / "feature_columns.json")
    feature_columns = feature_config["feature_columns"]

    train_feature_cols = [column for column in train_features.columns if column not in {"id", "well_name", "row_index", "split"}]
    test_feature_cols = [column for column in test_features.columns if column not in {"id", "well_name", "row_index", "split"}]
    forbidden_present = sorted(set(FORBIDDEN_MODEL_COLUMNS) & set(train_feature_cols))

    inf_columns = []
    nan_rates = []
    for column in feature_columns:
        train_col = pd.to_numeric(train_features[column], errors="coerce")
        test_col = pd.to_numeric(test_features[column], errors="coerce")
        if np.isinf(train_col.to_numpy(dtype=float)).any() or np.isinf(test_col.to_numpy(dtype=float)).any():
            inf_columns.append(column)
        nan_rates.append(
            {
                "feature": column,
                "train_nan_rate": float(train_col.isna().mean()),
                "test_nan_rate": float(test_col.isna().mean()),
            }
        )
    max_nan_rate = max([row["train_nan_rate"] for row in nan_rates] + [row["test_nan_rate"] for row in nan_rates]) if nan_rates else 0.0

    fold_leakage = False
    if folds["well_name"].duplicated().any():
        duplicated = folds.loc[folds["well_name"].duplicated(), "well_name"].unique()
        fold_leakage = any(folds[folds["well_name"].isin(duplicated)].groupby("well_name")["fold"].nunique() > 1)

    drift = numeric_drift_report(train_features, test_features, feature_columns)
    drift.to_csv(output_dir / "train_test_distribution_drift.csv", index=False)

    checks = {
        "train_test_feature_columns_exactly_match": train_feature_cols == test_feature_cols,
        "forbidden_columns_absent": len(forbidden_present) == 0,
        "test_id_order_matches_sample_submission": sample["id"].equals(test_rows["id"]),
        "no_inf_values": len(inf_columns) == 0,
        "max_nan_rate_lte_0_05": max_nan_rate <= 0.05,
        "train_well_row_index_unique": not train_rows[["well_name", "row_index"]].duplicated().any(),
        "test_well_row_index_unique": not test_rows[["well_name", "row_index"]].duplicated().any(),
        "train_hidden_rows_continuous_per_well": hidden_rows_are_continuous(train_rows),
        "test_hidden_rows_continuous_per_well": hidden_rows_are_continuous(test_rows),
        "folds_have_no_well_leakage": not fold_leakage,
        "feature_summary_saved": (args.feature_cache / "feature_columns.json").exists(),
        "train_test_distribution_drift_report_saved": (output_dir / "train_test_distribution_drift.csv").exists(),
    }
    passed = all(checks.values())
    report = {
        "passed": bool(passed),
        "checks": checks,
        "forbidden_present": forbidden_present,
        "inf_columns": inf_columns,
        "max_nan_rate": max_nan_rate,
        "feature_count": len(feature_columns),
        "train_rows": int(len(train_features)),
        "test_rows": int(len(test_features)),
    }
    write_json(report, output_dir / "validation_report.json")

    lines = ["# Data Pipeline v3 Validation", "", f"Passed: {passed}", ""]
    for name, value in checks.items():
        lines.append(f"- {name}: {value}")
    lines.append("")
    lines.append(f"Feature count: {len(feature_columns)}")
    lines.append(f"Max NaN rate: {max_nan_rate:.6f}")
    (output_dir / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")

    if not passed:
        raise SystemExit("Validation failed. See validation_report.json.")
    print(f"Validation finished: {output_dir}")


if __name__ == "__main__":
    main()
