from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline.v3 import (  # noqa: E402
    FORBIDDEN_MODEL_COLUMNS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    build_all_safe_rows,
    ensure_dir,
    raw_path_from_root,
    write_json,
    write_table,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build no-leakage safe data tables for v3.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--audit-dir", type=Path, default=PROJECT_ROOT / "processed" / "audited_data_v3")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "processed" / "safe_data_v3")
    parser.add_argument("--mode", choices=["strict", "leaderboard_diagnostic"], default="strict")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_path = raw_path_from_root(args.root)
    output_dir = ensure_dir(args.output_dir)

    train_rows, train_targets = build_all_safe_rows(raw_path, TRAIN_SPLIT)
    test_rows, _ = build_all_safe_rows(raw_path, TEST_SPLIT)
    sample_submission = pd.read_csv(raw_path / "sample_submission.csv")

    if train_targets is None:
        raise RuntimeError("Training targets were not found in raw train files.")

    write_table(train_rows, output_dir / "train_rows.parquet")
    write_table(train_targets, output_dir / "train_targets.parquet")
    write_table(test_rows, output_dir / "test_rows.parquet")
    write_table(sample_submission, output_dir / "sample_submission.parquet")

    feature_policy = {
        "mode": args.mode,
        "strict_mode": {
            "no_hidden_target_tvt_in_features": True,
            "no_test_target_overlap_usage": True,
            "no_leakage_columns": True,
        },
        "leaderboard_diagnostic_mode": {
            "may_report_overlap": True,
            "must_not_silently_inject_overlap_targets": True,
            "oracle_submission_requires_explicit_user_request": True,
        },
        "forbidden_model_input_columns": FORBIDDEN_MODEL_COLUMNS,
        "allowed_identifier_columns": ["id", "well_name", "row_index", "split"],
    }
    write_json(feature_policy, output_dir / "feature_policy.json")

    manifest = {
        "mode": args.mode,
        "train_rows": int(len(train_rows)),
        "train_wells": int(train_rows["well_name"].nunique()),
        "train_targets": int(len(train_targets)),
        "test_rows": int(len(test_rows)),
        "test_wells": int(test_rows["well_name"].nunique()),
        "sample_submission_rows": int(len(sample_submission)),
        "sample_submission_ids_match_test": bool(set(sample_submission["id"]) == set(test_rows["id"])),
        "audit_dir": str(args.audit_dir),
        "outputs": {
            "train_rows": "train_rows.parquet",
            "train_targets": "train_targets.parquet",
            "test_rows": "test_rows.parquet",
            "sample_submission": "sample_submission.parquet",
        },
    }
    write_json(manifest, output_dir / "data_manifest.json")
    print(f"Safe data finished: {output_dir}")


if __name__ == "__main__":
    main()
