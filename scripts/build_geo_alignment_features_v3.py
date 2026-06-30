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
    per_well_baseline_candidates,
    project_root_from_safe_data,
    raw_path_from_root,
    read_table,
    write_json,
    write_table,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build initial geo alignment v3 feature cache.")
    parser.add_argument("--safe-data", type=Path, default=PROJECT_ROOT / "processed" / "safe_data_v3")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "processed" / "model_features" / "geo_align_v3",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    project_root = project_root_from_safe_data(args.safe_data)
    raw_path = raw_path_from_root(project_root)
    train_rows = read_table(args.safe_data / "train_rows.parquet")
    test_rows = read_table(args.safe_data / "test_rows.parquet")

    train_align = per_well_baseline_candidates(raw_path, train_rows, "train")
    test_align = per_well_baseline_candidates(raw_path, test_rows, "test")
    row_features = pd.concat(
        [
            train_align.assign(split="train"),
            test_align.assign(split="test"),
        ],
        ignore_index=True,
    )
    well_features = (
        row_features.groupby(["split", "well_name"], as_index=False)
        .agg(
            alignment_best_offset=("alignment_best_offset", "first"),
            alignment_best_corr=("alignment_best_corr", "first"),
            alignment_confidence=("alignment_confidence", "first"),
            candidate_spread=("baseline_4_gr_alignment_projection", "std"),
            n_rows=("id", "size"),
        )
        .reset_index(drop=True)
    )

    train_features, test_features, feature_columns, fill_values = make_feature_matrix(
        train_rows,
        test_rows,
        extra_train=train_align,
        extra_test=test_align,
    )
    write_table(well_features, output_dir / "well_features.parquet")
    write_table(row_features, output_dir / "row_features.parquet")
    write_table(train_features, output_dir / "train_features.parquet")
    write_table(test_features, output_dir / "test_features.parquet")
    write_json({"feature_columns": feature_columns, "fill_values": fill_values}, output_dir / "feature_columns.json")
    write_json(
        {
            "status": "initial",
            "note": "This cache exposes prefix/typewell GR alignment features and well-level offset summaries.",
            "well_rows": int(len(well_features)),
            "row_rows": int(len(row_features)),
        },
        output_dir / "feature_summary.json",
    )
    print(f"Geo alignment features finished: {output_dir}")


if __name__ == "__main__":
    main()
