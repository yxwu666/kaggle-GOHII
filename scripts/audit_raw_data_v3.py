from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline.v3 import (  # noqa: E402
    TEST_SPLIT,
    TRAIN_SPLIT,
    build_all_safe_rows,
    discover_raw_schema,
    ensure_dir,
    list_well_ids,
    raw_path_from_root,
    read_horizontal,
    well_audit_row,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit GOH II raw data for v3 pipeline.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "processed" / "audited_data_v3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_path = raw_path_from_root(args.root)
    output_dir = ensure_dir(args.output_dir)

    schema_report = discover_raw_schema(raw_path)
    write_json(schema_report, output_dir / "raw_schema_report.json")

    well_rows = []
    for split in (TRAIN_SPLIT, TEST_SPLIT):
        for well_name in list_well_ids(raw_path, split):
            well_rows.append(well_audit_row(raw_path, split, well_name))
    well_profile = pd.DataFrame(well_rows)
    well_profile.to_csv(output_dir / "well_profile.csv", index=False)

    missingness_rows = []
    consistency_rows = []
    for split in (TRAIN_SPLIT, TEST_SPLIT):
        for well_name in list_well_ids(raw_path, split):
            h = read_horizontal(raw_path, split, well_name).reset_index(drop=True)
            for column in h.columns:
                missingness_rows.append(
                    {
                        "split": split,
                        "well_name": well_name,
                        "file_kind": "horizontal",
                        "column": column,
                        "missing_count": int(h[column].isna().sum()),
                        "missing_rate": float(h[column].isna().mean()),
                    }
                )
            profile = well_profile[(well_profile["split"] == split) & (well_profile["well_name"] == well_name)].iloc[0]
            consistency_rows.append(
                {
                    "split": split,
                    "well_name": well_name,
                    "md_monotonic_increasing": bool(profile["md_monotonic_increasing"]),
                    "tvt_input_prefix_separated": bool(profile["tvt_input_prefix_separated"]),
                    "hidden_has_target_tvt": bool(profile["hidden_has_target_tvt"]),
                    "prefix_count": int(profile["prefix_count"]),
                    "hidden_count": int(profile["hidden_count"]),
                    "ps_row_index": int(profile["ps_row_index"]),
                }
            )
    pd.DataFrame(missingness_rows).to_csv(output_dir / "missingness_report.csv", index=False)
    pd.DataFrame(consistency_rows).to_csv(output_dir / "md_tvt_consistency_report.csv", index=False)

    train_rows, train_targets = build_all_safe_rows(raw_path, TRAIN_SPLIT)
    test_rows, _ = build_all_safe_rows(raw_path, TEST_SPLIT)
    sample = pd.read_csv(raw_path / "sample_submission.csv")
    train_target_ids = set(train_targets["id"]) if train_targets is not None else set()
    test_ids = set(test_rows["id"])
    overlap_ids = sorted(test_ids & train_target_ids)

    sample_order_matches = sample["id"].equals(test_rows[["id"]].merge(sample[["id"]], on="id", how="right")["id"])
    sample_ids_match_test = set(sample["id"]) == test_ids
    mapping_report = test_rows[["id", "well_name", "row_index"]].merge(
        sample.reset_index().rename(columns={"index": "sample_order"})[["sample_order", "id"]],
        on="id",
        how="outer",
        indicator=True,
    )
    mapping_report["appears_in_train_targets"] = mapping_report["id"].isin(train_target_ids)
    mapping_report.to_csv(output_dir / "train_test_mapping_report.csv", index=False)

    overlap_report = {
        "train_hidden_target_rows": int(len(train_targets)) if train_targets is not None else 0,
        "test_hidden_rows": int(len(test_rows)),
        "sample_submission_rows": int(len(sample)),
        "sample_ids_match_test_hidden_ids": bool(sample_ids_match_test),
        "sample_order_matches_test_hidden_order": bool(sample_order_matches),
        "test_id_overlap_with_train_targets_count": int(len(overlap_ids)),
        "test_id_overlap_with_train_targets_rate": float(len(overlap_ids) / len(test_rows)) if len(test_rows) else 0.0,
        "test_well_row_overlap_with_train_targets_count": int(len(overlap_ids)),
        "overlap_examples": overlap_ids[:20],
        "answer": "Some test rows already appear in train targets." if overlap_ids else "No test rows found in train targets.",
        "normal_pipeline_policy": "Report overlap only. Do not inject overlapped target TVT into safe features.",
    }
    write_json(overlap_report, output_dir / "id_overlap_report.json")

    print(f"Audit finished: {output_dir}")


if __name__ == "__main__":
    main()
