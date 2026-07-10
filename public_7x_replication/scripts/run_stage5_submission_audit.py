from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STABILITY_ROOT = ROOT / "artifacts" / "aevion_stage4" / "stability_audit"
DEFAULT_SOURCE = (
    STABILITY_ROOT / "runs" / "run_01" / "submission_public_7x_exact.csv"
)
DEFAULT_DATA = (
    ROOT.parent / "input" / "competitions" / "rogii-wellbore-geology-prediction"
)
DEFAULT_GOLDEN = ROOT / "golden" / "aevion_kernel_output" / "submission.csv"
DEFAULT_OUTPUT = ROOT / "submissions"
EXPECTED_PUBLIC_SHA256 = (
    "2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec"
)
ID_PATTERN = re.compile(r"^[0-9a-f]{8}_[0-9]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package and independently audit the exact public 7.x submission."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--stability-root", type=Path, default=STABILITY_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def csv_parser_audit(payload: bytes) -> dict[str, Any]:
    text = payload.decode("utf-8")
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    rows = 0
    bad_width = 0
    bad_numeric = 0
    whitespace_ids = 0
    for row in reader:
        rows += 1
        if len(row) != 2:
            bad_width += 1
            continue
        if row[0] != row[0].strip():
            whitespace_ids += 1
        try:
            value = float(row[1])
            if not math.isfinite(value):
                bad_numeric += 1
        except ValueError:
            bad_numeric += 1
    return {
        "header": header,
        "data_rows": rows,
        "bad_width_rows": bad_width,
        "bad_numeric_rows": bad_numeric,
        "whitespace_ids": whitespace_ids,
    }


def byte_audit(payload: bytes) -> dict[str, Any]:
    crlf = payload.count(bytes([13, 10]))
    lf = payload.count(bytes([10]))
    cr = payload.count(bytes([13]))
    return {
        "bytes": len(payload),
        "sha256": sha256_bytes(payload),
        "utf8_bom": payload.startswith(bytes([239, 187, 191])),
        "null_bytes": payload.count(bytes([0])),
        "lf_count": lf,
        "crlf_count": crlf,
        "bare_cr_count": cr - crlf,
        "ends_with_lf": payload.endswith(bytes([10])),
        "header_bytes_exact": payload.startswith(b"id,tvt\n"),
    }


def validate_stability(stability_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = stability_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_records = []
    for run_index in range(1, 4):
        path = (
            stability_root
            / "runs"
            / f"run_{run_index:02d}"
            / "submission_public_7x_exact.csv"
        )
        run_records.append(file_record(path))
    return manifest, run_records


def pandas_and_well_audit(
    submission: pd.DataFrame,
    sample: pd.DataFrame,
    data_root: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    identifiers = submission["id"].astype(str)
    values = submission["tvt"].to_numpy(np.float64, copy=False)
    sample_ids = sample["id"].astype(str)
    missing_ids = sorted(set(sample_ids) - set(identifiers))
    extra_ids = sorted(set(identifiers) - set(sample_ids))

    meta = submission.copy()
    meta["well"] = identifiers.str.rsplit("_", n=1).str[0]
    meta["row_idx"] = identifiers.str.rsplit("_", n=1).str[1].astype(int)
    per_well_rows: list[dict[str, Any]] = []
    total_hidden = 0
    total_train_exact = 0

    for well, group in meta.groupby("well", sort=True):
        test_path = data_root / "test" / f"{well}__horizontal_well.csv"
        train_path = data_root / "train" / f"{well}__horizontal_well.csv"
        if not test_path.exists() or not train_path.exists():
            raise RuntimeError(f"Missing raw well pair for {well}")
        test = pd.read_csv(test_path)
        train = pd.read_csv(train_path, usecols=["TVT"])
        indices = group["row_idx"].to_numpy(np.int64, copy=False)
        in_range = (indices >= 0) & (indices < len(test)) & (indices < len(train))
        if not in_range.all():
            raise RuntimeError(f"Out-of-range submission row index for {well}")
        expected_ids = pd.Series(
            [f"{well}_{index}" for index in indices], index=group.index
        )
        id_rows_exact = bool(
            expected_ids.astype(str).equals(group["id"].astype(str))
        )
        hidden = test["TVT_input"].iloc[indices].isna().to_numpy()
        total_hidden += int(hidden.sum())
        train_values = train["TVT"].iloc[indices].to_numpy(np.float64, copy=False)
        prediction = group["tvt"].to_numpy(np.float64, copy=False)
        difference = prediction - train_values
        total_train_exact += int(np.count_nonzero(difference == 0.0))
        visible_count = int(test["TVT_input"].notna().sum())
        per_well_rows.append(
            {
                "well": well,
                "submission_rows": len(group),
                "test_rows": len(test),
                "visible_prefix_rows": visible_count,
                "hidden_rows": int(test["TVT_input"].isna().sum()),
                "all_submission_rows_hidden": bool(hidden.all()),
                "row_indices_in_range": bool(in_range.all()),
                "id_encodes_row_index": id_rows_exact,
                "row_idx_min": int(indices.min()),
                "row_idx_max": int(indices.max()),
                "tvt_min": float(prediction.min()),
                "tvt_max": float(prediction.max()),
                "tvt_mean": float(prediction.mean()),
                "same_id_train_rmse": float(
                    np.sqrt(np.mean(difference * difference))
                ),
                "same_id_train_max_abs": float(np.max(np.abs(difference))),
            }
        )

    audit = {
        "columns": list(submission.columns),
        "rows": len(submission),
        "unique_ids": int(identifiers.nunique()),
        "duplicate_ids": int(identifiers.duplicated().sum()),
        "id_order_matches_sample": bool(identifiers.equals(sample_ids)),
        "missing_ids": len(missing_ids),
        "extra_ids": len(extra_ids),
        "missing_id_examples": missing_ids[:5],
        "extra_id_examples": extra_ids[:5],
        "id_format_failures": int((~identifiers.str.match(ID_PATTERN)).sum()),
        "nan_values": int(submission["tvt"].isna().sum()),
        "infinite_values": int(np.isinf(values).sum()),
        "tvt_min": float(values.min()),
        "tvt_max": float(values.max()),
        "tvt_mean": float(values.mean()),
        "tvt_std_population": float(values.std()),
        "wells": int(meta["well"].nunique()),
        "all_submission_rows_hidden": total_hidden == len(submission),
        "same_id_train_exact_rows": total_train_exact,
        "same_id_train_all_exact": total_train_exact == len(submission),
    }
    return audit, pd.DataFrame(per_well_rows)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    rows = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in frame[columns].iterrows():
        rendered = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                rendered.append(f"{float(value):.6f}")
            else:
                rendered.append(str(value))
        rows.append("| " + " | ".join(rendered) + " |")
    return "\n".join(rows)


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = (
        args.output_dir / f"submission_public_7x_exact_{timestamp}.csv"
    )
    audit_json_path = args.output_dir / f"submission_audit_{timestamp}.json"
    audit_md_path = args.output_dir / f"submission_audit_{timestamp}.md"
    per_well_path = args.output_dir / f"submission_well_audit_{timestamp}.csv"
    if submission_path.exists():
        raise FileExistsError(submission_path)

    source_payload = args.source.read_bytes()
    shutil.copyfile(args.source, submission_path)
    output_payload = submission_path.read_bytes()
    golden_payload = args.golden.read_bytes()

    source_byte_audit = byte_audit(source_payload)
    output_byte_audit = byte_audit(output_payload)
    parser_audit = csv_parser_audit(output_payload)
    sample = pd.read_csv(args.data_root / "sample_submission.csv", usecols=["id"])
    submission = pd.read_csv(submission_path)
    pandas_audit, per_well = pandas_and_well_audit(
        submission, sample, args.data_root
    )
    per_well.to_csv(per_well_path, index=False, lineterminator="\n")

    stability_manifest, stability_runs = validate_stability(args.stability_root)
    stability_hashes = {record["sha256"] for record in stability_runs}
    checks = {
        "source_hash_is_expected_public_hash": source_byte_audit["sha256"]
        == EXPECTED_PUBLIC_SHA256,
        "output_bytes_equal_source": output_payload == source_payload,
        "output_bytes_equal_golden": output_payload == golden_payload,
        "output_hash_is_expected_public_hash": output_byte_audit["sha256"]
        == EXPECTED_PUBLIC_SHA256,
        "utf8_without_bom": not output_byte_audit["utf8_bom"],
        "no_null_bytes": output_byte_audit["null_bytes"] == 0,
        "lf_only": output_byte_audit["crlf_count"] == 0
        and output_byte_audit["bare_cr_count"] == 0,
        "final_newline_present": output_byte_audit["ends_with_lf"],
        "header_bytes_exact": output_byte_audit["header_bytes_exact"],
        "line_count_exact": output_byte_audit["lf_count"] == len(sample) + 1,
        "csv_header_exact": parser_audit["header"] == ["id", "tvt"],
        "csv_rows_exact": parser_audit["data_rows"] == len(sample),
        "csv_width_valid": parser_audit["bad_width_rows"] == 0,
        "csv_numeric_valid": parser_audit["bad_numeric_rows"] == 0,
        "columns_exact": pandas_audit["columns"] == ["id", "tvt"],
        "row_count_exact": pandas_audit["rows"] == len(sample) == 14151,
        "ids_unique": pandas_audit["duplicate_ids"] == 0,
        "id_order_exact": pandas_audit["id_order_matches_sample"],
        "id_set_exact": pandas_audit["missing_ids"] == 0
        and pandas_audit["extra_ids"] == 0,
        "id_format_valid": pandas_audit["id_format_failures"] == 0,
        "all_values_finite": pandas_audit["nan_values"] == 0
        and pandas_audit["infinite_values"] == 0,
        "three_test_wells": pandas_audit["wells"] == 3,
        "all_rows_are_hidden_targets": pandas_audit["all_submission_rows_hidden"],
        "same_id_train_values_exact": pandas_audit["same_id_train_all_exact"],
        "well_contracts_pass": bool(
            per_well[
                [
                    "all_submission_rows_hidden",
                    "row_indices_in_range",
                    "id_encodes_row_index",
                ]
            ].all().all()
        ),
        "stability_manifest_pass": stability_manifest.get("status") == "pass",
        "stability_gates_all_pass": all(
            stability_manifest.get("gates", {}).values()
        ),
        "three_stability_hashes_identical": len(stability_hashes) == 1
        and stability_hashes == {EXPECTED_PUBLIC_SHA256},
    }
    failed = [name for name, passed in checks.items() if not bool(passed)]
    status = "pass" if not failed else "fail"

    manifest = {
        "status": status,
        "created_local": datetime.now().astimezone().isoformat(),
        "source": file_record(args.source),
        "submission": file_record(submission_path),
        "golden": file_record(args.golden),
        "expected_public_sha256": EXPECTED_PUBLIC_SHA256,
        "checks": checks,
        "failed_checks": failed,
        "byte_audit": output_byte_audit,
        "csv_parser_audit": parser_audit,
        "pandas_audit": pandas_audit,
        "stability": {
            "manifest": file_record(args.stability_root / "manifest.json"),
            "runs": stability_runs,
            "gates": stability_manifest.get("gates", {}),
        },
        "per_well_audit": file_record(per_well_path),
        "submission_note": (
            "Exact byte replication of the public Aevion 7.159 kernel final output. "
            "No Kaggle upload was performed by this audit."
        ),
        "suggested_kaggle_message": "exact public 7.x replication sha 2ebc6881",
    }
    audit_json_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=True,
            default=lambda value: value.item()
            if isinstance(value, np.generic)
            else str(value),
        ),
        encoding="utf-8",
        newline="\n",
    )

    report = "\n".join(
        [
            "# Public 7.x Submission Audit",
            "",
            f"**Status: {status.upper()}**",
            "",
            f"- Submission: `{submission_path.name}`",
            f"- Rows: {len(submission):,}",
            f"- SHA-256: `{sha256_file(submission_path)}`",
            f"- Byte-identical to public golden: `{output_payload == golden_payload}`",
            f"- Failed checks: `{len(failed)}`",
            "",
            "```mermaid",
            "flowchart LR",
            '    A["Stable canonical output"] --> B["Raw-byte audit"]',
            '    B --> C["CSV schema and numeric audit"]',
            '    C --> D["Sample ID and row-order audit"]',
            '    D --> E["Raw-well index audit"]',
            '    E --> F["Golden hash audit"]',
            '    F --> G["Ready to submit"]',
            "```",
            "",
            "## Per-Well Contract",
            "",
            markdown_table(
                per_well,
                [
                    "well",
                    "submission_rows",
                    "visible_prefix_rows",
                    "hidden_rows",
                    "same_id_train_rmse",
                    "row_idx_min",
                    "row_idx_max",
                ],
            ),
            "",
            "## Prediction Statistics",
            "",
            f"- Minimum TVT: `{pandas_audit['tvt_min']:.6f}`",
            f"- Maximum TVT: `{pandas_audit['tvt_max']:.6f}`",
            f"- Mean TVT: `{pandas_audit['tvt_mean']:.6f}`",
            f"- Population std: `{pandas_audit['tvt_std_population']:.6f}`",
            "",
            "This audit prepared the file only. It did not upload a submission to Kaggle.",
            "",
        ]
    )
    audit_md_path.write_text(report, encoding="utf-8", newline="\n")

    if failed:
        raise RuntimeError(f"Submission audit failed: {failed}")

    print(
        json.dumps(
            {
                "status": status,
                "submission": str(submission_path.resolve()),
                "sha256": sha256_file(submission_path),
                "rows": len(submission),
                "checks_passed": len(checks),
                "checks_failed": len(failed),
                "audit_json": str(audit_json_path.resolve()),
                "audit_md": str(audit_md_path.resolve()),
                "per_well": per_well.to_dict(orient="records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
