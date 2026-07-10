from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = (
    ROOT / "sources" / "aevionlabs_public-score-rogii-lb-7-159.json"
)
RUNTIME_CELLS = (23, 26, 27, 29, 30, 31, 32)
OVERLAY_CELLS = (33, 35, 36, 37, 38, 39)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay Fleongg inference and all final public notebook overlays."
    )
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT.parent
        / "input"
        / "competitions"
        / "rogii-wellbore-geology-prediction",
    )
    parser.add_argument(
        "--models-root",
        type=Path,
        default=ROOT.parent
        / "input"
        / "datasets"
        / "fleongg"
        / "rogii-claude-models-pub",
    )
    parser.add_argument(
        "--sp45-input",
        type=Path,
        default=ROOT
        / "golden"
        / "aevion_kernel_output"
        / "sp45_projection_submission.csv",
    )
    parser.add_argument(
        "--physical-reference",
        type=Path,
        default=ROOT
        / "artifacts"
        / "aevion_stage4"
        / "sp45_chain"
        / "sub2_physical.csv",
    )
    parser.add_argument(
        "--train-reference",
        type=Path,
        default=ROOT
        / "artifacts"
        / "aevion_stage4"
        / "sp45_chain"
        / "same_id_train_reference.parquet",
    )
    parser.add_argument(
        "--golden-root",
        type=Path,
        default=ROOT / "golden" / "aevion_kernel_output",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts" / "aevion_stage4" / "fleongg_overlays",
    )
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


def lf_normalized_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(bytes([13, 10]), bytes([10]))


def load_notebook(path: Path) -> dict[str, Any]:
    outer = json.loads(path.read_text(encoding="utf-8"))
    source = outer["blob"]["source"]
    return json.loads(source) if isinstance(source, str) else source


def cell_source(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def cell_record(cells: list[dict[str, Any]], index: int) -> dict[str, Any]:
    source = cell_source(cells[index])
    return {
        "index": index,
        "id": cells[index].get("id"),
        "execution_count": cells[index].get("execution_count"),
        "lines": len(source.splitlines()),
        "sha256": sha256_bytes(source.encode("utf-8")),
    }


@contextmanager
def working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def initialize_runtime(
    notebook_path: Path, data_root: Path, output_root: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    notebook = load_notebook(notebook_path)
    cells = notebook["cells"]
    generated_path = ROOT / "generated" / "fleongg_inference_runtime.py"
    generated_path.parent.mkdir(parents=True, exist_ok=True)

    override = """
# Local path override inserted after the public Fleongg CFG cell.
CFG.DATA = Path(os.environ["AEVION_STAGE4_DATASET_PATH"])
CFG.OUT = Path(os.environ["AEVION_STAGE4_FLEONGG_OUT"])
CFG.SHOW_FIGS = False
CFG.FAST = False
CFG.N_TRAIN_WELLS = 0
"""
    source_parts = [
        "# Generated from the public Aevion notebook. Do not edit manually.\n",
        "# Source cells: 23, 26, 27, 29, 30, 31, 32.\n\n",
        cell_source(cells[23]),
        override,
    ]
    for index in RUNTIME_CELLS[1:]:
        source_parts.extend(["\n\n", cell_source(cells[index])])
    source_parts.append("\n")
    generated_bytes = "".join(source_parts).encode("utf-8")
    if not generated_path.exists() or generated_path.read_bytes() != generated_bytes:
        generated_path.write_bytes(generated_bytes)

    os.environ["AEVION_STAGE4_DATASET_PATH"] = str(data_root.resolve())
    os.environ["AEVION_STAGE4_FLEONGG_OUT"] = str(output_root.resolve())
    os.environ["ROGII_DATA"] = str(data_root.resolve())
    os.environ["SHOW_FIGS"] = "0"
    os.environ["FAST"] = "0"
    os.environ["N_TRAIN_WELLS"] = "0"
    os.environ["ROGII_GOLD_PROFILE"] = "conservative"

    module_name = "fleongg_inference_runtime"
    spec = importlib.util.spec_from_file_location(module_name, generated_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import generated runtime: {generated_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    started = time.perf_counter()
    with working_directory(output_root):
        spec.loader.exec_module(module)
    namespace = vars(module)
    runtime = {
        "notebook": file_record(notebook_path),
        "generated_cells": [cell_record(cells, index) for index in RUNTIME_CELLS],
        "executed_later_cells": [cell_record(cells, index) for index in OVERLAY_CELLS],
        "skipped_plot_cells": [cell_record(cells, index) for index in (24, 25, 28, 34)],
        "generated_module": file_record(generated_path),
        "module_import_seconds": time.perf_counter() - started,
    }
    return namespace, cells, runtime


def validate_submission(frame: pd.DataFrame, sample: pd.DataFrame, name: str) -> None:
    if list(frame.columns) != ["id", "tvt"]:
        raise RuntimeError(f"Invalid columns for {name}: {list(frame.columns)}")
    if len(frame) != len(sample) or frame["id"].nunique() != len(sample):
        raise RuntimeError(f"Invalid row or ID count for {name}")
    if not frame["id"].astype(str).equals(sample["id"].astype(str)):
        raise RuntimeError(f"ID order differs from sample for {name}")
    if not np.isfinite(frame["tvt"].to_numpy(np.float64)).all():
        raise RuntimeError(f"Non-finite TVT values for {name}")


def difference_stats(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, Any]:
    aligned = left.merge(
        right,
        on="id",
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    difference = aligned["tvt_left"].to_numpy(np.float64) - aligned[
        "tvt_right"
    ].to_numpy(np.float64)
    if not np.isfinite(difference).all():
        raise RuntimeError("Submission comparison contains non-finite values")
    absolute = np.abs(difference)
    return {
        "rows": len(aligned),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "mean_abs": float(np.mean(absolute)),
        "p95_abs": float(np.quantile(absolute, 0.95)),
        "max_abs": float(np.max(absolute)),
        "changed_rows": int(np.count_nonzero(difference)),
    }


def capture_submission(
    working_submission: Path,
    destination: Path,
    sample: pd.DataFrame,
    name: str,
) -> pd.DataFrame:
    shutil.copyfile(working_submission, destination)
    frame = pd.read_csv(destination, usecols=["id", "tvt"])
    validate_submission(frame, sample, name)
    return frame


def execute_cell(index: int, cells: list[dict[str, Any]], namespace: dict[str, Any]) -> float:
    started = time.perf_counter()
    exec(
        compile(cell_source(cells[index]), f"<notebook-cell-{index}>", "exec"),
        namespace,
    )
    return time.perf_counter() - started


def execute_fleongg_main(
    namespace: dict[str, Any],
    cells: list[dict[str, Any]],
    models_root: Path,
) -> tuple[pd.DataFrame, Any, float]:
    source = cell_source(cells[33])
    marker = "sub, cv_final = main()"
    if marker not in source:
        raise RuntimeError("Could not split notebook cell 33 before main()")
    definitions = source.split(marker, 1)[0]
    exec(compile(definitions, "<notebook-cell-33-definitions>", "exec"), namespace)
    namespace["_find_models"] = lambda: models_root
    started = time.perf_counter()
    sub, cv_final = namespace["main"]()
    elapsed = time.perf_counter() - started
    namespace["sub"] = sub
    namespace["cv_final"] = cv_final
    return sub[["id", "tvt"]].copy(), cv_final, elapsed


def model_inventory(models_root: Path) -> dict[str, Any]:
    features_path = models_root / "features.json"
    if not features_path.exists():
        raise FileNotFoundError(features_path)
    features = json.loads(features_path.read_text(encoding="utf-8"))
    models = sorted(models_root.glob("lgb*.pkl"))
    if len(models) != 3:
        raise RuntimeError(f"Expected 3 Fleongg models, found {len(models)}")
    return {
        "root": str(models_root.resolve()),
        "feature_count": len(features),
        "features": file_record(features_path),
        "models": [file_record(path) for path in models],
    }


def stage_ledger(stages: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for index, (name, frame) in enumerate(stages):
        row: dict[str, Any] = {
            "order": index,
            "stage": name,
            "rows": len(frame),
            "mean_tvt": float(frame["tvt"].mean()),
            "std_tvt": float(frame["tvt"].std()),
        }
        if index:
            row.update(difference_stats(frame, stages[index - 1][1]))
        else:
            row.update(
                {
                    "rmse": 0.0,
                    "mean_abs": 0.0,
                    "p95_abs": 0.0,
                    "max_abs": 0.0,
                    "changed_rows": 0,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def score_against_train_reference(
    stages: list[tuple[str, pd.DataFrame]], reference_path: Path
) -> pd.DataFrame:
    reference = pd.read_parquet(reference_path)
    rows: list[dict[str, Any]] = []
    for name, frame in stages:
        aligned = reference.merge(frame, on="id", how="inner", validate="one_to_one")
        error = aligned["tvt"].to_numpy(np.float64) - aligned[
            "tvt_train_reference"
        ].to_numpy(np.float64)
        absolute = np.abs(error)
        rows.append(
            {
                "stage": name,
                "rows": len(aligned),
                "rmse": float(np.sqrt(np.mean(error * error))),
                "mae": float(np.mean(absolute)),
                "bias": float(np.mean(error)),
                "p95_abs": float(np.quantile(absolute, 0.95)),
                "max_abs": float(np.max(absolute)),
            }
        )
    return pd.DataFrame(rows)


def compare_named_outputs(
    output_root: Path, golden_root: Path, sample: pd.DataFrame
) -> pd.DataFrame:
    names = [
        "fleongg_pretrained_submission.csv",
        "sp45_projection_submission.csv",
        "submission_sp45_fleongg_w0.50.csv",
        "submission_sp45_fleongg_w0.52.csv",
        "submission_sp45_fleongg_w0.55.csv",
        "submission_sp45_fleongg_w0.58.csv",
        "submission_sp45_fleongg_w0.60.csv",
        "submission_version2_refactor_copy.csv",
        "submission_public_self_verified.csv",
        "submission_gold_prefix_aggressive.csv",
        "submission_gold_prefix_balanced.csv",
        "submission_gold_prefix_conservative.csv",
        "submission.csv",
    ]
    rows: list[dict[str, Any]] = []
    for name in names:
        local_path = output_root / name
        golden_path = golden_root / name
        if not local_path.exists() or not golden_path.exists():
            rows.append({"file": name, "status": "missing"})
            continue
        local = pd.read_csv(local_path, usecols=["id", "tvt"])
        golden = pd.read_csv(golden_path, usecols=["id", "tvt"])
        validate_submission(local, sample, f"local {name}")
        validate_submission(golden, sample, f"golden {name}")
        rows.append(
            {
                "file": name,
                "status": "compared",
                **difference_stats(local, golden),
                "local_sha256": sha256_file(local_path),
                "golden_sha256": sha256_file(golden_path),
                "hash_equal": sha256_file(local_path) == sha256_file(golden_path),
                "local_lf_sha256": sha256_bytes(lf_normalized_bytes(local_path)),
                "lf_normalized_hash_equal": (
                    sha256_bytes(lf_normalized_bytes(local_path))
                    == sha256_file(golden_path)
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)

    sample_path = args.data_root / "sample_submission.csv"
    sample = pd.read_csv(sample_path, usecols=["id"])
    models = model_inventory(args.models_root)
    namespace, cells, runtime = initialize_runtime(
        args.notebook, args.data_root, args.output_root
    )

    working_submission = args.output_root / "submission.csv"
    sp45_path = args.output_root / "sp45_projection_submission.csv"
    shutil.copyfile(args.sp45_input, sp45_path)
    sp45 = pd.read_csv(sp45_path, usecols=["id", "tvt"])
    validate_submission(sp45, sample, "SP45 input")

    cell_timings: dict[str, float] = {}
    with working_directory(args.output_root):
        fleongg, cv_final, cell_timings["cell33_main"] = execute_fleongg_main(
            namespace, cells, args.models_root.resolve()
        )
        validate_submission(fleongg, sample, "Fleongg main")
        fleongg_snapshot = capture_submission(
            working_submission,
            args.output_root / "snapshot_01_fleongg.csv",
            sample,
            "Fleongg snapshot",
        )

        cell_timings["cell35_blend"] = execute_cell(35, cells, namespace)
        blend_snapshot = capture_submission(
            working_submission,
            args.output_root / "snapshot_02_blend_w055.csv",
            sample,
            "0.55 blend snapshot",
        )

        cell_timings["cell36_guarded_override"] = execute_cell(36, cells, namespace)
        guarded_snapshot = capture_submission(
            working_submission,
            args.output_root / "snapshot_03_guarded_physical.csv",
            sample,
            "guarded physical snapshot",
        )
        guarded_ok = int(namespace.get("_n_ok", -1))
        guarded_skip = int(namespace.get("_n_skip", -1))
        if guarded_ok != 3 or guarded_skip != 0:
            raise RuntimeError(
                f"Guarded override contract failed: ok={guarded_ok}, skip={guarded_skip}"
            )

        before_audit = guarded_snapshot.copy()
        cell_timings["cell37_artifact_audit"] = execute_cell(37, cells, namespace)
        after_audit = pd.read_csv(working_submission, usecols=["id", "tvt"])
        audit_prediction_change = difference_stats(after_audit, before_audit)
        if audit_prediction_change["max_abs"] != 0.0:
            raise RuntimeError("Cell 37 changed predictions")

        cell_timings["cell38_gold_prefix"] = execute_cell(38, cells, namespace)
        gold_snapshot = capture_submission(
            working_submission,
            args.output_root / "snapshot_04_gold_prefix.csv",
            sample,
            "Gold-prefix snapshot",
        )

        cell_timings["cell39_xr_recovery"] = execute_cell(39, cells, namespace)
        final_snapshot = capture_submission(
            working_submission,
            args.output_root / "snapshot_05_xr_recovery_final.csv",
            sample,
            "XR recovery snapshot",
        )

    physical = pd.read_csv(args.physical_reference, usecols=["id", "tvt"])
    validate_submission(physical, sample, "physical reference")
    guarded_vs_physical = difference_stats(guarded_snapshot, physical)
    if guarded_vs_physical["max_abs"] > 1e-9:
        raise RuntimeError(
            f"Guarded output differs from physical reference: {guarded_vs_physical}"
        )

    gold_audit_path = args.output_root / "gold_prefix_submission_audit.json"
    gold_audit = json.loads(gold_audit_path.read_text(encoding="utf-8"))
    if gold_audit.get("selected_profile") != "conservative":
        raise RuntimeError(f"Unexpected Gold profile: {gold_audit}")
    gold_vs_guarded = difference_stats(gold_snapshot, guarded_snapshot)
    if gold_vs_guarded["max_abs"] > 1e-9:
        raise RuntimeError(f"Gold layer changed guarded physical output: {gold_vs_guarded}")

    xr_audit = namespace.get("_xr_audit")
    if not isinstance(xr_audit, pd.DataFrame) or xr_audit.empty:
        raise RuntimeError("XR recovery audit is missing")
    xr_audit_path = args.output_root / "xr_recovery_audit.csv"
    xr_audit.to_csv(xr_audit_path, index=False)
    xr_accepted = int((xr_audit["accepted"].astype(str) != "").sum())
    xr_rows = int(xr_audit["rows_overridden"].sum())
    if xr_accepted != 3 or xr_rows != len(sample):
        raise RuntimeError(
            f"XR recovery contract failed: accepted={xr_accepted}, rows={xr_rows}"
        )

    stages = [
        ("00_sp45_projection_input", sp45),
        ("01_fleongg_pretrained", fleongg_snapshot),
        ("02_sp45_fleongg_w0.55", blend_snapshot),
        ("03_guarded_physical_override", guarded_snapshot),
        ("04_gold_prefix_conservative", gold_snapshot),
        ("05_xr_same_id_recovery", final_snapshot),
    ]
    ledger = stage_ledger(stages)
    ledger_path = args.output_root / "overwrite_ledger.csv"
    ledger.to_csv(ledger_path, index=False)
    train_metrics = score_against_train_reference(stages, args.train_reference)
    train_metrics_path = args.output_root / "stage_same_id_train_metrics.csv"
    train_metrics.to_csv(train_metrics_path, index=False)

    golden_comparison = compare_named_outputs(
        args.output_root, args.golden_root, sample
    )
    golden_comparison_path = args.output_root / "golden_numeric_comparison.csv"
    golden_comparison.to_csv(golden_comparison_path, index=False)
    final_row = golden_comparison.loc[golden_comparison["file"] == "submission.csv"]
    if final_row.empty or float(final_row.iloc[0]["max_abs"]) > 1e-9:
        raise RuntimeError("Final submission does not reproduce the golden final output")
    exact_after_lf = [
        "submission_version2_refactor_copy.csv",
        "submission_public_self_verified.csv",
        "submission_gold_prefix_aggressive.csv",
        "submission_gold_prefix_balanced.csv",
        "submission_gold_prefix_conservative.csv",
        "submission.csv",
    ]
    exact_rows = golden_comparison.loc[
        golden_comparison["file"].isin(exact_after_lf)
    ]
    if len(exact_rows) != len(exact_after_lf) or not exact_rows[
        "lf_normalized_hash_equal"
    ].astype(bool).all():
        raise RuntimeError("Final overlay artifacts are not byte-exact after LF normalization")
    kaggle_exact_path = args.output_root / "submission_public_7x_exact.csv"
    kaggle_exact_path.write_bytes(lf_normalized_bytes(working_submission))

    manifest = {
        "status": "pass",
        "elapsed_seconds": time.perf_counter() - started,
        "script": file_record(Path(__file__)),
        "runtime": runtime,
        "models": models,
        "inputs": {
            "sample": file_record(sample_path),
            "sp45": file_record(args.sp45_input),
            "physical_reference": file_record(args.physical_reference),
            "train_reference": file_record(args.train_reference),
        },
        "cell_timings_seconds": cell_timings,
        "fleongg": {
            "cv_final": cv_final,
            "golden_difference": difference_stats(
                fleongg_snapshot,
                pd.read_csv(
                    args.golden_root / "fleongg_pretrained_submission.csv",
                    usecols=["id", "tvt"],
                ),
            ),
        },
        "guarded_override": {
            "accepted_wells": guarded_ok,
            "skipped_wells": guarded_skip,
            "difference_vs_physical": guarded_vs_physical,
        },
        "artifact_audit_prediction_change": audit_prediction_change,
        "gold_prefix": {
            "audit": gold_audit,
            "difference_vs_guarded": gold_vs_guarded,
        },
        "xr_recovery": {
            "accepted_wells": xr_accepted,
            "rows_overridden": xr_rows,
            "audit": file_record(xr_audit_path),
        },
        "same_id_train_reference_note": (
            "Diagnostic only. These local same-ID train labels are not asserted to be "
            "the official hidden leaderboard labels."
        ),
        "stages": ledger.to_dict(orient="records"),
        "same_id_train_metrics": train_metrics.to_dict(orient="records"),
        "golden_numeric_comparison": golden_comparison.to_dict(orient="records"),
        "outputs": {
            "final_submission": file_record(working_submission),
            "kaggle_lf_exact_submission": file_record(kaggle_exact_path),
            "overwrite_ledger": file_record(ledger_path),
            "same_id_train_metrics": file_record(train_metrics_path),
            "golden_comparison": file_record(golden_comparison_path),
            "version2_audit": file_record(
                args.output_root / "version2_submission_audit.json"
            ),
            "gold_audit": file_record(gold_audit_path),
        },
    }
    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=True,
            default=lambda value: value.item()
            if isinstance(value, np.generic)
            else str(value),
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "status": manifest["status"],
                "fleongg_golden_difference": manifest["fleongg"][
                    "golden_difference"
                ],
                "guarded_override": manifest["guarded_override"],
                "gold_prefix_difference": manifest["gold_prefix"][
                    "difference_vs_guarded"
                ],
                "xr_recovery": manifest["xr_recovery"],
                "overwrite_ledger": manifest["stages"],
                "manifest": str(manifest_path.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
