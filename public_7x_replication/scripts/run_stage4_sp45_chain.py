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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay the public selector/physical/SP45 projection chain."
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
        "--artifact-root",
        type=Path,
        default=ROOT.parent
        / "input"
        / "datasets"
        / "ravaghi"
        / "wellbore-geology-prediction-artifacts",
    )
    parser.add_argument(
        "--ridge-pp-root",
        type=Path,
        default=ROOT / "artifacts" / "aevion_stage4" / "ridge_pp",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts" / "aevion_stage4" / "sp45_chain",
    )
    parser.add_argument(
        "--golden-root",
        type=Path,
        default=ROOT / "golden" / "aevion_kernel_output",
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


def initialize_runtime(
    notebook_path: Path, data_root: Path, artifact_root: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    notebook = load_notebook(notebook_path)
    cells = notebook["cells"]
    generated_path = ROOT / "generated" / "aevion_selector_physical_runtime.py"
    generated_path.parent.mkdir(parents=True, exist_ok=True)

    override = """
# Local path override inserted before the public selector/physical cell.
CFG.dataset_path = Path(os.environ["AEVION_STAGE4_DATASET_PATH"])
CFG.artifacts_path = Path(os.environ["AEVION_STAGE4_ARTIFACT_PATH"])
"""
    generated_source = (
        "# Generated from the public Aevion notebook. Do not edit manually.\n"
        "# Source cell indexes: 2, 3, 4.\n\n"
        + cell_source(cells[2])
        + "\n\n"
        + cell_source(cells[3])
        + override
        + "\n\n"
        + cell_source(cells[4])
        + "\n"
    )
    generated_bytes = generated_source.encode("utf-8")
    if not generated_path.exists() or generated_path.read_bytes() != generated_bytes:
        generated_path.write_bytes(generated_bytes)

    os.environ["AEVION_STAGE4_DATASET_PATH"] = str(data_root.resolve())
    os.environ["AEVION_STAGE4_ARTIFACT_PATH"] = str(artifact_root.resolve())
    module_name = "aevion_selector_physical_runtime"
    spec = importlib.util.spec_from_file_location(module_name, generated_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import generated runtime: {generated_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    started = time.perf_counter()
    spec.loader.exec_module(module)
    namespace = vars(module)
    runtime = {
        "notebook": file_record(notebook_path),
        "runtime_cells": [cell_record(cells, index) for index in (2, 3, 4)],
        "postprocessing_cells": [cell_record(cells, index) for index in (17, 18, 19, 20)],
        "generated_module": file_record(generated_path),
        "module_import_seconds": time.perf_counter() - started,
    }
    return namespace, cells, runtime


def finite_difference(left: np.ndarray, right: np.ndarray) -> dict[str, float | int]:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    if not np.isfinite(difference).all():
        raise RuntimeError("Comparison contains non-finite values")
    absolute = np.abs(difference)
    return {
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "mean_abs": float(np.mean(absolute)),
        "p95_abs": float(np.quantile(absolute, 0.95)),
        "max_abs": float(np.max(absolute)),
        "changed_rows": int(np.count_nonzero(difference)),
    }


def pair_metric(left: pd.Series, right: pd.Series) -> dict[str, float | int]:
    a = left.to_numpy(np.float64, copy=False)
    b = right.to_numpy(np.float64, copy=False)
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return {"rows": 0, "rmse": float("nan"), "mean_abs": float("nan"), "max_abs": float("nan")}
    difference = a[mask] - b[mask]
    absolute = np.abs(difference)
    return {
        "rows": int(mask.sum()),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "mean_abs": float(np.mean(absolute)),
        "max_abs": float(np.max(absolute)),
    }


def formation_reference(hw: pd.DataFrame, tw: pd.DataFrame) -> dict[str, Any]:
    geology = tw.dropna(subset=["Geology"])
    ref_col = "EGFDU"
    ref_tvt = geology.loc[geology["Geology"] == ref_col, "TVT"].min()
    if pd.isna(ref_tvt):
        ref_col = str(geology["Geology"].iloc[0])
        ref_tvt = geology.loc[geology["Geology"] == ref_col, "TVT"].min()
    raw = float(ref_tvt) - (hw["Z"] - hw[ref_col])
    offset = float((hw["TVT"] - raw).mean())
    return {"reference_formation": ref_col, "reference_tvt": float(ref_tvt), "offset": offset}


def build_direct_physical_reference(
    namespace: dict[str, Any], sample: pd.DataFrame, data_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample_meta = sample[["id"]].copy()
    sample_meta["well"] = sample_meta["id"].str[:8]
    sample_meta["row_idx"] = sample_meta["id"].str[9:].astype(int)

    train_wells = {
        path.stem.replace("__horizontal_well", "")
        for path in (data_root / "train").glob("*__horizontal_well.csv")
    }
    test_wells = sorted(
        path.stem.replace("__horizontal_well", "")
        for path in (data_root / "test").glob("*__horizontal_well.csv")
    )
    rows: list[dict[str, Any]] = []
    truth_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []

    for well in test_wells:
        in_train = well in train_wells
        if not in_train:
            raise RuntimeError(f"Test well has no same-ID train well: {well}")
        hw_test, _ = namespace["load_well"](well, "test")
        hw_train, tw_train = namespace["load_well"](well, "train")
        if len(hw_test) != len(hw_train):
            raise RuntimeError(f"Train/test row mismatch for {well}")

        selector_input = hw_test.copy()
        selector_input["TVT_input"] = hw_train["TVT_input"].to_numpy(copy=True)
        selector_code, selector_variant, n_eval, z_span = namespace[
            "selector_well_code"
        ](selector_input)
        physical = namespace["tvt_from_contacts"](hw_train, tw_train)
        if len(physical) != len(hw_train) or not np.isfinite(physical.to_numpy(np.float64)).all():
            raise RuntimeError(f"Invalid physical prediction for {well}")

        selected = sample_meta.loc[sample_meta["well"] == well]
        indices = selected["row_idx"].to_numpy(np.int64, copy=False)
        physical_values = physical.iloc[indices].to_numpy(np.float64, copy=False)
        truth_values = hw_train["TVT"].iloc[indices].to_numpy(np.float64, copy=False)
        for identifier, value, truth in zip(selected["id"], physical_values, truth_values):
            rows.append({"id": identifier, "tvt": float(value)})
            truth_rows.append(
                {"id": identifier, "well": well, "tvt_train_reference": float(truth)}
            )

        reference = formation_reference(hw_train, tw_train)
        audits.append(
            {
                "well": well,
                "in_train": in_train,
                "train_rows": len(hw_train),
                "test_rows": len(hw_test),
                "submission_rows": len(selected),
                "selector_code": int(selector_code),
                "selector_variant": str(selector_variant),
                "selector_n_eval": int(n_eval),
                "selector_z_span": float(z_span),
                "physical_rmse_vs_same_id_train": float(
                    np.sqrt(np.mean((physical_values - truth_values) ** 2))
                ),
                "md_train_test": pair_metric(hw_train["MD"], hw_test["MD"]),
                "z_train_test": pair_metric(hw_train["Z"], hw_test["Z"]),
                "gr_train_test": pair_metric(hw_train["GR"], hw_test["GR"]),
                "visible_tvt_input_train_test": pair_metric(
                    hw_train["TVT_input"], hw_test["TVT_input"]
                ),
                **reference,
            }
        )

    direct = sample[["id"]].merge(
        pd.DataFrame(rows), on="id", how="left", validate="one_to_one"
    )
    truth = sample[["id"]].merge(
        pd.DataFrame(truth_rows), on="id", how="left", validate="one_to_one"
    )
    if direct["tvt"].isna().any() or truth["tvt_train_reference"].isna().any():
        raise RuntimeError("Direct physical reference is incomplete")
    return direct, truth, pd.DataFrame(audits)


def execute_cell17_output_equivalent(
    namespace: dict[str, Any], cells: list[dict[str, Any]]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    calls: dict[str, list[dict[str, int]]] = {"pf": [], "beam": []}

    def pf_stub(
        hw: pd.DataFrame,
        tw: pd.DataFrame,
        scales: tuple[float, ...] | None = None,
        n_particles: int = 500,
        n_seeds: int = 128,
    ) -> dict[str, np.ndarray]:
        if scales is None:
            scales = tuple(namespace["SELECTOR_SCALES"])
        values = (
            hw["TVT_input"]
            .ffill()
            .bfill()
            .fillna(0.0)
            .to_numpy(np.float64, copy=True)
        )
        calls["pf"].append(
            {"rows": len(hw), "n_particles": n_particles, "n_seeds": n_seeds}
        )
        output = {f"pf_scale_{scale:g}": values.copy() for scale in scales}
        output["pf_mean"] = values.copy()
        return output

    def beam_stub(hw: pd.DataFrame, tw: pd.DataFrame) -> np.ndarray:
        calls["beam"].append({"rows": len(hw)})
        return (
            hw["TVT_input"]
            .ffill()
            .bfill()
            .fillna(0.0)
            .to_numpy(np.float64, copy=True)
        )

    original_pf = namespace["run_pf_lik_ensemble_scales"]
    original_beam = namespace["run_beam_ensemble"]
    namespace["run_pf_lik_ensemble_scales"] = pf_stub
    namespace["run_beam_ensemble"] = beam_stub
    started = time.perf_counter()
    try:
        exec(compile(cell_source(cells[17]), "<notebook-cell-17>", "exec"), namespace)
        exec(compile(cell_source(cells[18]), "<notebook-cell-18>", "exec"), namespace)
        sub2 = namespace["sub_2"][["id", "tvt"]].copy()
    finally:
        namespace["run_pf_lik_ensemble_scales"] = original_pf
        namespace["run_beam_ensemble"] = original_beam
    audit = {
        "execution_seconds": time.perf_counter() - started,
        "pf_calls": calls["pf"],
        "beam_calls": calls["beam"],
        "pf_beam_mode": "output-equivalent stubs",
        "justification": (
            "All test wells have successful same-ID physical predictions; notebook cell 17 "
            "selects tvt_phys for every submission row, so selector arrays are not read by sub_2."
        ),
    }
    return sub2, audit


@contextmanager
def working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def validate_submission(frame: pd.DataFrame, sample: pd.DataFrame, name: str) -> None:
    if list(frame.columns) != ["id", "tvt"]:
        raise RuntimeError(f"Invalid columns for {name}: {list(frame.columns)}")
    if len(frame) != len(sample) or frame["id"].nunique() != len(sample):
        raise RuntimeError(f"Invalid row or ID count for {name}")
    if not frame["id"].astype(str).equals(sample["id"].astype(str)):
        raise RuntimeError(f"ID order differs from sample for {name}")
    if not np.isfinite(frame["tvt"].to_numpy(np.float64)).all():
        raise RuntimeError(f"Non-finite TVT values for {name}")


def execute_blend_and_projection(
    namespace: dict[str, Any],
    cells: list[dict[str, Any]],
    sub1: pd.DataFrame,
    sub2: pd.DataFrame,
    sample: pd.DataFrame,
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    local_namespace = dict(namespace)
    local_namespace["sub_1"] = sub1.copy()
    local_namespace["sub_2"] = sub2.copy()
    submission_path = run_dir / "submission.csv"
    blend_path = run_dir / "blend_submission.csv"
    projection_path = run_dir / "sp45_projection_submission.csv"
    started = time.perf_counter()
    with working_directory(run_dir):
        exec(compile(cell_source(cells[19]), "<notebook-cell-19>", "exec"), local_namespace)
        blend = pd.read_csv(submission_path, usecols=["id", "tvt"])
        shutil.copyfile(submission_path, blend_path)
        exec(compile(cell_source(cells[20]), "<notebook-cell-20>", "exec"), local_namespace)
        projection = pd.read_csv(submission_path, usecols=["id", "tvt"])
        shutil.copyfile(submission_path, projection_path)
    validate_submission(blend, sample, f"{run_dir.name} blend")
    validate_submission(projection, sample, f"{run_dir.name} projection")
    return blend, projection, {
        "execution_seconds": time.perf_counter() - started,
        "projection_wells": int(local_namespace.get("_n_ok", -1)),
        "projection_move": finite_difference(
            projection["tvt"].to_numpy(np.float64),
            blend["tvt"].to_numpy(np.float64),
        ),
        "outputs": {
            "blend": file_record(blend_path),
            "projection": file_record(projection_path),
        },
    }


def score_candidate(
    name: str, candidate: pd.DataFrame, truth: pd.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame]:
    aligned = truth.merge(
        candidate[["id", "tvt"]], on="id", how="inner", validate="one_to_one"
    )
    error = aligned["tvt"].to_numpy(np.float64) - aligned[
        "tvt_train_reference"
    ].to_numpy(np.float64)
    absolute = np.abs(error)
    overall = {
        "candidate": name,
        "rows": len(aligned),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "mae": float(np.mean(absolute)),
        "bias": float(np.mean(error)),
        "p95_abs": float(np.quantile(absolute, 0.95)),
        "max_abs": float(np.max(absolute)),
    }
    detail = aligned[["id", "well"]].copy()
    detail["candidate"] = name
    detail["error"] = error
    detail["abs_error"] = absolute
    detail["sq_error"] = error * error
    per_well = detail.groupby(["candidate", "well"], as_index=False).agg(
        rows=("id", "size"),
        mse=("sq_error", "mean"),
        mae=("abs_error", "mean"),
        bias=("error", "mean"),
        p95_abs=("abs_error", lambda value: float(np.quantile(value, 0.95))),
        max_abs=("abs_error", "max"),
    )
    per_well["rmse"] = np.sqrt(per_well.pop("mse"))
    return overall, per_well


def compare_submissions(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, Any]:
    aligned = left.merge(
        right,
        on="id",
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    return {
        "rows": len(aligned),
        **finite_difference(
            aligned["tvt_left"].to_numpy(np.float64),
            aligned["tvt_right"].to_numpy(np.float64),
        ),
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    namespace, cells, runtime = initialize_runtime(
        args.notebook, args.data_root, args.artifact_root
    )

    sample_path = args.data_root / "sample_submission.csv"
    sample = pd.read_csv(sample_path, usecols=["id"])
    direct_sub2, truth, well_audit = build_direct_physical_reference(
        namespace, sample, args.data_root
    )
    sub2, selector_execution = execute_cell17_output_equivalent(namespace, cells)
    sub2 = sample[["id"]].merge(sub2, on="id", how="left", validate="one_to_one")
    validate_submission(sub2, sample, "cell17 sub_2")
    physical_equivalence = compare_submissions(sub2, direct_sub2)
    if physical_equivalence["max_abs"] > 1e-12:
        raise RuntimeError(f"Cell 17 sub_2 differs from direct physical result: {physical_equivalence}")

    sub2_path = args.output_root / "sub2_physical.csv"
    truth_path = args.output_root / "same_id_train_reference.parquet"
    well_audit_path = args.output_root / "selector_physical_audit.csv"
    sub2.to_csv(sub2_path, index=False)
    truth.to_parquet(truth_path, index=False)
    serializable_audit = well_audit.copy()
    for column in [
        "md_train_test",
        "z_train_test",
        "gr_train_test",
        "visible_tvt_input_train_test",
    ]:
        serializable_audit[column] = serializable_audit[column].map(json.dumps)
    serializable_audit.to_csv(well_audit_path, index=False)

    sub1_run1_path = args.ridge_pp_root / "sub1_pp_run1.csv"
    sub1_repeat_path = args.ridge_pp_root / "sub1_pp_repeat.csv"
    sub1_run1 = pd.read_csv(sub1_run1_path, usecols=["id", "tvt"])
    sub1_repeat = pd.read_csv(sub1_repeat_path, usecols=["id", "tvt"])
    validate_submission(sub1_run1, sample, "sub1 run1")
    validate_submission(sub1_repeat, sample, "sub1 repeat")

    blend_run1, projection_run1, run1_audit = execute_blend_and_projection(
        namespace, cells, sub1_run1, sub2, sample, args.output_root / "run1"
    )
    blend_repeat, projection_repeat, repeat_audit = execute_blend_and_projection(
        namespace, cells, sub1_repeat, sub2, sample, args.output_root / "repeat"
    )

    stages = {
        "sub1_pp": (sub1_run1, sub1_repeat),
        "blend_0.3_0.7": (blend_run1, blend_repeat),
        "sp45_projection": (projection_run1, projection_repeat),
    }
    stability_rows = []
    for name, (first, second) in stages.items():
        stability_rows.append({"stage": name, **compare_submissions(first, second)})
    stability = pd.DataFrame(stability_rows)
    baseline_mean_abs = float(
        stability.loc[stability["stage"] == "sub1_pp", "mean_abs"].iloc[0]
    )
    stability["mean_abs_fraction_of_sub1"] = stability["mean_abs"] / baseline_mean_abs
    stability_path = args.output_root / "stability_by_stage.csv"
    stability.to_csv(stability_path, index=False)

    candidates: dict[str, pd.DataFrame] = {
        "sub1_pp_run1": sub1_run1,
        "sub1_pp_repeat": sub1_repeat,
        "sub2_physical": sub2,
        "blend_run1": blend_run1,
        "blend_repeat": blend_repeat,
        "sp45_projection_run1": projection_run1,
        "sp45_projection_repeat": projection_repeat,
    }
    golden_names = [
        "sp45_projection_submission.csv",
        "fleongg_pretrained_submission.csv",
        "submission_sp45_fleongg_w0.55.csv",
        "submission_public_self_verified.csv",
        "submission_gold_prefix_conservative.csv",
        "submission.csv",
    ]
    golden_records: dict[str, Any] = {}
    for filename in golden_names:
        path = args.golden_root / filename
        if path.exists():
            frame = pd.read_csv(path, usecols=["id", "tvt"])
            validate_submission(frame, sample, f"golden {filename}")
            key = "golden_" + path.stem
            candidates[key] = frame
            golden_records[filename] = file_record(path)

    overall_rows: list[dict[str, Any]] = []
    per_well_rows: list[pd.DataFrame] = []
    for name, candidate in candidates.items():
        overall, per_well = score_candidate(name, candidate, truth)
        overall_rows.append(overall)
        per_well_rows.append(per_well)
    overall_metrics = pd.DataFrame(overall_rows).sort_values("rmse", ignore_index=True)
    per_well_metrics = pd.concat(per_well_rows, ignore_index=True)
    overall_path = args.output_root / "candidate_same_id_train_metrics.csv"
    per_well_path = args.output_root / "candidate_same_id_train_metrics_by_well.csv"
    overall_metrics.to_csv(overall_path, index=False)
    per_well_metrics.to_csv(per_well_path, index=False)

    golden_sp45 = candidates.get("golden_sp45_projection_submission")
    golden_comparison: dict[str, Any] = {}
    if golden_sp45 is not None:
        golden_comparison = {
            "run1": compare_submissions(projection_run1, golden_sp45),
            "repeat": compare_submissions(projection_repeat, golden_sp45),
        }
    golden_physical_comparison: dict[str, Any] = {}
    for key in [
        "golden_submission_public_self_verified",
        "golden_submission_gold_prefix_conservative",
        "golden_submission",
    ]:
        if key in candidates:
            golden_physical_comparison[key] = compare_submissions(
                sub2, candidates[key]
            )

    expected_wells = len(well_audit)
    selector_stub_contract = bool(
        len(selector_execution["pf_calls"]) == expected_wells
        and len(selector_execution["beam_calls"]) == expected_wells
    )
    all_physical = bool(
        expected_wells == 3
        and well_audit["in_train"].all()
        and physical_equivalence["max_abs"] <= 1e-12
    )
    if not selector_stub_contract:
        raise RuntimeError(f"Selector stub call contract failed: {selector_execution}")
    if not all_physical:
        raise RuntimeError("Not every submission row was proven to use the physical branch")
    if run1_audit["projection_wells"] != 3 or repeat_audit["projection_wells"] != 3:
        raise RuntimeError("Projection did not complete for all three wells")
    manifest = {
        "status": "pass",
        "elapsed_seconds": time.perf_counter() - started,
        "script": file_record(Path(__file__)),
        "runtime": runtime,
        "sample_submission": file_record(sample_path),
        "branch_proof": {
            "test_wells": int(len(well_audit)),
            "all_test_wells_have_same_id_train": bool(well_audit["in_train"].all()),
            "all_rows_use_physical_branch": all_physical,
            "selector_stub_contract": selector_stub_contract,
            "selector_arrays_consumed_by_submission": False,
            "cell17_vs_direct_physical": physical_equivalence,
            "selector_execution": selector_execution,
        },
        "runs": {"run1": run1_audit, "repeat": repeat_audit},
        "stability": stability.to_dict(orient="records"),
        "golden_sp45_comparison": golden_comparison,
        "golden_physical_comparison": golden_physical_comparison,
        "same_id_train_reference_note": (
            "Diagnostic only: these labels come from local same-ID train wells and are not "
            "claimed to be the official hidden leaderboard labels."
        ),
        "same_id_train_metrics": overall_metrics.to_dict(orient="records"),
        "golden_inputs": golden_records,
        "outputs": {
            "sub2_physical": file_record(sub2_path),
            "same_id_train_reference": file_record(truth_path),
            "selector_physical_audit": file_record(well_audit_path),
            "stability_by_stage": file_record(stability_path),
            "candidate_metrics": file_record(overall_path),
            "candidate_metrics_by_well": file_record(per_well_path),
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
                "branch_proof": manifest["branch_proof"],
                "stability": manifest["stability"],
                "golden_sp45_comparison": manifest["golden_sp45_comparison"],
                "same_id_train_metrics": overall_metrics[
                    ["candidate", "rmse", "mae", "bias"]
                ].to_dict(orient="records"),
                "manifest": str(manifest_path.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
