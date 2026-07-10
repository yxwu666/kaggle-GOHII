from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[1]
PP_PARAMS = {"alpha": 1.0, "tau": 85.0, "w_pf": 0.09}
EXPECTED_RIDGE_RMSE = 10.412896849921259


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay the public Aevion Ridge postprocessing stage."
    )
    parser.add_argument(
        "--stage3-root",
        type=Path,
        default=ROOT / "artifacts" / "aevion_stage3",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts" / "aevion_stage4" / "ridge_pp",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT.parent
        / "input"
        / "competitions"
        / "rogii-wellbore-geology-prediction",
    )
    parser.add_argument(
        "--golden-root",
        type=Path,
        default=ROOT / "golden" / "aevion_kernel_output",
    )
    return parser.parse_args()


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


def rmse_from_sse(sse: float, rows: int) -> float:
    return math.sqrt(sse / rows)


def apply_pp(frame: pd.DataFrame) -> np.ndarray:
    base = frame["last_known_tvt"].to_numpy(np.float64, copy=False)
    ridge = frame["ridge"].to_numpy(np.float64, copy=False)
    pf_delta = frame["pf_ancc"].to_numpy(np.float64, copy=False) - base
    delta = ridge * (1.0 - PP_PARAMS["w_pf"]) + pf_delta * PP_PARAMS["w_pf"]
    if PP_PARAMS["tau"]:
        md_since = frame["md_since"].to_numpy(np.float64, copy=False)
        delta *= 1.0 - np.exp(-np.maximum(md_since, 0.0) / PP_PARAMS["tau"])
    return base + delta * PP_PARAMS["alpha"]


def smooth_prediction(frame: pd.DataFrame, window: int = 17, order: int = 3) -> pd.DataFrame:
    result = frame.copy()
    for _, group in result.groupby("well", sort=False):
        values = group["pred"].to_numpy(np.float64, copy=True)
        width = min(window, len(values))
        if width % 2 == 0:
            width -= 1
        if width >= order + 2:
            values = savgol_filter(values, width, order)
        result.loc[group.index, "pred"] = values
    return result


def replay_oof(parts: list[Path]) -> tuple[dict[str, Any], pd.DataFrame, float]:
    required = [
        "well",
        "id",
        "target",
        "last_known_tvt",
        "pf_ancc",
        "md_since",
        "ridge",
    ]
    rows = 0
    sums = {
        "last_known_sse": 0.0,
        "ridge_sse": 0.0,
        "pf_sse": 0.0,
        "ridge_pp_sse": 0.0,
        "base": 0.0,
        "target": 0.0,
    }
    grouped_parts: list[pd.DataFrame] = []
    part_rows: list[int] = []

    for path in parts:
        frame = pd.read_parquet(path, columns=required)
        numeric = frame[required[2:]].to_numpy(np.float64, copy=False)
        if not np.isfinite(numeric).all():
            raise RuntimeError(f"Non-finite OOF input in {path}")

        target = frame["target"].to_numpy(np.float64, copy=False)
        base = frame["last_known_tvt"].to_numpy(np.float64, copy=False)
        ridge = frame["ridge"].to_numpy(np.float64, copy=False)
        pf_delta = frame["pf_ancc"].to_numpy(np.float64, copy=False) - base
        pp_absolute = apply_pp(frame)
        pp_delta = pp_absolute - base

        last_error = -target
        ridge_error = ridge - target
        pf_error = pf_delta - target
        pp_error = pp_delta - target

        sums["last_known_sse"] += float(np.dot(last_error, last_error))
        sums["ridge_sse"] += float(np.dot(ridge_error, ridge_error))
        sums["pf_sse"] += float(np.dot(pf_error, pf_error))
        sums["ridge_pp_sse"] += float(np.dot(pp_error, pp_error))
        sums["base"] += float(base.sum(dtype=np.float64))
        sums["target"] += float(target.sum(dtype=np.float64))

        metrics = pd.DataFrame(
            {
                "well": frame["well"].astype(str),
                "last_sq": last_error * last_error,
                "ridge_sq": ridge_error * ridge_error,
                "pf_sq": pf_error * pf_error,
                "pp_sq": pp_error * pp_error,
                "pp_error": pp_error,
            }
        )
        grouped = metrics.groupby("well", sort=False).agg(
            rows=("well", "size"),
            last_sse=("last_sq", "sum"),
            ridge_sse=("ridge_sq", "sum"),
            pf_sse=("pf_sq", "sum"),
            pp_sse=("pp_sq", "sum"),
            pp_error_sum=("pp_error", "sum"),
        )
        grouped_parts.append(grouped.reset_index())
        part_rows.append(len(frame))
        rows += len(frame)

    combined = pd.concat(grouped_parts, ignore_index=True)
    per_well = combined.groupby("well", sort=True, as_index=False).agg(
        rows=("rows", "sum"),
        last_sse=("last_sse", "sum"),
        ridge_sse=("ridge_sse", "sum"),
        pf_sse=("pf_sse", "sum"),
        pp_sse=("pp_sse", "sum"),
        pp_error_sum=("pp_error_sum", "sum"),
    )
    for source, target_name in [
        ("last_sse", "last_known_rmse"),
        ("ridge_sse", "ridge_raw_rmse"),
        ("pf_sse", "pf_rmse"),
        ("pp_sse", "ridge_pp_rmse"),
    ]:
        per_well[target_name] = np.sqrt(per_well[source] / per_well["rows"])
    per_well["ridge_pp_bias"] = per_well["pp_error_sum"] / per_well["rows"]
    per_well["pp_improvement_vs_ridge"] = (
        per_well["ridge_raw_rmse"] - per_well["ridge_pp_rmse"]
    )
    per_well = per_well[
        [
            "well",
            "rows",
            "last_known_rmse",
            "ridge_raw_rmse",
            "pf_rmse",
            "ridge_pp_rmse",
            "ridge_pp_bias",
            "pp_improvement_vs_ridge",
        ]
    ].sort_values("ridge_pp_rmse", ascending=False, ignore_index=True)

    metrics = {
        "rows": rows,
        "parts": len(parts),
        "part_rows": part_rows,
        "wells": int(per_well["well"].nunique()),
        "last_known_rmse": rmse_from_sse(sums["last_known_sse"], rows),
        "ridge_raw_rmse": rmse_from_sse(sums["ridge_sse"], rows),
        "pf_rmse": rmse_from_sse(sums["pf_sse"], rows),
        "ridge_pp_rmse": rmse_from_sse(sums["ridge_pp_sse"], rows),
    }
    metrics["pp_improvement_vs_ridge"] = (
        metrics["ridge_raw_rmse"] - metrics["ridge_pp_rmse"]
    )
    metrics["pp_improvement_vs_last_known"] = (
        metrics["last_known_rmse"] - metrics["ridge_pp_rmse"]
    )
    metrics["ridge_raw_delta_vs_stage3"] = (
        metrics["ridge_raw_rmse"] - EXPECTED_RIDGE_RMSE
    )
    fallback = sums["base"] / rows + sums["target"] / rows
    return metrics, per_well, fallback


def vector_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def difference_stats(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    absolute = np.abs(difference)
    return {
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "mean_abs": float(np.mean(absolute)),
        "p95_abs": float(np.quantile(absolute, 0.95)),
        "max_abs": float(np.max(absolute)),
        "changed_rows": int(np.count_nonzero(difference)),
    }


def replay_test(
    source: Path,
    sample: pd.DataFrame,
    fallback: float,
    output_root: Path,
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    columns = ["well", "id", "last_known_tvt", "pf_ancc", "md_since", "ridge"]
    frame = pd.read_parquet(source, columns=columns)
    numeric = frame[columns[2:]].to_numpy(np.float64, copy=False)
    if not np.isfinite(numeric).all():
        raise RuntimeError(f"Non-finite test input in {source}")
    if frame["id"].duplicated().any():
        raise RuntimeError(f"Duplicate test IDs in {source}")

    frame["pred_unsmoothed"] = apply_pp(frame)
    smooth_input = frame[["well", "id"]].copy()
    smooth_input["pred"] = frame["pred_unsmoothed"].to_numpy(np.float64, copy=False)
    smoothed = smooth_prediction(smooth_input)
    frame["pred_smoothed"] = smoothed["pred"].to_numpy(np.float64, copy=False)

    submission = sample[["id"]].merge(
        frame[["id", "pred_smoothed"]].rename(columns={"pred_smoothed": "tvt"}),
        on="id",
        how="left",
        validate="one_to_one",
    )
    missing_before_fill = int(submission["tvt"].isna().sum())
    submission["tvt"] = submission["tvt"].fillna(float(fallback))
    if not np.isfinite(submission["tvt"].to_numpy(np.float64)).all():
        raise RuntimeError(f"Non-finite submission values for {label}")

    detail_path = output_root / f"test_pp_{label}_detail.parquet"
    submission_path = output_root / f"sub1_pp_{label}.csv"
    frame.to_parquet(detail_path, index=False)
    submission.to_csv(submission_path, index=False)

    audit = {
        "source": file_record(source),
        "rows": len(frame),
        "wells": int(frame["well"].nunique()),
        "unique_ids": int(frame["id"].nunique()),
        "same_id_order_as_sample": bool(frame["id"].astype(str).equals(sample["id"].astype(str))),
        "missing_before_fill": missing_before_fill,
        "unsmoothed_stats": vector_stats(frame["pred_unsmoothed"].to_numpy(np.float64)),
        "smoothed_stats": vector_stats(frame["pred_smoothed"].to_numpy(np.float64)),
        "smoothing_move": difference_stats(
            frame["pred_smoothed"].to_numpy(np.float64),
            frame["pred_unsmoothed"].to_numpy(np.float64),
        ),
        "outputs": {
            "detail": file_record(detail_path),
            "submission": file_record(submission_path),
        },
    }
    return frame, submission, audit


def compare_with_golden(
    submission: pd.DataFrame, golden_root: Path
) -> dict[str, dict[str, Any]]:
    comparisons: dict[str, dict[str, Any]] = {}
    names = [
        "sp45_projection_submission.csv",
        "fleongg_pretrained_submission.csv",
        "submission_public_self_verified.csv",
        "submission.csv",
    ]
    for name in names:
        path = golden_root / name
        if not path.exists():
            continue
        golden = pd.read_csv(path, usecols=["id", "tvt"])
        aligned = submission.merge(
            golden,
            on="id",
            how="inner",
            suffixes=("_candidate", "_golden"),
            validate="one_to_one",
        )
        comparisons[name] = {
            "golden": file_record(path),
            "rows": len(aligned),
            "difference": difference_stats(
                aligned["tvt_candidate"].to_numpy(np.float64),
                aligned["tvt_golden"].to_numpy(np.float64),
            ),
        }
    return comparisons


def stability_by_well(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    merged = first[["well", "id", "pred_unsmoothed", "pred_smoothed"]].merge(
        second[["id", "pred_unsmoothed", "pred_smoothed"]],
        on="id",
        how="inner",
        suffixes=("_run1", "_repeat"),
        validate="one_to_one",
    )
    merged["unsmoothed_abs_diff"] = np.abs(
        merged["pred_unsmoothed_run1"] - merged["pred_unsmoothed_repeat"]
    )
    merged["smoothed_abs_diff"] = np.abs(
        merged["pred_smoothed_run1"] - merged["pred_smoothed_repeat"]
    )
    return merged.groupby("well", sort=True, as_index=False).agg(
        rows=("id", "size"),
        unsmoothed_mean_abs=("unsmoothed_abs_diff", "mean"),
        unsmoothed_max_abs=("unsmoothed_abs_diff", "max"),
        smoothed_mean_abs=("smoothed_abs_diff", "mean"),
        smoothed_max_abs=("smoothed_abs_diff", "max"),
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)

    parts = sorted((args.stage3_root / "oof_parts").glob("part-*.parquet"))
    if len(parts) != 38:
        raise RuntimeError(f"Expected 38 OOF parts, found {len(parts)}")
    sample_path = args.data_root / "sample_submission.csv"
    if not sample_path.exists():
        raise FileNotFoundError(sample_path)
    sample = pd.read_csv(sample_path, usecols=["id"])

    oof_metrics, per_well, fallback = replay_oof(parts)
    if abs(oof_metrics["ridge_raw_delta_vs_stage3"]) > 1e-10:
        raise RuntimeError(
            "Stage 3 Ridge RMSE contract changed: "
            f"{oof_metrics['ridge_raw_rmse']:.15f}"
        )
    per_well_path = args.output_root / "oof_pp_metrics_by_well.csv"
    per_well.to_csv(per_well_path, index=False)

    first, first_submission, first_audit = replay_test(
        args.stage3_root / "test_predictions.parquet",
        sample,
        fallback,
        args.output_root,
        "run1",
    )
    repeat, repeat_submission, repeat_audit = replay_test(
        args.stage3_root / "test_predictions_repeat.parquet",
        sample,
        fallback,
        args.output_root,
        "repeat",
    )
    if not first["id"].astype(str).equals(repeat["id"].astype(str)):
        raise RuntimeError("Repeated test predictions have different ID order")

    stability = {
        "unsmoothed": difference_stats(
            first["pred_unsmoothed"].to_numpy(np.float64),
            repeat["pred_unsmoothed"].to_numpy(np.float64),
        ),
        "smoothed": difference_stats(
            first["pred_smoothed"].to_numpy(np.float64),
            repeat["pred_smoothed"].to_numpy(np.float64),
        ),
    }
    by_well = stability_by_well(first, repeat)
    by_well_path = args.output_root / "test_pp_stability_by_well.csv"
    by_well.to_csv(by_well_path, index=False)

    manifest = {
        "status": "pass",
        "elapsed_seconds": time.perf_counter() - started,
        "script": file_record(Path(__file__)),
        "parameters": PP_PARAMS,
        "sample_submission": file_record(sample_path),
        "oof": oof_metrics,
        "worst_oof_wells": per_well.head(10).to_dict(orient="records"),
        "fallback_value": fallback,
        "test": {
            "run1": first_audit,
            "repeat": repeat_audit,
            "stability": stability,
            "stability_by_well": file_record(by_well_path),
        },
        "golden_comparisons": {
            "run1": compare_with_golden(first_submission, args.golden_root),
            "repeat": compare_with_golden(repeat_submission, args.golden_root),
        },
        "outputs": {
            "oof_metrics_by_well": file_record(per_well_path),
        },
    }
    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    print(json.dumps({
        "status": manifest["status"],
        "oof": manifest["oof"],
        "test_stability": manifest["test"]["stability"],
        "manifest": str(manifest_path.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
