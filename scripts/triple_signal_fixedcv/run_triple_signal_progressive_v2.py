from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import (
    BLEND_WEIGHTS,
    DEFAULT_CV,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_CONFIG,
    DEFAULT_RAW_DATA,
    DEFAULT_REFERENCE,
    SOURCE_PATH,
    build_one_well_features,
    check_inputs,
    load_public_namespace,
    per_well,
    rmse,
    valid_smoke_well,
)


WEIGHTS_FULLCV = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Progressive Triple-Signal validation V2.")
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA)
    parser.add_argument("--raw-path-config", type=Path, default=DEFAULT_RAW_CONFIG)
    parser.add_argument("--cv", type=Path, default=DEFAULT_CV)
    parser.add_argument("--reference-oof", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--train-cap", type=int, default=0, help="0 means all non-validation wells.")
    parser.add_argument("--validation-cap", type=int, default=0, help="0 means all validation wells.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def stable_hash(values: list[str]) -> str:
    joined = "\n".join(values).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def select_fold_wells(cv_path: Path, train_dir: Path, fold: int, train_cap: int, validation_cap: int) -> tuple[list[str], list[str]]:
    cv = pd.read_csv(cv_path)
    if not {"well_name", "fold"}.issubset(cv.columns):
        raise RuntimeError(f"CV file missing required columns: {cv_path}")
    cv["well_name"] = cv["well_name"].astype(str)
    train_ids = [wid for wid in cv.loc[cv["fold"] != fold, "well_name"].tolist() if valid_smoke_well(train_dir, wid)]
    valid_ids = [wid for wid in cv.loc[cv["fold"] == fold, "well_name"].tolist() if valid_smoke_well(train_dir, wid)]
    if train_cap > 0:
        train_ids = train_ids[:train_cap]
    if validation_cap > 0:
        valid_ids = valid_ids[:validation_cap]
    if len(train_ids) < 2:
        raise RuntimeError("Need at least 2 train wells with raw horizontal/typewell files.")
    if not valid_ids:
        raise RuntimeError("No validation wells have matching raw horizontal/typewell files.")
    return train_ids, valid_ids


def attach_reference(pred: pd.DataFrame, reference_oof: Path) -> pd.DataFrame:
    out = pred.copy()
    out["prediction_reference"] = np.nan
    if not reference_oof.exists():
        return out
    ref = pd.read_parquet(reference_oof)
    pred_col = next((c for c in ["prediction", "prediction_reference", "tvt"] if c in ref.columns), None)
    if pred_col is None or "id" not in ref.columns:
        return out
    ref = ref[["id", pred_col]].rename(columns={pred_col: "prediction_reference"}).drop_duplicates("id")
    out = out.drop(columns=["prediction_reference"]).merge(ref, on="id", how="left")
    return out


def score_fold0(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    well = per_well(pred, "prediction_triple_signal")
    overall = rmse(pred["target_tvt"], pred["prediction_triple_signal"])
    reference_rmse = rmse(pred["target_tvt"], pred["prediction_reference"]) if pred["prediction_reference"].notna().any() else math.nan
    improvement = reference_rmse - overall if np.isfinite(reference_rmse) and np.isfinite(overall) else math.nan
    residual_corr = math.nan
    oracle_rmse = math.nan
    if pred["prediction_reference"].notna().any():
        a = pred["target_tvt"] - pred["prediction_reference"]
        b = pred["target_tvt"] - pred["prediction_triple_signal"]
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() > 2:
            residual_corr = float(np.corrcoef(a[mask], b[mask])[0, 1])
        oracle = np.where(
            np.abs(pred["prediction_triple_signal"] - pred["target_tvt"]) < np.abs(pred["prediction_reference"] - pred["target_tvt"]),
            pred["prediction_triple_signal"],
            pred["prediction_reference"],
        )
        oracle_rmse = rmse(pred["target_tvt"], oracle)
    summary = {
        "overall_rmse": overall,
        "well_mean_rmse": float(well["rmse"].mean()) if not well.empty else math.nan,
        "p90_well_rmse": float(well["rmse"].quantile(0.90)) if not well.empty else math.nan,
        "p95_well_rmse": float(well["rmse"].quantile(0.95)) if not well.empty else math.nan,
        "worst_well_rmse": float(well["rmse"].max()) if not well.empty else math.nan,
        "top10_catastrophic_wells_mean_rmse": float(well.head(10)["rmse"].mean()) if not well.empty else math.nan,
        "local_reference_rmse_on_same_rows": reference_rmse,
        "improvement_vs_same_row_reference": improvement,
        "residual_corr_with_EnsembleReferenceV1_on_same_rows": residual_corr,
        "diagnostic_row_oracle_rmse": oracle_rmse,
    }
    rows = [{"model": "triple_signal_fold0_full", "blend_weight": math.nan, **summary}]
    if pred["prediction_reference"].notna().any():
        for weight in BLEND_WEIGHTS:
            blend = (1.0 - weight) * pred["prediction_reference"] + weight * pred["prediction_triple_signal"]
            rows.append(
                {
                    "model": f"triple_signal_fold0_full_blend_w{weight:.2f}",
                    "blend_weight": weight,
                    "overall_rmse": rmse(pred["target_tvt"], blend),
                    "local_reference_rmse_on_same_rows": reference_rmse,
                    "improvement_vs_same_row_reference": reference_rmse - rmse(pred["target_tvt"], blend) if np.isfinite(reference_rmse) else math.nan,
                }
            )
    return pd.DataFrame(rows), summary


def decision(summary: dict[str, Any], full_completed: bool) -> tuple[bool, str]:
    overall = summary.get("overall_rmse", math.nan)
    if not np.isfinite(overall):
        return False, "stop_invalid_score"
    if full_completed and overall < 12.0:
        return True, "proceed_to_full_fixed_cv"
    if full_completed and overall <= 13.5:
        return True, "proceed_to_full_fixed_cv_medium_risk"
    if not full_completed and overall < 12.0:
        return True, "capped_continue_if_runtime_path_clear"
    return False, "stop_and_investigate_smoke_vs_full_gap"


def run_fold_validation(args: argparse.Namespace, details: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    start = time.time()
    np.random.seed(args.seed)
    ns = load_public_namespace(args.source)
    train_dir = Path(details["raw_train_dir"])
    train_ids, valid_ids = select_fold_wells(args.cv, train_dir, args.fold, args.train_cap, args.validation_cap)
    all_train_ids, all_valid_ids = select_fold_wells(args.cv, train_dir, args.fold, 0, 0)
    full_completed = len(train_ids) == len(all_train_ids) and len(valid_ids) == len(all_valid_ids)

    imputer = ns["SpatialANCCImputer"](train_ids, train_dir)
    dense_imputer = ns["DenseANCCImputer"](train_ids, train_dir, samples_per_well=ns["DENSE_SAMPLES_PER_WELL"])

    feature_errors: list[dict[str, str]] = []
    train_parts: list[pd.DataFrame] = []
    for i, well_id in enumerate(train_ids, 1):
        feat, errors = build_one_well_features(ns, train_dir, well_id, imputer, dense_imputer)
        feature_errors.extend(errors)
        if not feat.empty:
            train_parts.append(feat)
        if i % 50 == 0:
            print(f"train_features {i}/{len(train_ids)} elapsed={time.time() - start:.1f}s", flush=True)
    if not train_parts:
        raise RuntimeError(f"No training feature frames built. Errors: {feature_errors[:5]}")
    train_df = pd.concat(train_parts, ignore_index=True)
    exclude = {"id", "well_name", "row_index", "pf_source", "target_tvt", "target_residual"}
    feature_cols = [c for c in train_df.columns if c not in exclude]
    model = ns["LGBMRegressor"](**ns["LGBM_PARAMS"])
    model.fit(train_df[feature_cols].astype(np.float32), train_df["target_residual"].astype(np.float32))
    train_rows = int(len(train_df))
    del train_df, train_parts
    gc.collect()

    pred_parts: list[pd.DataFrame] = []
    for i, well_id in enumerate(valid_ids, 1):
        feat, errors = build_one_well_features(ns, train_dir, well_id, imputer, dense_imputer)
        feature_errors.extend(errors)
        if not feat.empty:
            pred_delta = model.predict(feat[feature_cols].astype(np.float32)).astype(np.float32)
            out = feat[["id", "well_name", "row_index", "target_tvt", "last_known_tvt", "pf_source"]].copy()
            out["fold"] = args.fold
            out["prediction_triple_signal"] = out["last_known_tvt"].to_numpy(dtype=np.float32) + pred_delta
            out["status"] = "fold0_full_completed" if full_completed else "fold0_capped_completed"
            pred_parts.append(out)
        if i % 25 == 0:
            print(f"validation_features {i}/{len(valid_ids)} elapsed={time.time() - start:.1f}s", flush=True)
    if not pred_parts:
        raise RuntimeError(f"No validation predictions generated. Errors: {feature_errors[:5]}")
    pred = pd.concat(pred_parts, ignore_index=True)
    pred = attach_reference(pred, args.reference_oof)
    scores, summary = score_fold0(pred)
    proceed, classification = decision(summary, full_completed)
    metadata = {
        "status": "fold0_full_completed" if full_completed else "fold0_capped_completed",
        "classification": classification,
        "proceed_to_full_fixed_cv": proceed,
        "fold_id": args.fold,
        "train_cap": args.train_cap,
        "validation_cap": args.validation_cap,
        "fallback_cap_used": None if full_completed else args.train_cap,
        "whether_full_fold0_completed": full_completed,
        "seed": args.seed,
        "train_wells": train_ids,
        "validation_wells": valid_ids,
        "train_wells_hash": stable_hash(train_ids),
        "validation_wells_hash": stable_hash(valid_ids),
        "train_well_count": len(train_ids),
        "validation_well_count": len(valid_ids),
        "all_train_well_count": len(all_train_ids),
        "all_validation_well_count": len(all_valid_ids),
        "train_feature_rows": train_rows,
        "prediction_rows": int(len(pred)),
        "feature_count": len(feature_cols),
        "feature_errors": feature_errors,
        "feature_error_count": len(feature_errors),
        "runtime_seconds": time.time() - start,
        **summary,
    }
    return pred, scores, metadata


def write_report(path: Path, metadata: dict[str, Any], scores: pd.DataFrame) -> None:
    lines = [
        "# Triple-Signal Fold-0 Full Validation V2",
        "",
        f"Status: `{metadata['status']}`",
        f"Decision: `{metadata['classification']}`",
        f"proceed_to_full_fixed_cv: `{metadata['proceed_to_full_fixed_cv']}`",
        "",
        "## Metadata",
        "",
        "```json",
        json.dumps(metadata, indent=2),
        "```",
        "",
        "## Scores",
        "",
        scores.to_csv(index=False).strip(),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ok, blockers, details = check_inputs(args.raw_data_dir, args.raw_path_config, args.cv, args.reference_oof)
    if not ok:
        metadata = {"status": "blocked_missing_inputs", "blockers": blockers, "input_details": details}
        scores = pd.DataFrame([metadata])
        pd.DataFrame().to_parquet(args.output_dir / "triple_signal_fold0_full_predictions.parquet", index=False)
        scores.to_csv(args.output_dir / "triple_signal_fold0_full_scores.csv", index=False)
        write_report(args.output_dir / "triple_signal_fold0_full_report.md", metadata, scores)
        print(args.output_dir)
        return

    pred, scores, metadata = run_fold_validation(args, details)
    pred.to_parquet(args.output_dir / "triple_signal_fold0_full_predictions.parquet", index=False)
    scores.to_csv(args.output_dir / "triple_signal_fold0_full_scores.csv", index=False)
    (args.output_dir / "triple_signal_fold0_full_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "triple_signal_fold0_full_report.md", metadata, scores)
    print(args.output_dir)


if __name__ == "__main__":
    main()
