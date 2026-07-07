from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import (
    DEFAULT_CV,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_CONFIG,
    DEFAULT_RAW_DATA,
    DEFAULT_REFERENCE,
    SOURCE_PATH,
    check_inputs,
    per_well,
    rmse,
)
from scripts.triple_signal_fixedcv.run_triple_signal_progressive_v2 import run_fold_validation


BLEND_WEIGHTS = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Triple-Signal full fixed-CV validation V2.")
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA)
    parser.add_argument("--raw-path-config", type=Path, default=DEFAULT_RAW_CONFIG)
    parser.add_argument("--cv", type=Path, default=DEFAULT_CV)
    parser.add_argument("--reference-oof", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--train-cap", type=int, default=0)
    parser.add_argument("--validation-cap", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from partial predictions and manifest if present.")
    return parser.parse_args()


def score_fullcv(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred = pred.copy()
    well_ts = per_well(pred, "prediction_triple_signal").rename(columns={"rmse": "triple_signal_rmse"})
    if pred["prediction_reference"].notna().any():
        well_ref = per_well(pred, "prediction_reference").rename(columns={"rmse": "reference_rmse"})
        well = well_ts.merge(well_ref[["well_name", "reference_rmse"]], on="well_name", how="left")
    else:
        well = well_ts.copy()
        well["reference_rmse"] = math.nan
    well["rmse_delta_vs_reference"] = well["reference_rmse"] - well["triple_signal_rmse"]

    reference_rmse = rmse(pred["target_tvt"], pred["prediction_reference"]) if pred["prediction_reference"].notna().any() else math.nan
    triple_rmse = rmse(pred["target_tvt"], pred["prediction_triple_signal"])
    residual_corr = math.nan
    if pred["prediction_reference"].notna().any():
        a = pred["target_tvt"] - pred["prediction_reference"]
        b = pred["target_tvt"] - pred["prediction_triple_signal"]
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() > 2:
            residual_corr = float(np.corrcoef(a[mask], b[mask])[0, 1])

    row_oracle = math.nan
    well_oracle = math.nan
    segment_oracle = math.nan
    if pred["prediction_reference"].notna().any():
        row_best = np.where(
            np.abs(pred["prediction_triple_signal"] - pred["target_tvt"]) < np.abs(pred["prediction_reference"] - pred["target_tvt"]),
            pred["prediction_triple_signal"],
            pred["prediction_reference"],
        )
        row_oracle = rmse(pred["target_tvt"], row_best)

        by_well_rows = []
        for well_name, g in pred.groupby("well_name", sort=False):
            ts = rmse(g["target_tvt"], g["prediction_triple_signal"])
            ref = rmse(g["target_tvt"], g["prediction_reference"])
            pick = "triple_signal" if ts < ref else "reference"
            by_well_rows.append(g["prediction_triple_signal"] if pick == "triple_signal" else g["prediction_reference"])
        well_oracle = rmse(pred["target_tvt"], pd.concat(by_well_rows).sort_index())

        seg_pred = []
        tmp = pred.copy()
        tmp["segment_id"] = tmp["well_name"].astype(str) + "_" + (tmp["row_index"].astype(int) // 100).astype(str)
        for _, g in tmp.groupby("segment_id", sort=False):
            ts = rmse(g["target_tvt"], g["prediction_triple_signal"])
            ref = rmse(g["target_tvt"], g["prediction_reference"])
            seg_pred.append(g["prediction_triple_signal"] if ts < ref else g["prediction_reference"])
        segment_oracle = rmse(pred["target_tvt"], pd.concat(seg_pred).sort_index())

    top10_ref = float(well.sort_values("reference_rmse", ascending=False).head(10)["reference_rmse"].mean()) if well["reference_rmse"].notna().any() else math.nan
    top10_ts = float(well.sort_values("reference_rmse", ascending=False).head(10)["triple_signal_rmse"].mean()) if well["reference_rmse"].notna().any() else math.nan
    overall_worsening = triple_rmse - reference_rmse if np.isfinite(reference_rmse) else math.nan
    best_blend_improvement = math.nan

    base_row = {
        "model": "triple_signal_fullcv_v2",
        "overall_rmse": triple_rmse,
        "well_mean_rmse": float(well["triple_signal_rmse"].mean()),
        "p90_well_rmse": float(well["triple_signal_rmse"].quantile(0.90)),
        "p95_well_rmse": float(well["triple_signal_rmse"].quantile(0.95)),
        "worst_well_rmse": float(well["triple_signal_rmse"].max()),
        "top10_catastrophic_wells_mean_rmse": top10_ts,
        "improved_well_count_vs_EnsembleReferenceV1": int((well["rmse_delta_vs_reference"] > 0).sum()),
        "worsened_well_count_vs_EnsembleReferenceV1": int((well["rmse_delta_vs_reference"] < 0).sum()),
        "residual_corr_with_EnsembleReferenceV1": residual_corr,
        "same_row_EnsembleReferenceV1_RMSE": reference_rmse,
        "improvement_vs_EnsembleReferenceV1": reference_rmse - triple_rmse if np.isfinite(reference_rmse) else math.nan,
        "row_wise_oracle_rmse": row_oracle,
        "segment_wise_oracle_rmse": segment_oracle,
        "well_wise_oracle_rmse": well_oracle,
    }
    scores = pd.DataFrame([base_row])

    blend_rows = []
    if pred["prediction_reference"].notna().any():
        for weight in BLEND_WEIGHTS:
            blend = (1.0 - weight) * pred["prediction_reference"] + weight * pred["prediction_triple_signal"]
            blend_rmse = rmse(pred["target_tvt"], blend)
            blend_rows.append(
                {
                    "blend_weight": weight,
                    "overall_rmse": blend_rmse,
                    "same_row_EnsembleReferenceV1_RMSE": reference_rmse,
                    "improvement_vs_EnsembleReferenceV1": reference_rmse - blend_rmse,
                }
            )
        best_blend_improvement = max(row["improvement_vs_EnsembleReferenceV1"] for row in blend_rows)
    blend_scores = pd.DataFrame(blend_rows)

    high_potential = (
        triple_rmse < 12.0
        or (np.isfinite(reference_rmse) and reference_rmse - triple_rmse >= 0.5)
        or (np.isfinite(best_blend_improvement) and best_blend_improvement >= 0.20)
        or (np.isfinite(row_oracle) and row_oracle < 9.0)
        or (
            np.isfinite(top10_ref)
            and top10_ref - top10_ts >= 2.0
            and np.isfinite(overall_worsening)
            and overall_worsening <= 0.1
        )
    )
    scores["classification"] = "high_potential_continue" if high_potential else "exact_public_repro_required"
    scores["best_blend_improvement"] = best_blend_improvement
    scores["reference_top10_mean_rmse"] = top10_ref
    scores["top10_improvement_vs_reference"] = top10_ref - top10_ts if np.isfinite(top10_ref) and np.isfinite(top10_ts) else math.nan
    return scores, blend_scores, well


def write_report(path: Path, metadata: dict[str, Any], scores: pd.DataFrame, blend_scores: pd.DataFrame) -> None:
    lines = [
        "# Triple-Signal Full Fixed-CV V2",
        "",
        f"Status: `{metadata['status']}`",
        f"Classification: `{scores['classification'].iloc[0] if not scores.empty and 'classification' in scores else 'unknown'}`",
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
        "",
        "## Blend Scores",
        "",
        blend_scores.to_csv(index=False).strip(),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_component_notes(path: Path, classification: str, best_score: float) -> None:
    lines = [
        "# Triple-Signal Component Next Actions",
        "",
        "## Implemented Components",
        "",
        "- beam search",
        "- TVT particle filter",
        "- ANCC particle filter",
        "- spatial/dense ANCC imputer",
        "- feature construction",
        "- LightGBM training block",
        "",
        "## Public 7.x Components Not Fully Reproduced",
        "",
        "- formation ruler",
        "- ridge/plane prior",
        "- NCC/ANCC projection logic",
        "- final submission overwrite/projection",
        "- selector variants",
        "- CatBoost ensemble if present in exact public sources",
        "",
        "## Continue Decision",
        "",
        f"- classification: `{classification}`",
        f"- best current Triple-Signal full-CV RMSE: `{best_score}`",
        "",
    ]
    if classification == "high_potential_continue":
        lines.extend(
            [
                "Continue. Minimal next expansion is exact public component recovery around formation/ruler/projection while preserving frozen CV scoring.",
            ]
        )
    else:
        lines.extend(["Stop expanding this adapter until exact Aevion/rogii public reproduction clarifies missing ruler/projection components."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ok, blockers, details = check_inputs(args.raw_data_dir, args.raw_path_config, args.cv, args.reference_oof)
    if not ok:
        metadata = {"status": "blocked_missing_inputs", "blockers": blockers, "input_details": details}
        pd.DataFrame([metadata]).to_csv(args.output_dir / "triple_signal_fullcv_v2_scores.csv", index=False)
        pd.DataFrame().to_parquet(args.output_dir / "triple_signal_fullcv_v2_predictions.parquet", index=False)
        write_report(args.output_dir / "triple_signal_fullcv_v2_report.md", metadata, pd.DataFrame([metadata]), pd.DataFrame())
        print(args.output_dir)
        return

    start = time.time()
    partial_pred_path = args.output_dir / "triple_signal_fullcv_v2_predictions.partial.parquet"
    partial_manifest_path = args.output_dir / "triple_signal_fullcv_v2_manifest.partial.json"
    preds = []
    fold_meta = []
    completed_folds: set[int] = set()
    if args.resume and partial_pred_path.exists() and partial_manifest_path.exists():
        partial = pd.read_parquet(partial_pred_path)
        manifest = json.loads(partial_manifest_path.read_text(encoding="utf-8"))
        fold_meta = list(manifest.get("folds", []))
        completed_folds = {int(item["fold_id"]) for item in fold_meta if "fold_id" in item}
        if not partial.empty:
            preds.append(partial)
        print(f"fullcv_resume completed_folds={sorted(completed_folds)} rows={len(partial)}", flush=True)

    for fold in args.folds:
        if fold in completed_folds:
            print(f"fullcv_fold_skip fold={fold}", flush=True)
            continue
        fold_args = SimpleNamespace(**vars(args))
        fold_args.fold = fold
        print(f"fullcv_fold_start fold={fold}", flush=True)
        pred, _, metadata = run_fold_validation(fold_args, details)
        preds.append(pred)
        fold_meta.append(metadata)
        partial = pd.concat(preds, ignore_index=True)
        partial.to_parquet(partial_pred_path, index=False)
        partial_manifest_path.write_text(json.dumps({"folds": fold_meta}, indent=2), encoding="utf-8")
        print(f"fullcv_fold_done fold={fold} rows={len(pred)} total_rows={len(partial)} elapsed={time.time() - start:.1f}s", flush=True)

    pred_all = pd.concat(preds, ignore_index=True)
    scores, blend_scores, well_scores = score_fullcv(pred_all)
    pred_all.to_parquet(args.output_dir / "triple_signal_fullcv_v2_predictions.parquet", index=False)
    scores.to_csv(args.output_dir / "triple_signal_fullcv_v2_scores.csv", index=False)
    blend_scores.to_csv(args.output_dir / "triple_signal_fullcv_v2_blend_scores.csv", index=False)
    well_scores.to_csv(args.output_dir / "triple_signal_fullcv_v2_well_scores.csv", index=False)
    metadata = {
        "status": "fullcv_completed" if set(args.folds) == {0, 1, 2, 3, 4} else "partial_fullcv_completed",
        "folds": args.folds,
        "fold_metadata": fold_meta,
        "prediction_rows": int(len(pred_all)),
        "well_count": int(pred_all["well_name"].nunique()),
        "runtime_seconds": time.time() - start,
    }
    (args.output_dir / "triple_signal_fullcv_v2_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "triple_signal_fullcv_v2_report.md", metadata, scores, blend_scores)
    write_component_notes(
        args.output_dir / "triple_signal_component_next_actions.md",
        scores["classification"].iloc[0],
        float(scores["overall_rmse"].iloc[0]),
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
