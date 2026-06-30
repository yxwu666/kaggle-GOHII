from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def rmse(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(values**2)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Day1 RMSE-8 baseline and oracle error decomposition."
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "rmse8_day1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    oof_path = root / "processed" / "model_features" / "baseline_v3" / "baseline_predictions_oof.parquet"
    features_path = root / "processed" / "model_features" / "baseline_v3" / "train_features.parquet"

    oof = pd.read_parquet(oof_path)
    features = pd.read_parquet(
        features_path,
        columns=["id", "well_name", "row_index", "md_from_ps"],
    )
    df = oof.merge(features, on=["id", "well_name", "row_index"], how="left", validate="one_to_one")

    baseline_col = "baseline_0_last_known"
    df["baseline_error"] = df[baseline_col] - df["target_tvt"]

    baseline_rmse = rmse(df["baseline_error"].to_numpy())

    # Oracle 1: for each well, remove the true mean error of that well.
    # This is equivalent to knowing the best constant correction per well after seeing targets.
    df["oracle_well_bias"] = df.groupby("well_name")["baseline_error"].transform("mean")
    df["oracle_bias_error"] = df["baseline_error"] - df["oracle_well_bias"]
    oracle_bias_rmse = rmse(df["oracle_bias_error"].to_numpy())

    # Oracle 2: for each well, fit error = a + b * md_from_ps, then remove that true line.
    # This is equivalent to knowing each well's best constant offset plus trend after seeing targets.
    slope_rows = []
    corrected_errors = []
    for well_name, well in df.groupby("well_name", sort=True):
        x = well["md_from_ps"].to_numpy(dtype=float)
        e = well["baseline_error"].to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(e)
        if mask.sum() >= 2 and np.nanstd(x[mask]) > 0:
            design = np.vstack([np.ones(mask.sum()), x[mask]]).T
            coef, *_ = np.linalg.lstsq(design, e[mask], rcond=None)
            intercept = float(coef[0])
            slope = float(coef[1])
            fitted = intercept + slope * x
        else:
            intercept = float(np.nanmean(e))
            slope = 0.0
            fitted = np.full(len(well), intercept)
        residual = e - fitted
        corrected_errors.append(pd.Series(residual, index=well.index))
        slope_rows.append(
            {
                "well_name": well_name,
                "oracle_error_intercept": intercept,
                "oracle_error_slope_per_md": slope,
                "n_rows": int(len(well)),
                "baseline_rmse": rmse(e),
                "oracle_bias_rmse": rmse(e - np.nanmean(e)),
                "oracle_bias_slope_rmse": rmse(residual),
            }
        )

    df["oracle_bias_slope_error"] = pd.concat(corrected_errors).sort_index()
    oracle_bias_slope_rmse = rmse(df["oracle_bias_slope_error"].to_numpy())

    per_well = (
        df.groupby("well_name", as_index=False)
        .agg(
            n_rows=("id", "size"),
            baseline_bias=("baseline_error", "mean"),
            baseline_rmse=("baseline_error", lambda x: rmse(x.to_numpy())),
            oracle_bias_rmse=("oracle_bias_error", lambda x: rmse(x.to_numpy())),
            oracle_bias_slope_rmse=("oracle_bias_slope_error", lambda x: rmse(x.to_numpy())),
            target_min=("target_tvt", "min"),
            target_max=("target_tvt", "max"),
        )
        .sort_values("baseline_rmse", ascending=False)
    )
    per_well["abs_baseline_bias"] = per_well["baseline_bias"].abs()
    per_well["baseline_mse"] = per_well["baseline_rmse"] ** 2
    per_well["oracle_bias_mse"] = per_well["oracle_bias_rmse"] ** 2
    per_well["oracle_bias_slope_mse"] = per_well["oracle_bias_slope_rmse"] ** 2
    per_well["bias_mse_removed"] = per_well["baseline_mse"] - per_well["oracle_bias_mse"]
    per_well["slope_mse_removed"] = per_well["oracle_bias_mse"] - per_well["oracle_bias_slope_mse"]
    per_well["residual_mse_remaining"] = per_well["oracle_bias_slope_mse"]
    per_well["bias_share_of_baseline_mse"] = per_well["bias_mse_removed"] / per_well["baseline_mse"].replace(0, np.nan)
    per_well["slope_share_of_baseline_mse"] = per_well["slope_mse_removed"] / per_well["baseline_mse"].replace(0, np.nan)
    per_well["residual_share_of_baseline_mse"] = per_well["residual_mse_remaining"] / per_well["baseline_mse"].replace(0, np.nan)

    total_sse_baseline = float(np.square(df["baseline_error"].to_numpy(dtype=float)).sum())
    total_sse_after_bias = float(np.square(df["oracle_bias_error"].to_numpy(dtype=float)).sum())
    total_sse_after_bias_slope = float(np.square(df["oracle_bias_slope_error"].to_numpy(dtype=float)).sum())
    global_decomposition = {
        "baseline_sse": total_sse_baseline,
        "after_oracle_bias_sse": total_sse_after_bias,
        "after_oracle_bias_slope_sse": total_sse_after_bias_slope,
        "bias_sse_removed": total_sse_baseline - total_sse_after_bias,
        "slope_sse_removed": total_sse_after_bias - total_sse_after_bias_slope,
        "residual_sse_remaining": total_sse_after_bias_slope,
        "bias_share_of_baseline_sse": (total_sse_baseline - total_sse_after_bias) / total_sse_baseline,
        "slope_share_of_baseline_sse": (total_sse_after_bias - total_sse_after_bias_slope) / total_sse_baseline,
        "residual_share_of_baseline_sse": total_sse_after_bias_slope / total_sse_baseline,
    }

    metric_board = {
        "created_at": datetime.now().isoformat(),
        "source_files": {
            "oof": str(oof_path),
            "features": str(features_path),
        },
        "definitions": {
            "baseline_error": "baseline_0_last_known - target_tvt",
            "last_known_rmse": "RMSE of baseline_error over all train hidden rows.",
            "oracle_well_bias_rmse": "For each well, subtract that well's true mean baseline_error, then compute RMSE. This is an oracle because hidden targets are used to estimate the correction.",
            "oracle_bias_slope_rmse": "For each well, fit baseline_error = intercept + slope * md_from_ps using hidden targets, subtract the fitted line, then compute RMSE. This is an oracle lower-bound diagnostic.",
        },
        "metrics": {
            "last_known_rmse": baseline_rmse,
            "oracle_well_bias_rmse": oracle_bias_rmse,
            "oracle_bias_slope_rmse": oracle_bias_slope_rmse,
        },
        "interpretation": {
            "bias_gain": baseline_rmse - oracle_bias_rmse,
            "bias_slope_gain": baseline_rmse - oracle_bias_slope_rmse,
            "message": "The gap between last_known and oracle metrics estimates how much error is explained by whole-well offset and trend.",
        },
        "sse_decomposition": global_decomposition,
        "row_count": int(len(df)),
        "well_count": int(df["well_name"].nunique()),
    }

    (output_dir / "metric_board.json").write_text(
        json.dumps(metric_board, indent=2),
        encoding="utf-8",
    )
    per_well.to_csv(output_dir / "per_well_error_report.csv", index=False)
    per_well.head(30).to_csv(output_dir / "worst_30_wells.csv", index=False)
    pd.DataFrame(slope_rows).to_csv(output_dir / "oracle_well_line_fits.csv", index=False)
    error_decomposition = {
        "created_at": datetime.now().isoformat(),
        "metric_summary": metric_board["metrics"],
        "global_sse_decomposition": global_decomposition,
        "plain_language": {
            "bias": "Whole-well constant offset removed by subtracting each well's true mean baseline error.",
            "slope": "Whole-well linear trend removed by fitting each well's error against md_from_ps after accounting for offset.",
            "residual": "Remaining row-level error after oracle bias+slope correction.",
        },
        "worst_30_by_baseline_rmse": per_well.head(30)[
            [
                "well_name",
                "n_rows",
                "baseline_bias",
                "baseline_rmse",
                "oracle_bias_rmse",
                "oracle_bias_slope_rmse",
                "bias_share_of_baseline_mse",
                "slope_share_of_baseline_mse",
                "residual_share_of_baseline_mse",
                "target_min",
                "target_max",
            ]
        ].to_dict(orient="records"),
    }
    (output_dir / "error_decomposition.json").write_text(
        json.dumps(error_decomposition, indent=2),
        encoding="utf-8",
    )

    print("metric_board:", output_dir / "metric_board.json")
    print("last_known_rmse:", baseline_rmse)
    print("oracle_well_bias_rmse:", oracle_bias_rmse)
    print("oracle_bias_slope_rmse:", oracle_bias_slope_rmse)
    print("error_decomposition:", output_dir / "error_decomposition.json")


if __name__ == "__main__":
    main()
