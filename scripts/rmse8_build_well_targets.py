from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def rmse(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(arr**2)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one-row-per-well bias/slope targets for RMSE-8 Day1.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "processed" / "model_features" / "rmse8_day1",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "rmse8_day1",
    )
    return parser.parse_args()


def fit_bias_slope(group: pd.DataFrame) -> pd.Series:
    target_delta = group["target_tvt"].to_numpy(dtype=float) - group["last_known_tvt"].to_numpy(dtype=float)
    x = group["md_from_ps"].to_numpy(dtype=float)
    mask = np.isfinite(target_delta) & np.isfinite(x)
    if mask.sum() >= 2 and np.nanstd(x[mask]) > 0:
        design = np.vstack([np.ones(mask.sum()), x[mask]]).T
        coef, *_ = np.linalg.lstsq(design, target_delta[mask], rcond=None)
        bias = float(coef[0])
        slope = float(coef[1])
        fitted_delta = bias + slope * x
    else:
        bias = float(np.nanmean(target_delta))
        slope = 0.0
        fitted_delta = np.full(len(group), bias)

    last_known_pred = group["last_known_tvt"].to_numpy(dtype=float)
    bias_pred = last_known_pred + bias
    bias_slope_pred = last_known_pred + fitted_delta
    target = group["target_tvt"].to_numpy(dtype=float)

    return pd.Series(
        {
            "well_bias_target": bias,
            "well_slope_target": slope,
            "last_known_rmse": rmse(last_known_pred - target),
            "oracle_bias_rmse": rmse(bias_pred - target),
            "oracle_bias_slope_rmse": rmse(bias_slope_pred - target),
            "target_min": float(np.nanmin(target)),
            "target_max": float(np.nanmax(target)),
            "target_mean": float(np.nanmean(target)),
            "target_std": float(np.nanstd(target)),
            "target_range": float(np.nanmax(target) - np.nanmin(target)),
        }
    )


def main() -> None:
    args = parse_args()
    root = args.root
    output_dir = args.output_dir
    run_dir = args.run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_rows_path = root / "processed" / "safe_data_v3" / "train_rows.parquet"
    train_targets_path = root / "processed" / "safe_data_v3" / "train_targets.parquet"
    folds_path = root / "processed" / "audited_data_v3" / "cv" / "stratified_well_folds.csv"
    geo_well_path = root / "processed" / "model_features" / "geo_align_v3" / "well_features.parquet"

    train_rows = pd.read_parquet(train_rows_path)
    train_targets = pd.read_parquet(train_targets_path)
    folds = pd.read_csv(folds_path)

    merged = train_rows.merge(
        train_targets[["id", "well_name", "row_index", "target_tvt"]],
        on=["id", "well_name", "row_index"],
        how="left",
        validate="one_to_one",
    )
    if merged["target_tvt"].isna().any():
        raise ValueError("Some train rows are missing target_tvt after merge.")

    target_stats = (
        merged.groupby("well_name", sort=True, group_keys=True)
        .apply(fit_bias_slope, include_groups=False)
        .reset_index()
    )

    well_features = (
        merged.groupby("well_name", as_index=False)
        .agg(
            hidden_count=("id", "size"),
            prefix_count=("prefix_count", "first"),
            ps_row_index=("ps_row_index", "first"),
            last_known_tvt=("last_known_tvt", "first"),
            last_known_md=("last_known_md", "first"),
            last_known_gr=("last_known_gr", "first"),
            hidden_md_min=("MD", "min"),
            hidden_md_max=("MD", "max"),
            hidden_md_length=("md_from_ps", "max"),
            hidden_gr_missing_rate=("gr_missing", "mean"),
            prefix_gr_missing_rate=("prefix_gr_missing_rate", "first"),
            prefix_slope=("prefix_slope", "first"),
            prefix_robust_slope=("prefix_robust_slope", "first"),
            prefix_tvt_min=("prefix_tvt_min", "first"),
            prefix_tvt_max=("prefix_tvt_max", "first"),
            prefix_tvt_range=("prefix_tvt_range", "first"),
            typewell_tvt_min=("typewell_tvt_min", "first"),
            typewell_tvt_max=("typewell_tvt_max", "first"),
            typewell_gr_mean=("typewell_gr_mean", "first"),
            typewell_gr_std=("typewell_gr_std", "first"),
            x_from_ps_end=("x_from_ps", "last"),
            y_from_ps_end=("y_from_ps", "last"),
            z_from_ps_end=("z_from_ps", "last"),
            xy_distance_end=("xy_distance_from_ps", "last"),
            xyz_distance_end=("xyz_distance_from_ps", "last"),
        )
        .reset_index(drop=True)
    )
    well_features["typewell_tvt_range"] = well_features["typewell_tvt_max"] - well_features["typewell_tvt_min"]
    well_features["path_azimuth"] = np.arctan2(well_features["y_from_ps_end"], well_features["x_from_ps_end"])
    well_features["path_azimuth_sin"] = np.sin(well_features["path_azimuth"]).fillna(0.0)
    well_features["path_azimuth_cos"] = np.cos(well_features["path_azimuth"]).fillna(1.0)

    result = well_features.merge(target_stats, on="well_name", how="inner", validate="one_to_one")
    result = result.merge(folds[["well_name", "fold"]], on="well_name", how="left", validate="one_to_one")

    if geo_well_path.exists():
        geo = pd.read_parquet(geo_well_path)
        geo_train = geo.loc[geo["split"] == "train"].drop(columns=["split"], errors="ignore")
        rename = {
            column: f"geo_{column}"
            for column in geo_train.columns
            if column not in {"well_name"}
        }
        geo_train = geo_train.rename(columns=rename)
        result = result.merge(geo_train, on="well_name", how="left", validate="one_to_one")

    first_columns = [
        "well_name",
        "fold",
        "hidden_count",
        "prefix_count",
        "last_known_tvt",
        "well_bias_target",
        "well_slope_target",
        "last_known_rmse",
        "oracle_bias_rmse",
        "oracle_bias_slope_rmse",
    ]
    remaining = [column for column in result.columns if column not in first_columns]
    result = result[first_columns + remaining].sort_values("well_name").reset_index(drop=True)

    out_path = output_dir / "well_targets.parquet"
    result.to_parquet(out_path, index=False)

    report = {
        "created_at": datetime.now().isoformat(),
        "output": str(out_path),
        "rows": int(len(result)),
        "folds": sorted(int(x) for x in result["fold"].dropna().unique()),
        "summary": {
            "well_bias_target_mean": float(result["well_bias_target"].mean()),
            "well_bias_target_std": float(result["well_bias_target"].std(ddof=0)),
            "well_bias_target_abs_p50": float(result["well_bias_target"].abs().quantile(0.50)),
            "well_bias_target_abs_p90": float(result["well_bias_target"].abs().quantile(0.90)),
            "well_bias_target_abs_max": float(result["well_bias_target"].abs().max()),
            "well_slope_target_mean": float(result["well_slope_target"].mean()),
            "well_slope_target_std": float(result["well_slope_target"].std(ddof=0)),
            "last_known_rmse_mean_by_well": float(result["last_known_rmse"].mean()),
            "oracle_bias_rmse_mean_by_well": float(result["oracle_bias_rmse"].mean()),
            "oracle_bias_slope_rmse_mean_by_well": float(result["oracle_bias_slope_rmse"].mean()),
        },
        "source_files": {
            "train_rows": str(train_rows_path),
            "train_targets": str(train_targets_path),
            "folds": str(folds_path),
            "geo_well_features": str(geo_well_path),
        },
    }
    (run_dir / "well_target_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    result.sort_values("last_known_rmse", ascending=False).head(30).to_csv(
        run_dir / "well_target_worst_30.csv",
        index=False,
    )
    result[
        [
            "well_name",
            "fold",
            "hidden_count",
            "prefix_count",
            "well_bias_target",
            "well_slope_target",
            "last_known_rmse",
            "oracle_bias_rmse",
            "oracle_bias_slope_rmse",
            "target_range",
            "hidden_gr_missing_rate",
        ]
    ].to_csv(run_dir / "well_target_report.csv", index=False)

    print("well_targets:", out_path)
    print("rows:", len(result))
    print("bias abs p90:", report["summary"]["well_bias_target_abs_p90"])
    print("mean well last_known rmse:", report["summary"]["last_known_rmse_mean_by_well"])
    print("mean well oracle bias+slope rmse:", report["summary"]["oracle_bias_slope_rmse_mean_by_well"])


if __name__ == "__main__":
    main()
