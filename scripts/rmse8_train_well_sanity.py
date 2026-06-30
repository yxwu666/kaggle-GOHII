from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]


TARGET_COLUMNS = {
    "well_bias_target",
    "well_slope_target",
}

LEAKAGE_COLUMNS = {
    "well_name",
    "fold",
    "well_bias_target",
    "well_slope_target",
    "last_known_rmse",
    "oracle_bias_rmse",
    "oracle_bias_slope_rmse",
    "target_min",
    "target_max",
    "target_mean",
    "target_std",
    "target_range",
}


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def mae(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Day1 strict-CV sanity well bias/slope models.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--well-targets",
        type=Path,
        default=PROJECT_ROOT / "processed" / "model_features" / "rmse8_day1" / "well_targets.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "rmse8_day1",
    )
    parser.add_argument(
        "--feature-output-dir",
        type=Path,
        default=PROJECT_ROOT / "processed" / "model_features" / "rmse8_day1",
    )
    return parser.parse_args()


def feature_columns(well_targets: pd.DataFrame) -> list[str]:
    cols = []
    for column in well_targets.columns:
        if column in LEAKAGE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(well_targets[column]):
            cols.append(column)
    return cols


def build_models(random_state: int = 42) -> dict[str, object]:
    models: dict[str, object] = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
        "huber": make_pipeline(StandardScaler(), HuberRegressor(alpha=0.01, epsilon=1.35, max_iter=500)),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=500,
            min_samples_leaf=5,
            max_features=0.75,
            random_state=random_state,
            n_jobs=-1,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=5,
            max_features=0.75,
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    try:
        from lightgbm import LGBMRegressor

        models["lightgbm"] = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=5.0,
            random_state=random_state,
            verbose=-1,
        )
    except Exception:
        pass

    try:
        from catboost import CatBoostRegressor

        models["catboost"] = CatBoostRegressor(
            iterations=300,
            learning_rate=0.03,
            depth=4,
            loss_function="RMSE",
            random_seed=random_state,
            verbose=False,
            allow_writing_files=False,
        )
    except Exception:
        pass

    return models


def fill_features(train: pd.DataFrame, valid: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    train_x = train[cols].replace([np.inf, -np.inf], np.nan).copy()
    valid_x = valid[cols].replace([np.inf, -np.inf], np.nan).copy()
    fills = {}
    for column in cols:
        median = train_x[column].median()
        if not np.isfinite(median):
            median = 0.0
        fills[column] = float(median)
        train_x[column] = train_x[column].fillna(median)
        valid_x[column] = valid_x[column].fillna(median)
    return train_x, valid_x, fills


def train_oof(
    well_targets: pd.DataFrame,
    cols: list[str],
    target_col: str,
    models: dict[str, object],
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    oof = well_targets[["well_name", "fold", target_col]].copy()
    metrics: dict[str, dict[str, float]] = {}

    for model_name, model_template in models.items():
        pred_col = f"pred_{target_col}_{model_name}"
        oof[pred_col] = np.nan
        fold_metrics = {}

        for fold in sorted(well_targets["fold"].dropna().unique()):
            train = well_targets.loc[well_targets["fold"] != fold].copy()
            valid = well_targets.loc[well_targets["fold"] == fold].copy()
            train_x, valid_x, _ = fill_features(train, valid, cols)
            y_train = train[target_col].to_numpy(dtype=float)

            # Recreate model per fold because sklearn estimators mutate on fit.
            fold_model = build_models(random_state=42 + int(fold))[model_name]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fold_model.fit(train_x, y_train)
            pred = fold_model.predict(valid_x)
            if target_col == "well_bias_target":
                pred = np.clip(pred, -60.0, 60.0)
            else:
                pred = np.clip(pred, -0.035, 0.035)
            oof.loc[valid.index, pred_col] = pred
            fold_metrics[str(int(fold))] = {
                "rmse": rmse(valid[target_col], pred),
                "mae": mae(valid[target_col], pred),
                "n_wells": int(len(valid)),
            }

        metrics[model_name] = {
            "target_rmse": rmse(well_targets[target_col], oof[pred_col]),
            "target_mae": mae(well_targets[target_col], oof[pred_col]),
            "folds": fold_metrics,
        }

    return oof, metrics


def evaluate_row_rmse(
    root: Path,
    well_oof: pd.DataFrame,
    model_names: list[str],
) -> pd.DataFrame:
    train_rows = pd.read_parquet(
        root / "processed" / "safe_data_v3" / "train_rows.parquet",
        columns=["id", "well_name", "row_index", "last_known_tvt", "md_from_ps"],
    )
    train_targets = pd.read_parquet(
        root / "processed" / "safe_data_v3" / "train_targets.parquet",
        columns=["id", "well_name", "row_index", "target_tvt"],
    )
    rows = train_rows.merge(
        train_targets,
        on=["id", "well_name", "row_index"],
        how="inner",
        validate="one_to_one",
    )
    rows = rows.merge(well_oof[["well_name"] + [c for c in well_oof.columns if c.startswith("pred_")]], on="well_name", how="left", validate="many_to_one")

    results = []
    baseline_pred = rows["last_known_tvt"].to_numpy(dtype=float)
    target = rows["target_tvt"].to_numpy(dtype=float)
    results.append(
        {
            "model": "last_known",
            "bias_target_rmse": None,
            "slope_target_rmse": None,
            "row_rmse_bias_only": rmse(target, baseline_pred),
            "row_rmse_bias_slope": rmse(target, baseline_pred),
        }
    )

    for model_name in model_names:
        bias_col = f"pred_well_bias_target_{model_name}"
        slope_col = f"pred_well_slope_target_{model_name}"
        if bias_col not in rows.columns or slope_col not in rows.columns:
            continue
        pred_bias = rows["last_known_tvt"].to_numpy(dtype=float) + rows[bias_col].to_numpy(dtype=float)
        pred_bias_slope = pred_bias + rows[slope_col].to_numpy(dtype=float) * rows["md_from_ps"].to_numpy(dtype=float)
        results.append(
            {
                "model": model_name,
                "bias_target_rmse": rmse(well_oof["well_bias_target"], well_oof[bias_col]),
                "slope_target_rmse": rmse(well_oof["well_slope_target"], well_oof[slope_col]),
                "row_rmse_bias_only": rmse(target, pred_bias),
                "row_rmse_bias_slope": rmse(target, pred_bias_slope),
            }
        )

    return pd.DataFrame(results).sort_values("row_rmse_bias_slope").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.feature_output_dir.mkdir(parents=True, exist_ok=True)

    well_targets = pd.read_parquet(args.well_targets)
    cols = feature_columns(well_targets)
    models = build_models()

    bias_oof, bias_metrics = train_oof(well_targets, cols, "well_bias_target", models)
    slope_oof, slope_metrics = train_oof(well_targets, cols, "well_slope_target", models)
    well_oof = bias_oof.merge(
        slope_oof.drop(columns=["fold"]),
        on=["well_name"],
        how="inner",
        validate="one_to_one",
    )
    row_metrics = evaluate_row_rmse(args.root, well_oof, list(models.keys()))

    oof_csv = args.output_dir / "well_sanity_oof.csv"
    oof_parquet = args.feature_output_dir / "well_sanity_oof.parquet"
    metrics_json = args.output_dir / "well_sanity_metrics.json"
    row_metrics_csv = args.output_dir / "well_sanity_row_metrics.csv"

    well_oof.to_csv(oof_csv, index=False)
    well_oof.to_parquet(oof_parquet, index=False)
    row_metrics.to_csv(row_metrics_csv, index=False)

    best_bias_only = row_metrics.loc[row_metrics["model"] != "last_known"].sort_values("row_rmse_bias_only").head(1)
    best_bias_slope = row_metrics.loc[row_metrics["model"] != "last_known"].sort_values("row_rmse_bias_slope").head(1)
    report = {
        "created_at": datetime.now().isoformat(),
        "source": str(args.well_targets),
        "feature_columns": cols,
        "n_features": len(cols),
        "n_wells": int(len(well_targets)),
        "models": list(models.keys()),
        "bias_target_metrics": bias_metrics,
        "slope_target_metrics": slope_metrics,
        "row_metrics": row_metrics.to_dict(orient="records"),
        "best_bias_only": best_bias_only.to_dict(orient="records")[0] if len(best_bias_only) else None,
        "best_bias_slope": best_bias_slope.to_dict(orient="records")[0] if len(best_bias_slope) else None,
        "outputs": {
            "well_sanity_oof_csv": str(oof_csv),
            "well_sanity_oof_parquet": str(oof_parquet),
            "row_metrics": str(row_metrics_csv),
        },
    }
    metrics_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("well_sanity_metrics:", metrics_json)
    print("feature_count:", len(cols))
    print("models:", ", ".join(models.keys()))
    print(row_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
