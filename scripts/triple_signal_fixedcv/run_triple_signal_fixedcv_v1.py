from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "public_sources" / "shinyanagai123__triple-signal-beam-search-dual-pf-lightgbm.py"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "public_7x_nextstep"
DEFAULT_RAW_DATA = PROJECT_ROOT / "raw_data"
DEFAULT_RAW_CONFIG = PROJECT_ROOT / "configs" / "public_7x_raw_input_paths.yaml"
DEFAULT_CV = PROJECT_ROOT / "processed" / "audited_data_v3" / "cv" / "stratified_well_folds.csv"
DEFAULT_REFERENCE = PROJECT_ROOT / "runs" / "dynamic_reference_v2" / "20260706T040425_dynamic_reference_v2" / "dynamic_reference_v2_oof.parquet"
OFFICIAL_LOCAL_BASELINE_RMSE = 13.500932268787553
REFERENCE_PROXY_RMSE = 13.515787111706278

BLEND_WEIGHTS = [0.02, 0.05, 0.10, 0.20]
CORE_COMPONENTS = [
    "beam_search",
    "run_beam",
    "run_pf_z_velocity",
    "run_pf_ancc",
    "SpatialANCCImputer",
    "DenseANCCImputer",
    "build_features",
    "LightGBM training block",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Triple-Signal fixed-CV adaptation V1.")
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA)
    parser.add_argument("--raw-path-config", type=Path, default=DEFAULT_RAW_CONFIG)
    parser.add_argument("--cv", type=Path, default=DEFAULT_CV)
    parser.add_argument("--reference-oof", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-wells", type=int, default=5)
    parser.add_argument("--train-wells", type=int, default=10)
    return parser.parse_args()


def read_simple_yaml(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        out[key.strip().lstrip("\ufeff")] = value.strip().strip("'\"")
    return out


def resolve_raw_paths(raw_data: Path, config_path: Path) -> dict[str, Any]:
    config = read_simple_yaml(config_path)
    train_dir = Path(config.get("raw_train_dir", str(raw_data / "train")))
    test_dir = Path(config.get("raw_test_dir", str(raw_data / "test")))
    if not train_dir.is_absolute():
        train_dir = (PROJECT_ROOT / train_dir).resolve()
    if not test_dir.is_absolute():
        test_dir = (PROJECT_ROOT / test_dir).resolve()
    horizontal_glob = config.get("horizontal_glob", "*__horizontal_well.csv")
    typewell_glob = config.get("typewell_glob", "*__typewell.csv")
    return {
        "config_path": str(config_path),
        "config_exists": config_path.exists(),
        "raw_train_dir": train_dir,
        "raw_test_dir": test_dir,
        "horizontal_glob": horizontal_glob,
        "typewell_glob": typewell_glob,
    }


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y[mask] - p[mask]) ** 2)))


def per_well(pred: pd.DataFrame, pred_col: str = "prediction") -> pd.DataFrame:
    if pred.empty:
        return pd.DataFrame(columns=["well_name", "rmse", "n_rows"])
    tmp = pred.copy()
    tmp["error"] = tmp[pred_col] - tmp["target_tvt"]
    return (
        tmp.groupby("well_name", as_index=False)
        .agg(rmse=("error", lambda x: float(np.sqrt(np.mean(np.square(x))))), n_rows=("id", "size"))
        .sort_values("rmse", ascending=False)
        .reset_index(drop=True)
    )


def source_component_ranges(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    ranges: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in CORE_COMPONENTS:
            ranges[node.name] = f"{node.lineno}-{getattr(node, 'end_lineno', node.lineno)}"
    lightgbm_lines = [i + 1 for i, line in enumerate(source.splitlines()) if "LGBMRegressor" in line or "Training LightGBM" in line]
    if lightgbm_lines:
        ranges["LightGBM training block"] = f"{min(lightgbm_lines)}-{max(lightgbm_lines)}"
    return ranges


def check_inputs(raw_data: Path, config_path: Path, cv: Path, reference_oof: Path) -> tuple[bool, list[str], dict[str, Any]]:
    blockers: list[str] = []
    raw_paths = resolve_raw_paths(raw_data, config_path)
    train_dir = raw_paths["raw_train_dir"]
    test_dir = raw_paths["raw_test_dir"]
    horizontal_glob = raw_paths["horizontal_glob"]
    typewell_glob = raw_paths["typewell_glob"]
    train_horizontal = list(train_dir.glob(horizontal_glob)) if train_dir.exists() else []
    train_typewell = list(train_dir.glob(typewell_glob)) if train_dir.exists() else []
    test_horizontal = list(test_dir.glob(horizontal_glob)) if test_dir.exists() else []
    test_typewell = list(test_dir.glob(typewell_glob)) if test_dir.exists() else []
    details = {
        "raw_data_dir": str(raw_data),
        "raw_path_config": raw_paths["config_path"],
        "raw_path_config_exists": raw_paths["config_exists"],
        "raw_train_dir": str(train_dir),
        "raw_test_dir": str(test_dir),
        "horizontal_glob": horizontal_glob,
        "typewell_glob": typewell_glob,
        "train_dir_exists": train_dir.exists(),
        "test_dir_exists": test_dir.exists(),
        "train_horizontal_files": len(train_horizontal),
        "train_typewell_files": len(train_typewell),
        "test_horizontal_files": len(test_horizontal),
        "test_typewell_files": len(test_typewell),
        "required_train_horizontal_glob": str(train_dir / horizontal_glob),
        "required_train_typewell_glob": str(train_dir / typewell_glob),
        "required_test_horizontal_glob": str(test_dir / horizontal_glob),
        "required_test_typewell_glob": str(test_dir / typewell_glob),
        "cv_exists": cv.exists(),
        "reference_oof_exists": reference_oof.exists(),
    }
    if not details["train_dir_exists"] or details["train_horizontal_files"] == 0:
        blockers.append(f"missing train horizontal files matching {details['required_train_horizontal_glob']}")
    if not details["train_dir_exists"] or details["train_typewell_files"] == 0:
        blockers.append(f"missing train typewell files matching {details['required_train_typewell_glob']}")
    if not cv.exists():
        blockers.append("frozen CV file is missing")
    if not reference_oof.exists():
        blockers.append("reference OOF is missing")
    return not blockers, blockers, details


def empty_predictions(path: Path) -> None:
    df = pd.DataFrame(
        {
            "id": pd.Series(dtype="object"),
            "well_name": pd.Series(dtype="object"),
            "row_index": pd.Series(dtype="int64"),
            "fold": pd.Series(dtype="int64"),
            "target_tvt": pd.Series(dtype="float64"),
            "prediction_reference": pd.Series(dtype="float64"),
            "prediction_triple_signal": pd.Series(dtype="float64"),
            "status": pd.Series(dtype="object"),
        }
    )
    df.to_parquet(path, index=False)


def load_public_namespace(source_path: Path) -> dict[str, Any]:
    source = source_path.read_text(encoding="utf-8", errors="replace")
    marker = "hw_files = sorted(glob.glob(str(TRAIN_DIR / '*__horizontal_well.csv')))"
    if marker not in source:
        raise RuntimeError("Could not find public notebook top-level training marker.")
    prefix = source[: source.index(marker)]
    namespace: dict[str, Any] = {"__name__": "triple_signal_public_smoke"}
    exec(compile(prefix, str(source_path), "exec"), namespace)

    namespace["PF_N_PARTICLES"] = min(int(namespace.get("PF_N_PARTICLES", 500)), 80)
    namespace["ANCC_N_PARTICLES"] = min(int(namespace.get("ANCC_N_PARTICLES", 500)), 80)
    namespace["DENSE_SAMPLES_PER_WELL"] = min(int(namespace.get("DENSE_SAMPLES_PER_WELL", 40)), 12)
    namespace["DENSE_K"] = min(int(namespace.get("DENSE_K", 20)), 8)
    namespace["SPATIAL_PLANE_K"] = min(int(namespace.get("SPATIAL_PLANE_K", 10)), 5)
    namespace["LGBM_PARAMS"] = {
        "n_estimators": 120,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "reg_alpha": 0.1,
        "objective": "regression",
        "random_state": int(namespace.get("RANDOM_STATE", 42)),
        "verbose": -1,
        "n_jobs": -1,
    }
    return namespace


def well_files(train_dir: Path, well_id: str) -> tuple[Path, Path]:
    return train_dir / f"{well_id}__horizontal_well.csv", train_dir / f"{well_id}__typewell.csv"


def valid_smoke_well(train_dir: Path, well_id: str) -> bool:
    hw_path, tw_path = well_files(train_dir, well_id)
    return hw_path.exists() and tw_path.exists()


def select_wells(cv_path: Path, train_dir: Path, fold: int, max_wells: int, train_wells: int) -> tuple[list[str], list[str]]:
    cv = pd.read_csv(cv_path)
    if not {"well_name", "fold"}.issubset(cv.columns):
        raise RuntimeError(f"CV file missing required columns: {cv_path}")
    cv["well_name"] = cv["well_name"].astype(str)
    train_candidates = cv.loc[cv["fold"] != fold, "well_name"].tolist()
    valid_candidates = cv.loc[cv["fold"] == fold, "well_name"].tolist()
    train_ids = [wid for wid in train_candidates if valid_smoke_well(train_dir, wid)][: max(2, min(train_wells, 10))]
    valid_ids = [wid for wid in valid_candidates if valid_smoke_well(train_dir, wid)][: max(1, min(max_wells, 5))]
    if len(train_ids) < 2:
        raise RuntimeError("Need at least 2 non-validation wells with raw horizontal/typewell files for smoke training.")
    if not valid_ids:
        raise RuntimeError("No fold validation wells have matching raw horizontal/typewell files.")
    return train_ids, valid_ids


def build_one_well_features(ns: dict[str, Any], train_dir: Path, well_id: str, imputer: Any, dense_imputer: Any) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    hw_path, tw_path = well_files(train_dir, well_id)
    try:
        hw = pd.read_csv(hw_path)
        tw = pd.read_csv(tw_path)
        if not {"TVT", "GR"}.issubset(tw.columns) or len(tw) < 2:
            return pd.DataFrame(), [{"well_name": well_id, "stage": "input", "reason": "invalid typewell columns or length"}]
        known = hw[hw["TVT_input"].notna()]
        evalz = hw[hw["TVT_input"].isna()]
        eval_with_gt = hw[hw["TVT_input"].isna() & hw["TVT"].notna()]
        if len(evalz) == 0 or len(known) < 10 or len(eval_with_gt) == 0:
            return pd.DataFrame(), [{"well_name": well_id, "stage": "input", "reason": "insufficient known/eval/target rows"}]

        tw_tvt = tw["TVT"].to_numpy(dtype=np.float32)
        tw_gr = tw["GR"].to_numpy(dtype=np.float32)
        pf_pred, pf_std = ns["run_pf_z_velocity"](hw, tw_tvt, tw_gr, n_particles=ns["PF_N_PARTICLES"])
        ancc_pred, ancc_std = ns["run_pf_ancc"](hw, tw_tvt, tw_gr, n_particles=ns["ANCC_N_PARTICLES"])
        if len(pf_pred) == 0:
            return pd.DataFrame(), [{"well_name": well_id, "stage": "pf", "reason": "empty PF prediction"}]
        if len(ancc_pred) > 0 and not np.any(np.isnan(ancc_pred)):
            pf_use = ancc_pred.astype(np.float32)
            std_use = ancc_std.astype(np.float32)
            pf_source = "ancc_pf"
        else:
            pf_use = pf_pred.astype(np.float32)
            std_use = pf_std.astype(np.float32)
            pf_source = "z_velocity_pf"

        beam_cons, _ = ns["run_beam"](hw, tw, beam_size=10, move_cost=20.0, emit_scale=144.0, radius=3)
        beam_loose, _ = ns["run_beam"](hw, tw, beam_size=10, move_cost=8.0, emit_scale=64.0, radius=3)
        feat = ns["build_features"](
            hw,
            tw,
            pf_use,
            std_use,
            imputer,
            dense_imputer,
            well_id,
            beam_cons=beam_cons,
            beam_loose=beam_loose,
            is_train=True,
        )
        if feat.empty:
            return pd.DataFrame(), [{"well_name": well_id, "stage": "features", "reason": "empty feature frame"}]
        eval_indices = evalz.index.to_numpy()
        feat["id"] = [f"{well_id}_{idx}" for idx in eval_indices[: len(feat)]]
        feat["well_name"] = well_id
        feat["row_index"] = eval_indices[: len(feat)]
        feat["pf_source"] = pf_source
        return feat, errors
    except Exception as exc:
        return pd.DataFrame(), [{"well_name": well_id, "stage": "exception", "reason": repr(exc)}]


def score_predictions(pred: pd.DataFrame, reference_oof: Path) -> pd.DataFrame:
    pred = pred.copy()
    reference_rmse = math.nan
    residual_corr = math.nan
    oracle_rmse = math.nan
    if reference_oof.exists():
        try:
            ref = pd.read_parquet(reference_oof)
            ref_cols = [c for c in ref.columns if c in {"id", "target_tvt", "prediction", "prediction_reference", "tvt"}]
            ref = ref[ref_cols].copy()
            pred_col = next((c for c in ["prediction", "prediction_reference", "tvt"] if c in ref.columns), None)
            if pred_col and "id" in ref.columns:
                ref = ref.rename(columns={pred_col: "prediction_reference"})
                ref = ref[["id", "prediction_reference"]].drop_duplicates("id")
                pred = pred.merge(ref, on="id", how="left")
                if pred["prediction_reference"].notna().any():
                    reference_rmse = rmse(pred["target_tvt"], pred["prediction_reference"])
                    a = pred["target_tvt"] - pred["prediction_reference"]
                    b = pred["target_tvt"] - pred["prediction_triple_signal"]
                    mask = np.isfinite(a) & np.isfinite(b)
                    if mask.sum() > 2:
                        residual_corr = float(np.corrcoef(a[mask], b[mask])[0, 1])
                    oracle = np.where(
                        np.abs(pred["prediction_triple_signal"] - pred["target_tvt"])
                        < np.abs(pred["prediction_reference"] - pred["target_tvt"]),
                        pred["prediction_triple_signal"],
                        pred["prediction_reference"],
                    )
                    oracle_rmse = rmse(pred["target_tvt"], oracle)
        except Exception:
            pass

    well = per_well(pred, "prediction_triple_signal")
    overall = rmse(pred["target_tvt"], pred["prediction_triple_signal"])
    rows: list[dict[str, Any]] = [
        {
            "model": "triple_signal_fixedcv_v1_smoke",
            "status": "smoke_completed",
            "blocker": "",
            "overall_rmse": overall,
            "well_mean_rmse": float(well["rmse"].mean()) if not well.empty else math.nan,
            "p90_well_rmse": float(well["rmse"].quantile(0.90)) if not well.empty else math.nan,
            "p95_well_rmse": float(well["rmse"].quantile(0.95)) if not well.empty else math.nan,
            "worst_well_rmse": float(well["rmse"].max()) if not well.empty else math.nan,
            "top10_catastrophic_wells_mean_rmse": float(well.head(10)["rmse"].mean()) if not well.empty else math.nan,
            "reference_rmse": reference_rmse,
            "improvement_vs_reference": reference_rmse - overall if np.isfinite(reference_rmse) and np.isfinite(overall) else math.nan,
            "residual_corr_with_EnsembleReferenceV1": residual_corr,
            "diagnostic_oracle_rmse": oracle_rmse,
            "blend_weight": math.nan,
        }
    ]
    if "prediction_reference" in pred.columns and pred["prediction_reference"].notna().any():
        for weight in BLEND_WEIGHTS:
            blend = (1.0 - weight) * pred["prediction_reference"] + weight * pred["prediction_triple_signal"]
            blend_rmse = rmse(pred["target_tvt"], blend)
            rows.append(
                {
                    "model": f"triple_signal_fixedcv_v1_smoke_blend_w{weight:.2f}",
                    "status": "smoke_completed",
                    "blocker": "",
                    "overall_rmse": blend_rmse,
                    "reference_rmse": reference_rmse,
                    "improvement_vs_reference": reference_rmse - blend_rmse if np.isfinite(reference_rmse) else math.nan,
                    "blend_weight": weight,
                }
            )
    return pd.DataFrame(rows)


def run_fold0_smoke(args: argparse.Namespace, details: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    start = time.time()
    ns = load_public_namespace(args.source)
    train_dir = Path(details["raw_train_dir"])
    train_ids, valid_ids = select_wells(args.cv, train_dir, args.fold, args.max_wells, args.train_wells)

    imputer = ns["SpatialANCCImputer"](train_ids, train_dir)
    dense_imputer = ns["DenseANCCImputer"](train_ids, train_dir, samples_per_well=ns["DENSE_SAMPLES_PER_WELL"])

    feature_errors: list[dict[str, str]] = []
    train_parts: list[pd.DataFrame] = []
    for well_id in train_ids:
        feat, errors = build_one_well_features(ns, train_dir, well_id, imputer, dense_imputer)
        feature_errors.extend(errors)
        if not feat.empty:
            train_parts.append(feat)
    if not train_parts:
        raise RuntimeError(f"No training feature frames built. Errors: {feature_errors[:5]}")
    train_df = pd.concat(train_parts, ignore_index=True)
    exclude = {"id", "well_name", "row_index", "pf_source", "target_tvt", "target_residual"}
    feature_cols = [c for c in train_df.columns if c not in exclude]
    x_train = train_df[feature_cols].astype(np.float32)
    y_train = train_df["target_residual"].astype(np.float32)

    model = ns["LGBMRegressor"](**ns["LGBM_PARAMS"])
    model.fit(x_train, y_train)
    del train_df, x_train, y_train
    gc.collect()

    pred_parts: list[pd.DataFrame] = []
    for well_id in valid_ids:
        feat, errors = build_one_well_features(ns, train_dir, well_id, imputer, dense_imputer)
        feature_errors.extend(errors)
        if feat.empty:
            continue
        x_valid = feat[feature_cols].astype(np.float32)
        pred_delta = model.predict(x_valid).astype(np.float32)
        out = feat[["id", "well_name", "row_index", "target_tvt", "last_known_tvt", "pf_source"]].copy()
        out["fold"] = args.fold
        out["prediction_triple_signal"] = out["last_known_tvt"].to_numpy(dtype=np.float32) + pred_delta
        out["status"] = "smoke_completed"
        pred_parts.append(out)
    if not pred_parts:
        raise RuntimeError(f"No validation predictions generated. Errors: {feature_errors[:5]}")

    pred = pd.concat(pred_parts, ignore_index=True)
    scores = score_predictions(pred, args.reference_oof)
    metadata = {
        "status": "smoke_completed",
        "fold": args.fold,
        "train_wells": train_ids,
        "validation_wells": valid_ids,
        "train_well_count": len(train_ids),
        "validation_well_count": len(valid_ids),
        "prediction_rows": int(len(pred)),
        "feature_count": len(feature_cols),
        "feature_error_count": len(feature_errors),
        "feature_errors_sample": feature_errors[:20],
        "runtime_seconds": time.time() - start,
        "raw_train_dir": str(train_dir),
    }
    return pred, scores, metadata, []


def blocked_scores(reason: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {
            "model": "triple_signal_fixedcv_v1",
            "status": "blocked",
            "blocker": reason,
            "overall_rmse": math.nan,
            "well_mean_rmse": math.nan,
            "p90_well_rmse": math.nan,
            "p95_well_rmse": math.nan,
            "worst_well_rmse": math.nan,
            "top10_catastrophic_wells_mean_rmse": math.nan,
            "reference_rmse": REFERENCE_PROXY_RMSE,
            "improvement_vs_reference": math.nan,
            "residual_corr_with_EnsembleReferenceV1": math.nan,
            "diagnostic_oracle_rmse": math.nan,
            "blend_weight": math.nan,
        }
    ]
    for weight in BLEND_WEIGHTS:
        rows.append(
            {
                "model": f"triple_signal_fixedcv_v1_blend_w{weight:.2f}",
                "status": "blocked",
                "blocker": reason,
                "overall_rmse": math.nan,
                "reference_rmse": REFERENCE_PROXY_RMSE,
                "improvement_vs_reference": math.nan,
                "blend_weight": weight,
            }
        )
    return pd.DataFrame(rows)


def write_notes(path: Path, ranges: dict[str, str], blockers: list[str], details: dict[str, Any]) -> None:
    lines = [
        "# Triple-Signal Fixed-CV V1 Component Notes",
        "",
        "## Extracted Public Components",
        "",
    ]
    for name in CORE_COMPONENTS:
        lines.append(f"- `{name}`: source lines `{ranges.get(name, 'not found')}`")
    lines.extend(
        [
            "",
            "## Local Input Check",
            "",
            "```json",
            json.dumps(details, indent=2),
            "```",
            "",
            "## Blockers",
            "",
        ]
    )
    if blockers:
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Adaptation Plan",
            "",
            "1. Extract the standalone beam/PF/ANCC/feature-construction blocks without executing notebook top-level training.",
            "2. Replace public script's full-data training with our frozen `well_name -> fold` split.",
            "3. Build fold-local spatial/dense ANCC imputers from training wells only.",
            "4. Train a small fixed LightGBM target model per fold only after the smoke subset succeeds.",
            "5. Score against Ensemble Reference V1 / Dynamic Reference V2 proxy and write row-aligned OOF.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(path: Path, scores: pd.DataFrame, blockers: list[str], classification: str, metadata: dict[str, Any] | None = None) -> None:
    metadata = metadata or {}
    lines = [
        "# Triple-Signal Fixed-CV Adaptation V1",
        "",
        f"Official local baseline RMSE: `{OFFICIAL_LOCAL_BASELINE_RMSE}`",
        f"Reference proxy RMSE for row diagnostics: `{REFERENCE_PROXY_RMSE}`",
        "",
        f"Classification: `{classification}`",
        "",
        "## Scores",
        scores.to_csv(index=False).strip(),
        "",
        "## Status",
    ]
    if blockers:
        lines.append("Smoke is blocked before fixed-CV training because required raw horizontal/typewell CSV inputs are missing locally.")
        lines.extend(f"- {item}" for item in blockers)
        lines.extend(
            [
                "",
                "## Required Missing Inputs",
                "",
                "- `raw_train_dir` containing `*__horizontal_well.csv`",
                "- `raw_train_dir` containing `*__typewell.csv`",
                "- for submission/inference smoke later: `raw_test_dir` containing matching test horizontal/typewell CSV files",
                "",
                "## Kaggle Data / Partner Artifact Request List",
                "",
                "- Kaggle competition raw data: `train/*__horizontal_well.csv`, `train/*__typewell.csv`, `test/*__horizontal_well.csv`, `test/*__typewell.csv`, `sample_submission.csv`",
                "- If paths differ locally, provide `configs/public_7x_raw_input_paths.yaml` with `raw_train_dir`, `raw_test_dir`, `horizontal_glob`, `typewell_glob`.",
                "- Public exact-replication artifacts remain separate: `koolbox`, joblib/model bundles, and projection/overwrite inputs for Aevion/rogii/sp45.",
            ]
        )
    else:
        lines.append("Fold-0 small-well smoke used raw public-format horizontal/typewell CSVs and public Triple-Signal components.")
        lines.extend(
            [
                "",
                "## Smoke Metadata",
                "",
                "```json",
                json.dumps(metadata, indent=2),
                "```",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_nextstep_report(path: Path, blockers: list[str], classification: str) -> None:
    lines = [
        "# Public 7.x Replication Nextstep Report",
        "",
        "## Local Responsibility",
        "",
        "- Triple-Signal fixed-CV adaptation remains the local priority.",
        f"- Current local status: `{classification}`.",
        "",
        "## Partner Responsibility",
        "",
        "- Exact replicate Aevion LB 7.159, rogii LB 7.201, and sp45-fleongg blend in Kaggle with their public artifacts.",
        "- Provide required input artifact list, especially `koolbox`, joblib bundles, and projection/overwrite steps.",
        "",
        "## Blockers",
    ]
    lines.extend(f"- {item}" for item in blockers) if blockers else lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_smoke_report(
    path: Path,
    classification: str,
    blockers: list[str],
    details: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    scores: pd.DataFrame | None = None,
) -> None:
    metadata = metadata or {}
    lines = [
        "# Triple-Signal Fixed-CV V1 Smoke Report",
        "",
        f"Status: `{classification}`",
        "",
        "## Raw Input Resolution",
        "",
        "```json",
        json.dumps(details, indent=2),
        "```",
        "",
    ]
    if blockers:
        lines.extend(
            [
                "## Smoke Decision",
                "",
                "Raw input is not resolved. Per task constraints, no model smoke was run and no prediction was fabricated.",
                "",
                "## Required Missing Inputs",
            ]
        )
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.extend(
            [
                "## Smoke Decision",
                "",
                "Raw input is resolved. Fold 0 only smoke was attempted with public beam/PF/ANCC feature construction.",
                "",
                "## Smoke Metadata",
                "",
                "```json",
                json.dumps(metadata, indent=2),
                "```",
            ]
        )
        if scores is not None:
            lines.extend(["", "## Smoke Scores", "", scores.to_csv(index=False).strip()])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = args.source.read_text(encoding="utf-8", errors="replace")
    ranges = source_component_ranges(source)
    ok, blockers, details = check_inputs(args.raw_data_dir, args.raw_path_config, args.cv, args.reference_oof)
    metadata: dict[str, Any] = {}
    if not ok:
        reason = "; ".join(blockers)
        scores = blocked_scores(reason)
        empty_predictions(args.output_dir / "triple_signal_fixedcv_v1_predictions.parquet")
        classification = "blocked_missing_raw_inputs"
    else:
        try:
            pred, scores, metadata, blockers = run_fold0_smoke(args, details)
            pred.to_parquet(args.output_dir / "triple_signal_fixedcv_v1_predictions.parquet", index=False)
            scores.to_csv(args.output_dir / "triple_signal_fixedcv_v1_smoke_scores.csv", index=False)
            classification = "smoke_completed"
        except Exception as exc:
            blockers = [f"fold-0 smoke failed: {repr(exc)}"]
            scores = blocked_scores(blockers[0])
            empty_predictions(args.output_dir / "triple_signal_fixedcv_v1_predictions.parquet")
            metadata = {"status": "smoke_failed", "error": repr(exc), "fold": args.fold, "max_wells": args.max_wells, "train_wells": args.train_wells}
            classification = "smoke_failed"
    scores.to_csv(args.output_dir / "triple_signal_fixedcv_v1_scores.csv", index=False)
    write_notes(args.output_dir / "triple_signal_fixedcv_v1_component_notes.md", ranges, blockers, details)
    write_report(args.output_dir / "triple_signal_fixedcv_v1_report.md", scores, blockers, classification, metadata)
    write_smoke_report(args.output_dir / "triple_signal_fixedcv_v1_smoke_report.md", classification, blockers, details, metadata, scores)
    write_nextstep_report(args.output_dir / "public_7x_replication_nextstep_report.md", blockers, classification)
    (args.output_dir / "triple_signal_fixedcv_v1_manifest.json").write_text(
        json.dumps({"classification": classification, "blockers": blockers, "input_details": details, "smoke_metadata": metadata}, indent=2),
        encoding="utf-8",
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
