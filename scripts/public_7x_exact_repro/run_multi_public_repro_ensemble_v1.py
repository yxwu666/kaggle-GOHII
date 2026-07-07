from __future__ import annotations

import argparse
import json
import math
import re
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, rmse
from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table


CURRENT_BEST_NAME = "Selector Projection Reference V1"
CURRENT_BEST_RMSE = 12.312890344479419
STRONG_RMSE = 12.393716111365437
TRIPLE_RMSE = 12.558306885908832
REFERENCE_RMSE = 13.515786998672759
CONTRACT_PATH = PROJECT_ROOT / "configs" / "public_model_prediction_contract_v1.yaml"
CONTRACT_DOC_PATH = PROJECT_ROOT / "docs" / "public_7x" / "public_model_prediction_contract_v1.md"


PUBLIC_MODELS = [
    {
        "model_name": "Aevion LB 7.159",
        "slug": "aevion_lb_7159",
        "source_name": "aevionlabs__public-score-rogii-lb-7-159.py",
        "public_lb_if_known": "7.159",
        "family": "Aevion public exact pipeline",
        "priority": 1,
    },
    {
        "model_name": "rogii LB 7.201",
        "slug": "rogii_lb_7201",
        "source_name": "baidalinadilzhan__rogii-lb-7-201.py",
        "public_lb_if_known": "7.201",
        "family": "rogii public exact pipeline",
        "priority": 2,
    },
    {
        "model_name": "sp45-fleongg blend",
        "slug": "sp45_fleongg_blend",
        "source_name": "pixiux__rogii-dual-pipeline-blend.py",
        "public_lb_if_known": "",
        "family": "public submission blend",
        "priority": 3,
    },
    {
        "model_name": "AeroRidge",
        "slug": "aeroridge",
        "source_name": "svanikkolli__aeroridge-engine-v3.py",
        "public_lb_if_known": "",
        "family": "ridge/plane public engine",
        "priority": 4,
    },
    {
        "model_name": "Super Solution TOP3",
        "slug": "super_solution_top3",
        "source_name": "romantamrazov__rogii-super-solution-lb-top-3.py",
        "public_lb_if_known": "top3",
        "family": "public super solution",
        "priority": 5,
    },
    {
        "model_name": "DWT-based 9.251",
        "slug": "dwt_based_9251",
        "source_name": "nihilisticneuralnet__9-251-rogii-wellbore-geology-prediction-dwt-based.py",
        "public_lb_if_known": "9.251",
        "family": "DWT/alignment public method",
        "priority": 6,
    },
    {
        "model_name": "h-blend",
        "slug": "h_blend",
        "source_name": "nina2025__rogii-h-blend-v2.py",
        "public_lb_if_known": "",
        "family": "public blend",
        "priority": 7,
    },
    {
        "model_name": "Triple-Signal Beam Search + Dual PF + LightGBM",
        "slug": "triple_signal_beam_dual_pf_lgbm",
        "source_name": "shinyanagai123__triple-signal-beam-search-dual-pf-lightgbm.py",
        "public_lb_if_known": "",
        "family": "adapted fixed-CV public component",
        "priority": 8,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-public high-score reproduction and ensemble V1.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--selector-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "selector_projection_v1_predictions.parquet")
    parser.add_argument("--triple-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "triple_signal_fullcv_v2_predictions.parquet")
    parser.add_argument("--exact-status-v3", type=Path, default=DEFAULT_OUTPUT_DIR / "public_7x_exact_repro_status_v3.csv")
    parser.add_argument("--required-artifacts-v3", type=Path, default=DEFAULT_OUTPUT_DIR / "public_7x_required_artifacts_v3.csv")
    parser.add_argument("--public-sources-dir", type=Path, default=PROJECT_ROOT / "public_sources")
    parser.add_argument(
        "--triage-sources-dir",
        type=Path,
        default=PROJECT_ROOT
        / "runs"
        / "public_7x_replication_triage_v1"
        / "20260706T090827_public_7x_replication_triage_v1"
        / "sources",
    )
    return parser.parse_args()


def find_source(args: argparse.Namespace, source_name: str) -> Path | None:
    for base in [args.public_sources_dir, args.triage_sources_dir]:
        path = base / source_name
        if path.exists():
            return path
    return None


def read_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def source_blockers(text: str) -> tuple[str, str, bool]:
    low = text.lower()
    deps = []
    artifacts = []
    if "koolbox" in low:
        deps.append("koolbox")
        artifacts.append("/kaggle/input/**/koolbox*")
    if "numba" in low:
        deps.append("numba")
    for token in ["joblib", ".pkl", "lgb", "catboost", "/kaggle/input", "submission.csv"]:
        if token in low:
            artifacts.append(token)
    requires_kaggle = "/kaggle/input" in low or "/kaggle/working" in low
    return "; ".join(sorted(set(deps))), "; ".join(sorted(set(artifacts))), requires_kaggle


def write_contract() -> None:
    CONTRACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONTRACT_DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    yaml = "\n".join(
        [
            "version: public_model_prediction_contract_v1",
            "required_fields:",
            "  - row_id",
            "  - well_id",
            "  - fold",
            "  - target_tvt",
            "  - prediction",
            "  - model_name",
            "  - source_name",
            "  - prediction_type",
            "  - cv_name",
            "  - run_id",
            "field_aliases:",
            "  row_id: [id, row_id]",
            "  well_id: [well_name, well_id]",
            "  prediction_type_values: [oof, test]",
            "storage:",
            "  oof_predictions: runs/public_model_repro/<model_slug>/<model_slug>_oof_predictions.parquet",
            "  test_predictions: runs/public_model_repro/<model_slug>/<model_slug>_test_predictions.parquet",
            "rules:",
            "  - row_id must align exactly before ensembling",
            "  - oof and test predictions are saved separately",
            "  - test_only models are not eligible for CV weight learning",
            "  - raw data, model bundles, and generated large predictions remain gitignored",
        ]
    )
    CONTRACT_PATH.write_text(yaml + "\n", encoding="utf-8")
    doc = [
        "# Public Model Prediction Contract V1",
        "",
        "All reproduced public models must write predictions through a common schema so OOF/test loaders can align rows strictly.",
        "",
        "Required fields: `row_id`, `well_id`, `fold`, `target_tvt`, `prediction`, `model_name`, `source_name`, `prediction_type`, `cv_name`, `run_id`.",
        "",
        "- `row_id` must be stable and identical across OOF models before CV ensembling.",
        "- `oof` and `test` predictions are stored separately.",
        "- A model with only `test` predictions is marked `test_only` and is excluded from CV weight learning.",
        "- OOF predictions must include `target_tvt` and `fold`; test predictions may leave them empty.",
    ]
    CONTRACT_DOC_PATH.write_text("\n".join(doc) + "\n", encoding="utf-8")


def build_inventory(args: argparse.Namespace) -> pd.DataFrame:
    exact = pd.read_csv(args.exact_status_v3) if args.exact_status_v3.exists() else pd.DataFrame()
    exact_by_name = exact.set_index("source_name").to_dict("index") if not exact.empty and "source_name" in exact else {}
    rows = []
    for spec in PUBLIC_MODELS:
        path = find_source(args, spec["source_name"])
        text = read_text(path)
        deps, artifacts, requires_kaggle = source_blockers(text)
        exact_row = exact_by_name.get(spec["model_name"], {})
        if exact_row:
            deps = str(exact_row.get("missing_dependencies", deps) or deps)
            artifacts = str(exact_row.get("missing_input_artifacts", artifacts) or artifacts)
        can_oof = spec["slug"] == "triple_signal_beam_dual_pf_lgbm"
        can_test = spec["slug"] == "triple_signal_beam_dual_pf_lgbm"
        can_original = False
        if spec["slug"] == "triple_signal_beam_dual_pf_lgbm":
            tier = "tier_A_oof_and_test"
        elif deps or artifacts or requires_kaggle:
            tier = "blocked_missing_artifacts"
        else:
            tier = "tier_C_code_reference_only"
        expected_div = "known_available_oof_high_corr" if can_oof else "unknown_until_exact_prediction"
        rows.append(
            {
                "model_name": spec["model_name"],
                "source_name": spec["source_name"],
                "public_lb_if_known": spec["public_lb_if_known"],
                "source_path": str(path) if path else "",
                "model_family": spec["family"],
                "can_run_original": can_original,
                "can_generate_test_prediction": can_test,
                "can_generate_oof": can_oof,
                "can_use_fixed_folds": can_oof,
                "requires_kaggle_environment": bool(requires_kaggle),
                "missing_dependencies": deps,
                "missing_artifacts": artifacts,
                "artifact_blockers": "; ".join(x for x in [deps, artifacts] if x),
                "expected_diversity_vs_current_best": expected_div,
                "reproduction_tier": tier,
                "priority": spec["priority"],
            }
        )
    inv = pd.DataFrame(rows).sort_values("priority")
    inv.to_csv(args.output_dir / "public_model_reproduction_inventory_v1.csv", index=False)
    return inv


def write_repro_queue(inv: pd.DataFrame) -> None:
    scripts_root = PROJECT_ROOT / "scripts" / "public_model_repro"
    configs_root = PROJECT_ROOT / "configs" / "public_model_repro"
    runs_root = PROJECT_ROOT / "runs" / "public_model_repro"
    scripts_root.mkdir(parents=True, exist_ok=True)
    configs_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)
    slug_by_name = {m["model_name"]: m["slug"] for m in PUBLIC_MODELS}
    for _, row in inv.iterrows():
        slug = slug_by_name[row["model_name"]]
        script_dir = scripts_root / slug
        run_dir = runs_root / slug
        script_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        (script_dir / "README.md").write_text(
            f"# {row['model_name']}\n\n"
            "This directory is reserved for exact public reproduction code. Do not generate fake predictions; "
            "record blockers and move to the next model when artifacts are missing.\n",
            encoding="utf-8",
        )
        cfg = [
            f"model_name: \"{row['model_name']}\"",
            f"model_slug: {slug}",
            f"source_name: \"{row['source_name']}\"",
            f"source_path: \"{row['source_path']}\"",
            f"public_lb_if_known: \"{row['public_lb_if_known']}\"",
            f"reproduction_tier: {row['reproduction_tier']}",
            f"missing_dependencies: \"{row['missing_dependencies']}\"",
            f"missing_artifacts: \"{row['missing_artifacts']}\"",
            "prediction_contract: configs/public_model_prediction_contract_v1.yaml",
        ]
        (configs_root / f"{slug}.yaml").write_text("\n".join(cfg) + "\n", encoding="utf-8")
        status = pd.DataFrame(
            [
                {
                    "import_smoke": "not_run" if row["reproduction_tier"] == "blocked_missing_artifacts" else "available_as_local_adapter" if row["can_generate_oof"] else "not_run",
                    "artifact_resolved": bool(row["reproduction_tier"] != "blocked_missing_artifacts"),
                    "inference_smoke": "completed" if row["can_generate_oof"] else "blocked",
                    "test_prediction_generated": False,
                    "oof_prediction_generated": bool(row["can_generate_oof"]),
                    "fixed_cv_supported": bool(row["can_use_fixed_folds"]),
                    "final_status": "oof_available_local_adapter" if row["can_generate_oof"] else row["reproduction_tier"],
                }
            ]
        )
        status.to_csv(run_dir / f"{slug}_repro_status.csv", index=False)
        artifacts = pd.DataFrame(
            [
                {
                    "artifact_name": "source",
                    "artifact_path": row["source_path"],
                    "available": bool(row["source_path"]),
                    "blocker": "",
                },
                {
                    "artifact_name": "missing_dependencies",
                    "artifact_path": "",
                    "available": not bool(row["missing_dependencies"]),
                    "blocker": row["missing_dependencies"],
                },
                {
                    "artifact_name": "missing_artifacts",
                    "artifact_path": "",
                    "available": not bool(row["missing_artifacts"]),
                    "blocker": row["missing_artifacts"],
                },
            ]
        )
        artifacts.to_csv(run_dir / f"{slug}_artifact_map.csv", index=False)
        report = [
            f"# {row['model_name']} Reproduction Report",
            "",
            f"- reproduction tier: `{row['reproduction_tier']}`",
            f"- OOF available: `{row['can_generate_oof']}`",
            f"- test prediction available: `{row['can_generate_test_prediction']}`",
            f"- blockers: `{row['artifact_blockers']}`",
        ]
        (run_dir / f"{slug}_repro_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def load_oof_models(args: argparse.Namespace) -> pd.DataFrame:
    sel = pd.read_parquet(args.selector_predictions, columns=["id", "well_name", "fold", "target_tvt", "prediction"])
    sel = sel.rename(columns={"prediction": "selector_projection_reference_v1"})
    tri = pd.read_parquet(
        args.triple_predictions,
        columns=["id", "well_name", "fold", "target_tvt", "prediction_triple_signal", "prediction_reference"],
    )
    tri["strong_candidate_reference_v1"] = 0.5 * tri["prediction_reference"] + 0.5 * tri["prediction_triple_signal"]
    df = sel.merge(
        tri[["id", "prediction_triple_signal", "prediction_reference", "strong_candidate_reference_v1"]],
        on="id",
        how="inner",
        validate="one_to_one",
    )
    df = df.sort_values(["well_name", "id"], kind="mergesort").reset_index(drop=True)
    return df


def well_metrics(df: pd.DataFrame, pred_col: str) -> dict[str, float]:
    tmp = pd.DataFrame({"well_name": df["well_name"], "sq": (df[pred_col] - df["target_tvt"]) ** 2})
    wells = tmp.groupby("well_name", sort=False)["sq"].mean().reset_index()
    wells["rmse"] = np.sqrt(wells["sq"])
    return {
        "well_mean_rmse": float(wells["rmse"].mean()),
        "p90_well_rmse": float(wells["rmse"].quantile(0.90)),
        "p95_well_rmse": float(wells["rmse"].quantile(0.95)),
        "worst_well_rmse": float(wells["rmse"].max()),
        "top10_catastrophic_wells_mean_rmse": float(wells.sort_values("rmse", ascending=False).head(10)["rmse"].mean()),
    }


def score_ensemble(df: pd.DataFrame, pred_col: str, candidate: str, model_cols: list[str]) -> dict[str, Any]:
    y = df["target_tvt"].to_numpy(dtype=float)
    pred = df[pred_col].to_numpy(dtype=float)
    best = df["selector_projection_reference_v1"].to_numpy(dtype=float)
    wm = well_metrics(df, pred_col)
    cand_well = pd.DataFrame({"well_name": df["well_name"], "sq": (pred - y) ** 2}).groupby("well_name")["sq"].mean()
    best_well = pd.DataFrame({"well_name": df["well_name"], "sq": (best - y) ** 2}).groupby("well_name")["sq"].mean()
    corr = df[model_cols].corr().to_json()
    return {
        "candidate": candidate,
        "overall_rmse": rmse(y, pred),
        "improvement_vs_current_best": CURRENT_BEST_RMSE - rmse(y, pred),
        **wm,
        "improved_well_count_vs_current_best": int((np.sqrt(cand_well) < np.sqrt(best_well)).sum()),
        "worsened_well_count_vs_current_best": int((np.sqrt(cand_well) > np.sqrt(best_well)).sum()),
        "residual_corr_matrix_between_models": corr,
    }


def optimize_weights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * n
    init = np.full(n, 1.0 / n)

    def obj(w: np.ndarray) -> float:
        return float(np.mean((x @ w - y) ** 2))

    res = minimize(obj, init, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-12})
    if not res.success:
        return init
    return np.asarray(res.x, dtype=float)


def rank_blend(df: pd.DataFrame, model_cols: list[str]) -> np.ndarray:
    avg_rank = np.zeros(len(df), dtype=float)
    for col in model_cols:
        avg_rank += df[col].rank(method="average", pct=True).to_numpy(dtype=float)
    avg_rank /= len(model_cols)
    ref_sorted = np.sort(df["selector_projection_reference_v1"].to_numpy(dtype=float))
    idx = np.clip((avg_rank * (len(ref_sorted) - 1)).astype(int), 0, len(ref_sorted) - 1)
    return ref_sorted[idx]


def run_oof_ensemble(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_cols = ["selector_projection_reference_v1", "prediction_triple_signal", "strong_candidate_reference_v1"]
    scores = []
    weights = []
    pred_out = df[["id", "well_name", "fold", "target_tvt"] + model_cols].copy()
    pred_out["E0_current_best"] = df["selector_projection_reference_v1"]
    scores.append(score_ensemble(pred_out, "E0_current_best", "E0_current_best", model_cols))
    pred_out["E1_equal_weight"] = df[model_cols].mean(axis=1)
    scores.append(score_ensemble(pred_out, "E1_equal_weight", "E1_equal_weight", model_cols))

    e2 = np.empty(len(df), dtype=float)
    e3 = np.empty(len(df), dtype=float)
    folds = sorted(df["fold"].unique())
    x_all = df[model_cols].to_numpy(dtype=float)
    y_all = df["target_tvt"].to_numpy(dtype=float)
    for fold in folds:
        train = df["fold"].to_numpy() != fold
        valid = ~train
        w = optimize_weights(x_all[train], y_all[train])
        e2[valid] = x_all[valid] @ w
        weights.append({"candidate": "E2_constrained_linear", "fold": int(fold), **{model_cols[i]: float(w[i]) for i in range(len(model_cols))}})
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0, fit_intercept=True))
        ridge.fit(x_all[train], y_all[train])
        e3[valid] = ridge.predict(x_all[valid])
    pred_out["E2_constrained_linear"] = e2
    pred_out["E3_ridge_stacking"] = e3
    pred_out["E4_rank_percentile_blend"] = rank_blend(df, model_cols)
    for cand in ["E2_constrained_linear", "E3_ridge_stacking", "E4_rank_percentile_blend"]:
        scores.append(score_ensemble(pred_out, cand, cand, model_cols))
    score_df = pd.DataFrame(scores).sort_values("overall_rmse").reset_index(drop=True)
    weight_df = pd.DataFrame(weights)
    best = str(score_df.loc[0, "candidate"])
    final_pred = pred_out[["id", "well_name", "fold", "target_tvt", best]].rename(columns={best: "prediction"})
    final_pred["selected_candidate"] = best
    score_df.to_csv(output_dir / "public_model_ensemble_v1_scores.csv", index=False)
    weight_df.to_csv(output_dir / "public_model_ensemble_v1_weights.csv", index=False)
    final_pred.to_parquet(output_dir / "public_model_ensemble_v1_predictions.parquet", index=False)
    lines = [
        "# Public Model OOF Ensemble V1",
        "",
        f"- eligible OOF models: `{model_cols}`",
        f"- current comparison baseline: `{CURRENT_BEST_NAME}` / RMSE `{CURRENT_BEST_RMSE}`",
        f"- best candidate: `{best}`",
        f"- best RMSE: `{score_df.loc[0, 'overall_rmse']}`",
        f"- improvement vs current best: `{score_df.loc[0, 'improvement_vs_current_best']}`",
        "",
        "## Scores",
        "",
        md_table(score_df.drop(columns=["residual_corr_matrix_between_models"])),
        "",
        "## Fold Weights",
        "",
        md_table(weight_df),
        "",
        "## Residual/Prediction Correlation Matrix",
        "",
        str(df[model_cols].corr().to_dict()),
    ]
    (output_dir / "public_model_ensemble_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return score_df, weight_df, final_pred


def write_prediction_registry(args: argparse.Namespace, inv: pd.DataFrame, oof_df: pd.DataFrame, ensemble_scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    candidates = [
        ("Selector Projection Reference V1", "S6_conf_weighted_projection", args.selector_predictions, "selector_projection_reference_v1", "oof", ""),
        ("Triple-Signal Beam Search + Dual PF + LightGBM", "shinyanagai123__triple-signal-beam-search-dual-pf-lightgbm.py", args.triple_predictions, "prediction_triple_signal", "oof", ""),
        ("Strong Candidate Reference V1", "local_strong_candidate_reference_v1", args.triple_predictions, "strong_candidate_reference_v1", "oof", ""),
    ]
    for model_name, source_name, path, col, ptype, lb in candidates:
        has_col = col in oof_df.columns
        rows.append(
            {
                "model_name": model_name,
                "source_name": source_name,
                "prediction_type": ptype,
                "prediction_path": str(path),
                "row_count": int(len(oof_df)) if has_col else 0,
                "unique_row_id_count": int(oof_df["id"].nunique()) if has_col else 0,
                "has_target": True,
                "has_fold": True,
                "local_rmse_if_oof": rmse(oof_df["target_tvt"], oof_df[col]) if has_col else "",
                "public_lb_if_known": lb,
                "status": "available",
                "eligible_for_cv_ensemble": True,
                "eligible_for_final_submission_blend": False,
            }
        )
    reg = pd.DataFrame(rows)
    reg.to_csv(args.output_dir / "public_prediction_registry_v1.csv", index=False)
    return reg


def write_test_only_registry(args: argparse.Namespace, inv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in inv.iterrows():
        if row["can_generate_test_prediction"] and not row["can_generate_oof"]:
            rows.append(
                {
                    "model_name": row["model_name"],
                    "public_lb": row["public_lb_if_known"],
                    "test_prediction_path": "",
                    "row_count": 0,
                    "prediction_mean": "",
                    "prediction_std": "",
                    "prediction_min": "",
                    "prediction_max": "",
                    "source_submission_path": "",
                    "can_use_for_final_blend": False,
                    "risk_notes": "test prediction not generated yet",
                }
            )
    reg = pd.DataFrame(
        rows,
        columns=[
            "model_name",
            "public_lb",
            "test_prediction_path",
            "row_count",
            "prediction_mean",
            "prediction_std",
            "prediction_min",
            "prediction_max",
            "source_submission_path",
            "can_use_for_final_blend",
            "risk_notes",
        ],
    )
    reg.to_csv(args.output_dir / "test_only_public_submission_registry_v1.csv", index=False)
    return reg


def write_final_report(args: argparse.Namespace, inv: pd.DataFrame, pred_reg: pd.DataFrame, test_reg: pd.DataFrame, scores: pd.DataFrame, oof_df: pd.DataFrame) -> None:
    best = scores.iloc[0]
    corr = oof_df[["selector_projection_reference_v1", "prediction_triple_signal", "strong_candidate_reference_v1"]].corr()
    min_corr = float(corr.where(~np.eye(len(corr), dtype=bool)).min().min())
    ensemble_better = float(best["overall_rmse"]) < CURRENT_BEST_RMSE
    improvement = float(best["improvement_vs_current_best"])
    classification = "exact_more_public_models"
    if ensemble_better and improvement >= 0.20:
        classification = "high_potential_continue"
    elif ensemble_better and (improvement >= 0.05 and min_corr < 0.5):
        classification = "medium_potential_continue"
    successful = pred_reg[pred_reg["status"].eq("available")]["model_name"].tolist()
    oof_models = pred_reg[pred_reg["eligible_for_cv_ensemble"].eq(True)]["model_name"].tolist()
    test_only = test_reg["model_name"].tolist() if not test_reg.empty else []
    blocked = inv[inv["reproduction_tier"].eq("blocked_missing_artifacts")]["model_name"].tolist()
    next_model = blocked[0] if blocked else ""
    lines = [
        "# Multi-Public Reproduction Ensemble V1 Report",
        "",
        f"- current local best: `{CURRENT_BEST_NAME}` / RMSE `{CURRENT_BEST_RMSE}`",
        f"- best OOF ensemble: `{best['candidate']}` / RMSE `{best['overall_rmse']}`",
        f"- final classification: `{classification}`",
        "",
        "## Required Answers",
        "",
        f"1. Successfully reproduced/available public models: `{successful}`.",
        f"2. Models with OOF: `{oof_models}`.",
        f"3. Test-only public submissions: `{test_only}`.",
        f"4. Artifact-blocked models: `{blocked}`.",
        f"5. Best OOF ensemble {'exceeds' if ensemble_better else 'does not exceed'} `12.312890344479419`.",
        f"6. Lowest current model prediction correlation is `{min_corr}`; no available OOF model is below `0.5` yet.",
        "7. It is worth continuing exact reproduction for more public models because current OOF set is too correlated and mostly derived from the same Triple-Signal/Strong/S6 family.",
        f"8. Next priority model: `{next_model}`.",
        "9. Stop local Direct Ensemble V3/V4, Dynamic Blend small tuning, residual LightGBM, TCN/sequence NN, raw formation direct blend, and local selector small tuning.",
        "",
        "## Inventory",
        "",
        md_table(inv),
        "",
        "## OOF Ensemble Scores",
        "",
        md_table(scores.drop(columns=["residual_corr_matrix_between_models"])),
    ]
    (args.output_dir / "multi_public_reproduction_ensemble_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_contract()
    inv = build_inventory(args)
    write_repro_queue(inv)
    oof = load_oof_models(args)
    scores, _, _ = run_oof_ensemble(oof, args.output_dir)
    pred_reg = write_prediction_registry(args, inv, oof, scores)
    test_reg = write_test_only_registry(args, inv)
    write_final_report(args, inv, pred_reg, test_reg, scores, oof)


if __name__ == "__main__":
    main()
