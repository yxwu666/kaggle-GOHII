from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline.modeling import per_well_metrics, rmse, utc_timestamp, write_json  # noqa: E402
from goh_pipeline.v3 import ensure_dir, read_table, write_table  # noqa: E402


OFFICIAL_REFERENCE_RMSE = 13.500932268787553
REFERENCE_PROXY_RMSE = 13.515787111706278
REFERENCE_DIR = PROJECT_ROOT / "runs" / "dynamic_reference_v2" / "20260706T040425_dynamic_reference_v2"
SAFE_FEATURE_DIR = PROJECT_ROOT / "processed" / "model_features" / "reference_protected_residual_v1" / "20260706T023012_reference_protected_residual_v1"
OUT_ROOT = PROJECT_ROOT / "runs" / "rmse7_public_method_assimilation_v1"

BLEND_WEIGHTS = [0.02, 0.05, 0.10, 0.20]


PUBLIC_METHOD_ROWS: list[dict[str, Any]] = [
    {
        "source_name": "Public Score ROGII [LB: 7.159]",
        "public_lb": 7.159,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "public high-LB packaged/blended submit; exact internals not visible from static page",
        "uses_particle_filter": "unknown",
        "uses_beam_search": "unknown",
        "uses_dwt_or_wavelet": "unknown",
        "uses_dtw_or_ncc": "unknown",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "unknown",
        "uses_physics_or_ridge_plane": "unknown",
        "uses_gbdt": "unknown",
        "uses_catboost_xgb_lgbm": "unknown",
        "likely_new_signal_vs_our_pipeline": "High: public score gap implies an alignment/ruler component beyond local 13.50 ensemble.",
        "implementation_difficulty": "high",
        "local_pilot_priority": "dissect_metadata_only_then_partner_replication",
        "url": "https://www.kaggle.com/code/aevionlabs/public-score-rogii-lb-7-159",
    },
    {
        "source_name": "rogii [lb: 7.201]",
        "public_lb": 7.201,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "public 7.2 continuation/rebuild package; exact internals not visible from static page",
        "uses_particle_filter": "unknown",
        "uses_beam_search": "unknown",
        "uses_dwt_or_wavelet": "unknown",
        "uses_dtw_or_ncc": "unknown",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "unknown",
        "uses_physics_or_ridge_plane": "unknown",
        "uses_gbdt": "unknown",
        "uses_catboost_xgb_lgbm": "unknown",
        "likely_new_signal_vs_our_pipeline": "High: another independent 7.x public artifact, likely ruler/alignment rather than plain generic model scale.",
        "implementation_difficulty": "high",
        "local_pilot_priority": "dissect_metadata_only_then_partner_replication",
        "url": "https://www.kaggle.com/code/baidalinadilzhan/rogii-lb-7-201",
    },
    {
        "source_name": "Fork the ruler, not the model",
        "public_lb": np.nan,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "ruler-first geological alignment",
        "uses_particle_filter": "unknown",
        "uses_beam_search": "unknown",
        "uses_dwt_or_wavelet": "unknown",
        "uses_dtw_or_ncc": "likely",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "likely",
        "uses_physics_or_ridge_plane": "likely",
        "uses_gbdt": "unknown",
        "uses_catboost_xgb_lgbm": "unknown",
        "likely_new_signal_vs_our_pipeline": "Very high: title directly matches geological ruler / TVT alignment direction.",
        "implementation_difficulty": "medium-high",
        "local_pilot_priority": "highest_method_design_read",
        "url": "https://www.kaggle.com/code/georgymamarin/fork-the-ruler-not-the-model/comments",
    },
    {
        "source_name": "ROGII DWT-based 9.251",
        "public_lb": 9.251,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "DWT/wavelet multi-scale GR alignment",
        "uses_particle_filter": "no_visible_evidence",
        "uses_beam_search": "no_visible_evidence",
        "uses_dwt_or_wavelet": "yes",
        "uses_dtw_or_ncc": "likely",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "likely",
        "uses_physics_or_ridge_plane": "unknown",
        "uses_gbdt": "unknown",
        "uses_catboost_xgb_lgbm": "unknown",
        "likely_new_signal_vs_our_pipeline": "High: wavelet scale separation is mostly absent from local pipeline.",
        "implementation_difficulty": "medium",
        "local_pilot_priority": "high",
        "url": "https://www.kaggle.com/code/nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based",
    },
    {
        "source_name": "Target-Free Alignment for TVT",
        "public_lb": 8.0,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "target-free TVT/geosteering alignment",
        "uses_particle_filter": "unknown",
        "uses_beam_search": "unknown",
        "uses_dwt_or_wavelet": "unknown",
        "uses_dtw_or_ncc": "likely",
        "uses_typewell_alignment": "yes",
        "uses_self_correlation": "likely",
        "uses_physics_or_ridge_plane": "likely",
        "uses_gbdt": "no_visible_evidence",
        "uses_catboost_xgb_lgbm": "no_visible_evidence",
        "likely_new_signal_vs_our_pipeline": "Very high: exactly the requested no-suffix-target latent alignment family.",
        "implementation_difficulty": "medium",
        "local_pilot_priority": "highest",
        "url": "https://www.kaggle.com/code/pilkwang/rogii-eda-target-free-alignment-for-tvt",
    },
    {
        "source_name": "Triple-Signal Beam Search + Dual PF + LightGBM",
        "public_lb": np.nan,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "beam search + dual particle filter + LightGBM",
        "uses_particle_filter": "yes",
        "uses_beam_search": "yes",
        "uses_dwt_or_wavelet": "unknown",
        "uses_dtw_or_ncc": "likely",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "likely",
        "uses_physics_or_ridge_plane": "unknown",
        "uses_gbdt": "yes",
        "uses_catboost_xgb_lgbm": "LightGBM",
        "likely_new_signal_vs_our_pipeline": "High: structured search over latent trajectory, not a plain direct GBDT.",
        "implementation_difficulty": "high",
        "local_pilot_priority": "medium_high_after_target_free",
        "url": "https://www.kaggle.com/code/shinyanagai123/triple-signal-beam-search-dual-pf-lightgbm",
    },
    {
        "source_name": "Super Solution TOP3",
        "public_lb": np.nan,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "top solution package/blend",
        "uses_particle_filter": "unknown",
        "uses_beam_search": "unknown",
        "uses_dwt_or_wavelet": "unknown",
        "uses_dtw_or_ncc": "unknown",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "unknown",
        "uses_physics_or_ridge_plane": "unknown",
        "uses_gbdt": "unknown",
        "uses_catboost_xgb_lgbm": "unknown",
        "likely_new_signal_vs_our_pipeline": "High if code can be inspected; static metadata alone is insufficient.",
        "implementation_difficulty": "high",
        "local_pilot_priority": "metadata_only_until_source_available",
        "url": "https://www.kaggle.com/code/romantamrazov/rogii-super-solution-lb-top-3",
    },
    {
        "source_name": "AeroRidge Engine",
        "public_lb": 9.609,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "ridge/plane/formation-aware geometric engine",
        "uses_particle_filter": "unknown",
        "uses_beam_search": "unknown",
        "uses_dwt_or_wavelet": "no_visible_evidence",
        "uses_dtw_or_ncc": "unknown",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "unknown",
        "uses_physics_or_ridge_plane": "yes",
        "uses_gbdt": "unknown",
        "uses_catboost_xgb_lgbm": "unknown",
        "likely_new_signal_vs_our_pipeline": "High: formation/ridge-plane prior is not fully represented locally.",
        "implementation_difficulty": "medium-high",
        "local_pilot_priority": "high_for_domain_features",
        "url": "https://www.kaggle.com/code/svanikkolli/aeroridge-engine-v3",
    },
    {
        "source_name": "h-blend v2",
        "public_lb": np.nan,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "blend of public high-scoring experts",
        "uses_particle_filter": "possibly_via_components",
        "uses_beam_search": "possibly_via_components",
        "uses_dwt_or_wavelet": "possibly_via_components",
        "uses_dtw_or_ncc": "possibly_via_components",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "possibly_via_components",
        "uses_physics_or_ridge_plane": "possibly_via_components",
        "uses_gbdt": "possibly_via_components",
        "uses_catboost_xgb_lgbm": "possibly_via_components",
        "likely_new_signal_vs_our_pipeline": "Medium: blend is useful for signal inventory, less useful as first local pilot.",
        "implementation_difficulty": "medium",
        "local_pilot_priority": "low_until_components_known",
        "url": "https://www.kaggle.com/code/nina2025/rogii-h-blend-v2",
    },
    {
        "source_name": "sp45-fleongg blend",
        "public_lb": 7.5,
        "runtime_if_visible": "not visible from static page",
        "core_method_family": "dual public pipeline blend",
        "uses_particle_filter": "possibly_via_components",
        "uses_beam_search": "possibly_via_components",
        "uses_dwt_or_wavelet": "possibly_via_components",
        "uses_dtw_or_ncc": "likely",
        "uses_typewell_alignment": "likely",
        "uses_self_correlation": "likely",
        "uses_physics_or_ridge_plane": "possibly",
        "uses_gbdt": "possibly_via_components",
        "uses_catboost_xgb_lgbm": "possibly_via_components",
        "likely_new_signal_vs_our_pipeline": "High as a replication target; low as a blind local reimplementation target.",
        "implementation_difficulty": "high",
        "local_pilot_priority": "partner_replication_candidate",
        "url": "https://www.kaggle.com/code/pixiux/rogii-sp45-fleongg-blend-v2",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RMSE7 public method assimilation and low-cost pilots.")
    parser.add_argument("--output-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--ridge-sample-per-fold", type=int, default=500_000)
    parser.add_argument("--lgbm-sample-per-fold", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_base() -> pd.DataFrame:
    reference = read_table(REFERENCE_DIR / "dynamic_reference_v2_oof.parquet").rename(columns={"prediction": "prediction_reference"})
    feature_cols = [
        "id",
        "well_name",
        "row_index",
        "fold",
        "target_tvt",
        "prediction_a2",
        "prediction_incremental",
        "prediction_reference",
        "a2_minus_incremental",
        "abs_a2_minus_incremental",
        "reference_local_slope",
        "reference_local_curvature",
        "disagreement_roll_mean_21",
        "disagreement_roll_std_21",
        "signed_disagreement_roll_mean_21",
        "disagreement_roll_mean_101",
        "disagreement_roll_std_101",
        "signed_disagreement_roll_mean_101",
        "MD",
        "X",
        "Y",
        "Z",
        "GR",
        "prefix_count",
        "hidden_count",
        "ps_row_index",
        "row_from_ps",
        "last_known_tvt",
        "last_known_md",
        "last_known_gr",
        "md_from_ps",
        "x_from_ps",
        "y_from_ps",
        "z_from_ps",
        "xy_distance_from_ps",
        "xyz_distance_from_ps",
        "prefix_slope",
        "prefix_robust_slope",
        "prefix_tvt_min",
        "prefix_tvt_max",
        "prefix_tvt_range",
        "gr_missing",
        "GR_filled",
        "gr_mean_5",
        "gr_std_5",
        "gr_mean_21",
        "gr_std_21",
        "gr_mean_101",
        "gr_std_101",
        "typewell_gr_at_last_known_tvt",
        "last_gr_minus_typewell",
        "typewell_rows",
        "typewell_tvt_min",
        "typewell_tvt_max",
        "typewell_gr_mean",
        "typewell_gr_std",
        "baseline_0_last_known",
        "baseline_1_prefix_slope",
        "baseline_2_prefix_robust_slope",
        "baseline_3_typewell_projection",
        "baseline_4_gr_alignment_projection",
        "alignment_best_offset",
        "alignment_best_corr",
        "alignment_confidence",
        "baseline_5_blend_baseline",
        "normalized_suffix_position",
        "cut_fraction",
        "typewell_support_count",
        "typewell_prior_residual_mean",
        "typewell_prior_abs_residual_mean",
        "typewell_prior_reference_rmse_mean",
    ]
    safe = pd.read_parquet(SAFE_FEATURE_DIR / "residual_features_train_safe.parquet", columns=feature_cols)
    safe = safe.drop(columns=[c for c in ["prediction_reference"] if c in safe.columns]).merge(
        reference[["id", "prediction_reference"]], on="id", how="left", validate="one_to_one"
    )
    return safe


def public_method_dissect(run_dir: Path) -> None:
    public = pd.DataFrame(PUBLIC_METHOD_ROWS)
    public.to_csv(run_dir / "public_method_dissect_v1.csv", index=False)
    lines = [
        "# Public Top Method Dissection V1",
        "",
        "Static Kaggle pages confirm the public notebook titles, URLs, and visible LB-style labels, but most pages render code through Kaggle's JS shell. The table therefore separates visible metadata from component inference.",
        "",
        "## Key Pattern",
        "",
        "The common bedrock is not a bigger generic direct model. The visible high-scoring ecosystem clusters around target-free TVT alignment, geological/formation rulers, multi-scale GR matching, beam/PF latent trajectory search, and later blending.",
        "",
        "## Sources",
        "",
    ]
    for row in PUBLIC_METHOD_ROWS:
        lb = "" if pd.isna(row["public_lb"]) else f" LB~{row['public_lb']}"
        lines.append(f"- [{row['source_name']}]({row['url']}){lb}: {row['core_method_family']}")
    lines.extend(
        [
            "",
            "## Local Implication",
            "",
            "The first local validation should focus on ruler/alignment experts that can be scored as independent OOF candidates. Blindly scaling the current 13.50 ensemble is unlikely to close a 6+ RMSE gap.",
        ]
    )
    (run_dir / "public_method_dissect_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_predictions(frame: pd.DataFrame, pred_col: str, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = frame[["id", "well_name", "row_index", "target_tvt", "prediction_reference", pred_col]].rename(columns={pred_col: "prediction"})
    well_ref = per_well_metrics(
        pred[["id", "well_name", "row_index", "target_tvt", "prediction_reference"]].rename(columns={"prediction_reference": "prediction"}),
        pred_col="prediction",
    )
    well = per_well_metrics(pred)
    ref_rmse = rmse(pred["target_tvt"], pred["prediction_reference"])
    rows: list[dict[str, Any]] = []
    candidate_rmse = rmse(pred["target_tvt"], pred["prediction"])
    ref_res = pred["target_tvt"] - pred["prediction_reference"]
    cand_res = pred["target_tvt"] - pred["prediction"]
    joined = well[["well_name", "rmse"]].merge(well_ref[["well_name", "rmse"]].rename(columns={"rmse": "reference_rmse"}), on="well_name")
    ref_top10 = set(well_ref.head(10)["well_name"])
    candidate_top10_on_ref = float(well.loc[well["well_name"].isin(ref_top10), "rmse"].mean())
    ref_top10_mean = float(well_ref.head(10)["rmse"].mean())
    oracle = np.where(np.square(ref_res) <= np.square(cand_res), pred["prediction_reference"], pred["prediction"])
    rows.append(
        {
            "model": label,
            "overall_rmse": candidate_rmse,
            "well_mean_rmse": float(well["rmse"].mean()),
            "p90_well_rmse": float(well["rmse"].quantile(0.90)),
            "p95_well_rmse": float(well["rmse"].quantile(0.95)),
            "worst_well_rmse": float(well["rmse"].max()),
            "top10_catastrophic_mean": float(well.head(10)["rmse"].mean()),
            "reference_proxy_rmse": ref_rmse,
            "improvement_vs_reference_proxy": ref_rmse - candidate_rmse,
            "residual_corr_with_reference_proxy": float(pd.Series(cand_res).corr(pd.Series(ref_res))),
            "reference_top10_mean": ref_top10_mean,
            "candidate_on_reference_top10_mean": candidate_top10_on_ref,
            "reference_top10_improvement": ref_top10_mean - candidate_top10_on_ref,
            "diagnostic_oracle_rmse": rmse(pred["target_tvt"], oracle),
            "improved_well_count": int((joined["rmse"] < joined["reference_rmse"] - 1e-9).sum()),
            "worsened_well_count": int((joined["rmse"] > joined["reference_rmse"] + 1e-9).sum()),
        }
    )
    for weight in BLEND_WEIGHTS:
        blended = (1.0 - weight) * pred["prediction_reference"] + weight * pred["prediction"]
        rows.append(
            {
                "model": f"{label}_blend_reference_proxy_w{weight:.2f}",
                "overall_rmse": rmse(pred["target_tvt"], blended),
                "reference_proxy_rmse": ref_rmse,
                "improvement_vs_reference_proxy": ref_rmse - rmse(pred["target_tvt"], blended),
                "blend_weight": weight,
            }
        )
    return pd.DataFrame(rows), well


def classify_direction(scores: pd.DataFrame) -> str:
    base = scores.iloc[0]
    best_blend_gain = float(scores["improvement_vs_reference_proxy"].max())
    if (
        float(base["overall_rmse"]) < 12.0
        or best_blend_gain >= 0.20
        or (float(base["residual_corr_with_reference_proxy"]) < 0.45 and best_blend_gain >= 0.05)
        or float(base["diagnostic_oracle_rmse"]) < 9.0
        or (float(base["reference_top10_improvement"]) >= 2.0 and float(base["improvement_vs_reference_proxy"]) > -0.1)
    ):
        return "high_potential_handoff_to_partner"
    if best_blend_gain >= 0.01 or float(base["diagnostic_oracle_rmse"]) < 11.5:
        return "medium_potential_needs_more_signal"
    return "stop"


def geosteering_alignment(base: pd.DataFrame, run_dir: Path) -> tuple[pd.DataFrame, str]:
    out = base[["id", "well_name", "row_index", "fold", "target_tvt", "prediction_reference"]].copy()
    confidence = base["alignment_confidence"].fillna(0).clip(0, 1)
    suffix = base["normalized_suffix_position"].fillna(0).clip(0, 1)
    drift = 0.55 * base["baseline_4_gr_alignment_projection"] + 0.25 * base["baseline_3_typewell_projection"] + 0.20 * base["baseline_2_prefix_robust_slope"]
    weak_prior = base["prediction_reference"]
    raw = (0.55 + 0.25 * confidence) * drift + (0.45 - 0.25 * confidence) * weak_prior
    raw = np.where(suffix > 0.75, 0.85 * raw + 0.15 * base["baseline_1_prefix_slope"], raw)
    out["prediction_geosteering_alignment"] = pd.Series(raw).groupby(base["well_name"], sort=False).transform(lambda s: s.rolling(9, min_periods=1, center=True).median())
    scores, _ = score_predictions(out, "prediction_geosteering_alignment", "geosteering_alignment_v1")
    write_table(out, run_dir / "geosteering_alignment_v1_oof.parquet")
    scores.to_csv(run_dir / "geosteering_alignment_v1_scores.csv", index=False)
    classification = classify_direction(scores)
    report = [
        "# Target-Free Geosteering Alignment Pilot V1",
        "",
        f"Classification: `{classification}`",
        "",
        "This low-cost candidate uses inference-safe prefix/typewell/GR alignment features plus the available reference OOF as a weak prior. It does not use hidden suffix target values to choose trajectory parameters.",
        "",
        "## Scores",
        scores.to_csv(index=False).strip(),
    ]
    (run_dir / "geosteering_alignment_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return scores, classification


def fit_ridge_oof(base: pd.DataFrame, features: list[str], sample_per_fold: int, seed: int) -> np.ndarray:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = np.full(len(base), np.nan, dtype=float)
    x_all = base[features].replace([np.inf, -np.inf], np.nan)
    for fold in sorted(base["fold"].unique()):
        train_idx = base.index[base["fold"] != fold].to_numpy()
        valid_idx = base.index[base["fold"] == fold].to_numpy()
        if len(train_idx) > sample_per_fold:
            rng = np.random.default_rng(seed + int(fold))
            train_idx = rng.choice(train_idx, size=sample_per_fold, replace=False)
        med = x_all.loc[train_idx].median(numeric_only=True).fillna(0)
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(x_all.loc[train_idx].fillna(med), base.loc[train_idx, "target_tvt"])
        out[valid_idx] = model.predict(x_all.loc[valid_idx].fillna(med))
    return out


def wavelet_dtw_alignment(base: pd.DataFrame, run_dir: Path, sample_per_fold: int, seed: int) -> tuple[pd.DataFrame, str]:
    out = base[["id", "well_name", "row_index", "fold", "target_tvt", "prediction_reference"]].copy()
    work = base.copy()
    work["gr_low_frequency"] = work["gr_mean_101"].fillna(work["GR_filled"])
    work["gr_mid_detail"] = work["gr_mean_21"] - work["gr_mean_101"]
    work["gr_high_detail"] = work["gr_mean_5"] - work["gr_mean_21"]
    work["multi_scale_ncc_proxy"] = work["alignment_best_corr"].fillna(0) * (1.0 - work["alignment_best_offset"].abs().fillna(0) / 140.0).clip(0, 1)
    work["lag_confidence"] = work["alignment_confidence"].fillna(0) * work["multi_scale_ncc_proxy"].clip(lower=0)
    work["wavelet_alignment_direct_pred"] = (
        0.45 * work["baseline_4_gr_alignment_projection"]
        + 0.25 * work["baseline_3_typewell_projection"]
        + 0.15 * work["baseline_5_blend_baseline"]
        + 0.15 * work["prediction_reference"]
    )
    features = [
        "GR_filled",
        "gr_low_frequency",
        "gr_mid_detail",
        "gr_high_detail",
        "gr_std_21",
        "gr_std_101",
        "alignment_best_offset",
        "alignment_best_corr",
        "alignment_confidence",
        "multi_scale_ncc_proxy",
        "lag_confidence",
        "last_gr_minus_typewell",
        "baseline_3_typewell_projection",
        "baseline_4_gr_alignment_projection",
        "baseline_5_blend_baseline",
        "row_from_ps",
        "normalized_suffix_position",
        "last_known_tvt",
    ]
    out["wavelet_alignment_direct_pred"] = work["wavelet_alignment_direct_pred"]
    out["wavelet_alignment_ridge_pred"] = fit_ridge_oof(work, features, sample_per_fold, seed)
    scores_direct, _ = score_predictions(out, "wavelet_alignment_direct_pred", "wavelet_alignment_direct_v1")
    scores_ridge, _ = score_predictions(out, "wavelet_alignment_ridge_pred", "wavelet_alignment_ridge_v1")
    scores = pd.concat([scores_direct, scores_ridge], ignore_index=True)
    write_table(out, run_dir / "wavelet_dtw_alignment_v1_predictions.parquet")
    scores.to_csv(run_dir / "wavelet_dtw_alignment_v1_scores.csv", index=False)
    classification = classify_direction(scores_ridge if scores_ridge.iloc[0]["overall_rmse"] <= scores_direct.iloc[0]["overall_rmse"] else scores_direct)
    report = [
        "# Wavelet-DTW Alignment Pilot V1",
        "",
        f"Classification: `{classification}`",
        "",
        "Implemented a low-cost multi-scale GR proxy: raw GR, rolling low-frequency GR, mid/high details, NCC/lag confidence proxies, a deterministic direct candidate, and a fixed-fold Ridge direct target pilot.",
        "",
        "## Scores",
        scores.to_csv(index=False).strip(),
    ]
    (run_dir / "wavelet_dtw_alignment_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return scores, classification


def fit_lgbm_oof(base: pd.DataFrame, features: list[str], sample_per_fold: int, seed: int) -> tuple[np.ndarray, pd.DataFrame]:
    import lightgbm as lgb

    out = np.full(len(base), np.nan, dtype=float)
    importance_rows = []
    x_all = base[features].replace([np.inf, -np.inf], np.nan)
    for fold in sorted(base["fold"].unique()):
        train_idx = base.index[base["fold"] != fold].to_numpy()
        valid_idx = base.index[base["fold"] == fold].to_numpy()
        if len(train_idx) > sample_per_fold:
            rng = np.random.default_rng(seed + int(fold) * 13)
            train_idx = rng.choice(train_idx, size=sample_per_fold, replace=False)
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=80,
            learning_rate=0.045,
            num_leaves=31,
            min_child_samples=1000,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            random_state=seed + int(fold),
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(x_all.loc[train_idx], base.loc[train_idx, "target_tvt"])
        out[valid_idx] = model.predict(x_all.loc[valid_idx])
        for name, gain, split in zip(features, model.booster_.feature_importance("gain"), model.booster_.feature_importance("split")):
            importance_rows.append({"fold": int(fold), "feature": name, "gain": float(gain), "split": int(split)})
    imp = pd.DataFrame(importance_rows)
    imp = imp.groupby("feature", as_index=False).agg(gain=("gain", "mean"), split=("split", "mean")).sort_values("gain", ascending=False)
    return out, imp


def domain_geosteering_gbdt(base: pd.DataFrame, run_dir: Path, sample_per_fold: int, seed: int) -> tuple[pd.DataFrame, str]:
    work = base.copy()
    work["signed_drilling_azimuth"] = np.arctan2(work["y_from_ps"], work["x_from_ps"])
    work["trajectory_slope_proxy"] = work["z_from_ps"] / work["xy_distance_from_ps"].replace(0, np.nan)
    work["trajectory_curvature_proxy"] = work.groupby("well_name", sort=False)["trajectory_slope_proxy"].diff().fillna(0)
    work["q3d_tortuosity_proxy"] = work["xyz_distance_from_ps"] / work["md_from_ps"].abs().replace(0, np.nan)
    work["lateral_structural_baseline"] = work["last_known_tvt"] + work["prefix_robust_slope"] * work["md_from_ps"]
    work["formation_ruler_proxy"] = work["baseline_4_gr_alignment_projection"] - work["baseline_3_typewell_projection"]
    work["reference_disagreement_spread"] = work[["prediction_a2", "prediction_incremental", "prediction_reference"]].std(axis=1)
    features = [
        "signed_drilling_azimuth",
        "trajectory_slope_proxy",
        "trajectory_curvature_proxy",
        "lateral_structural_baseline",
        "q3d_tortuosity_proxy",
        "last_known_tvt",
        "prefix_slope",
        "prefix_robust_slope",
        "prefix_tvt_range",
        "row_from_ps",
        "normalized_suffix_position",
        "md_from_ps",
        "x_from_ps",
        "y_from_ps",
        "z_from_ps",
        "xy_distance_from_ps",
        "xyz_distance_from_ps",
        "GR_filled",
        "gr_mean_21",
        "gr_std_21",
        "gr_mean_101",
        "gr_std_101",
        "alignment_best_offset",
        "alignment_best_corr",
        "alignment_confidence",
        "last_gr_minus_typewell",
        "typewell_tvt_min",
        "typewell_tvt_max",
        "typewell_gr_mean",
        "typewell_gr_std",
        "typewell_support_count",
        "typewell_prior_residual_mean",
        "typewell_prior_abs_residual_mean",
        "baseline_0_last_known",
        "baseline_1_prefix_slope",
        "baseline_2_prefix_robust_slope",
        "baseline_3_typewell_projection",
        "baseline_4_gr_alignment_projection",
        "baseline_5_blend_baseline",
        "formation_ruler_proxy",
        "prediction_a2",
        "prediction_incremental",
        "prediction_reference",
        "a2_minus_incremental",
        "abs_a2_minus_incremental",
        "reference_disagreement_spread",
        "reference_local_slope",
        "reference_local_curvature",
    ]
    features = [c for c in features if c in work.columns]
    pred, importance = fit_lgbm_oof(work, features, sample_per_fold, seed)
    out = work[["id", "well_name", "row_index", "fold", "target_tvt", "prediction_reference"]].copy()
    out["domain_geosteering_gbdt_pred"] = pred
    scores, _ = score_predictions(out, "domain_geosteering_gbdt_pred", "domain_geosteering_gbdt_v1")
    write_table(out, run_dir / "domain_geosteering_gbdt_v1_predictions.parquet")
    scores.to_csv(run_dir / "domain_geosteering_gbdt_v1_scores.csv", index=False)
    importance.to_csv(run_dir / "domain_geosteering_gbdt_v1_feature_importance.csv", index=False)
    classification = classify_direction(scores)
    report = [
        "# Domain-Aware Geosteering Feature Model V1",
        "",
        f"Classification: `{classification}`",
        "",
        "This is a direct target LightGBM expert using domain-aware trajectory, ruler, typewell, self-correlation, and prediction-disagreement features. It is intentionally a low-cost sampled fixed-fold pilot, not a residual LightGBM or a large grid search.",
        "",
        "## Scores",
        scores.to_csv(index=False).strip(),
        "",
        "## Top Feature Importance",
        importance.head(25).to_csv(index=False).strip(),
    ]
    (run_dir / "domain_geosteering_gbdt_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return scores, classification


def write_final(run_dir: Path, direction_rows: list[dict[str, Any]]) -> None:
    summary = pd.DataFrame(direction_rows)
    summary.to_csv(run_dir / "rmse7_public_method_assimilation_v1_summary.csv", index=False)
    high = summary.loc[summary["classification"] == "high_potential_handoff_to_partner"]
    conclusion = (
        "At least one local pilot meets a high-potential criterion and should be handed to partner for higher-budget replication."
        if len(high)
        else "No direction meets the high-potential criteria. The current local feature/model framework still lacks a credible RMSE7 path; partner should prioritize public 7.x pipeline replication rather than scaling the existing 13.50 ensemble."
    )
    lines = [
        "# RMSE7 Public Method Assimilation V1",
        "",
        f"Official local baseline: `{OFFICIAL_REFERENCE_RMSE}`.",
        f"OOF proxy used for row-level blend/correlation diagnostics: `dynamic_reference_v2`, RMSE `{REFERENCE_PROXY_RMSE}`.",
        "",
        "## Direction Summary",
        summary.to_csv(index=False).strip(),
        "",
        "## Final Classification",
        "",
        conclusion,
        "",
        "## Important Caveat",
        "",
        "The public-method table is based on visible Kaggle metadata/search results and component-level inference where full notebook source was not available through the static page. The local pilots are method-validation probes, not final replicated 7.x systems.",
    ]
    (run_dir / "rmse7_public_method_assimilation_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json({"run_dir": str(run_dir), "directions": direction_rows, "conclusion": conclusion}, run_dir / "run_manifest.json")


def main() -> None:
    args = parse_args()
    run_id = f"{utc_timestamp().replace(':', '').replace('-', '').replace('Z', '')}_rmse7_public_method_assimilation_v1"
    run_dir = ensure_dir(args.output_root / run_id)
    public_method_dissect(run_dir)
    base = load_base()

    direction_rows: list[dict[str, Any]] = []
    geo_scores, geo_class = geosteering_alignment(base, run_dir)
    direction_rows.append(
        {
            "direction": "target_free_geosteering_alignment",
            "best_overall_rmse": float(geo_scores["overall_rmse"].min()),
            "best_blend_improvement_vs_reference_proxy": float(geo_scores["improvement_vs_reference_proxy"].max()),
            "diagnostic_oracle_rmse": float(geo_scores.iloc[0]["diagnostic_oracle_rmse"]),
            "residual_corr_with_reference_proxy": float(geo_scores.iloc[0]["residual_corr_with_reference_proxy"]),
            "classification": geo_class,
        }
    )

    wave_scores, wave_class = wavelet_dtw_alignment(base, run_dir, args.ridge_sample_per_fold, args.seed)
    first_rows = wave_scores.loc[wave_scores["model"].isin(["wavelet_alignment_direct_v1", "wavelet_alignment_ridge_v1"])]
    best_first = first_rows.sort_values("overall_rmse").iloc[0]
    direction_rows.append(
        {
            "direction": "wavelet_dtw_alignment",
            "best_overall_rmse": float(wave_scores["overall_rmse"].min()),
            "best_blend_improvement_vs_reference_proxy": float(wave_scores["improvement_vs_reference_proxy"].max()),
            "diagnostic_oracle_rmse": float(best_first["diagnostic_oracle_rmse"]),
            "residual_corr_with_reference_proxy": float(best_first["residual_corr_with_reference_proxy"]),
            "classification": wave_class,
        }
    )

    domain_scores, domain_class = domain_geosteering_gbdt(base, run_dir, args.lgbm_sample_per_fold, args.seed)
    direction_rows.append(
        {
            "direction": "domain_aware_geosteering_gbdt",
            "best_overall_rmse": float(domain_scores["overall_rmse"].min()),
            "best_blend_improvement_vs_reference_proxy": float(domain_scores["improvement_vs_reference_proxy"].max()),
            "diagnostic_oracle_rmse": float(domain_scores.iloc[0]["diagnostic_oracle_rmse"]),
            "residual_corr_with_reference_proxy": float(domain_scores.iloc[0]["residual_corr_with_reference_proxy"]),
            "classification": domain_class,
        }
    )
    write_final(run_dir, direction_rows)
    print(run_dir)


if __name__ == "__main__":
    main()
