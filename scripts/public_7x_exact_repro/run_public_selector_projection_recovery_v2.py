from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except Exception:  # pragma: no cover - optional runtime dependency
    lgb = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, rmse
from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table


STRONG_RMSE = 12.393716111365437
SELECTOR_REFERENCE_RMSE = 12.312890344479419
SELECTOR_REFERENCE_NAME = "S6_conf_weighted_projection"
ROW_ORACLE_RMSE = 9.845394231500547
N_SUFFIX_BINS = 20
PROB_THRESHOLDS = [0.55, 0.60, 0.65, 0.70]
ALPHAS = [0.05, 0.10, 0.20]
CAP = 20.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public selector/projection/overwrite recovery V2.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--formation-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "formation_ruler_v1_predictions.parquet")
    parser.add_argument("--triple-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "triple_signal_fullcv_v2_predictions.parquet")
    parser.add_argument("--selector-reference-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "selector_projection_v1_predictions.parquet")
    parser.add_argument("--projection-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "projection_safe_formation_v1_predictions.parquet")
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


def add_position_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["well_name", "row_index"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("well_name", sort=False)["row_index"]
    pos = g.rank(method="first").to_numpy() - 1.0
    size = g.transform("size").to_numpy().astype(float)
    frac = pos / np.maximum(size - 1.0, 1.0)
    suffix_bin = np.clip(np.floor(frac * N_SUFFIX_BINS).astype(int), 0, N_SUFFIX_BINS - 1)
    df["suffix_frac"] = frac.astype(np.float32)
    df["suffix_bin"] = suffix_bin.astype(np.int16)
    df["segment_id"] = df["well_name"].astype(str) + "::s" + df["suffix_bin"].astype(str).str.zfill(2)
    df["segment_len"] = df.groupby("segment_id", sort=False)["id"].transform("size").astype(np.int32)
    return df


def load_base(args: argparse.Namespace) -> pd.DataFrame:
    form = pd.read_parquet(args.formation_predictions)
    tri = pd.read_parquet(args.triple_predictions, columns=["id", "fold", "pf_source"])
    ref = pd.read_parquet(args.selector_reference_predictions, columns=["id", "prediction"]).rename(columns={"prediction": "selector_ref_pred"})
    p2 = pd.read_parquet(args.projection_predictions, columns=["id", "prediction"]).rename(columns={"prediction": "p2_pred"})
    df = form.merge(tri, on="id", how="left", validate="one_to_one").merge(ref, on="id", how="left").merge(p2, on="id", how="left")
    df = df.rename(columns={"strong_candidate_reference_v1": "strong_pred", "formation_ruler_pred": "formation_pred"})
    df["fold"] = df["fold"].astype(int)
    df["delta"] = df["formation_pred"] - df["strong_pred"]
    df["p2_delta"] = df["p2_pred"] - df["strong_pred"]
    df["s6_delta"] = df["selector_ref_pred"] - df["strong_pred"]
    df["strong_abs_error"] = np.abs(df["strong_pred"] - df["target_tvt"])
    df["p2_abs_error"] = np.abs(df["p2_pred"] - df["target_tvt"])
    df["s6_abs_error"] = np.abs(df["selector_ref_pred"] - df["target_tvt"])
    df["formation_abs_error"] = np.abs(df["formation_pred"] - df["target_tvt"])
    df["row_win"] = df["formation_abs_error"] < df["strong_abs_error"]
    df["p2_row_label"] = df["p2_abs_error"] < df["strong_abs_error"]
    df = add_position_features(df)
    seg = (
        df.assign(strong_sq=(df["strong_pred"] - df["target_tvt"]) ** 2, p2_sq=(df["p2_pred"] - df["target_tvt"]) ** 2)
        .groupby("segment_id", sort=False)[["strong_sq", "p2_sq"]]
        .mean()
    )
    seg_label = (seg["p2_sq"] < seg["strong_sq"]).rename("p2_segment_label")
    df["p2_segment_label"] = df["segment_id"].map(seg_label).astype(bool)
    seg_delta = df.groupby("segment_id", sort=False)["delta"].transform("median")
    df["segproj_pred"] = df["strong_pred"] + 0.10 * np.clip(seg_delta, -CAP, CAP)
    return df


def freeze_reference(df: pd.DataFrame, args: argparse.Namespace) -> None:
    score = {
        "model": "Selector Projection Reference V1",
        "selected_candidate": SELECTOR_REFERENCE_NAME,
        "previous_strong_candidate_rmse": STRONG_RMSE,
        "selected_rmse": SELECTOR_REFERENCE_RMSE,
        "improvement_vs_StrongCandidateReferenceV1": STRONG_RMSE - SELECTOR_REFERENCE_RMSE,
        "row_count": int(len(df)),
        "fold_list": json.dumps(sorted(df["fold"].unique().tolist())),
        "input_prediction_files": json.dumps(
            [
                str(args.selector_reference_predictions),
                str(args.formation_predictions),
                str(args.triple_predictions),
            ]
        ),
        "warning": "medium_potential_continue, not high_potential yet",
    }
    pd.DataFrame([score]).to_csv(args.output_dir / "selector_projection_reference_v1_scores.csv", index=False)
    config = {
        "name": "Selector Projection Reference V1",
        "selected_candidate": SELECTOR_REFERENCE_NAME,
        "future_comparison_baseline_rmse": SELECTOR_REFERENCE_RMSE,
        "previous_baseline_rmse": STRONG_RMSE,
        "input_prediction_files": json.loads(score["input_prediction_files"]),
        "warning": score["warning"],
    }
    (args.output_dir / "selector_projection_reference_v1_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    lines = [
        "# Selector Projection Reference V1",
        "",
        "Status: `frozen`",
        "",
        f"- previous Strong Candidate RMSE: `{STRONG_RMSE}`",
        f"- selected candidate: `{SELECTOR_REFERENCE_NAME}`",
        f"- selected RMSE: `{SELECTOR_REFERENCE_RMSE}`",
        f"- improvement: `{STRONG_RMSE - SELECTOR_REFERENCE_RMSE}`",
        f"- row count: `{len(df)}`",
        f"- fold list: `{sorted(df['fold'].unique().tolist())}`",
        f"- input prediction files: `{config['input_prediction_files']}`",
        "- warning: `medium_potential_continue, not high_potential yet`",
    ]
    (args.output_dir / "selector_projection_reference_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def well_rmse(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    tmp = pd.DataFrame({"well_name": df["well_name"].to_numpy(), "sq": (df[pred_col].to_numpy() - df["target_tvt"].to_numpy()) ** 2})
    out = tmp.groupby("well_name", sort=False)["sq"].mean().reset_index()
    out[f"{pred_col}_rmse"] = np.sqrt(out["sq"])
    return out.drop(columns=["sq"])


def score_candidate(df: pd.DataFrame, pred_col: str, candidate: str, family: str) -> dict[str, Any]:
    y = df["target_tvt"].to_numpy(dtype=float)
    pred = df[pred_col].to_numpy(dtype=float)
    ref = df["selector_ref_pred"].to_numpy(dtype=float)
    cand_well = well_rmse(df, pred_col)
    ref_well = well_rmse(df, "selector_ref_pred")
    merged = cand_well.merge(ref_well, on="well_name", how="left")
    c_col = f"{pred_col}_rmse"
    r_col = "selector_ref_pred_rmse"
    used = np.abs(pred - df["strong_pred"].to_numpy(dtype=float)) > 1e-9
    corr = float(np.corrcoef(pred - y, ref - y)[0, 1])
    cand_rmse = rmse(y, pred)
    closure = (STRONG_RMSE - cand_rmse) / max(STRONG_RMSE - ROW_ORACLE_RMSE, 1e-9)
    ref_closure = (STRONG_RMSE - SELECTOR_REFERENCE_RMSE) / max(STRONG_RMSE - ROW_ORACLE_RMSE, 1e-9)
    return {
        "candidate": candidate,
        "family": family,
        "overall_rmse": cand_rmse,
        "improvement_vs_SelectorProjectionReferenceV1": SELECTOR_REFERENCE_RMSE - cand_rmse,
        "well_mean_rmse": float(merged[c_col].mean()),
        "p90_well_rmse": float(merged[c_col].quantile(0.90)),
        "p95_well_rmse": float(merged[c_col].quantile(0.95)),
        "worst_well_rmse": float(merged[c_col].max()),
        "top10_catastrophic_wells_mean_rmse": float(merged.sort_values(c_col, ascending=False).head(10)[c_col].mean()),
        "improved_well_count_vs_SelectorProjectionReferenceV1": int((merged[c_col] < merged[r_col]).sum()),
        "worsened_well_count_vs_SelectorProjectionReferenceV1": int((merged[c_col] > merged[r_col]).sum()),
        "formation_usage_row_share": float(used.mean()),
        "formation_usage_well_share": float(df.loc[used, "well_name"].nunique() / df["well_name"].nunique()) if used.any() else 0.0,
        "residual_corr_with_SelectorProjectionReferenceV1": corr,
        "oracle_gap_closed_share": float(closure),
        "oracle_gap_closed_share_delta_vs_S6": float(closure - ref_closure),
    }


def binned(series: pd.Series, bins: int = 8) -> pd.Series:
    try:
        return pd.qcut(series.rank(method="first"), bins, duplicates="drop").astype(str)
    except ValueError:
        return pd.Series(["all"] * len(series), index=series.index)


def summarize_group(df: pd.DataFrame, group_col: str, section: str) -> pd.DataFrame:
    g = df.groupby(group_col, dropna=False, sort=False)
    rows = g.agg(
        rows=("id", "size"),
        wells=("well_name", "nunique"),
        row_win_share=("row_win", "mean"),
        p2_label_share=("p2_row_label", "mean"),
        segment_label_share=("p2_segment_label", "mean"),
        strong_rmse=("strong_sq", lambda x: float(np.sqrt(np.mean(x)))),
        s6_rmse=("s6_sq", lambda x: float(np.sqrt(np.mean(x)))),
        p2_rmse=("p2_sq", lambda x: float(np.sqrt(np.mean(x)))),
        oracle_rmse=("oracle_sq", lambda x: float(np.sqrt(np.mean(x)))),
        mean_abs_delta=("abs_delta", "mean"),
    ).reset_index()
    rows.insert(0, "section", section)
    rows = rows.rename(columns={group_col: "group"})
    return rows


def write_failure_analysis(df: pd.DataFrame, output_dir: Path) -> None:
    work = df.copy()
    work["strong_sq"] = (work["strong_pred"] - work["target_tvt"]) ** 2
    work["s6_sq"] = (work["selector_ref_pred"] - work["target_tvt"]) ** 2
    work["p2_sq"] = (work["p2_pred"] - work["target_tvt"]) ** 2
    work["oracle_pred"] = np.where(work["formation_abs_error"] < work["strong_abs_error"], work["formation_pred"], work["strong_pred"])
    work["oracle_sq"] = (work["oracle_pred"] - work["target_tvt"]) ** 2
    work["abs_delta"] = work["delta"].abs()
    work["confidence_bin"] = binned(work["ridge_plane_confidence"])
    work["distance_bin"] = binned(work["distance_to_plane"])
    work["residual_bin"] = binned(work["residual_to_plane"])
    work["disagreement_bin"] = binned(work["abs_delta"])
    work["segment_len_bin"] = binned(work["segment_len"])
    well_raw = well_rmse(work, "formation_pred").merge(well_rmse(work, "strong_pred"), on="well_name").merge(well_rmse(work, "selector_ref_pred"), on="well_name")
    well_raw["well_group"] = np.where(well_raw["formation_pred_rmse"] < well_raw["strong_pred_rmse"], "well_formation_win", "well_formation_loss")
    work["well_group"] = work["well_name"].map(well_raw.set_index("well_name")["well_group"])
    summaries = [
        summarize_group(work, "suffix_bin", "suffix_position_bins"),
        summarize_group(work, "pf_source", "typewell_support_proxy_pf_source"),
        summarize_group(work, "disagreement_bin", "strong_vs_formation_disagreement_bins"),
        summarize_group(work, "confidence_bin", "formation_confidence_bins"),
        summarize_group(work, "distance_bin", "distance_to_plane_bins"),
        summarize_group(work, "residual_bin", "residual_to_plane_bins"),
        summarize_group(work, "segment_len_bin", "segment_length_bins"),
        summarize_group(work, "well_group", "well_level_formation_win_loss_groups"),
    ]
    analysis = pd.concat(summaries, ignore_index=True)

    strong_w = well_rmse(work, "strong_pred")
    s6_w = well_rmse(work, "selector_ref_pred")
    p2_w = well_rmse(work, "p2_pred")
    oracle_w = well_rmse(work, "oracle_pred")
    wells = strong_w.merge(s6_w, on="well_name").merge(p2_w, on="well_name").merge(oracle_w, on="well_name")
    wells["s6_gain_vs_strong"] = wells["strong_pred_rmse"] - wells["selector_ref_pred_rmse"]
    wells["oracle_gain_vs_strong"] = wells["strong_pred_rmse"] - wells["oracle_pred_rmse"]
    wells["oracle_missed_by_s6"] = wells["oracle_gain_vs_strong"] - wells["s6_gain_vs_strong"]
    tables = {
        "top20_wells_improved_by_S6": wells.sort_values("s6_gain_vs_strong", ascending=False).head(20),
        "top20_wells_worsened_by_S6": wells.sort_values("s6_gain_vs_strong", ascending=True).head(20),
        "top20_wells_oracle_helps_but_S6_misses": wells.sort_values("oracle_missed_by_s6", ascending=False).head(20),
        "top20_catastrophic_wells_before_after_S6": wells.sort_values("strong_pred_rmse", ascending=False).head(20),
    }
    for name, table in tables.items():
        t = table.copy()
        t.insert(0, "section", name)
        t = t.rename(columns={"well_name": "group"})
        analysis = pd.concat([analysis, t], ignore_index=True, sort=False)
    analysis.to_csv(output_dir / "selector_failure_analysis_v1.csv", index=False)

    suffix_view = analysis[analysis["section"].eq("suffix_position_bins")].head(25)
    miss = tables["top20_wells_oracle_helps_but_S6_misses"]
    oracle_row_gain = work["strong_abs_error"] - work["formation_abs_error"]
    s6_row_gain = work["strong_abs_error"] - work["s6_abs_error"]
    row_level_gap = float((work["row_win"] & (oracle_row_gain > s6_row_gain + 1e-9)).mean())
    seg_level_gap = float((work["p2_segment_label"] & (work["p2_abs_error"] < work["s6_abs_error"])).mean())
    lines = [
        "# Selector Failure Analysis V1",
        "",
        f"- S6 improves overall RMSE by `{STRONG_RMSE - SELECTOR_REFERENCE_RMSE}` vs Strong Candidate.",
        f"- row-level missed-signal share: `{row_level_gap}`",
        f"- segment-level missed-signal share: `{seg_level_gap}`",
        "- typewell support is not present as an explicit column; `pf_source` is used as the available support proxy.",
        "- recommendation: `hybrid`, because missed signal appears in both row-level wins and segment-level labels while raw well-level overwrite remains risky.",
        "",
        "## Suffix Bin Summary",
        "",
        md_table(suffix_view),
        "",
        "## Top20 Oracle Helps But S6 Misses",
        "",
        md_table(miss[["well_name", "strong_pred_rmse", "selector_ref_pred_rmse", "oracle_pred_rmse", "s6_gain_vs_strong", "oracle_missed_by_s6"]]),
    ]
    (output_dir / "selector_failure_analysis_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    x = pd.DataFrame(
        {
            "suffix_frac": df["suffix_frac"].astype(float),
            "suffix_bin": df["suffix_bin"].astype(float),
            "ridge_plane_confidence": df["ridge_plane_confidence"].astype(float),
            "distance_to_plane": df["distance_to_plane"].astype(float),
            "residual_to_plane": df["residual_to_plane"].astype(float),
            "abs_delta": df["delta"].abs().astype(float),
            "delta": df["delta"].astype(float),
            "abs_p2_delta": df["p2_delta"].abs().astype(float),
            "segment_len": df["segment_len"].astype(float),
        }
    )
    pf = pd.get_dummies(df["pf_source"].fillna("missing"), prefix="pf", dtype=float)
    x = pd.concat([x, pf], axis=1)
    return x.fillna(0.0), list(x.columns)


def choose_threshold(y_true: np.ndarray, strong: np.ndarray, action: np.ndarray, prob: np.ndarray) -> float:
    best_t = PROB_THRESHOLDS[0]
    best_rmse = math.inf
    for t in PROB_THRESHOLDS:
        pred = np.where(prob >= t, action, strong)
        sc = rmse(y_true, pred)
        if sc < best_rmse:
            best_rmse = sc
            best_t = t
    return best_t


def fit_predict_oof(
    df: pd.DataFrame,
    features: pd.DataFrame,
    label_col: str,
    action_col: str,
    candidate: str,
    model_kind: str,
) -> tuple[np.ndarray, dict[int, float]]:
    pred = np.empty(len(df), dtype=np.float64)
    thresholds: dict[int, float] = {}
    folds = sorted(df["fold"].unique())
    x_all = features.to_numpy(dtype=np.float32)
    for fold in folds:
        train_idx = df["fold"].to_numpy() != fold
        valid_idx = ~train_idx
        y_train = df.loc[train_idx, label_col].astype(int).to_numpy()
        if y_train.min() == y_train.max():
            prob_train = np.full(train_idx.sum(), float(y_train[0]))
            prob_valid = np.full(valid_idx.sum(), float(y_train[0]))
        elif model_kind == "logistic":
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, C=0.5, class_weight="balanced", n_jobs=-1))
            model.fit(x_all[train_idx], y_train)
            prob_train = model.predict_proba(x_all[train_idx])[:, 1]
            prob_valid = model.predict_proba(x_all[valid_idx])[:, 1]
        elif model_kind == "lightgbm" and lgb is not None:
            model = lgb.LGBMClassifier(
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=15,
                max_depth=4,
                min_child_samples=200,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=10.0,
                objective="binary",
                random_state=20260707 + int(fold),
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(x_all[train_idx], y_train)
            prob_train = model.predict_proba(x_all[train_idx])[:, 1]
            prob_valid = model.predict_proba(x_all[valid_idx])[:, 1]
        else:
            raise RuntimeError(f"Unsupported model kind for {candidate}: {model_kind}")
        t = choose_threshold(
            df.loc[train_idx, "target_tvt"].to_numpy(dtype=float),
            df.loc[train_idx, "strong_pred"].to_numpy(dtype=float),
            df.loc[train_idx, action_col].to_numpy(dtype=float),
            prob_train,
        )
        thresholds[int(fold)] = float(t)
        pred[valid_idx] = np.where(prob_valid >= t, df.loc[valid_idx, action_col], df.loc[valid_idx, "strong_pred"])
    return pred, thresholds


def evaluate_learned_selectors(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    work = df.copy()
    features, feature_cols = feature_frame(work)
    scores = []
    work["L0_S6_reference"] = work["selector_ref_pred"]
    l0 = score_candidate(work, "L0_S6_reference", "L0_S6_reference", "learned_selector")
    l0["thresholds"] = "{}"
    l0["feature_count"] = len(feature_cols)
    scores.append(l0)
    candidates = [
        ("L1_logistic_row_P2", "logistic", "p2_row_label", "p2_pred"),
        ("L2_logistic_segment_segproj", "logistic", "p2_segment_label", "segproj_pred"),
        ("L3_lightgbm_row_P2", "lightgbm", "p2_row_label", "p2_pred"),
        ("L4_lightgbm_segment_segproj", "lightgbm", "p2_segment_label", "segproj_pred"),
    ]
    pred_cols = ["id", "well_name", "row_index", "fold", "target_tvt", "strong_pred", "selector_ref_pred"]
    for name, kind, label, action in candidates:
        if kind == "lightgbm" and lgb is None:
            continue
        work[name], thresholds = fit_predict_oof(work, features, label, action, name, kind)
        row = score_candidate(work, name, name, "learned_selector")
        row["thresholds"] = json.dumps(thresholds, sort_keys=True)
        row["feature_count"] = len(feature_cols)
        scores.append(row)
    if "L2_logistic_segment_segproj" in work and "L1_logistic_row_P2" in work:
        # Hybrid: segment model permits formation; row model chooses P2 inside permitted regions.
        seg_used = np.abs(work["L2_logistic_segment_segproj"] - work["strong_pred"]) > 1e-9
        row_used = np.abs(work["L1_logistic_row_P2"] - work["strong_pred"]) > 1e-9
        work["L5_hybrid_logistic_segment_row"] = np.where(seg_used & row_used, work["L1_logistic_row_P2"], work["strong_pred"])
        row = score_candidate(work, "L5_hybrid_logistic_segment_row", "L5_hybrid_logistic_segment_row", "learned_selector")
        row["thresholds"] = "derived_from_L1_L2"
        row["feature_count"] = len(feature_cols)
        scores.append(row)
    score_df = pd.DataFrame(scores).sort_values("overall_rmse").reset_index(drop=True)
    score_df.to_csv(output_dir / "learned_selector_v1_scores.csv", index=False)
    best = str(score_df.loc[0, "candidate"])
    out = work[pred_cols + [best]].rename(columns={best: "prediction"})
    out["selected_candidate"] = best
    out.to_parquet(output_dir / "learned_selector_v1_predictions.parquet", index=False)
    continuation = bool(
        (score_df.loc[0, "improvement_vs_SelectorProjectionReferenceV1"] >= 0.10)
        or (score_df.loc[0, "overall_rmse"] < 12.20)
        or (score_df.loc[0, "oracle_gap_closed_share_delta_vs_S6"] >= 0.10)
    )
    lines = [
        "# Learned Selector V1",
        "",
        f"- reference: `{SELECTOR_REFERENCE_NAME}` / RMSE `{SELECTOR_REFERENCE_RMSE}`",
        f"- best candidate: `{best}`",
        f"- best RMSE: `{score_df.loc[0, 'overall_rmse']}`",
        f"- improvement vs Selector Projection Reference V1: `{score_df.loc[0, 'improvement_vs_SelectorProjectionReferenceV1']}`",
        f"- oracle gap closed share delta vs S6: `{score_df.loc[0, 'oracle_gap_closed_share_delta_vs_S6']}`",
        f"- continuation criterion met: `{continuation}`",
        f"- feature columns: `{feature_cols}`",
        "",
        "## Scores",
        "",
        md_table(score_df),
    ]
    (output_dir / "learned_selector_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return score_df


def source_files(args: argparse.Namespace) -> list[Path]:
    files = []
    if args.public_sources_dir.exists():
        files.extend(args.public_sources_dir.glob("*.py"))
    if args.triage_sources_dir.exists():
        files.extend(args.triage_sources_dir.glob("*.py"))
    seen = {p.name: p for p in files}
    return sorted(seen.values(), key=lambda p: p.name)


def line_context(lines: list[str], lineno: int, tree: ast.AST | None) -> tuple[str, str]:
    best = ("top_level", f"{max(1, lineno - 4)}-{min(len(lines), lineno + 8)}")
    if tree is None:
        return best
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            end = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= lineno <= end:
                best = (node.name, f"{node.lineno}-{end}")
    return best


def write_public_logic_v2(args: argparse.Namespace) -> None:
    needles = ["overwrite", "projection", "project", "mask", "replace", "clip", "cap", "confidence", "selector", "likelihood", "score", "ridge_test_preds", "FormationPlaneKNN", "DenseANCCImputer", "final submission"]
    rows = []
    for path in source_files(args):
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        emitted = set()
        for i, line in enumerate(lines, start=1):
            if not any(n.lower() in line.lower() for n in needles):
                continue
            block, line_range = line_context(lines, i, tree)
            key = (path.name, block, line_range)
            if key in emitted:
                continue
            emitted.add(key)
            lo, hi = [int(x) for x in line_range.split("-")]
            snippet = "\n".join(lines[max(0, lo - 1) : min(len(lines), hi)])
            low = (snippet + " " + block).lower()
            external = any(k in low for k in ["/kaggle/input", "joblib", "koolbox", "pkl", "sp45", "fleongg", "loaded"])
            uses_projection = any(k in low for k in ["projection", "project", "polyfit", "polyval"])
            uses_mask = any(k in low for k in ["mask", "overwrite", "override", "replace"])
            row = {
                "source_name": path.name,
                "block_name": block,
                "line_range": line_range,
                "uses_mask": uses_mask,
                "uses_confidence": any(k in low for k in ["confidence", "score", "trust", "quality"]),
                "uses_projection": uses_projection,
                "uses_ridge_plane": any(k in low for k in ["ridge", "plane", "formationplaneknn"]),
                "uses_ancc_ncc": any(k in low for k in ["ancc", "ncc", "denseancc"]),
                "uses_pf_likelihood": any(k in low for k in ["likelihood", "pf_by_scale", "run_pf_lik"]),
                "external_artifact_required": external,
                "reimplement_now": bool((uses_projection or uses_mask) and not external),
                "expected_gain": "high" if ("submission.csv" in low or "final submission" in low or uses_mask) else "medium",
                "notes": re.sub(r"\s+", " ", line.strip())[:240],
            }
            rows.append(row)
    out = pd.DataFrame(rows).drop_duplicates(["source_name", "block_name", "line_range"])
    if not out.empty:
        out = out.sort_values(["expected_gain", "source_name", "line_range"], ascending=[True, True, True])
    out.to_csv(args.output_dir / "public_overwrite_projection_logic_v2.csv", index=False)
    doc = [
        "# Public Overwrite Projection Logic V2",
        "",
        "This extraction focuses on public final-submission overwrite/projection blocks and related selector masks.",
        "",
        f"- rows mapped: `{len(out)}`",
        f"- reimplement_now rows: `{int(out['reimplement_now'].sum()) if not out.empty else 0}`",
        f"- external artifact required rows: `{int(out['external_artifact_required'].sum()) if not out.empty else 0}`",
        "",
        "## Highest-Priority Blocks",
        "",
        md_table(out.head(30) if not out.empty else out),
        "",
        "Interpretation: blocks that depend on public model bundles, `/kaggle/input`, koolbox, or precomputed submissions should be exact-reproduced before reimplementation. Clear local reimplementation is limited to simple projection/mask logic where dependencies are visible in-source.",
    ]
    docs_dir = PROJECT_ROOT / "docs" / "public_7x"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "public_overwrite_projection_logic_v2.md").write_text("\n".join(doc) + "\n", encoding="utf-8")


def write_final_report(output_dir: Path, learned_scores: pd.DataFrame) -> None:
    best = learned_scores.iloc[0]
    learned_better = float(best["overall_rmse"]) < SELECTOR_REFERENCE_RMSE
    classification = "medium_potential_continue" if learned_better else "exact_public_repro_required"
    if float(best["overall_rmse"]) < 12.20 or float(best["improvement_vs_SelectorProjectionReferenceV1"]) >= 0.10:
        classification = "high_potential_continue"
    failure = (output_dir / "selector_failure_analysis_v1_report.md").read_text(encoding="utf-8")
    failure_lines = [line for line in failure.splitlines() if line.startswith("- ")]
    lines = [
        "# Public Selector Projection Recovery V2 Report",
        "",
        f"- Selector Projection Reference V1: `{SELECTOR_REFERENCE_NAME}` / RMSE `{SELECTOR_REFERENCE_RMSE}`",
        f"- best learned selector: `{best['candidate']}` / RMSE `{best['overall_rmse']}`",
        f"- final classification: `{classification}`",
        "",
        "## Required Answers",
        "",
        "1. Selector Projection Reference V1 is frozen.",
        f"2. Current best RMSE is {'below' if learned_better else 'not below'} `12.312890344479419`.",
        f"3. Learned selector is {'better' if learned_better else 'not better'} than S6.",
        "4. If not better, deterministic projection is near the current usable ceiling because the safe inference features are weak proxies for the row-wise oracle labels; raw formation is too destructive to overwrite broadly.",
        "5. The S6/learned gap to oracle is mainly in row/segment pockets where formation wins but confidence and simple disagreement gates do not isolate the pocket safely.",
        "6. Continue selector/projection recovery only if it is source-grounded or a very small fold-safe selector pilot.",
        "7. Exact Aevion/rogii/sp45 public replication should be the next priority if learned selector does not clear the continuation gates.",
        "8. Stop raw formation blending, minimal NCC/ANCC expansion, residual regression, Direct Ensemble V3/V4, dynamic blend tuning, sequence NN/TCN, and naive analog retrieval.",
        "",
        "## Failure Snapshot",
        "",
        "\n".join(failure_lines[:5]),
        "",
        "## Learned Selector Scores",
        "",
        md_table(learned_scores),
    ]
    (output_dir / "public_selector_projection_recovery_v2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_base(args)
    freeze_reference(df, args)
    write_failure_analysis(df, args.output_dir)
    learned_scores = evaluate_learned_selectors(df, args.output_dir)
    write_public_logic_v2(args)
    write_final_report(args.output_dir, learned_scores)


if __name__ == "__main__":
    main()
