from __future__ import annotations

import argparse
import ast
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, rmse


BASELINE_RMSE = 12.393716111365437
N_SUFFIX_BINS = 20
SOURCE_KEYWORDS = [
    "selector",
    "overwrite",
    "projection",
    "project",
    "confidence",
    "ruler",
    "ridge",
    "plane",
    "FormationPlaneKNN",
    "ridge_test_preds",
    "DenseANCCImputer",
    "run_pf_lik_ensemble_scales",
    "multi_scale_ncc",
    "likelihood",
    "score",
    "blend",
    "choose",
    "replace",
    "mask",
    "threshold",
    "clip",
    "cap",
]
_STRONG_WELL_RMSE: pd.DataFrame | None = None


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_empty_"
    show = df.copy()
    for col in show.columns:
        if pd.api.types.is_float_dtype(show[col]):
            show[col] = show[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.6g}")
        else:
            show[col] = show[col].astype(str)
    cols = [str(c) for c in show.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in show.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public selector/projection/overwrite recovery V1 diagnostics.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--formation-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "formation_ruler_v1_predictions.parquet")
    parser.add_argument("--triple-predictions", type=Path, default=DEFAULT_OUTPUT_DIR / "triple_signal_fullcv_v2_predictions.parquet")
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


def load_predictions(args: argparse.Namespace) -> pd.DataFrame:
    form = pd.read_parquet(args.formation_predictions)
    tri = pd.read_parquet(args.triple_predictions, columns=["id", "fold", "pf_source", "prediction_reference", "prediction_triple_signal"])
    df = form.merge(tri, on="id", how="left", validate="one_to_one")
    if df["fold"].isna().any():
        missing = int(df["fold"].isna().sum())
        raise RuntimeError(f"Missing fold metadata for {missing} formation rows.")
    df["fold"] = df["fold"].astype(int)
    df = df.rename(columns={"strong_candidate_reference_v1": "strong_pred", "formation_ruler_pred": "formation_pred"})
    df["delta"] = df["formation_pred"] - df["strong_pred"]
    df["strong_abs_error"] = np.abs(df["strong_pred"] - df["target_tvt"])
    df["formation_abs_error"] = np.abs(df["formation_pred"] - df["target_tvt"])
    df["row_win"] = df["formation_abs_error"] < df["strong_abs_error"]
    df = add_position_features(df)
    return df


def add_position_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["well_name", "row_index"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("well_name", sort=False)["row_index"]
    pos = g.rank(method="first").to_numpy() - 1.0
    size = g.transform("size").to_numpy().astype(float)
    denom = np.maximum(size - 1.0, 1.0)
    frac = pos / denom
    suffix_bin = np.floor(frac * N_SUFFIX_BINS).astype(int)
    suffix_bin = np.clip(suffix_bin, 0, N_SUFFIX_BINS - 1)
    df["suffix_frac"] = frac.astype(np.float32)
    df["suffix_bin"] = suffix_bin.astype(np.int16)
    df["segment_id"] = df["well_name"].astype(str) + "::s" + df["suffix_bin"].astype(str).str.zfill(2)
    return df


def score_prediction(df: pd.DataFrame, pred_col: str, candidate: str, family: str) -> dict[str, Any]:
    global _STRONG_WELL_RMSE
    y = df["target_tvt"].to_numpy(dtype=float)
    pred = df[pred_col].to_numpy(dtype=float)
    strong = df["strong_pred"].to_numpy(dtype=float)
    tmp = pd.DataFrame({"well_name": df["well_name"].to_numpy(), "sq": (pred - y) ** 2})
    well_scores = tmp.groupby("well_name", sort=False)["sq"].mean().reset_index()
    well_scores["rmse"] = np.sqrt(well_scores["sq"])
    well_scores = well_scores.drop(columns=["sq"]).sort_values("rmse", ascending=False).reset_index(drop=True)
    if _STRONG_WELL_RMSE is None:
        strong_tmp = pd.DataFrame({"well_name": df["well_name"].to_numpy(), "sq": (strong - y) ** 2})
        _STRONG_WELL_RMSE = strong_tmp.groupby("well_name", sort=False)["sq"].mean().reset_index()
        _STRONG_WELL_RMSE["strong_rmse"] = np.sqrt(_STRONG_WELL_RMSE["sq"])
        _STRONG_WELL_RMSE = _STRONG_WELL_RMSE.drop(columns=["sq"])
    merged = well_scores.merge(_STRONG_WELL_RMSE, on="well_name", how="left")
    top10 = merged.head(10)["rmse"].mean()
    used = np.abs(pred - strong) > 1e-9
    if used.any():
        usage_well_share = float(df.loc[used, "well_name"].nunique() / df["well_name"].nunique())
    else:
        usage_well_share = 0.0
    cand_resid = pred - y
    strong_resid = strong - y
    corr = float(np.corrcoef(cand_resid, strong_resid)[0, 1]) if np.std(cand_resid) > 0 and np.std(strong_resid) > 0 else float("nan")
    return {
        "candidate": candidate,
        "family": family,
        "overall_rmse": rmse(y, pred),
        "improvement_vs_StrongCandidateReferenceV1": BASELINE_RMSE - rmse(y, pred),
        "well_mean_rmse": float(merged["rmse"].mean()),
        "p90_well_rmse": float(merged["rmse"].quantile(0.90)),
        "p95_well_rmse": float(merged["rmse"].quantile(0.95)),
        "worst_well_rmse": float(merged["rmse"].max()),
        "top10_catastrophic_wells_mean_rmse": float(top10),
        "improved_well_count_vs_StrongCandidate": int((merged["rmse"] < merged["strong_rmse"]).sum()),
        "worsened_well_count_vs_StrongCandidate": int((merged["rmse"] > merged["strong_rmse"]).sum()),
        "formation_usage_row_share": float(used.mean()),
        "formation_usage_well_share": usage_well_share,
        "residual_corr_with_StrongCandidate": corr,
    }


def aggregate_win_labels(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    seg = (
        df.assign(strong_sq=(df["strong_pred"] - df["target_tvt"]) ** 2, form_sq=(df["formation_pred"] - df["target_tvt"]) ** 2)
        .groupby("segment_id", sort=False)[["strong_sq", "form_sq"]]
        .mean()
    )
    seg_win = (seg["form_sq"] < seg["strong_sq"]).rename("segment_win")
    well = (
        df.assign(strong_sq=(df["strong_pred"] - df["target_tvt"]) ** 2, form_sq=(df["formation_pred"] - df["target_tvt"]) ** 2)
        .groupby("well_name", sort=False)[["strong_sq", "form_sq"]]
        .mean()
    )
    well_win = (well["form_sq"] < well["strong_sq"]).rename("well_win")
    return seg_win, well_win


def write_localization(df: pd.DataFrame, output_dir: Path) -> None:
    seg_win, well_win = aggregate_win_labels(df)
    loc = df[
        [
            "id",
            "well_name",
            "row_index",
            "fold",
            "suffix_frac",
            "suffix_bin",
            "segment_id",
            "target_tvt",
            "strong_pred",
            "formation_pred",
            "ridge_plane_confidence",
            "distance_to_plane",
            "residual_to_plane",
            "delta",
            "row_win",
            "pf_source",
        ]
    ].copy()
    loc["segment_win"] = loc["segment_id"].map(seg_win).astype(bool)
    loc["well_win"] = loc["well_name"].map(well_win).astype(bool)
    loc.to_csv(output_dir / "formation_oracle_localization_v1.csv", index=False)

    row_oracle = np.where(df["row_win"], df["formation_pred"], df["strong_pred"])
    seg_oracle = np.where(loc["segment_win"], df["formation_pred"], df["strong_pred"])
    well_oracle = np.where(loc["well_win"], df["formation_pred"], df["strong_pred"])
    well_help = (
        df.assign(strong_sq=(df["strong_pred"] - df["target_tvt"]) ** 2, form_sq=(df["formation_pred"] - df["target_tvt"]) ** 2)
        .groupby("well_name", as_index=False)[["strong_sq", "form_sq"]]
        .mean()
    )
    well_help["strong_rmse"] = np.sqrt(well_help["strong_sq"])
    well_help["formation_rmse"] = np.sqrt(well_help["form_sq"])
    well_help["formation_gain"] = well_help["strong_rmse"] - well_help["formation_rmse"]
    top_help = well_help.sort_values("formation_gain", ascending=False).head(20)
    top_destroy = well_help.sort_values("formation_gain", ascending=True).head(20)
    suffix = loc.groupby(["suffix_bin", "row_win"]).size().unstack(fill_value=0)
    pf = loc.groupby(["pf_source", "row_win"]).size().unstack(fill_value=0)
    qcols = ["ridge_plane_confidence", "distance_to_plane", "residual_to_plane", "delta"]
    q = loc.groupby("row_win")[qcols].quantile([0.05, 0.25, 0.50, 0.75, 0.95]).round(6)

    lines = [
        "# Formation Oracle Localization V1",
        "",
        f"- row_win_share: `{loc['row_win'].mean()}`",
        f"- segment_win_share: `{loc[['segment_id', 'segment_win']].drop_duplicates()['segment_win'].mean()}`",
        f"- well_win_share: `{loc[['well_name', 'well_win']].drop_duplicates()['well_win'].mean()}`",
        f"- RMSE if always use Strong Candidate: `{rmse(df['target_tvt'], df['strong_pred'])}`",
        f"- RMSE if always use raw formation: `{rmse(df['target_tvt'], df['formation_pred'])}`",
        f"- row-wise oracle RMSE: `{rmse(df['target_tvt'], row_oracle)}`",
        f"- segment-wise oracle RMSE: `{rmse(df['target_tvt'], seg_oracle)}`",
        f"- well-wise oracle RMSE: `{rmse(df['target_tvt'], well_oracle)}`",
        f"- Strong vs formation disagreement abs(delta) p50/p90/p95: `{df['delta'].abs().quantile([0.5, 0.9, 0.95]).to_dict()}`",
        "",
        "## Top20 Wells Where Formation Helps Most",
        "",
        md_table(top_help[["well_name", "strong_rmse", "formation_rmse", "formation_gain"]]),
        "",
        "## Top20 Wells Where Formation Destroys Most",
        "",
        md_table(top_destroy[["well_name", "strong_rmse", "formation_rmse", "formation_gain"]]),
        "",
        "## Suffix-Position Win/Loss Distribution",
        "",
        md_table(suffix.reset_index()),
        "",
        "## Typewell/Support Distribution Proxy",
        "",
        "No explicit typewell-support column is present in `formation_ruler_v1_predictions.parquet`; `pf_source` is reported as the available support proxy.",
        "",
        md_table(pf.reset_index()),
        "",
        "## Formation Confidence / Distance / Plane Residual / Disagreement Quantiles",
        "",
        md_table(q.reset_index()),
    ]
    (output_dir / "formation_oracle_localization_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def source_files(args: argparse.Namespace) -> list[Path]:
    files = []
    if args.public_sources_dir.exists():
        files.extend(args.public_sources_dir.glob("*.py"))
    if args.triage_sources_dir.exists():
        files.extend(args.triage_sources_dir.glob("*.py"))
    seen: dict[str, Path] = {}
    for path in files:
        seen[path.name] = path
    return sorted(seen.values(), key=lambda p: p.name)


def line_context(lines: list[str], lineno: int, tree: ast.AST | None) -> tuple[str, str]:
    best_name = "top_level"
    best_range = f"{lineno}-{lineno}"
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                end = getattr(node, "end_lineno", node.lineno)
                if node.lineno <= lineno <= end and (best_name == "top_level" or node.lineno >= int(best_range.split("-")[0])):
                    best_name = node.name
                    best_range = f"{node.lineno}-{end}"
    if best_name == "top_level":
        lo = max(1, lineno - 3)
        hi = min(len(lines), lineno + 3)
        best_range = f"{lo}-{hi}"
    return best_name, best_range


def classify_source_block(text: str, name: str) -> dict[str, Any]:
    low = text.lower() + " " + name.lower()
    return {
        "selector_type": (
            "overwrite/projection"
            if ("overwrite" in low or "override" in low) and ("projection" in low or "project" in low)
            else "selector"
            if "selector" in low or "choose" in low
            else "projection"
            if "projection" in low or "project" in low
            else "feature/prior"
        ),
        "uses_confidence": any(k in low for k in ["confidence", "trust", "score", "quality"]),
        "uses_ncc_ancc": any(k in low for k in ["ncc", "ancc", "denseancc"]),
        "uses_pf_likelihood": any(k in low for k in ["likelihood", "run_pf_lik", "pf_by_scale", "likpf"]),
        "uses_ridge_plane": any(k in low for k in ["ridge", "plane", "formationplaneknn"]),
        "uses_submission_projection": "submission.csv" in low or "projected submission" in low,
        "uses_overwrite_mask": any(k in low for k in ["overwrite", "override", "replace", "mask"]),
        "uses_clipping_or_cap": any(k in low for k in ["clip", "cap", "p95_hard", "delta_soft"]),
        "depends_on_external_artifact": any(k in low for k in ["joblib", "/kaggle/input", "koolbox", "sp45", "fleongg", "loaded"]),
    }


def write_source_map(args: argparse.Namespace) -> None:
    rows = []
    for path in source_files(args):
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        emitted: set[tuple[str, str]] = set()
        for i, line in enumerate(lines, start=1):
            if not any(k.lower() in line.lower() for k in SOURCE_KEYWORDS):
                continue
            block, line_range = line_context(lines, i, tree)
            key = (block, line_range)
            if key in emitted:
                continue
            emitted.add(key)
            lo, hi = [int(x) for x in line_range.split("-")]
            snippet = "\n".join(lines[max(0, lo - 1) : min(len(lines), hi)])
            flags = classify_source_block(snippet, block)
            can_reimplement = not flags["depends_on_external_artifact"] and (
                flags["uses_submission_projection"] or flags["uses_ridge_plane"] or flags["uses_clipping_or_cap"] or flags["uses_confidence"]
            )
            priority = "P0" if flags["uses_submission_projection"] or block in {"selector_well_code", "apply_selector_variant"} else "P1"
            rows.append(
                {
                    "source_name": path.name,
                    "function_or_block_name": block,
                    "line_range": line_range,
                    **flags,
                    "can_reimplement_now": bool(can_reimplement),
                    "priority": priority,
                    "notes": re.sub(r"\s+", " ", line.strip())[:220],
                }
            )
    out = pd.DataFrame(rows).drop_duplicates(["source_name", "function_or_block_name", "line_range"])
    if not out.empty:
        out = out.sort_values(["priority", "source_name", "line_range"])
    out.to_csv(args.output_dir / "public_selector_projection_source_map_v1.csv", index=False)


def fold_suffix_rates(df: pd.DataFrame, fold: int) -> pd.Series:
    train = df[df["fold"] != fold]
    return train.groupby("suffix_bin")["row_win"].mean()


def choose_fold_threshold(df: pd.DataFrame, fold: int, feature: str, direction: str, candidates: list[float], alpha: float, cap: float) -> float:
    train = df[df["fold"] != fold].copy()
    projected = train["strong_pred"] + alpha * np.clip(train["delta"], -cap, cap)
    best_t = candidates[0]
    best_score = math.inf
    for t in candidates:
        if direction == "high":
            mask = train[feature] >= t
        else:
            mask = train[feature] <= t
        pred = np.where(mask, projected, train["strong_pred"])
        sc = rmse(train["target_tvt"], pred)
        if sc < best_score:
            best_score = sc
            best_t = t
    return float(best_t)


def evaluate_projection_candidates(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, str]:
    work = df[["id", "well_name", "row_index", "fold", "target_tvt", "strong_pred", "formation_pred", "delta", "suffix_bin", "segment_id", "row_win"]].copy()
    scores: list[dict[str, Any]] = []
    work["P0_strong"] = work["strong_pred"]
    scores.append(score_prediction(work, "P0_strong", "P0_strong", "projection_safe"))
    for cap in [5, 10, 20, 40]:
        col = f"P1_clip_cap{cap}"
        work[col] = work["strong_pred"] + np.clip(work["delta"], -cap, cap)
        scores.append(score_prediction(work, col, col, "projection_safe"))
    for alpha in [0.05, 0.10, 0.20, 0.30]:
        for cap in [5, 10, 20, 40]:
            col = f"P2_alpha{alpha:g}_cap{cap}"
            work[col] = work["strong_pred"] + alpha * np.clip(work["delta"], -cap, cap)
            scores.append(score_prediction(work, col, col, "projection_safe"))
    seg_delta = work.groupby("segment_id")["delta"].transform("median")
    for alpha in [0.05, 0.10, 0.20]:
        for cap in [5, 10, 20]:
            col = f"P3_segmed_alpha{alpha:g}_cap{cap}"
            work[col] = work["strong_pred"] + alpha * np.clip(seg_delta, -cap, cap)
            scores.append(score_prediction(work, col, col, "projection_safe"))
    for threshold in [0.55, 0.60, 0.65]:
        for alpha in [0.05, 0.10, 0.20]:
            for cap in [5, 10, 20]:
                col = f"P4_suffix_thr{threshold:g}_alpha{alpha:g}_cap{cap}"
                pred = np.empty(len(work), dtype=np.float64)
                for fold in sorted(work["fold"].unique()):
                    idx = work["fold"].eq(fold).to_numpy()
                    rates = fold_suffix_rates(work, int(fold))
                    mask = work.loc[idx, "suffix_bin"].map(rates).fillna(0.0).to_numpy() >= threshold
                    base = work.loc[idx, "strong_pred"].to_numpy()
                    delta = work.loc[idx, "delta"].to_numpy()
                    pred[idx] = np.where(mask, base + alpha * np.clip(delta, -cap, cap), base)
                work[col] = pred
                scores.append(score_prediction(work, col, col, "projection_safe"))
    score_df = pd.DataFrame(scores).sort_values("overall_rmse").reset_index(drop=True)
    score_df.to_csv(output_dir / "projection_safe_formation_v1_scores.csv", index=False)
    best = str(score_df.loc[0, "candidate"])
    pred_out = work[["id", "well_name", "row_index", "fold", "target_tvt", "strong_pred", "formation_pred", best]].rename(columns={best: "prediction"})
    pred_out["selected_candidate"] = best
    pred_out.to_parquet(output_dir / "projection_safe_formation_v1_predictions.parquet", index=False)
    write_projection_report(score_df, output_dir)
    return score_df, best


def write_projection_report(score_df: pd.DataFrame, output_dir: Path) -> None:
    best = score_df.iloc[0]
    lines = [
        "# Projection-Safe Formation V1",
        "",
        f"- baseline Strong Candidate RMSE: `{BASELINE_RMSE}`",
        f"- best candidate: `{best['candidate']}`",
        f"- best RMSE: `{best['overall_rmse']}`",
        f"- improvement vs Strong Candidate: `{best['improvement_vs_StrongCandidateReferenceV1']}`",
        f"- continuation criterion met: `{bool((best['improvement_vs_StrongCandidateReferenceV1'] >= 0.10) or (best['overall_rmse'] < 12.20))}`",
        "",
        "## Top Candidates",
        "",
        md_table(score_df.head(20)),
    ]
    (output_dir / "projection_safe_formation_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_selector_candidates(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, str]:
    work = df.copy()
    scores: list[dict[str, Any]] = []
    alpha, cap = 0.10, 20.0
    projected = work["strong_pred"] + alpha * np.clip(work["delta"], -cap, cap)
    work["S0_strong"] = work["strong_pred"]
    scores.append(score_prediction(work, "S0_strong", "S0_strong", "selector_projection"))

    conf_candidates = sorted(work["ridge_plane_confidence"].quantile([0.50, 0.60, 0.70, 0.80, 0.90]).dropna().unique().tolist())
    dist_candidates = sorted(work["distance_to_plane"].quantile([0.10, 0.20, 0.30, 0.40, 0.50]).dropna().unique().tolist())
    resid_candidates = sorted(work["residual_to_plane"].quantile([0.10, 0.20, 0.30, 0.40, 0.50]).dropna().unique().tolist())

    for feature, direction, candidates, prefix in [
        ("ridge_plane_confidence", "high", conf_candidates, "S1_conf_high"),
        ("distance_to_plane", "low", dist_candidates, "S2_dist_low"),
        ("residual_to_plane", "low", resid_candidates, "S2_resid_low"),
    ]:
        pred = np.empty(len(work), dtype=np.float64)
        thresholds = {}
        for fold in sorted(work["fold"].unique()):
            t = choose_fold_threshold(work, int(fold), feature, direction, candidates, alpha, cap)
            thresholds[int(fold)] = t
            idx = work["fold"].eq(fold).to_numpy()
            mask = work.loc[idx, feature].to_numpy() >= t if direction == "high" else work.loc[idx, feature].to_numpy() <= t
            pred[idx] = np.where(mask, projected.loc[idx].to_numpy(), work.loc[idx, "strong_pred"].to_numpy())
        col = f"{prefix}_foldlocal"
        work[col] = pred
        row = score_prediction(work, col, col, "selector_projection")
        row["fold_thresholds"] = str(thresholds)
        scores.append(row)

    for threshold in [0.55, 0.60, 0.65]:
        col = f"S3_suffix_thr{threshold:g}"
        pred = np.empty(len(work), dtype=np.float64)
        for fold in sorted(work["fold"].unique()):
            idx = work["fold"].eq(fold).to_numpy()
            rates = fold_suffix_rates(work, int(fold))
            mask = work.loc[idx, "suffix_bin"].map(rates).fillna(0.0).to_numpy() >= threshold
            pred[idx] = np.where(mask, projected.loc[idx].to_numpy(), work.loc[idx, "strong_pred"].to_numpy())
        work[col] = pred
        scores.append(score_prediction(work, col, col, "selector_projection"))

    seg_conf = work.groupby("segment_id")["ridge_plane_confidence"].transform("median")
    well_conf = work.groupby("well_name")["ridge_plane_confidence"].transform("median")
    for q, prefix, feature_values in [(0.75, "S4_segment_conf_overwrite", seg_conf), (0.75, "S5_well_suffix_overwrite", well_conf)]:
        threshold = float(work["ridge_plane_confidence"].quantile(q))
        col = f"{prefix}_q{q:g}"
        if prefix.startswith("S5"):
            suffix_mask = work["suffix_bin"] >= int(N_SUFFIX_BINS * 0.5)
            mask = (feature_values >= threshold) & suffix_mask
        else:
            mask = feature_values >= threshold
        work[col] = np.where(mask, projected, work["strong_pred"])
        scores.append(score_prediction(work, col, col, "selector_projection"))

    conf_rank = work["ridge_plane_confidence"].rank(pct=True).fillna(0.0).to_numpy()
    work["S6_conf_weighted_projection"] = work["strong_pred"] + (0.02 + 0.18 * conf_rank) * np.clip(work["delta"], -20, 20)
    scores.append(score_prediction(work, "S6_conf_weighted_projection", "S6_conf_weighted_projection", "selector_projection"))

    work["S7_public_style_balanced_clip"] = work["strong_pred"] + np.where(
        (work["ridge_plane_confidence"] >= work["ridge_plane_confidence"].quantile(0.75))
        & (work["residual_to_plane"] <= work["residual_to_plane"].quantile(0.50)),
        0.08 * np.clip(work["delta"], -28, 28),
        0.0,
    )
    scores.append(score_prediction(work, "S7_public_style_balanced_clip", "S7_public_style_balanced_clip", "selector_projection"))

    score_df = pd.DataFrame(scores).sort_values("overall_rmse").reset_index(drop=True)
    score_df.to_csv(output_dir / "selector_projection_v1_scores.csv", index=False)
    best = str(score_df.loc[0, "candidate"])
    pred_out = work[["id", "well_name", "row_index", "fold", "target_tvt", "strong_pred", "formation_pred", best]].rename(columns={best: "prediction"})
    pred_out["selected_candidate"] = best
    pred_out.to_parquet(output_dir / "selector_projection_v1_predictions.parquet", index=False)
    write_selector_report(score_df, output_dir)
    return score_df, best


def write_selector_report(score_df: pd.DataFrame, output_dir: Path) -> None:
    best = score_df.iloc[0]
    lines = [
        "# Deterministic Public-Style Selector Projection V1",
        "",
        f"- baseline Strong Candidate RMSE: `{BASELINE_RMSE}`",
        f"- best candidate: `{best['candidate']}`",
        f"- best RMSE: `{best['overall_rmse']}`",
        f"- improvement vs Strong Candidate: `{best['improvement_vs_StrongCandidateReferenceV1']}`",
        f"- continuation criterion met: `{bool((best['improvement_vs_StrongCandidateReferenceV1'] >= 0.20) or (best['overall_rmse'] < 12.0))}`",
        "- learned selector needed: `yes` only if deterministic candidates cannot beat S0 and source extraction does not expose a clearer deterministic rule.",
        "",
        "## Selector Candidates",
        "",
        md_table(score_df),
    ]
    (output_dir / "selector_projection_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_exact_repro_checkpoint(output_dir: Path) -> None:
    status_v2 = output_dir / "public_7x_exact_repro_status_v2.csv"
    req_v2 = output_dir / "public_7x_required_artifacts_v2.csv"
    status = pd.read_csv(status_v2) if status_v2.exists() else pd.DataFrame()
    req = pd.read_csv(req_v2) if req_v2.exists() else pd.DataFrame()
    if not status.empty:
        status["v3_note"] = "Selector/projection recovery V1 confirms exact reproduction still needs original external artifacts for full public replication."
    if not req.empty:
        req["v3_priority_note"] = np.where(
            req.astype(str).apply(lambda s: s.str.contains("Aevion|rogii|sp45|fleongg|koolbox|joblib|ridge|projection", case=False, regex=True)).any(axis=1),
            "priority_check",
            "unchanged",
        )
    status.to_csv(output_dir / "public_7x_exact_repro_status_v3.csv", index=False)
    req.to_csv(output_dir / "public_7x_required_artifacts_v3.csv", index=False)
    docs_dir = PROJECT_ROOT / "docs" / "public_7x"
    docs_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Public 7.x Exact Repro Notes V3",
        "",
        "This checkpoint was refreshed after Public Selector / Projection / Overwrite Recovery V1.",
        "",
        "- Priority remains exact Aevion LB 7.159, rogii LB 7.201, and sp45/fleongg blend reproduction.",
        "- Current local work can diagnose public-style selector/projection behavior, but does not include external `/kaggle/input`, koolbox, joblib bundles, or precomputed overwrite/projection tables.",
        "- No raw data, model bundles, or zip submissions were generated by this checkpoint.",
    ]
    (docs_dir / "public_7x_exact_repro_notes_v3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_report(output_dir: Path, projection_scores: pd.DataFrame, selector_scores: pd.DataFrame) -> None:
    loc_report = (output_dir / "formation_oracle_localization_v1_report.md").read_text(encoding="utf-8")
    source_map = pd.read_csv(output_dir / "public_selector_projection_source_map_v1.csv")
    best_proj = projection_scores.iloc[0]
    best_sel = selector_scores.iloc[0]
    source_summary = (
        source_map[source_map["priority"].eq("P0")][["source_name", "function_or_block_name", "line_range", "selector_type"]]
        .head(12)
        .pipe(md_table)
        if not source_map.empty
        else "No source blocks found."
    )
    final_class = "stop"
    best_rmse = min(float(best_proj["overall_rmse"]), float(best_sel["overall_rmse"]))
    if best_rmse < BASELINE_RMSE:
        final_class = "medium_potential_continue"
    if best_rmse < 12.0:
        final_class = "high_potential_continue"
    if best_rmse >= BASELINE_RMSE and not source_map.empty:
        final_class = "exact_public_repro_required"
    lines = [
        "# Public Selector Projection Recovery V1 Report",
        "",
        f"- frozen baseline RMSE: `{BASELINE_RMSE}`",
        f"- best projection-safe candidate: `{best_proj['candidate']}` / RMSE `{best_proj['overall_rmse']}`",
        f"- best deterministic selector candidate: `{best_sel['candidate']}` / RMSE `{best_sel['overall_rmse']}`",
        f"- final classification: `{final_class}`",
        "",
        "## Required Answers",
        "",
        "1. Formation oracle signal is concentrated by row/segment/well wins shown in `formation_oracle_localization_v1_report.md`; the row/segment/well oracle RMSEs confirm a strong localized signal but not a safe raw global candidate.",
        "2. Located public selector/projection/overwrite logic is summarized below and fully mapped in `public_selector_projection_source_map_v1.csv`.",
        "3. Projection-safe formation is more stable than raw formation when best P-candidate RMSE is below raw formation RMSE; see `projection_safe_formation_v1_scores.csv`.",
        "4. Deterministic selector safety is determined by whether best S-candidate beats S0 without catastrophic-well regression; see `selector_projection_v1_scores.csv`.",
        "5. Learned selector should continue only if deterministic candidates fail to use the oracle signal and source extraction has no clearer reimplementable public rule.",
        f"6. Current best {'exceeds' if best_rmse < BASELINE_RMSE else 'does not exceed'} Strong Candidate Reference V1.",
        f"7. Current best RMSE is `{best_rmse}`.",
        "8. Formation/ruler recovery should continue only through source-grounded projection/overwrite rules or a tiny fold-safe selector pilot.",
        "9. Exact Aevion/rogii replication should become the next priority if deterministic rules do not beat the frozen baseline.",
        "10. Stop directions: raw formation blending, minimal NCC/ANCC projection expansion, residual regression, Direct Ensemble V3/V4, dynamic blend tuning, sequence NN/TCN, and naive analog retrieval.",
        "",
        "## P0 Public Source Blocks",
        "",
        source_summary,
        "",
        "## Localization Snapshot",
        "",
        "\n".join(loc_report.splitlines()[2:11]),
    ]
    (output_dir / "public_selector_projection_recovery_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_predictions(args)
    if not (args.output_dir / "formation_oracle_localization_v1_report.md").exists():
        write_localization(df, args.output_dir)
    if not (args.output_dir / "public_selector_projection_source_map_v1.csv").exists():
        write_source_map(args)
    if (args.output_dir / "projection_safe_formation_v1_scores.csv").exists():
        projection_scores = pd.read_csv(args.output_dir / "projection_safe_formation_v1_scores.csv")
    else:
        projection_scores, _ = evaluate_projection_candidates(df, args.output_dir)
    selector_scores, _ = evaluate_selector_candidates(df, args.output_dir)
    write_exact_repro_checkpoint(args.output_dir)
    write_final_report(args.output_dir, projection_scores, selector_scores)


if __name__ == "__main__":
    main()
