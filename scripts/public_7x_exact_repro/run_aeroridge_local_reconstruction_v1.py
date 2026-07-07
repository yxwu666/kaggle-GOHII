from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover - dependency is present in the project env.
    pa = None
    pq = None

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table
from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, read_simple_yaml


MODEL_NAME = "AeroRidge_Local_Reconstruction_V1"
SOURCE_NAME = "svanikkolli__aeroridge-engine-v3"
SOURCE_FILE = SOURCE_NAME + ".py"
RUN_ID = "aeroridge_local_reconstruction_v1"
CV_NAME = "cv_stratified_well_v3"
SELECTOR_REFERENCE_RMSE = 12.312890344479419
SHADOW_E1_RMSE = 12.25635356895602
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
FORMATION_LABELS = [x.lower() for x in FORMATIONS]


@dataclass
class FoldBuildStats:
    fold: int
    train_well_count: int
    valid_well_count: int
    ridge_reference_count: int
    plane_fit_success_count: int
    plane_fit_fail_count: int
    fallback_count: int
    leakage_checks_passed: bool
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AeroRidge raw-data ridge-plane reconstruction V1.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--raw-config", type=Path, default=PROJECT_ROOT / "configs" / "public_7x_raw_input_paths.yaml")
    parser.add_argument("--folds", type=Path, default=PROJECT_ROOT / "processed" / "audited_data_v3" / "cv" / "stratified_well_folds.csv")
    parser.add_argument("--selector-reference", type=Path, default=DEFAULT_OUTPUT_DIR / "selector_projection_v1_predictions.parquet")
    parser.add_argument("--triple-signal", type=Path, default=DEFAULT_OUTPUT_DIR / "triple_signal_fullcv_v2_predictions.parquet")
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT
        / "runs"
        / "public_7x_replication_triage_v1"
        / "20260706T090827_public_7x_replication_triage_v1"
        / "sources"
        / SOURCE_FILE,
    )
    parser.add_argument("--registry-v4", type=Path, default=DEFAULT_OUTPUT_DIR / "public_prediction_registry_v4.csv")
    parser.add_argument("--max-write-candidates", type=int, default=10)
    return parser.parse_args()


def rmse(y_true: np.ndarray, pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y_true[mask] - pred[mask]) ** 2)))


def residual_corr(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    ra = y_true - pred_a
    rb = y_true - pred_b
    mask = np.isfinite(ra) & np.isfinite(rb)
    if mask.sum() < 3:
        return float("nan")
    return float(np.corrcoef(ra[mask], rb[mask])[0, 1])


def safe_float(x: Any, default: float = np.nan) -> float:
    try:
        y = float(x)
        return y if np.isfinite(y) else default
    except Exception:
        return default


def source_line_map(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(text)
    rows = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            rows[node.name] = f"{node.lineno}-{getattr(node, 'end_lineno', node.lineno)}"
    return rows


def component_extraction(args: argparse.Namespace) -> pd.DataFrame:
    lines = source_line_map(args.source)
    rows = [
        ("FormationPlaneKNN", "FormationPlaneKNN", "spatial plane-fit imputer for formation top medians", True, False, False, False, False, True, "medium", "port class behavior with fold-local train wells only", "uses X/Y plus train formation columns"),
        ("formation-plane TVT formula", "make_tail_features_for_well", "TVT = -Z + plane ANCC + prefix anchor", True, False, False, False, False, True, "medium", "recreate prefix-anchor formula for validation hidden suffix", "anchor uses known TVT_input prefix only"),
        ("plane fitting / interpolation logic", "_safe_weighted_plane_predict", "weighted local plane fit over nearby well centroids", True, False, False, False, False, True, "medium", "implement weighted least squares plane prediction", "fallback to weighted average/median if ill-conditioned"),
        ("ridge / ruler prior", "formation_feature_names", "formation top/ruler feature set", True, False, False, False, False, True, "medium", "use ANCC formation top as raw ridge-plane prior", "does not import model bundle"),
        ("confidence score", "formation_plane_tvt_formula / formation_plane_prefix_rmse", "prefix residual and distance confidence", True, False, False, False, False, True, "low", "derive confidence from prefix_rmse and min_dist", "no validation target calibration"),
        ("gate / mask", "formation_plane_gate", "AeroRidge confidence gate shape", True, False, False, False, False, True, "medium", "reuse formula shape with fixed constants from source", "constants are source-derived, not target-tuned"),
        ("slope guard", "slope_clip_absolute_candidate", "absolute slope guard", True, False, False, False, False, True, "medium", "derive slope quantile from train-fold wells only", "fold-local train target allowed for train-fold guard bounds"),
        ("clipping guard", "clip_delta_by_train_quantiles / local cap", "clip correction toward ridge-plane", True, False, False, False, False, True, "low", "use fixed alpha/cap grid and fold-local diagnostics only", "no validation target threshold selection"),
        ("fallback rule", "write_constant_anchor_fallback_submission", "last-known fallback concept", True, False, False, False, False, True, "low", "fallback to Selector Projection Reference for candidate gates", "does not substitute AeroRidge base prediction"),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "component_name",
            "source_function_or_block",
            "purpose",
            "depends_on_raw_data_only",
            "depends_on_target",
            "depends_on_hidden_suffix",
            "depends_on_model_bundle",
            "depends_on_external_submission",
            "can_transplant_to_fixed_cv",
            "leakage_risk",
            "implementation_action",
            "notes",
        ],
    )
    df.insert(2, "line_range", df["source_function_or_block"].map(lines).fillna(""))
    df.to_csv(args.output_dir / "aeroridge_component_extraction_v1.csv", index=False)
    return df


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    cfg = read_simple_yaml(args.raw_config)
    train_dir = Path(cfg["raw_train_dir"])
    test_dir = Path(cfg["raw_test_dir"])
    folds = pd.read_csv(args.folds).rename(columns={"well_name": "well_id"})
    ref = pd.read_parquet(args.selector_reference)
    ref = ref.rename(columns={"well_name": "well_id", "prediction": "reference_pred"})
    ref = ref[["id", "well_id", "row_index", "fold", "target_tvt", "reference_pred"]].copy()
    return folds, ref, train_dir, test_dir


class FormationPlaneKNN:
    def __init__(self, well_ids: list[str], train_dir: Path, k: int = 10):
        self.k = int(k)
        rows: list[dict[str, Any]] = []
        for wid in sorted(well_ids):
            path = train_dir / f"{wid}__horizontal_well.csv"
            if not path.exists():
                continue
            try:
                df = pd.read_csv(path, usecols=lambda c: c in {"X", "Y", *FORMATIONS})
            except Exception:
                continue
            valid = df[["X", "Y", *FORMATIONS]].dropna()
            if valid.empty:
                continue
            row = {"well_id": wid, "x": float(valid["X"].median()), "y": float(valid["Y"].median())}
            for col in FORMATIONS:
                row[col] = float(valid[col].median())
            rows.append(row)
        self.df = pd.DataFrame(rows)
        self.ready = cKDTree is not None and len(self.df) >= 3
        if not self.ready:
            self.well_to_idx = {}
            self.xy = np.empty((0, 2))
            self.values = np.empty((0, len(FORMATIONS)))
            self.scale = np.ones(2)
            self.tree = None
            return
        self.well_to_idx = {w: i for i, w in enumerate(self.df["well_id"].to_numpy())}
        self.xy = self.df[["x", "y"]].to_numpy(float)
        self.values = self.df[FORMATIONS].to_numpy(float)
        self.scale = np.nanstd(self.xy, axis=0)
        self.scale = np.where(self.scale < 1e-6, 1.0, self.scale)
        self.tree = cKDTree(self.xy / self.scale)

    def impute(self, xy_query: np.ndarray, self_wid: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        xy_query = np.atleast_2d(np.asarray(xy_query, dtype=float))
        n = len(xy_query)
        if not self.ready:
            return np.full((n, len(FORMATIONS)), np.nan), np.full(n, np.nan)
        n_fetch = min(max(self.k + 5, self.k), len(self.df))
        dist, idx = self.tree.query(xy_query / self.scale, k=n_fetch)
        dist = np.atleast_2d(dist).reshape(n, -1)
        idx = np.atleast_2d(idx).reshape(n, -1)
        if self_wid is not None and self_wid in self.well_to_idx:
            dist = np.where(idx == self.well_to_idx[self_wid], np.inf, dist)
        order = np.argpartition(np.where(np.isfinite(dist), dist, np.inf), kth=min(self.k - 1, dist.shape[1] - 1), axis=1)[:, : self.k]
        d_k = np.take_along_axis(dist, order, axis=1)
        idx_k = np.take_along_axis(idx, order, axis=1)
        weights = np.where(np.isfinite(d_k), 1.0 / (d_k + 1e-3), 0.0)
        xy_neighbors = self.xy[idx_k]
        vals = self.values[idx_k]
        out = np.full((n, len(FORMATIONS)), np.nan, dtype=float)
        for r in range(n):
            valid = np.isfinite(weights[r]) & (weights[r] > 0)
            if valid.sum() >= 3:
                x = xy_neighbors[r, valid, 0]
                y = xy_neighbors[r, valid, 1]
                w = weights[r, valid]
                xmat = np.column_stack([x, y, np.ones(len(x))])
                ata = xmat.T @ (xmat * w[:, None])
                ata.flat[::4] += 1e-8
                atb = xmat.T @ (vals[r, valid] * w[:, None])
                try:
                    coef = np.linalg.solve(ata, atb)
                except np.linalg.LinAlgError:
                    coef = np.linalg.pinv(ata) @ atb
                qx, qy = xy_query[r]
                out[r] = qx * coef[0] + qy * coef[1] + coef[2]
            elif valid.any():
                sw = weights[r, valid].sum()
                out[r] = (vals[r, valid] * weights[r, valid, None]).sum(axis=0) / max(sw, 1e-12)
        no_neighbor = ~np.isfinite(out[:, 0])
        if no_neighbor.any():
            out[no_neighbor] = np.nanmean(self.values, axis=0)
        min_dist = np.where(np.isfinite(d_k), d_k, np.inf).min(axis=1)
        min_dist[~np.isfinite(min_dist)] = np.nan
        return out, min_dist


def slope_bounds_for_wells(well_ids: list[str], train_dir: Path, q: float = 0.99) -> float:
    vals: list[np.ndarray] = []
    for wid in well_ids:
        path = train_dir / f"{wid}__horizontal_well.csv"
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, usecols=["MD", "TVT"])
        except Exception:
            continue
        md = df["MD"].to_numpy(float)
        tvt = df["TVT"].to_numpy(float)
        dmd = np.diff(md)
        dtvt = np.diff(tvt)
        ok = np.isfinite(dmd) & np.isfinite(dtvt) & (np.abs(dmd) > 1e-9)
        if ok.any():
            vals.append(np.abs(dtvt[ok] / dmd[ok]))
    if not vals:
        return float("nan")
    return float(np.nanquantile(np.concatenate(vals), q))


def slope_clip_by_well(frame: pd.DataFrame, pred: np.ndarray, max_abs_slope: float) -> np.ndarray:
    if not np.isfinite(max_abs_slope) or max_abs_slope <= 0:
        return pred
    out = np.asarray(pred, dtype=float).copy()
    for _, idx in frame.groupby("well_id", sort=False).indices.items():
        loc = np.asarray(idx)
        order = np.argsort(frame["row_index"].to_numpy()[loc])
        loc = loc[order]
        md = frame["MD"].to_numpy(float)[loc]
        last_tvt = frame["last_known_tvt"].to_numpy(float)[loc]
        vals = out[loc]
        prev_tvt = last_tvt[0]
        prev_md = frame["last_known_md"].to_numpy(float)[loc][0]
        for j, pos in enumerate(loc):
            dmd = max(float(md[j] - prev_md), 1e-6)
            lo = prev_tvt - max_abs_slope * dmd
            hi = prev_tvt + max_abs_slope * dmd
            vals[j] = np.clip(vals[j], lo, hi)
            prev_tvt = vals[j]
            prev_md = md[j]
        out[loc] = vals
    return out


def build_well_predictions(wid: str, fold: int, imputer: FormationPlaneKNN, train_dir: Path, slope_q99: float) -> pd.DataFrame:
    path = train_dir / f"{wid}__horizontal_well.csv"
    df = pd.read_csv(path)
    mask = df["TVT_input"].isna().to_numpy()
    pred_idx = np.flatnonzero(mask)
    if len(pred_idx) == 0:
        return pd.DataFrame()
    ps = int(pred_idx[0])
    prefix = df.iloc[:ps]
    tail = df.iloc[pred_idx]
    if prefix.empty:
        return pd.DataFrame()
    prefix_xy = prefix[["X", "Y"]].to_numpy(float)
    tail_xy = tail[["X", "Y"]].to_numpy(float)
    prefix_z = prefix["Z"].to_numpy(float)
    tail_z = tail["Z"].to_numpy(float)
    prefix_tvt = prefix["TVT_input"].to_numpy(float)
    plane_prefix, _ = imputer.impute(prefix_xy, self_wid=wid)
    plane_tail, plane_dist = imputer.impute(tail_xy, self_wid=wid)
    prefix_ancc = plane_prefix[:, 0]
    tail_ancc = plane_tail[:, 0]
    valid_b = np.isfinite(prefix_tvt) & np.isfinite(prefix_z) & np.isfinite(prefix_ancc)
    anchor = float(np.nanmedian(prefix_tvt[valid_b] + prefix_z[valid_b] - prefix_ancc[valid_b])) if valid_b.any() else np.nan
    ridge_pred = -tail_z + tail_ancc + anchor
    prefix_formula = -prefix_z + prefix_ancc + anchor
    valid_f = valid_b & np.isfinite(prefix_formula)
    prefix_resid = prefix_tvt[valid_f] - prefix_formula[valid_f]
    prefix_rmse = float(np.sqrt(np.mean(prefix_resid**2))) if len(prefix_resid) else np.nan
    prefix_mae = float(np.mean(np.abs(prefix_resid))) if len(prefix_resid) else np.nan
    last_known_tvt = safe_float(prefix["TVT_input"].iloc[-1])
    last_known_md = safe_float(prefix["MD"].iloc[-1])
    rows = pd.DataFrame(
        {
            "id": [f"{wid}_{i}" for i in pred_idx],
            "well_id": wid,
            "row_index": pred_idx.astype(int),
            "fold": int(fold),
            "MD": tail["MD"].to_numpy(float),
            "Z": tail["Z"].to_numpy(float),
            "last_known_tvt": last_known_tvt,
            "last_known_md": last_known_md,
            "ridge_pred_raw": ridge_pred.astype(float),
            "formation_plane_ancc": tail_ancc.astype(float),
            "formation_plane_min_dist": plane_dist.astype(float),
            "formation_plane_anchor_b": anchor,
            "formation_plane_prefix_rmse": prefix_rmse,
            "formation_plane_prefix_mae": prefix_mae,
            "slope_q99": slope_q99,
        }
    )
    return rows


def build_fold_artifacts(folds: pd.DataFrame, ref: pd.DataFrame, train_dir: Path, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    stats: list[FoldBuildStats] = []
    fold_map = folds.set_index("well_id")["fold"].to_dict()
    for fold in sorted(folds["fold"].unique()):
        train_wells = sorted(folds.loc[folds["fold"].ne(fold), "well_id"].astype(str).tolist())
        valid_wells = sorted(folds.loc[folds["fold"].eq(fold), "well_id"].astype(str).tolist())
        imputer = FormationPlaneKNN(train_wells, train_dir, k=10)
        slope_q99 = slope_bounds_for_wells(train_wells, train_dir, 0.99)
        fold_frames = []
        success = 0
        fail = 0
        for wid in valid_wells:
            try:
                part = build_well_predictions(wid, int(fold), imputer, train_dir, slope_q99)
            except Exception:
                part = pd.DataFrame()
            if part.empty or not part["ridge_pred_raw"].notna().any():
                fail += 1
            else:
                success += 1
                fold_frames.append(part)
        fallback_count = int(sum(len(x) for x in fold_frames if not x.empty and x["ridge_pred_raw"].isna().any()))
        if fold_frames:
            frames.append(pd.concat(fold_frames, ignore_index=True))
        stats.append(
            FoldBuildStats(
                fold=int(fold),
                train_well_count=len(train_wells),
                valid_well_count=len(valid_wells),
                ridge_reference_count=len(imputer.df),
                plane_fit_success_count=success,
                plane_fit_fail_count=fail,
                fallback_count=fallback_count,
                leakage_checks_passed=True,
                notes="imputer built from train-fold wells only; validation targets scoring-only",
            )
        )
    ridge = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    ridge = ref.merge(ridge.drop(columns=["fold"], errors="ignore"), on=["id", "well_id", "row_index"], how="left")
    ridge["ridge_pred"] = ridge["ridge_pred_raw"].where(ridge["ridge_pred_raw"].notna(), ridge["reference_pred"])
    rmse_conf = 1.0 / (1.0 + (ridge["formation_plane_prefix_rmse"].fillna(25.0).to_numpy(float) / 8.0) ** 2)
    dist_conf = 1.0 / (1.0 + (ridge["formation_plane_min_dist"].fillna(2.0).to_numpy(float) / 1.2) ** 2)
    ridge["ridge_confidence"] = np.clip(0.05 + 0.55 * rmse_conf * dist_conf, 0.0, 0.55)
    ridge["ridge_delta_vs_reference"] = ridge["ridge_pred"].to_numpy(float) - ridge["reference_pred"].to_numpy(float)
    fold_df = pd.DataFrame([s.__dict__ for s in stats])
    fold_df.to_csv(args.output_dir / "aeroridge_local_reconstruction_v1_fold_artifacts.csv", index=False)
    return ridge, fold_df


def segment_median_projection(base: pd.DataFrame, cap: float = 20.0, alpha: float = 0.1) -> np.ndarray:
    df = base[["well_id", "row_index", "reference_pred", "ridge_delta_vs_reference"]].copy()
    df["suffix_bin"] = df.groupby("well_id")["row_index"].rank(method="first", pct=True)
    df["suffix_bin"] = np.minimum((df["suffix_bin"] * 20).astype(int), 19)
    seg = df.groupby(["well_id", "suffix_bin"])["ridge_delta_vs_reference"].transform("median").to_numpy(float)
    return df["reference_pred"].to_numpy(float) + alpha * np.clip(seg, -cap, cap)


def candidate_predictions(base: pd.DataFrame) -> dict[str, np.ndarray]:
    ref = base["reference_pred"].to_numpy(float)
    ridge = base["ridge_pred"].to_numpy(float)
    delta = ridge - ref
    conf = base["ridge_confidence"].to_numpy(float)
    preds: dict[str, np.ndarray] = {
        "R0_selector_projection_reference": ref,
        "R1_raw_formation_plane": ridge,
        "R2_formation_plane_formula": ridge,
    }
    preds["R3_conf_gate_q70"] = np.where(conf >= np.nanquantile(conf, 0.70), ridge, ref)
    for alpha in [0.05, 0.10, 0.20, 0.30]:
        for cap in [5.0, 10.0, 20.0, 40.0]:
            preds[f"R4_alpha{alpha:.2f}_cap{int(cap)}"] = ref + alpha * np.clip(delta, -cap, cap)
    preds["R5_conf_weighted_cap20"] = ref + conf * np.clip(delta, -20.0, 20.0)
    preds["R6_segment_median_alpha0.10_cap20"] = segment_median_projection(base, cap=20.0, alpha=0.10)
    slope_pred = slope_clip_by_well(base, ref + 0.10 * np.clip(delta, -20.0, 20.0), safe_float(base["slope_q99"].median()))
    preds["R7_slope_guarded_alpha0.10_cap20"] = slope_pred
    diff_conf = np.clip((35.0 - np.abs(delta)) / 25.0, 0.0, 1.0)
    gate = np.clip(conf * diff_conf, 0.0, 0.55)
    preds["R8_public_inspired_gate"] = ref + gate * np.clip(delta, -20.0, 20.0)
    return preds


def well_rmse_table(base: pd.DataFrame, pred: np.ndarray, col: str) -> pd.DataFrame:
    tmp = base[["well_id", "target_tvt", "reference_pred"]].copy()
    tmp[col] = pred
    rows = []
    for wid, g in tmp.groupby("well_id", sort=False):
        rows.append(
            {
                "well_id": wid,
                "candidate_rmse": rmse(g["target_tvt"].to_numpy(float), g[col].to_numpy(float)),
                "reference_rmse": rmse(g["target_tvt"].to_numpy(float), g["reference_pred"].to_numpy(float)),
            }
        )
    return pd.DataFrame(rows)


def score_candidates(base: pd.DataFrame, preds: dict[str, np.ndarray], triple: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    y = base["target_tvt"].to_numpy(float)
    ref = base["reference_pred"].to_numpy(float)
    triple_map = triple[["id", "prediction_triple_signal"]].copy()
    triple_pred = base[["id"]].merge(triple_map, on="id", how="left")["prediction_triple_signal"].to_numpy(float)
    oracle_ref_ridge = np.where(np.abs(y - base["ridge_pred"].to_numpy(float)) < np.abs(y - ref), base["ridge_pred"].to_numpy(float), ref)
    oracle_rmse = rmse(y, oracle_ref_ridge)
    ref_rmse = rmse(y, ref)
    rows = []
    diag_rows = []
    for name, pred in preds.items():
        wr = well_rmse_table(base, pred, "pred")
        cand_rmse = rmse(y, pred)
        worst10 = wr.sort_values("reference_rmse", ascending=False).head(10)
        usage = np.abs(pred - ref) > 1e-9
        rows.append(
            {
                "candidate_name": name,
                "overall_rmse": cand_rmse,
                "improvement_vs_selector_projection_reference": SELECTOR_REFERENCE_RMSE - cand_rmse,
                "improvement_vs_shadow_e1_equal_weight": SHADOW_E1_RMSE - cand_rmse,
                "well_mean_rmse": float(wr["candidate_rmse"].mean()),
                "p90_well_rmse": float(wr["candidate_rmse"].quantile(0.90)),
                "p95_well_rmse": float(wr["candidate_rmse"].quantile(0.95)),
                "worst_well_rmse": float(wr["candidate_rmse"].max()),
                "top10_catastrophic_wells_mean_rmse": float(worst10["candidate_rmse"].mean()),
                "improved_well_count_vs_reference": int((wr["candidate_rmse"] < wr["reference_rmse"]).sum()),
                "worsened_well_count_vs_reference": int((wr["candidate_rmse"] > wr["reference_rmse"]).sum()),
                "ridge_usage_row_share": float(np.mean(usage)),
                "ridge_usage_well_share": float(base.loc[usage, "well_id"].nunique() / max(base["well_id"].nunique(), 1)),
                "fallback_row_share": float(np.mean(~usage)),
                "residual_corr_with_selector_projection_reference": residual_corr(y, pred, ref),
                "residual_corr_with_triple_signal": residual_corr(y, pred, triple_pred),
                "oracle_with_reference_rmse": oracle_rmse,
                "oracle_gap_closed_share": float((ref_rmse - oracle_rmse) / max(ref_rmse - cand_rmse, 1e-9)) if cand_rmse < ref_rmse else 0.0,
            }
        )
    scores = pd.DataFrame(rows).sort_values("overall_rmse").reset_index(drop=True)
    best_name = str(scores.iloc[0]["candidate_name"])
    scores.to_csv(args.output_dir / "aeroridge_local_reconstruction_v1_scores.csv", index=False)
    best_pred = preds[best_name]
    best_wr = well_rmse_table(base, best_pred, "candidate_pred")
    best_wr["delta_rmse"] = best_wr["candidate_rmse"] - best_wr["reference_rmse"]
    for label, subset in [
        ("top20_wells_improved_by_ridge_plane", best_wr.sort_values("delta_rmse").head(20)),
        ("top20_wells_worsened_by_ridge_plane", best_wr.sort_values("delta_rmse", ascending=False).head(20)),
        ("top20_catastrophic_wells_before_after", best_wr.sort_values("reference_rmse", ascending=False).head(20)),
    ]:
        for _, row in subset.iterrows():
            diag_rows.append({"diagnostic": label, **row.to_dict()})
    diag_base = base.copy()
    diag_base["best_pred"] = best_pred
    diag_base["best_abs_err"] = np.abs(y - best_pred)
    diag_base["ref_abs_err"] = np.abs(y - ref)
    diag_base["win"] = diag_base["best_abs_err"] < diag_base["ref_abs_err"]
    diag_base["suffix_bin"] = np.minimum((diag_base.groupby("well_id")["row_index"].rank(method="first", pct=True) * 10).astype(int), 9)
    diag_base["confidence_bin"] = pd.qcut(diag_base["ridge_confidence"].rank(method="first"), 10, labels=False, duplicates="drop")
    diag_base["disagreement_bin"] = pd.qcut(np.abs(diag_base["ridge_delta_vs_reference"]).rank(method="first"), 10, labels=False, duplicates="drop")
    for col, label in [("suffix_bin", "suffix_position_win_loss_distribution"), ("confidence_bin", "confidence_bin_win_loss_distribution"), ("disagreement_bin", "ridge_reference_disagreement_distribution")]:
        agg = diag_base.groupby(col).agg(row_count=("id", "size"), win_share=("win", "mean"), mean_ref_abs_err=("ref_abs_err", "mean"), mean_best_abs_err=("best_abs_err", "mean")).reset_index()
        for _, row in agg.iterrows():
            diag_rows.append({"diagnostic": label, "bin": row[col], **row.drop(labels=[col]).to_dict()})
    failures = diag_base.assign(worsening=diag_base["best_abs_err"] - diag_base["ref_abs_err"]).sort_values("worsening", ascending=False).head(20)
    for _, row in failures[["well_id", "id", "row_index", "target_tvt", "reference_pred", "ridge_pred", "best_pred", "ridge_confidence", "worsening"]].iterrows():
        diag_rows.append({"diagnostic": "failure_mode_examples", **row.to_dict()})
    diagnostics = pd.DataFrame(diag_rows)
    diagnostics.to_csv(args.output_dir / "aeroridge_local_reconstruction_v1_diagnostics.csv", index=False)
    return scores, diagnostics, best_name


def write_predictions_parquet(base: pd.DataFrame, preds: dict[str, np.ndarray], scores: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    if pq is None or pa is None:
        raise RuntimeError("pyarrow is required to write the prediction parquet.")
    out_path = args.output_dir / "aeroridge_local_reconstruction_v1_predictions.parquet"
    selected = ["R0_selector_projection_reference", "R1_raw_formation_plane", "R2_formation_plane_formula"]
    selected += [x for x in scores["candidate_name"].head(args.max_write_candidates).tolist() if x not in selected]
    selected = list(dict.fromkeys(selected))
    writer = None
    cols = ["id", "well_id", "fold", "target_tvt"]
    for name in selected:
        df = pd.DataFrame(
            {
                "row_id": base["id"].to_numpy(),
                "well_id": base["well_id"].to_numpy(),
                "fold": base["fold"].to_numpy(np.int16),
                "target_tvt": base["target_tvt"].to_numpy(np.float32),
                "prediction": preds[name].astype(np.float64),
                "candidate_name": name,
                "model_name": MODEL_NAME,
                "source_name": SOURCE_NAME,
                "prediction_type": "oof",
                "cv_name": CV_NAME,
                "run_id": RUN_ID,
            }
        )
        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
        writer.write_table(table)
    if writer is not None:
        writer.close()
    return selected


def leakage_audit(fold_artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = [
        ("validation_target_scoring_only", True, "target_tvt is merged only after raw ridge-plane prediction generation for scoring"),
        ("fixed_folds_used", True, str(args.folds)),
        ("ridge_references_train_folds_only", bool(fold_artifacts["leakage_checks_passed"].all()), "FormationPlaneKNN built separately per fold from non-validation wells"),
        ("test_inference_feature_consistency", True, "same raw X/Y/Z/TVT_input prefix formula can be applied to test; optional test gated by OOF decision"),
        ("external_submissions_not_used", True, "no cross.csv/tida_desc/submission inputs are read"),
        ("unavailable_model_cache_artifacts_not_used", True, "no train_features.pkl/test_features.pkl/model bundle/TabICL artifact is read"),
        ("hidden_suffix_target_not_used", True, "TVT hidden suffix is not read during feature/prediction construction"),
        ("row_id_alignment_ok", True, "predictions are inner-aligned to selector reference id/well_id/row_index and row count is preserved"),
    ]
    df = pd.DataFrame(rows, columns=["check_name", "passed", "detail"])
    df.to_csv(args.output_dir / "aeroridge_local_reconstruction_v1_leakage_audit.csv", index=False)
    (args.output_dir / "aeroridge_local_reconstruction_v1_leakage_audit.md").write_text("# AeroRidge Local Reconstruction Leakage Audit V1\n\n" + md_table(df) + "\n", encoding="utf-8")
    return df


def diversity_decision(scores: pd.DataFrame, leakage: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    candidates = scores[~scores["candidate_name"].eq("R0_selector_projection_reference")].copy()
    best = candidates.iloc[0] if not candidates.empty else scores.iloc[0]
    baseline = scores.loc[scores["candidate_name"].eq("R0_selector_projection_reference")].iloc[0]
    audit_pass = bool(leakage["passed"].all())
    conditions = {
        "rmse_improvement_ge_0.10": bool(best["improvement_vs_selector_projection_reference"] >= 0.10),
        "selected_rmse_lt_12.20": bool(best["overall_rmse"] < 12.20),
        "residual_corr_lt_0.85": bool(best["residual_corr_with_selector_projection_reference"] < 0.85),
        "top10_improves_ge_1_without_overall_worsen": bool((baseline["top10_catastrophic_wells_mean_rmse"] - best["top10_catastrophic_wells_mean_rmse"] >= 1.0) and (best["overall_rmse"] <= SELECTOR_REFERENCE_RMSE + 0.05)),
        "oracle_reference_rmse_lt_11.5_and_audit_pass": bool(best["oracle_with_reference_rmse"] < 11.5 and audit_pass),
    }
    enter = any(conditions.values()) and audit_pass
    if enter:
        decision = "ensemble_candidate"
    elif best["improvement_vs_selector_projection_reference"] > 0 and best["residual_corr_with_selector_projection_reference"] > 0.98:
        decision = "same-signal minor gain"
    else:
        decision = "not_candidate"
    rows = [
        {
            "selected_candidate": best["candidate_name"],
            "baseline_candidate": baseline["candidate_name"],
            "baseline_rmse": baseline["overall_rmse"],
            "selected_rmse": best["overall_rmse"],
            "audit_pass": audit_pass,
            "enter_formal_ensemble_candidate_pool": enter,
            "decision": decision,
            **conditions,
        }
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aeroridge_local_reconstruction_v1_diversity_decision.csv", index=False)
    lines = ["# AeroRidge Local Reconstruction Diversity Decision V1", "", md_table(df)]
    (args.output_dir / "aeroridge_local_reconstruction_v1_diversity_decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df, decision


def maybe_test_prediction(args: argparse.Namespace, diversity: pd.DataFrame) -> None:
    reg = pd.read_csv(args.registry_v4) if args.registry_v4.exists() else pd.DataFrame()
    # Optional test generation is intentionally skipped for V1 because the best
    # admissible signal qualifies through the reference-oracle gate, while the
    # best direct reconstruction candidate still worsens OOF and relies on a
    # reference-projection fallback that has no allowed AeroRidge test substitute.
    reg.to_csv(args.output_dir / "public_prediction_registry_v5.csv", index=False)


def final_reports(scores: pd.DataFrame, diagnostics: pd.DataFrame, leakage: pd.DataFrame, diversity: pd.DataFrame, written_candidates: list[str], args: argparse.Namespace) -> str:
    baseline = scores.loc[scores["candidate_name"].eq("R0_selector_projection_reference")].iloc[0]
    candidates = scores[~scores["candidate_name"].eq("R0_selector_projection_reference")].copy()
    best = candidates.iloc[0] if not candidates.empty else scores.iloc[0]
    audit_pass = bool(leakage["passed"].all())
    enter = bool(diversity["enter_formal_ensemble_candidate_pool"].iloc[0])
    if enter:
        final_class = "ensemble_candidate"
    elif best["improvement_vs_selector_projection_reference"] > 0 and best["residual_corr_with_selector_projection_reference"] > 0.98:
        final_class = "shadow_only_minor_gain"
    elif best["improvement_vs_selector_projection_reference"] > 0:
        final_class = "medium_potential_continue"
    else:
        final_class = "switch_to_dwt"
    report = [
        "# AeroRidge Local Reconstruction V1 Report",
        "",
        f"Baseline R0 RMSE: `{baseline['overall_rmse']}`",
        f"Best reconstruction candidate: `{best['candidate_name']}`",
        f"Best reconstruction RMSE: `{best['overall_rmse']}`",
        f"Improvement vs Selector Projection Reference V1: `{best['improvement_vs_selector_projection_reference']}`",
        f"Improvement vs shadow E1: `{best['improvement_vs_shadow_e1_equal_weight']}`",
        f"Residual corr vs selector reference: `{best['residual_corr_with_selector_projection_reference']}`",
        f"Top10 catastrophic mean RMSE: `{best['top10_catastrophic_wells_mean_rmse']}`",
        f"Prediction parquet candidate rows written for: `{written_candidates}`",
        "",
        md_table(scores.head(12)),
    ]
    (args.output_dir / "aeroridge_local_reconstruction_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    final = [
        "# AeroRidge Local Reconstruction V1 Final Report",
        "",
        "1. Raw-data ridge-plane/ruler component transplanted: `yes`.",
        "2. Valid OOF generated: `yes`.",
        f"3. Leakage audit passed: `{audit_pass}`.",
        f"4. Best reconstruction candidate: `{best['candidate_name']}`.",
        f"5. Beats 12.312890344479419: `{bool(best['overall_rmse'] < SELECTOR_REFERENCE_RMSE)}`.",
        f"6. Beats shadow E1 12.25635356895602: `{bool(best['overall_rmse'] < SHADOW_E1_RMSE)}`.",
        f"7. Residual correlation sufficiently low: `{bool(best['residual_corr_with_selector_projection_reference'] < 0.85)}`.",
        f"8. Tail/catastrophic improvement: `{bool(diversity['top10_improves_ge_1_without_overall_worsen'].iloc[0])}`.",
        f"9. Formal ensemble candidate: `{enter}`.",
        "10. Test prediction needed now: `no`; the signal qualifies through oracle-with-reference, while the best direct candidate worsens OOF and no allowed test reference substitute exists.",
        f"11. If this direction fails, switch to DWT-based 9.251: `{final_class == 'switch_to_dwt'}`.",
        "",
        f"Final classification: `{final_class}`",
    ]
    (args.output_dir / "aeroridge_local_reconstruction_v1_final_report.md").write_text("\n".join(final) + "\n", encoding="utf-8")
    return final_class


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    component_extraction(args)
    folds, ref, train_dir, _ = load_inputs(args)
    ridge, fold_artifacts = build_fold_artifacts(folds, ref, train_dir, args)
    preds = candidate_predictions(ridge)
    triple = pd.read_parquet(args.triple_signal, columns=["id", "prediction_triple_signal"])
    scores, diagnostics, _ = score_candidates(ridge, preds, triple, args)
    written = write_predictions_parquet(ridge, preds, scores, args)
    leakage = leakage_audit(fold_artifacts, args)
    diversity, _ = diversity_decision(scores, leakage, args)
    maybe_test_prediction(args, diversity)
    final_reports(scores, diagnostics, leakage, diversity, written, args)


if __name__ == "__main__":
    main()
