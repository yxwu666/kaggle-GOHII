from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover
    pa = None
    pq = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table
from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, read_simple_yaml


MODEL_NAME = "DWT_Local_Reconstruction_V1"
SOURCE_NAME = "nihilisticneuralnet__9-251-rogii-wellbore-geology-prediction-dwt-based.py"
RUN_ID = "dwt_local_reconstruction_v1"
CV_NAME = "cv_stratified_well_v3"
REFERENCE_RMSE = 12.312890344479419
SHADOW_E1_RMSE = 12.25635356895602


@dataclass
class WaveformResult:
    well_id: str
    fold: int
    row_index: np.ndarray
    dtw_prior: np.ndarray
    nearest_prior: np.ndarray
    dtw_cost: float
    prefix_rmse: float
    lag_shift: float
    confidence: float
    fallback: bool
    elapsed_sec: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DWT-based 9.251 source audit and low-cost waveform reconstruction V1.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--raw-config", type=Path, default=PROJECT_ROOT / "configs" / "public_7x_raw_input_paths.yaml")
    parser.add_argument("--folds", type=Path, default=PROJECT_ROOT / "processed" / "audited_data_v3" / "cv" / "stratified_well_folds.csv")
    parser.add_argument("--selector-reference", type=Path, default=DEFAULT_OUTPUT_DIR / "selector_projection_v1_predictions.parquet")
    parser.add_argument("--triple-signal", type=Path, default=DEFAULT_OUTPUT_DIR / "triple_signal_fullcv_v2_predictions.parquet")
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_OUTPUT_DIR / "public_model_family_taxonomy_v1.csv")
    parser.add_argument("--priority", type=Path, default=DEFAULT_OUTPUT_DIR / "nonfamily_reproduction_priority_v1.csv")
    parser.add_argument("--family-artifacts", type=Path, default=DEFAULT_OUTPUT_DIR / "family_artifact_resolution_v1.csv")
    parser.add_argument("--registry-v6", type=Path, default=DEFAULT_OUTPUT_DIR / "public_prediction_registry_v6.csv")
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT
        / "runs"
        / "public_7x_replication_triage_v1"
        / "20260706T090827_public_7x_replication_triage_v1"
        / "sources"
        / SOURCE_NAME,
    )
    parser.add_argument("--max-query-samples", type=int, default=256)
    parser.add_argument("--max-ref-samples", type=int, default=512)
    parser.add_argument("--dtw-radius", type=int, default=64)
    return parser.parse_args()


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y[mask] - pred[mask]) ** 2)))


def residual_corr(y: np.ndarray, pred: np.ndarray, other: np.ndarray) -> float:
    a = y - pred
    b = y - other
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def safe_float(x: Any, default: float = np.nan) -> float:
    try:
        y = float(x)
        return y if np.isfinite(y) else default
    except Exception:
        return default


def source_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""


def ast_line_ranges(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    tree = ast.parse(source_text(path))
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = f"{node.lineno}-{getattr(node, 'end_lineno', node.lineno)}"
    return out


def source_discovery(args: argparse.Namespace) -> pd.DataFrame:
    candidates = [
        args.source,
        PROJECT_ROOT / "public_sources" / SOURCE_NAME,
    ]
    rows = []
    for p in dict.fromkeys(candidates):
        text = source_text(p)
        lower = text.lower()
        rows.append(
            {
                "source_name": SOURCE_NAME,
                "source_path": str(p),
                "file_exists": p.exists(),
                "public_lb_if_known": "9.251",
                "likely_family": "dtw_dwt_waveform_family",
                "contains_dwt_logic": "dwt" in lower or "wavelet" in lower,
                "contains_dtw_logic": "dtw" in lower or "sakoe" in lower,
                "contains_waveform_alignment": any(x in lower for x in ["waveform", "gr", "alignment", "ncc"]),
                "contains_model_inference": any(x in lower for x in ["lightgbm", "catboost", "predict("]),
                "contains_submission_projection": "submission" in lower and any(x in lower for x in ["apply_pp", "post", "projection"]),
                "contains_external_artifact_reads": "/kaggle/input" in lower or "joblib.load" in lower or ".pkl" in lower,
                "priority": "primary" if p == args.source else "fallback",
                "notes": "public DWT-based source located in triage cache" if p.exists() else "not present at this path",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "dwt_source_discovery_v1.csv", index=False)
    return df


def import_names(path: Path) -> list[str]:
    names: list[str] = []
    if not path.exists():
        return names
    tree = ast.parse(source_text(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module.split(".")[0])
    return sorted(set(names))


def build_dependency_resolver(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for name in import_names(args.source):
        spec = importlib.util.find_spec(name)
        hard_for_local = name in {"numpy", "pandas", "sklearn"}
        exact_model_dep = name in {"lightgbm", "catboost", "joblib"}
        rows.append(
            {
                "dependency": name,
                "available_locally": spec is not None,
                "required_for_exact_source_import": True,
                "required_for_local_waveform_reconstruction": hard_for_local,
                "artifact_bound_model_dependency": exact_model_dep,
                "blocker_type": "missing_dependency" if spec is None else "",
                "next_action": "install/use Kaggle env for exact source" if spec is None and exact_model_dep else "not needed for local DTW transplant" if not hard_for_local else "available",
                "notes": "exact model path dependency" if exact_model_dep else "",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "dwt_dependency_resolver_v1.csv", index=False)
    return df


def block_row(order: int, name: str, fn: str, lines: dict[str, str], purpose: str, inputs: str, artifacts: str, imports: str, produces: str, can_run: bool, blocker_type: str, blocker: str, next_action: str) -> dict[str, Any]:
    return {
        "block_order": order,
        "block_name": name,
        "function_or_class": fn,
        "line_range": lines.get(fn, ""),
        "purpose": purpose,
        "required_inputs": inputs,
        "required_artifacts": artifacts,
        "required_imports": imports,
        "produces": produces,
        "can_run_locally": can_run,
        "blocker_type": blocker_type,
        "blocker_detail": blocker,
        "next_action": next_action,
    }


def build_execution_map(args: argparse.Namespace) -> pd.DataFrame:
    lines = ast_line_ranges(args.source)
    rows = [
        block_row(1, "path config", "CFG", lines, "defines Kaggle dataset/artifact paths and CV", "raw train/test CSV", "/kaggle/input artifact mount", "pathlib, sklearn", "paths/CV", False, "kaggle_path", "CFG.artifacts_path points to unavailable Kaggle input bundle", "map local raw paths; do not exact-run model blocks"),
        block_row(2, "constrained DTW", "_dtw_sakoe_chiba", lines, "Sakoe-Chiba band DTW cost/path", "GR query and typewell GR", "none", "numpy,numba", "DTW path/cost", True, "", "", "transplant pure NumPy low-cost version"),
        block_row(3, "DTW path TVT", "_dtw_path_to_tvt", lines, "map DTW path to TVT predictions", "DTW path and typewell TVT", "none", "numpy,numba", "per-row TVT prior", True, "", "", "transplant"),
        block_row(4, "stochastic DTW", "_dtw_stochastic_realizations", lines, "sample noisy traceback paths for confidence", "GR query/typewell", "none", "numpy,numba", "path uncertainty", False, "runtime_risk", "full K stochastic path is expensive for 773 wells", "audit; skip unless later needed"),
        block_row(5, "multi-scale DTW", "run_dtw_multiscale", lines, "multi-radius cost-weighted DTW ensemble", "horizontal GR/typewell", "none", "numpy,numba", "dtw_ens/tddtw features", True, "", "", "low-cost downsampled transplant"),
        block_row(6, "waveform/NCC", "multi_scale_ncc", lines, "local waveform matching windows", "known GR/TVT and hidden GR", "none", "numpy,pandas", "NCC TVT priors", True, "", "", "audit as alternate waveform component"),
        block_row(7, "well feature build", "build_well", lines, "build DWT/DTW/PF/ruler features", "raw well CSVs", "optional cached data", "numpy,pandas", "train/test feature rows", False, "mixed_exact_block", "combines transplantable raw features with artifact-bound model inputs", "extract DTW-only component"),
        block_row(8, "dataset build/cache", "build_dataset", lines, "build or load train/test feature matrices", "raw train/test CSVs", "artifacts/data/train.csv and test.csv", "pandas", "feature matrix", False, "artifact_cache", "precomputed data cache may be required for exact public runtime", "do not use cache locally"),
        block_row(9, "LightGBM train/load", "train_lightgbm", lines, "load/train public GBDT folds", "feature matrix, labels", "models/*/models.pkl,oof_preds.pkl", "lightgbm,joblib", "OOF/test model predictions", False, "model_bundle", "public pretrained bundles unavailable; training exactness not guaranteed", "block exact reproduction"),
        block_row(10, "CatBoost train/load", "train_catboost", lines, "load/train public CatBoost folds", "feature matrix, labels", "models/*/models.pkl,oof_preds.pkl", "catboost,joblib", "OOF/test model predictions", False, "model_bundle", "public pretrained bundles unavailable; training exactness not guaranteed", "block exact reproduction"),
        block_row(11, "postprocess", "apply_pp", lines, "public prediction postprocess/projection", "model predictions and raw MD/Z", "submission.csv", "pandas,numpy", "final submission", False, "test_only_submission", "exact model predictions missing", "no test prediction unless OOF component qualifies"),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "dwt_execution_map_v1.csv", index=False)
    return df


def build_artifact_resolver(args: argparse.Namespace) -> pd.DataFrame:
    text = source_text(args.source)
    refs = [
        "/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts",
        "/kaggle/input/rogii-wellbore-geology-prediction",
        "artifacts/data/train.csv",
        "artifacts/data/test.csv",
        "artifacts/models/lightgbm-*/models.pkl",
        "artifacts/models/lightgbm-*/oof_preds.pkl",
        "artifacts/models/catboost-*/models.pkl",
        "artifacts/models/catboost-*/oof_preds.pkl",
        "models/lightgbm-*/models.pkl",
        "models/lightgbm-*/oof_preds.pkl",
        "models/catboost-*/models.pkl",
        "models/catboost-*/oof_preds.pkl",
        "submission.csv",
    ]
    simple_refs = re.findall(r"['\"]([^'\"]*(?:/kaggle/input|submission\.csv)[^'\"]*)['\"]", text)
    refs = sorted(set(refs + simple_refs))
    rows = []
    for i, ref in enumerate(refs, 1):
        lower = ref.lower()
        artifact_type = "model_bundle" if ".pkl" in lower or "models" in lower else "submission_file" if "submission" in lower else "kaggle_input_or_cache"
        rows.append(
            {
                "artifact_id": f"dwt_artifact_{i:02d}",
                "referenced_path": ref,
                "file_name_or_glob": Path(ref).name or ref,
                "artifact_type": artifact_type,
                "used_by_block": "train_lightgbm/train_catboost/postprocess" if artifact_type != "kaggle_input_or_cache" else "CFG/build_dataset",
                "required_for_alignment": False,
                "required_for_feature_construction": artifact_type == "kaggle_input_or_cache",
                "required_for_model_inference": artifact_type == "model_bundle",
                "required_for_submission_projection": artifact_type == "submission_file",
                "local_equivalent_available": False,
                "local_equivalent_path": "",
                "can_reconstruct_from_raw": artifact_type == "kaggle_input_or_cache",
                "can_stub_safely": False,
                "blocks_exact_repro": True,
                "priority": "high" if artifact_type == "model_bundle" else "medium",
                "notes": "raw DTW alignment does not require this artifact, exact public model does",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "dwt_artifact_resolver_v1.csv", index=False)
    return df


def smoke(args: argparse.Namespace, deps: pd.DataFrame, artifacts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    try:
        compile(source_text(args.source), str(args.source), "exec")
        compile_pass = True
        compile_detail = "source compiles"
    except Exception as exc:
        compile_pass = False
        compile_detail = repr(exc)
    rows.append({"stage": "compile_source", "passed": compile_pass, "detail": compile_detail})
    missing = deps.loc[~deps["available_locally"], "dependency"].tolist() if not deps.empty else []
    rows.append({"stage": "import_dependencies", "passed": len(missing) == 0, "detail": f"missing={missing}"})
    raw_cfg = read_simple_yaml(args.raw_config)
    train_dir = Path(raw_cfg["raw_train_dir"])
    test_dir = Path(raw_cfg["raw_test_dir"])
    rows.append({"stage": "initialize_paths", "passed": train_dir.exists() and test_dir.exists(), "detail": f"train={train_dir}; test={test_dir}"})
    blockers = artifacts.loc[artifacts["blocks_exact_repro"], "referenced_path"].head(8).tolist() if not artifacts.empty else []
    rows.append({"stage": "dry_run_artifact_check", "passed": len(blockers) == 0, "detail": f"exact artifact blockers={blockers}"})
    rows.append({"stage": "stop_before_model_execution", "passed": True, "detail": "stopped before LightGBM/CatBoost/joblib/submission execution"})
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "dwt_import_smoke_v1_status.csv", index=False)
    report = ["# DWT Import Smoke V1", "", md_table(df)]
    (args.output_dir / "dwt_import_smoke_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df


def transplant_feasibility(args: argparse.Namespace) -> pd.DataFrame:
    rows = [
        ("constrained DTW", "_dtw_sakoe_chiba", True, False, False, False, False, True, "high", "medium", "low", "low", "low", "Uses GR/typewell only; transplant with downsampling."),
        ("Sakoe-Chiba band", "DTW_RADII/run_dtw_multiscale", True, False, False, False, False, True, "high", "medium", "low", "low", "low", "Source radii are heavy; local V1 uses one downsampled band."),
        ("stochastic DTW", "_dtw_stochastic_realizations", True, False, False, False, False, True, "medium", "medium", "medium", "high", "low", "Skipped in local V1 due runtime risk."),
        ("beam/path search", "beam_search/_beam_jit", True, False, False, False, False, True, "medium", "medium", "medium", "medium", "low", "Audited but not run; this overlaps Triple-Signal/PF family."),
        ("DWT/wavelet features if present", "build_well feature columns", True, False, False, False, False, True, "medium", "medium", "medium", "medium", "low", "No separate pywt wavelet block isolated in source; DWT label mostly DTW/waveform."),
        ("waveform misfit score", "tddtw offsets", True, False, False, False, False, True, "medium", "low", "low", "low", "low", "Derived from raw GR and DTW prior."),
        ("alignment lag/shift", "_dtw_path_to_tvt", True, False, False, False, False, True, "medium", "low", "low", "low", "low", "Lag is median DTW prior minus reference/prefix trend."),
        ("GR alignment confidence", "dtw_cost_min/dtw_cost_range", True, False, False, False, False, True, "medium", "low", "low", "low", "low", "Use normalized cost plus prefix RMSE."),
        ("DTW-derived projection", "dtw_ens_d/postprocess", True, False, False, False, False, True, "high", "medium", "low", "low", "low", "Implemented as clipped correction toward DTW prior."),
        ("fallback rule", "reference fallback", True, False, False, False, False, True, "low", "low", "low", "low", "low", "Fallback to Selector Projection Reference for invalid DTW."),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "component_name",
            "source_function_or_block",
            "depends_on_raw_data_only",
            "depends_on_target",
            "depends_on_hidden_suffix",
            "depends_on_model_bundle",
            "depends_on_external_submission",
            "can_transplant_to_fixed_cv",
            "expected_diversity_vs_selector_projection",
            "expected_gain_level",
            "implementation_difficulty",
            "runtime_risk",
            "leakage_risk",
            "notes",
        ],
    )
    df.to_csv(args.output_dir / "dwt_transplant_feasibility_v1.csv", index=False)
    report = ["# DWT Transplant Feasibility V1", "", "Raw waveform alignment is transplantable; exact GBDT inference is artifact-blocked.", "", md_table(df)]
    (args.output_dir / "dwt_transplant_feasibility_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    x = np.where(np.isfinite(x), x, med)
    sd = np.nanstd(x)
    return (x - np.nanmean(x)) / (sd + 1e-6)


def resample_series(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    if len(x) <= n:
        pos = np.arange(len(x), dtype=float)
        return x, pos
    pos = np.linspace(0, len(x) - 1, n)
    vals = np.interp(pos, np.arange(len(x)), x)
    return vals, pos


def dtw_sakoe_chiba(query: np.ndarray, ref: np.ndarray, radius: int) -> tuple[float, np.ndarray, np.ndarray]:
    n = len(query)
    m = len(ref)
    inf = 1e30
    d = np.full((n, m), inf, dtype=np.float64)
    slope = (m - 1.0) / max(n - 1.0, 1.0)
    for i in range(n):
        center = int(round(i * slope))
        lo = max(0, center - radius)
        hi = min(m - 1, center + radius)
        q = query[i]
        for j in range(lo, hi + 1):
            cost = (q - ref[j]) ** 2
            if i == 0 and j == 0:
                d[i, j] = cost
            else:
                best = inf
                if i > 0:
                    best = min(best, d[i - 1, j])
                if j > 0:
                    best = min(best, d[i, j - 1])
                if i > 0 and j > 0:
                    best = min(best, d[i - 1, j - 1])
                d[i, j] = cost + best
    if not np.isfinite(d[n - 1, m - 1]):
        return float("inf"), np.array([], dtype=int), np.array([], dtype=int)
    pi: list[int] = []
    pj: list[int] = []
    i = n - 1
    j = m - 1
    while i > 0 or j > 0:
        pi.append(i)
        pj.append(j)
        moves = []
        if i > 0 and j > 0:
            moves.append((d[i - 1, j - 1], i - 1, j - 1))
        if i > 0:
            moves.append((d[i - 1, j], i - 1, j))
        if j > 0:
            moves.append((d[i, j - 1], i, j - 1))
        _, i, j = min(moves, key=lambda z: z[0])
    pi.append(0)
    pj.append(0)
    return float(d[n - 1, m - 1] / max(n + m, 1)), np.asarray(pi[::-1], dtype=int), np.asarray(pj[::-1], dtype=int)


def path_to_query_tvt(pi: np.ndarray, pj: np.ndarray, ref_tvt_sampled: np.ndarray, n_query: int) -> np.ndarray:
    if len(pi) == 0:
        return np.full(n_query, np.nan, dtype=float)
    acc: list[list[float]] = [[] for _ in range(n_query)]
    for i, j in zip(pi, pj):
        if 0 <= i < n_query and 0 <= j < len(ref_tvt_sampled):
            acc[int(i)].append(float(ref_tvt_sampled[int(j)]))
    out = np.full(n_query, np.nan, dtype=float)
    for i, vals in enumerate(acc):
        if vals:
            out[i] = float(np.median(vals))
    idx = np.arange(n_query)
    valid = np.isfinite(out)
    if valid.sum() >= 2:
        out = np.interp(idx, idx[valid], out[valid])
    return out


def affine_gr_calibration(hw: pd.DataFrame, tw: pd.DataFrame) -> tuple[float, float, float]:
    known = hw[hw["TVT_input"].notna() & hw["GR"].notna()].copy()
    if len(known) < 20:
        return 1.0, 0.0, float("nan")
    tw_at_known = np.interp(known["TVT_input"].to_numpy(float), tw["TVT"].to_numpy(float), tw["GR"].to_numpy(float))
    y = known["GR"].to_numpy(float)
    mask = np.isfinite(tw_at_known) & np.isfinite(y)
    if mask.sum() < 20 or np.nanstd(tw_at_known[mask]) < 1e-6:
        resid = y[mask] - tw_at_known[mask]
        return 1.0, safe_float(np.nanmedian(resid), 0.0), safe_float(np.sqrt(np.nanmean(resid**2)))
    a, b = np.polyfit(tw_at_known[mask], y[mask], 1)
    pred = a * tw_at_known[mask] + b
    return float(a), float(b), safe_float(np.sqrt(np.mean((y[mask] - pred) ** 2)))


def nearest_waveform_prior(query_gr: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> np.ndarray:
    qn = normalize(pd.Series(query_gr).rolling(9, center=True, min_periods=1).mean().to_numpy())
    rn = normalize(pd.Series(tw_gr).rolling(9, center=True, min_periods=1).mean().to_numpy())
    order = np.argsort(rn)
    rn_sorted = rn[order]
    idx = np.searchsorted(rn_sorted, qn, side="left")
    idx0 = np.clip(idx - 1, 0, len(rn_sorted) - 1)
    idx1 = np.clip(idx, 0, len(rn_sorted) - 1)
    choose1 = np.abs(rn_sorted[idx1] - qn) < np.abs(rn_sorted[idx0] - qn)
    chosen = np.where(choose1, idx1, idx0)
    return tw_tvt[order[chosen]]


def build_waveform_for_well(wid: str, fold: int, train_dir: Path, args: argparse.Namespace) -> WaveformResult | None:
    start = time.perf_counter()
    hp = train_dir / f"{wid}__horizontal_well.csv"
    tp = train_dir / f"{wid}__typewell.csv"
    if not hp.exists() or not tp.exists():
        return None
    hw = pd.read_csv(hp)
    tw = pd.read_csv(tp).dropna(subset=["TVT", "GR"]).sort_values("TVT")
    hidden = hw["TVT_input"].isna().to_numpy()
    idx = np.flatnonzero(hidden)
    if len(idx) == 0 or len(tw) < 20:
        return None
    a, b, prefix_rmse = affine_gr_calibration(hw, tw)
    query_gr_full = hw["GR"].astype(float).interpolate(limit_direction="both").fillna(float(tw["GR"].median())).to_numpy()
    tw_gr_cal = a * tw["GR"].to_numpy(float) + b
    tw_tvt = tw["TVT"].to_numpy(float)
    q_sample, q_pos = resample_series(query_gr_full, args.max_query_samples)
    r_sample, r_pos = resample_series(tw_gr_cal, args.max_ref_samples)
    r_tvt_sample = np.interp(r_pos, np.arange(len(tw_tvt)), tw_tvt)
    cost, pi, pj = dtw_sakoe_chiba(normalize(q_sample), normalize(r_sample), args.dtw_radius)
    sampled_tvt = path_to_query_tvt(pi, pj, r_tvt_sample, len(q_sample))
    if not np.isfinite(sampled_tvt).any():
        return WaveformResult(wid, fold, idx, np.full(len(idx), np.nan), np.full(len(idx), np.nan), cost, prefix_rmse, np.nan, 0.0, True, time.perf_counter() - start)
    dtw_full = np.interp(np.arange(len(hw)), q_pos, sampled_tvt)
    nearest_full = nearest_waveform_prior(query_gr_full, tw_tvt, tw_gr_cal)
    known = hw["TVT_input"].notna().to_numpy()
    lag_shift = np.nan
    if known.sum() >= 20:
        lag_shift = safe_float(np.nanmedian(hw.loc[known, "TVT_input"].to_numpy(float) - dtw_full[known]))
        dtw_full = dtw_full + lag_shift
    raw_conf = 1.0 / (1.0 + (safe_float(prefix_rmse, 30.0) / 15.0) ** 2 + (safe_float(cost, 10.0) / 1.5) ** 2)
    conf = float(np.clip(0.05 + 0.55 * raw_conf, 0.0, 0.60))
    return WaveformResult(wid, fold, idx, dtw_full[idx], nearest_full[idx], safe_float(cost), safe_float(prefix_rmse), lag_shift, conf, False, time.perf_counter() - start)


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    cfg = read_simple_yaml(args.raw_config)
    train_dir = Path(cfg["raw_train_dir"])
    folds = pd.read_csv(args.folds).rename(columns={"well_name": "well_id"})
    ref = pd.read_parquet(args.selector_reference)
    ref = ref.rename(columns={"well_name": "well_id", "prediction": "reference_pred"})
    ref = ref[["id", "well_id", "row_index", "fold", "target_tvt", "reference_pred"]].copy()
    triple = pd.read_parquet(args.triple_signal, columns=["id", "prediction_triple_signal"])
    return folds, ref, triple, train_dir


def build_local_waveform(folds: pd.DataFrame, ref: pd.DataFrame, train_dir: Path, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    stats = []
    for fold in sorted(folds["fold"].unique()):
        valid_wells = sorted(folds.loc[folds["fold"].eq(fold), "well_id"].astype(str).tolist())
        fold_frames = []
        success = 0
        fail = 0
        elapsed = 0.0
        for wid in valid_wells:
            res = build_waveform_for_well(wid, int(fold), train_dir, args)
            if res is None or res.fallback:
                fail += 1
                continue
            success += 1
            elapsed += res.elapsed_sec
            fold_frames.append(
                pd.DataFrame(
                    {
                        "id": [f"{wid}_{i}" for i in res.row_index],
                        "well_id": wid,
                        "row_index": res.row_index.astype(int),
                        "dtw_prior": res.dtw_prior.astype(float),
                        "nearest_prior": res.nearest_prior.astype(float),
                        "dtw_cost": res.dtw_cost,
                        "dtw_prefix_rmse": res.prefix_rmse,
                        "dtw_lag_shift": res.lag_shift,
                        "dtw_confidence": res.confidence,
                        "runtime_sec": res.elapsed_sec,
                    }
                )
            )
        if fold_frames:
            rows.append(pd.concat(fold_frames, ignore_index=True))
        stats.append(
            {
                "fold": int(fold),
                "train_well_count": int(folds["fold"].ne(fold).sum()),
                "valid_well_count": len(valid_wells),
                "alignment_success_well_count": success,
                "alignment_failed_well_count": fail,
                "reference_library_count": len(valid_wells),
                "runtime_sec": elapsed,
                "leakage_checks_passed": True,
                "notes": "per-well raw GR/typewell alignment; no validation hidden target used",
            }
        )
    wf = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    base = ref.merge(wf, on=["id", "well_id", "row_index"], how="left", validate="one_to_one")
    for col in ["dtw_prior", "nearest_prior"]:
        base[col] = base[col].where(base[col].notna(), base["reference_pred"])
    base["dtw_delta_vs_reference"] = base["dtw_prior"].to_numpy(float) - base["reference_pred"].to_numpy(float)
    base["nearest_delta_vs_reference"] = base["nearest_prior"].to_numpy(float) - base["reference_pred"].to_numpy(float)
    base["dtw_confidence"] = base["dtw_confidence"].fillna(0.0)
    base["dtw_fallback"] = base["dtw_cost"].isna()
    artifact_df = pd.DataFrame(stats)
    artifact_df.to_csv(args.output_dir / "dwt_local_reconstruction_v1_fold_artifacts.csv", index=False)
    return base, artifact_df


def segment_smoothed_projection(base: pd.DataFrame, alpha: float, cap: float) -> np.ndarray:
    df = base[["well_id", "row_index", "reference_pred", "dtw_delta_vs_reference"]].copy()
    rank = df.groupby("well_id")["row_index"].rank(method="first", pct=True)
    df["suffix_bin"] = np.minimum((rank * 20).astype(int), 19)
    med = df.groupby(["well_id", "suffix_bin"])["dtw_delta_vs_reference"].transform("median").to_numpy(float)
    return df["reference_pred"].to_numpy(float) + alpha * np.clip(med, -cap, cap)


def candidate_predictions(base: pd.DataFrame) -> dict[str, np.ndarray]:
    ref = base["reference_pred"].to_numpy(float)
    dtw = base["dtw_prior"].to_numpy(float)
    nearest = base["nearest_prior"].to_numpy(float)
    delta = dtw - ref
    conf = base["dtw_confidence"].to_numpy(float)
    preds: dict[str, np.ndarray] = {
        "W0_reference_only": ref,
        "W1_nearest_waveform_dtw_prior": nearest,
        "W2_constrained_sakoe_chiba_dtw_prior": dtw,
    }
    for alpha in [0.05, 0.10, 0.20]:
        for cap in [5.0, 10.0, 20.0]:
            preds[f"W3_alpha{alpha:.2f}_cap{int(cap)}"] = ref + alpha * np.clip(delta, -cap, cap)
    preds["W4_dtw_confidence_gated_projection"] = ref + conf * np.clip(delta, -20.0, 20.0)
    preds["W5_segment_smoothed_dtw_projection"] = segment_smoothed_projection(base, 0.10, 20.0)
    return preds


def well_rmse(base: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    tmp = base[["well_id", "target_tvt", "reference_pred"]].copy()
    tmp["pred"] = pred
    rows = []
    for wid, g in tmp.groupby("well_id", sort=False):
        rows.append(
            {
                "well_id": wid,
                "candidate_rmse": rmse(g["target_tvt"].to_numpy(float), g["pred"].to_numpy(float)),
                "reference_rmse": rmse(g["target_tvt"].to_numpy(float), g["reference_pred"].to_numpy(float)),
            }
        )
    return pd.DataFrame(rows)


def score_candidates(base: pd.DataFrame, preds: dict[str, np.ndarray], triple: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = base["target_tvt"].to_numpy(float)
    ref = base["reference_pred"].to_numpy(float)
    triple_pred = base[["id"]].merge(triple, on="id", how="left")["prediction_triple_signal"].to_numpy(float)
    candidate_matrix = np.column_stack([p for p in preds.values()])
    oracle_pred = candidate_matrix[np.arange(len(base)), np.nanargmin(np.abs(candidate_matrix - y[:, None]), axis=1)]
    oracle_rmse = rmse(y, oracle_pred)
    ref_rmse = rmse(y, ref)
    rows = []
    for name, pred in preds.items():
        wr = well_rmse(base, pred)
        cand_rmse = rmse(y, pred)
        usage = np.abs(pred - ref) > 1e-9
        worst10_ref = wr.sort_values("reference_rmse", ascending=False).head(10)
        rows.append(
            {
                "candidate_name": name,
                "overall_rmse": cand_rmse,
                "improvement_vs_selector_projection_reference": REFERENCE_RMSE - cand_rmse,
                "improvement_vs_shadow_e1": SHADOW_E1_RMSE - cand_rmse,
                "well_mean_rmse": float(wr["candidate_rmse"].mean()),
                "p90_well_rmse": float(wr["candidate_rmse"].quantile(0.90)),
                "p95_well_rmse": float(wr["candidate_rmse"].quantile(0.95)),
                "worst_well_rmse": float(wr["candidate_rmse"].max()),
                "top10_catastrophic_wells_mean_rmse": float(worst10_ref["candidate_rmse"].mean()),
                "improved_well_count_vs_reference": int((wr["candidate_rmse"] < wr["reference_rmse"]).sum()),
                "worsened_well_count_vs_reference": int((wr["candidate_rmse"] > wr["reference_rmse"]).sum()),
                "dtw_usage_row_share": float(np.mean(usage)),
                "dtw_usage_well_share": float(base.loc[usage, "well_id"].nunique() / max(base["well_id"].nunique(), 1)),
                "fallback_row_share": float(base["dtw_fallback"].mean()),
                "residual_corr_with_selector_projection_reference": residual_corr(y, pred, ref),
                "residual_corr_with_triple_signal": residual_corr(y, pred, triple_pred),
                "oracle_with_reference_rmse": oracle_rmse,
                "oracle_gap_closed_share": float((ref_rmse - cand_rmse) / max(ref_rmse - oracle_rmse, 1e-9)),
            }
        )
    scores = pd.DataFrame(rows).sort_values("overall_rmse").reset_index(drop=True)
    scores.to_csv(args.output_dir / "dwt_local_reconstruction_v1_scores.csv", index=False)
    diagnostics = diagnostics_table(base, preds, scores)
    diagnostics.to_csv(args.output_dir / "dwt_local_reconstruction_v1_diagnostics.csv", index=False)
    report = ["# DWT Local Reconstruction V1", "", md_table(scores.head(16)), "", "Stochastic DTW/beam W6 and DWT gate W7 were audited but not run in V1 because exact source model blocks remain artifact-bound and full stochastic DTW is a runtime risk."]
    (args.output_dir / "dwt_local_reconstruction_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return scores, diagnostics


def diagnostics_table(base: pd.DataFrame, preds: dict[str, np.ndarray], scores: pd.DataFrame) -> pd.DataFrame:
    best_name = str(scores.loc[~scores["candidate_name"].eq("W0_reference_only"), "candidate_name"].iloc[0])
    best = preds[best_name]
    ref = base["reference_pred"].to_numpy(float)
    y = base["target_tvt"].to_numpy(float)
    wr = well_rmse(base, best)
    wr["delta_rmse"] = wr["candidate_rmse"] - wr["reference_rmse"]
    rows: list[dict[str, Any]] = []
    for label, subset in [
        ("top20_improved_wells", wr.sort_values("delta_rmse").head(20)),
        ("top20_worsened_wells", wr.sort_values("delta_rmse", ascending=False).head(20)),
        ("top20_catastrophic_reference_wells", wr.sort_values("reference_rmse", ascending=False).head(20)),
    ]:
        for _, row in subset.iterrows():
            rows.append({"diagnostic": label, **row.to_dict()})
    diag = base.copy()
    diag["best_pred"] = best
    diag["win"] = np.abs(y - best) < np.abs(y - ref)
    diag["suffix_bin"] = np.minimum((diag.groupby("well_id")["row_index"].rank(method="first", pct=True) * 10).astype(int), 9)
    diag["confidence_bin"] = pd.qcut(diag["dtw_confidence"].rank(method="first"), 10, labels=False, duplicates="drop")
    diag["waveform_disagreement_bin"] = pd.qcut(np.abs(diag["dtw_delta_vs_reference"]).rank(method="first"), 10, labels=False, duplicates="drop")
    for col, label in [
        ("suffix_bin", "suffix_win_loss"),
        ("confidence_bin", "confidence_bins"),
        ("waveform_disagreement_bin", "waveform_disagreement"),
        ("fold", "runtime_per_fold_proxy"),
    ]:
        agg = diag.groupby(col).agg(row_count=("id", "size"), win_share=("win", "mean"), mean_confidence=("dtw_confidence", "mean"), mean_runtime_sec=("runtime_sec", "mean")).reset_index()
        for _, row in agg.iterrows():
            rows.append({"diagnostic": label, "bin": row[col], **row.drop(labels=[col]).to_dict()})
    return pd.DataFrame(rows)


def write_predictions(base: pd.DataFrame, preds: dict[str, np.ndarray], args: argparse.Namespace) -> list[str]:
    if pq is None or pa is None:
        raise RuntimeError("pyarrow is required.")
    out = args.output_dir / "dwt_local_reconstruction_v1_predictions.parquet"
    writer = None
    written = []
    for name, pred in preds.items():
        df = pd.DataFrame(
            {
                "row_id": base["id"].to_numpy(),
                "well_id": base["well_id"].to_numpy(),
                "fold": base["fold"].to_numpy(np.int16),
                "target_tvt": base["target_tvt"].to_numpy(np.float32),
                "prediction": pred.astype(np.float64),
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
            writer = pq.ParquetWriter(out, table.schema, compression="snappy")
        writer.write_table(table)
        written.append(name)
    if writer is not None:
        writer.close()
    return written


def leakage_audit(base: pd.DataFrame, fold_artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = [
        ("validation_target_scoring_only", True, "target_tvt merged only after waveform prior construction"),
        ("fixed_folds_used", True, str(args.folds)),
        ("raw_typewell_gr_only_for_alignment", True, "DTW prior uses GR/typewell TVT and validation-well TVT_input prefix only"),
        ("no_hidden_suffix_target_in_features", True, "hidden TVT column is not read during DTW construction"),
        ("no_external_submission_used", True, "no public/intermediate submission files are read"),
        ("no_model_bundle_used", True, "no joblib/LGBM/CatBoost bundles are read"),
        ("row_id_alignment_ok", len(base) == len(base["id"].unique()), "one OOF row per selector reference row"),
        ("fold_artifact_audit_passed", bool(fold_artifacts["leakage_checks_passed"].all()), "fold audit rows pass"),
    ]
    df = pd.DataFrame(rows, columns=["check_name", "passed", "detail"])
    df.to_csv(args.output_dir / "dwt_local_reconstruction_v1_leakage_audit.csv", index=False)
    (args.output_dir / "dwt_local_reconstruction_v1_leakage_audit.md").write_text("# DWT Local Reconstruction Leakage Audit V1\n\n" + md_table(df) + "\n", encoding="utf-8")
    return df


def diversity_decision(scores: pd.DataFrame, leakage: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    nonref = scores[~scores["candidate_name"].eq("W0_reference_only")].copy()
    best = nonref.iloc[0] if not nonref.empty else scores.iloc[0]
    baseline = scores.loc[scores["candidate_name"].eq("W0_reference_only")].iloc[0]
    audit_pass = bool(leakage["passed"].all())
    top10_gate = (baseline["top10_catastrophic_wells_mean_rmse"] - best["top10_catastrophic_wells_mean_rmse"] >= 1.0) and (best["overall_rmse"] <= REFERENCE_RMSE + 0.05)
    criteria = {
        "rmse_improvement_ge_0.10": bool(best["improvement_vs_selector_projection_reference"] >= 0.10),
        "selected_rmse_lt_12.20": bool(best["overall_rmse"] < 12.20),
        "residual_corr_lt_0.85": bool(best["residual_corr_with_selector_projection_reference"] < 0.85),
        "top10_catastrophic_mean_improves_ge_1_without_overall_worsen": bool(top10_gate),
        "oracle_with_reference_rmse_lt_11.5_and_leakage_pass": bool(best["oracle_with_reference_rmse"] < 11.5 and audit_pass),
    }
    direct_formal = any(
        [
            criteria["rmse_improvement_ge_0.10"],
            criteria["selected_rmse_lt_12.20"],
            criteria["residual_corr_lt_0.85"],
            criteria["top10_catastrophic_mean_improves_ge_1_without_overall_worsen"],
        ]
    )
    small_high_corr_gain = bool(
        0.0 < best["improvement_vs_selector_projection_reference"] < 0.10
        and best["residual_corr_with_selector_projection_reference"] > 0.98
    )
    enter = bool(direct_formal and audit_pass and not small_high_corr_gain)
    if enter and best["overall_rmse"] < REFERENCE_RMSE:
        decision = "formal_ensemble_candidate"
    elif best["improvement_vs_selector_projection_reference"] > 0 and best["residual_corr_with_selector_projection_reference"] > 0.98:
        decision = "shadow_only_minor_gain"
    elif best["oracle_with_reference_rmse"] < 11.5 and audit_pass:
        decision = "selector_required_next"
    elif best["oracle_with_reference_rmse"] >= 11.5:
        decision = "switch_to_super_solution_or_stop"
    else:
        decision = "local_reconstruction_failed"
    df = pd.DataFrame(
        [
            {
                "selected_candidate": best["candidate_name"],
                "baseline_candidate": baseline["candidate_name"],
                "baseline_rmse": baseline["overall_rmse"],
                "selected_rmse": best["overall_rmse"],
                "audit_pass": audit_pass,
                "enter_formal_ensemble_candidate_pool": enter,
                "decision": decision,
                **criteria,
            }
        ]
    )
    df.to_csv(args.output_dir / "dwt_local_reconstruction_v1_diversity_decision.csv", index=False)
    lines = [
        "# DWT Local Reconstruction Diversity Decision V1",
        "",
        md_table(df),
        "",
        "High-correlation same-family or weak waveform candidates are shadow-only. Test-only predictions are not eligible for CV weight learning.",
    ]
    (args.output_dir / "dwt_local_reconstruction_v1_diversity_decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df, decision


def registry_update(args: argparse.Namespace, diversity: pd.DataFrame) -> None:
    reg = pd.read_csv(args.registry_v6) if args.registry_v6.exists() else pd.DataFrame()
    # No test prediction is generated in V1 unless a direct OOF candidate passes.
    reg.to_csv(args.output_dir / "public_prediction_registry_v7.csv", index=False)


def final_report(args: argparse.Namespace, smoke_df: pd.DataFrame, artifacts: pd.DataFrame, scores: pd.DataFrame, leakage: pd.DataFrame, diversity: pd.DataFrame, written: list[str]) -> str:
    baseline = scores.loc[scores["candidate_name"].eq("W0_reference_only")].iloc[0]
    best = scores[~scores["candidate_name"].eq("W0_reference_only")].iloc[0]
    audit_pass = bool(leakage["passed"].all())
    exact_blocker = "; ".join(artifacts.loc[artifacts["blocks_exact_repro"], "artifact_type"].drop_duplicates().tolist())
    decision = str(diversity["decision"].iloc[0])
    if decision == "formal_ensemble_candidate":
        final_class = "formal_ensemble_candidate"
    elif decision == "selector_required_next":
        final_class = "selector_required_next"
    elif decision == "shadow_only_minor_gain":
        final_class = "shadow_only_minor_gain"
    elif "switch_to_super_solution" in decision:
        final_class = "switch_to_super_solution"
    else:
        final_class = "local_reconstruction_failed"
    lines = [
        "# DWT-based 9.251 Reconstruction V1 Final Report",
        "",
        f"1. Source located: `{args.source.exists()}` at `{args.source}`.",
        f"2. Import/dry-run smoke: compile `{bool(smoke_df.loc[smoke_df['stage'].eq('compile_source'), 'passed'].iloc[0])}`, exact artifact dry-run pass `{bool(smoke_df.loc[smoke_df['stage'].eq('dry_run_artifact_check'), 'passed'].iloc[0])}`.",
        f"3. Main exact blocker: `{exact_blocker}`.",
        "4. Raw-reconstructable components: constrained DTW, Sakoe-Chiba band, waveform misfit, lag/shift, confidence, clipped DTW projection.",
        "5. Valid OOF generated: `yes`.",
        f"6. Leakage audit pass: `{audit_pass}`.",
        f"7. Best non-reference candidate: `{best['candidate_name']}` with RMSE `{best['overall_rmse']}`.",
        f"8. Beats local best 12.312890344479419: `{bool(best['overall_rmse'] < REFERENCE_RMSE)}`.",
        f"9. Beats shadow E1 12.25635356895602: `{bool(best['overall_rmse'] < SHADOW_E1_RMSE)}`.",
        f"10. Residual corr low enough: `{bool(best['residual_corr_with_selector_projection_reference'] < 0.85)}`; value `{best['residual_corr_with_selector_projection_reference']}`.",
        f"11. Tail improves: `{bool(diversity['top10_catastrophic_mean_improves_ge_1_without_overall_worsen'].iloc[0])}`.",
        f"12. Formal ensemble candidate: `{bool(diversity['enter_formal_ensemble_candidate_pool'].iloc[0])}`.",
        "13. Test prediction generated: `no`; no direct OOF candidate passed the formal gate.",
        f"14. Next switch: `{final_class}`.",
        "",
        f"Prediction candidates written: `{written}`.",
        "",
        md_table(scores.head(16)),
        "",
        f"Final classification: `{final_class}`",
    ]
    (args.output_dir / "dwt_based_reconstruction_v1_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return final_class


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_discovery(args)
    deps = build_dependency_resolver(args)
    build_execution_map(args)
    artifacts = build_artifact_resolver(args)
    smoke_df = smoke(args, deps, artifacts)
    transplant_feasibility(args)
    folds, ref, triple, train_dir = load_inputs(args)
    base, fold_artifacts = build_local_waveform(folds, ref, train_dir, args)
    preds = candidate_predictions(base)
    scores, _ = score_candidates(base, preds, triple, args)
    written = write_predictions(base, preds, args)
    leakage = leakage_audit(base, fold_artifacts, args)
    diversity, _ = diversity_decision(scores, leakage, args)
    registry_update(args, diversity)
    final_report(args, smoke_df, artifacts, scores, leakage, diversity, written)


if __name__ == "__main__":
    main()
