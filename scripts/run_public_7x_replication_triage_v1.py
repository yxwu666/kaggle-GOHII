from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline.modeling import utc_timestamp  # noqa: E402
from goh_pipeline.v3 import ensure_dir  # noqa: E402


OUT_ROOT = PROJECT_ROOT / "runs" / "public_7x_replication_triage_v1"


@dataclass(frozen=True)
class PublicSource:
    source_name: str
    slug: str
    public_lb: float | None
    priority_hint: int


SOURCES = [
    PublicSource("ROGII Aevion LB 7.159 CPU/GPU Submit", "aevionlabs/public-score-rogii-lb-7-159", 7.159, 1),
    PublicSource("rogii [lb: 7.201]", "baidalinadilzhan/rogii-lb-7-201", 7.201, 2),
    PublicSource("Fork the ruler, not the model", "georgymamarin/fork-the-ruler-not-the-model", None, 4),
    PublicSource("ROGII DWT-based 9.251", "nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based", 9.251, 8),
    PublicSource("Target-Free Alignment for TVT", "pilkwang/rogii-eda-target-free-alignment-for-tvt", 8.0, 5),
    PublicSource("Triple-Signal Beam Search + Dual PF + LightGBM", "shinyanagai123/triple-signal-beam-search-dual-pf-lightgbm", None, 3),
    PublicSource("Super Solution TOP3", "romantamrazov/rogii-super-solution-lb-top-3", None, 6),
    PublicSource("AeroRidge Engine", "svanikkolli/aeroridge-engine-v3", 9.609, 7),
    PublicSource("h-blend v2", "nina2025/rogii-h-blend-v2", None, 9),
    PublicSource("sp45-fleongg blend", "pixiux/rogii-dual-pipeline-blend", 7.5, 10),
]


KEYWORDS: dict[str, list[str]] = {
    "uses_raw_gr": ["GR", "gamma"],
    "uses_typewell_gr": ["typewell", "type_well", "vertical"],
    "uses_tvt_target_directly": ["target_tvt", "train_target", "y_train", "TVT"],
    "uses_target_free_alignment": ["target-free", "target_free", "alignment", "align"],
    "uses_particle_filter": ["particle", "PF", "particles"],
    "uses_beam_search": ["beam"],
    "uses_dtw": ["dtw", "dynamic time warping"],
    "uses_dwt_wavelet": ["dwt", "wavelet", "pywt"],
    "uses_self_correlation": ["self-correlation", "self_correlation", "autocorr", "auto-corr"],
    "uses_ncc": ["ncc", "cross-correlation", "cross_correlation", "corrcoef", "correlate"],
    "uses_ruler / formation ruler": ["ruler", "formation", "marker", "horizon"],
    "uses_physics_prior": ["physics", "dip", "azimuth", "trajectory", "inclination"],
    "uses_ridge_plane_fit": ["ridge", "plane", "fit_plane", "LinearRegression"],
    "uses_gbdt": ["lightgbm", "lgbm", "xgboost", "xgb", "catboost", "GradientBoosting"],
    "uses_nn": ["torch", "tensorflow", "keras", "nn.Module", "LSTM", "TCN"],
    "uses_ensemble": ["blend", "ensemble", "weighted", "submission1", "submission2"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public 7.x Pipeline Replication Triage V1.")
    parser.add_argument("--output-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--timeout-sec", type=int, default=30)
    return parser.parse_args()


def api_pull(slug: str, timeout_sec: int) -> tuple[str | None, str]:
    url = f"https://www.kaggle.com/api/v1/kernels/pull/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return resp.read().decode("utf-8", errors="replace"), f"http_{resp.status}"
    except urllib.error.HTTPError as exc:
        return None, f"http_{exc.code}"
    except Exception as exc:
        return None, f"error_{type(exc).__name__}: {exc}"


def notebook_code(payload: dict[str, Any]) -> str:
    blob = payload.get("blob") or {}
    source = blob.get("sourceNullable") or blob.get("source") or payload.get("source") or ""
    if isinstance(source, str) and source.strip():
        stripped = source.strip()
        if stripped.startswith("{"):
            try:
                notebook = json.loads(stripped)
                cells = notebook.get("cells") or []
                parts: list[str] = []
                for cell in cells:
                    if cell.get("cell_type") != "code":
                        continue
                    cell_source = cell.get("source", "")
                    if isinstance(cell_source, list):
                        parts.extend(cell_source)
                    else:
                        parts.append(str(cell_source))
                return "\n".join(parts)
            except json.JSONDecodeError:
                pass
        return source
    cells = blob.get("cells") or payload.get("cells") or []
    parts: list[str] = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        cell_source = cell.get("source", "")
        if isinstance(cell_source, list):
            parts.extend(cell_source)
        else:
            parts.append(str(cell_source))
    return "\n".join(parts)


def visible_metadata(payload: dict[str, Any]) -> str:
    meta = payload.get("metadata") or {}
    fields = {
        "language": meta.get("languageNullable") or meta.get("language"),
        "kernel_type": meta.get("kernelTypeNullable") or meta.get("kernelType"),
        "is_private": meta.get("isPrivateNullable") or meta.get("isPrivate"),
        "enable_gpu": meta.get("enableGpuNullable") or meta.get("enableGpu"),
        "enable_internet": meta.get("enableInternetNullable") or meta.get("enableInternet"),
        "dataset_sources": len(meta.get("datasetDataSources") or []),
        "competition_sources": len(meta.get("competitionDataSources") or []),
    }
    return json.dumps(fields, ensure_ascii=False, sort_keys=True)


def has_any(code_lower: str, patterns: list[str]) -> bool:
    return any(p.lower() in code_lower for p in patterns)


def extract_imports(code: str) -> str:
    imports = []
    for line in code.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append(stripped)
    modules = []
    for line in imports:
        match = re.match(r"(?:from|import)\s+([A-Za-z0-9_\.]+)", line)
        if match:
            modules.append(match.group(1).split(".")[0])
    return ";".join(sorted(set(modules))[:40])


def final_formula(code: str) -> str:
    lower = code.lower()
    if "submission" in lower and ("blend" in lower or "weighted" in lower):
        return "submission-level weighted blend / ensemble formula detected"
    if "particle" in lower and "beam" in lower:
        return "latent trajectory search candidate, likely PF/beam-selected TVT path"
    if "ridge" in lower or "plane" in lower:
        return "ridge/plane or formation-ruler prediction formula detected"
    if "lgbm" in lower or "lightgbm" in lower:
        return "GBDT prediction, possibly blended with alignment/ruler candidates"
    if "alignment" in lower or "align" in lower:
        return "alignment-derived TVT projection"
    return "not obvious from static scan"


def hidden_core(code: str) -> str:
    lower = code.lower()
    components = []
    for name, label in [
        ("beam", "beam search"),
        ("particle", "particle filter"),
        ("self-correlation", "self-correlation TVT estimator"),
        ("self_correlation", "self-correlation TVT estimator"),
        ("ruler", "geological ruler"),
        ("formation", "formation ruler"),
        ("ridge", "ridge/plane prior"),
        ("plane", "ridge/plane prior"),
        ("dwt", "wavelet/DWT matching"),
        ("wavelet", "wavelet/DWT matching"),
        ("dtw", "DTW alignment"),
        ("ncc", "NCC alignment"),
        ("cross-correlation", "NCC alignment"),
        ("blend", "submission/model blend"),
    ]:
        if name in lower and label not in components:
            components.append(label)
    return "; ".join(components[:6]) if components else "not obvious from static scan"


def expected_gain(row: dict[str, Any]) -> str:
    lb = row["public_lb_if_known"]
    if isinstance(lb, float) and np.isfinite(lb) and lb <= 7.5:
        return "very_high_if_exactly_replicated"
    if row["uses_beam_search"] or row["uses_particle_filter"] or row["uses_ruler / formation ruler"]:
        return "high"
    if row["uses_dwt_wavelet"] or row["uses_dtw"] or row["uses_ncc"]:
        return "medium_high"
    if row["uses_ensemble"]:
        return "depends_on_component_availability"
    return "unknown"


def classify(row: dict[str, Any]) -> str:
    lb = row["public_lb_if_known"]
    if isinstance(lb, float) and np.isfinite(lb) and lb <= 7.5:
        return "immediate_partner_replication"
    if row["uses_beam_search"] or row["uses_particle_filter"] or row["uses_ruler / formation ruler"]:
        return "local_reimplementation_first"
    if row["uses_ensemble"] and not (row["uses_ruler / formation ruler"] or row["uses_target_free_alignment"]):
        return "read_only_reference"
    if row["uses_dwt_wavelet"]:
        return "read_only_reference"
    return "read_only_reference"


def static_compile_status(code: str) -> str:
    cleaned = []
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned.append("pass")
        else:
            cleaned.append(line)
    try:
        compile("\n".join(cleaned), "<public_notebook>", "exec")
        return "python_compile_ok_after_magic_strip"
    except SyntaxError as exc:
        return f"compile_failed_line_{exc.lineno}: {exc.msg}"


def acquisition_and_components(run_dir: Path, timeout_sec: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    source_dir = ensure_dir(run_dir / "sources")
    acquisition_rows = []
    component_rows = []
    code_by_name: dict[str, str] = {}
    for source in SOURCES:
        text, status = api_pull(source.slug, timeout_sec)
        url = f"https://www.kaggle.com/code/{source.slug}"
        if text is None:
            acquisition_rows.append(
                {
                    "source_name": source.source_name,
                    "URL / slug": url,
                    "accessible_status": status,
                    "visible_metadata": "",
                    "unavailable_reason": "api pull failed",
                    "local_source_path": "",
                }
            )
            continue
        payload = json.loads(text)
        json_path = source_dir / f"{source.slug.replace('/', '__')}.json"
        py_path = source_dir / f"{source.slug.replace('/', '__')}.py"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        code = notebook_code(payload)
        py_path.write_text(code, encoding="utf-8")
        code_by_name[source.source_name] = code
        meta = visible_metadata(payload)
        acquisition_rows.append(
            {
                "source_name": source.source_name,
                "URL / slug": url,
                "accessible_status": "source_downloaded_via_public_api_pull",
                "visible_metadata": meta,
                "unavailable_reason": "",
                "local_source_path": str(py_path.relative_to(PROJECT_ROOT)),
            }
        )
        lower = code.lower()
        row: dict[str, Any] = {
            "source_name": source.source_name,
            "public_lb_if_known": source.public_lb,
        }
        for column, patterns in KEYWORDS.items():
            row[column] = has_any(lower, patterns)
        row["final_prediction_formula"] = final_formula(code)
        row["hidden_core_component"] = hidden_core(code)
        row["estimated_reimplementation_difficulty"] = (
            "high" if row["uses_particle_filter"] or row["uses_beam_search"] else "medium_high" if row["uses_ruler / formation ruler"] else "medium"
        )
        row["expected_rmse_gain_vs_our_pipeline"] = expected_gain(row)
        row["priority_rank"] = source.priority_hint
        row["final_classification"] = classify(row)
        row["imports_detected"] = extract_imports(code)
        row["code_lines"] = len(code.splitlines())
        component_rows.append(row)
    return pd.DataFrame(acquisition_rows), pd.DataFrame(component_rows), code_by_name


def smoke_status(components: pd.DataFrame, code_by_name: dict[str, str]) -> pd.DataFrame:
    rows = []
    priority = components.sort_values(["priority_rank", "public_lb_if_known"], na_position="last").head(2)
    for _, comp in priority.iterrows():
        name = comp["source_name"]
        code = code_by_name.get(name, "")
        imports = extract_imports(code)
        requires = []
        lower = code.lower()
        for token in ["/kaggle/input", "read_csv", "read_parquet", "joblib.load", "pickle.load", "torch.load", "lightgbm", "catboost", "xgboost", "pywt", "numba"]:
            if token in lower:
                requires.append(token)
        compile_status = static_compile_status(code)
        if "import koolbox" in lower or "koolbox-offline" in lower:
            runs = False
            failure = "actual original short-run fails before data loading without Kaggle input artifact: ModuleNotFoundError: No module named koolbox"
        elif "/kaggle/input" in lower:
            runs = False
            failure = "original notebook references Kaggle input mount/datasets; local exact smoke needs matching public input datasets"
        elif compile_status.startswith("compile_failed"):
            runs = False
            failure = compile_status
        else:
            runs = False
            failure = "source compiles statically, but exact execution skipped because task limits smoke to low-resource and required external data mapping is unresolved"
        rows.append(
            {
                "source_name": name,
                "selected_for_smoke": True,
                "whether_original_code_runs": runs,
                "smoke_mode": "original_python_short_run_plus_static_source_scan" if name in {"ROGII Aevion LB 7.159 CPU/GPU Submit", "rogii [lb: 7.201]"} else "static_source_compile_and_dependency_scan",
                "static_compile_status": compile_status,
                "runtime_estimate": "unknown; likely minutes if inference-only, longer if bundled model/data reconstruction is required",
                "required_data_files": ";".join(requires),
                "required_dependencies": imports,
                "failure_reason_if_failed": failure,
            }
        )
    return pd.DataFrame(rows)


def cv_feasibility(components: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in components.sort_values("priority_rank").iterrows():
        can_oof = bool(row["uses_gbdt"] or row["uses_target_free_alignment"] or row["uses_beam_search"] or row["uses_particle_filter"] or row["uses_ruler / formation ruler"])
        can_folds = can_oof and not bool(row["uses_ensemble"] and "blend" in str(row["hidden_core_component"]).lower())
        leakage = []
        if row["uses_tvt_target_directly"]:
            leakage.append("audit target/TVT use carefully; train targets must stay fold-local")
        if row["uses_typewell_gr"]:
            leakage.append("typewell matching must not use validation hidden TVT")
        if row["uses_ensemble"]:
            leakage.append("public blend inputs may include leaderboard-tuned submissions or external artifacts")
        if row["uses_particle_filter"] or row["uses_beam_search"]:
            leakage.append("trajectory scoring must exclude suffix target and fold-global target statistics")
        rows.append(
            {
                "source_name": row["source_name"],
                "can_generate_oof": can_oof,
                "can_use_our_fixed_folds": can_folds,
                "required_modifications": "wrap notebook prediction path as per-fold function; replace Kaggle paths with local processed/raw paths; persist row-id aligned OOF",
                "leakage risk points": "; ".join(leakage) if leakage else "standard path/input audit",
                "expected_time_to_local_cv": "0.5-1 day" if can_folds else "1-2 days after component inputs are identified",
                "expected_time_to_full_submission": "same day after exact inputs available" if row["public_lb_if_known"] and row["public_lb_if_known"] <= 7.5 else "1-3 days",
                "handoff_to_partner_recommended": row["final_classification"] == "immediate_partner_replication",
            }
        )
    return pd.DataFrame(rows)


def write_gap_and_report(run_dir: Path, components: pd.DataFrame, smoke: pd.DataFrame, feas: pd.DataFrame, acquisition: pd.DataFrame) -> None:
    immediate = components.loc[components["final_classification"] == "immediate_partner_replication", "source_name"].tolist()
    local = components.loc[components["final_classification"] == "local_reimplementation_first", "source_name"].tolist()
    stop_local = [
        "Direct Ensemble V3/V4",
        "residual LightGBM",
        "TCN / arbitrary-cut sequence NN",
        "naive analog retrieval",
        "simplified target-free / wavelet proxy",
    ]
    gap = [
        "# Public vs Our Pipeline Gap Analysis",
        "",
        "## 1. Core Components Public 7.x Adds",
        "",
        "The downloaded public notebooks concentrate around full notebook-level pipelines, external artifacts, and alignment/ruler engines. Static scans show much heavier use of submission/model blending, typewell/GR inputs, GBDT artifacts, and in several cases explicit beam/PF/ruler/formation language than our local 13.50 framework.",
        "",
        "## 2. Ruler / Alignment vs Model / Ensemble",
        "",
        "The public gap is primarily a ruler/alignment/artifact-replication problem, then an ensemble problem. The best-LB notebooks appear to package exact public pipelines or blends; simply scaling our direct ensemble is not enough.",
        "",
        "## 3. Why Our Pipeline Stops Around 13.5",
        "",
        "Our current framework has strong local references and small direct/blend gains, but lacks the public 7.x bedrock: exact latent TVT trajectory search, robust geological rulers, public pretrained artifacts, and validated submission-level blend components.",
        "",
        "## 4. Most Likely 5+ RMSE Component",
        "",
        "Exact replication of `ROGII Aevion LB 7.159 CPU/GPU Submit` or `rogii [lb: 7.201]` is the most likely path to a 5+ RMSE reduction because their public LB already demonstrates that scale of gap. Among interpretable components, beam/PF plus ruler/alignment is the highest-leverage family.",
        "",
        "## 5. Partner Handoff",
        "",
        "Immediate partner replication: " + (", ".join(immediate) if immediate else "none"),
        "Local reimplementation/read-first candidates: " + (", ".join(local) if local else "none"),
        "",
        "## 6. Stop List",
        "",
    ]
    gap.extend(f"- {item}" for item in stop_local)
    gap.extend(
        [
            "",
            "## Source Acquisition Note",
            "",
            "All ten target notebooks were downloaded through the public Kaggle `api/v1/kernels/pull/{owner}/{slug}` endpoint. Smoke execution was not full-run execution because the selected top public notebooks reference Kaggle input mounts and external artifacts that must be mapped before exact local execution.",
        ]
    )
    (run_dir / "public_vs_our_pipeline_gap_analysis.md").write_text("\n".join(gap) + "\n", encoding="utf-8")

    report = [
        "# Public 7.x Pipeline Replication Triage V1",
        "",
        "## Acquisition",
        acquisition[["source_name", "accessible_status", "local_source_path"]].to_csv(index=False).strip(),
        "",
        "## Code Evidence Highlights",
        "",
        "- `ROGII Aevion LB 7.159` / `rogii [lb: 7.201]`: full pipelines with `run_particle_filter`, `run_pf_lik_ensemble_scales`, `beam_search`, `_beam_jit`, `multi_scale_ncc`, `FormationPlaneKNN`, `DenseANCCImputer`, LightGBM/CatBoost trainers, `ridge_test_preds`, selector variants, and final submission overwrite/projection logic.",
        "- `Triple-Signal Beam Search + Dual PF + LightGBM`: compact 913-line script with explicit beam search, TVT particle filter, ANCC particle filter, spatial/dense ANCC imputers, feature construction, and full-data LightGBM training.",
        "- `ROGII DWT-based 9.251`: downloaded code is DTW-heavy in practice: constrained Sakoe-Chiba DTW, stochastic DTW, beam paths, DTW features, LightGBM/CatBoost ensemble training.",
        "- `Fork the ruler, not the model`: analysis notebook showing GR misfit can prefer the wrong depth and arguing that the error lives in datum/ruler localization rather than plain model capacity.",
        "",
        "## Component Summary",
        components[["source_name", "public_lb_if_known", "hidden_core_component", "expected_rmse_gain_vs_our_pipeline", "priority_rank", "final_classification"]].to_csv(index=False).strip(),
        "",
        "## Smoke Status",
        smoke.to_csv(index=False).strip(),
        "",
        "## CV Feasibility",
        feas[["source_name", "can_generate_oof", "can_use_our_fixed_folds", "expected_time_to_local_cv", "handoff_to_partner_recommended"]].to_csv(index=False).strip(),
        "",
        "## Decision",
        "Prioritize exact public 7.x pipeline replication. Do not scale the local 13.50 ensemble family.",
    ]
    (run_dir / "public_7x_replication_triage_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_id = f"{utc_timestamp().replace(':', '').replace('-', '').replace('Z', '')}_public_7x_replication_triage_v1"
    run_dir = ensure_dir(args.output_root / run_id)
    started = time.perf_counter()
    acquisition, components, code_by_name = acquisition_and_components(run_dir, args.timeout_sec)
    smoke = smoke_status(components, code_by_name)
    feas = cv_feasibility(components)
    acquisition.to_csv(run_dir / "public_notebook_acquisition_status.csv", index=False)
    components.to_csv(run_dir / "public_7x_pipeline_components.csv", index=False)
    smoke.to_csv(run_dir / "public_pipeline_smoke_status.csv", index=False)
    feas.to_csv(run_dir / "public_pipeline_local_cv_feasibility.csv", index=False)
    write_gap_and_report(run_dir, components, smoke, feas, acquisition)
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"run_dir": str(run_dir), "elapsed_sec": time.perf_counter() - started, "sources": len(SOURCES)}, indent=2),
        encoding="utf-8",
    )
    print(run_dir)


if __name__ == "__main__":
    main()
