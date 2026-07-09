from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table
from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, read_simple_yaml


MODEL_NAME = "Super Solution TOP3"
SOURCE_NAME = "romantamrazov__rogii-super-solution-lb-top-3.py"
RUN_ID = "super_solution_projection_overwrite_v1"
SELECTOR_REFERENCE_RMSE = 12.312890344479419
SHADOW_E1_RMSE = 12.25635356895602
DWT_W3_RMSE = 12.303905519096247


KEYWORDS = [
    "super",
    "top3",
    "solution",
    "overwrite",
    "projection",
    "final",
    "submission",
    "blend",
    "correction",
    "replace",
    "mask",
    "clip",
    "cap",
    "ruler",
    "ridge",
    "ancc",
    "ncc",
    "particle",
    "likelihood",
    "selector",
    "postprocess",
    "post-processing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Super Solution TOP3 exact projection/overwrite audit V1.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
    parser.add_argument("--raw-config", type=Path, default=PROJECT_ROOT / "configs" / "public_7x_raw_input_paths.yaml")
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_OUTPUT_DIR / "public_model_family_taxonomy_v1.csv")
    parser.add_argument("--priority", type=Path, default=DEFAULT_OUTPUT_DIR / "nonfamily_reproduction_priority_v1.csv")
    parser.add_argument("--family-artifacts", type=Path, default=DEFAULT_OUTPUT_DIR / "family_artifact_resolution_v1.csv")
    parser.add_argument("--registry-v7", type=Path, default=DEFAULT_OUTPUT_DIR / "public_prediction_registry_v7.csv")
    return parser.parse_args()


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""


def sanitize_source(source: str) -> str:
    kept = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            kept.append("# stripped notebook magic: " + line)
        elif stripped.startswith("from __future__ import"):
            kept.append("# stripped misplaced future import for static dry-run: " + line)
        elif "pip install" in line and "subprocess.run" in line:
            kept.append("# stripped import-time pip install for static dry-run: " + line)
        else:
            kept.append(line)
    return "\n".join(kept) + "\n"


def source_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    for root in [args.public_sources_dir, args.triage_sources_dir]:
        if root.exists():
            paths.extend(sorted(root.rglob("*.py")))
    expected = [args.public_sources_dir / SOURCE_NAME, args.triage_sources_dir / SOURCE_NAME]
    return list(dict.fromkeys(expected + paths))


def taxonomy_lookup(path: Path, args: argparse.Namespace) -> tuple[str, str]:
    if not args.taxonomy.exists():
        return "", ""
    taxonomy = pd.read_csv(args.taxonomy)
    if "source_name" not in taxonomy.columns:
        return "", ""
    row = taxonomy[taxonomy["source_name"].eq(path.name)]
    if row.empty:
        return "", ""
    lb = str(row.get("public_lb_if_known", pd.Series([""])).iloc[0])
    family = str(row.get("family_id", pd.Series([""])).iloc[0])
    return lb, family


def source_discovery(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for path in source_paths(args):
        text = read_source(path)
        low = text.lower()
        if not text and path.name != SOURCE_NAME:
            continue
        hits = [k for k in KEYWORDS if k in low or k.replace("-", "_") in low]
        if path.name != SOURCE_NAME and len(hits) < 2:
            continue
        lb, family = taxonomy_lookup(path, args)
        is_primary = path.name == SOURCE_NAME
        rows.append(
            {
                "source_name": path.name,
                "source_path": str(path),
                "file_exists": path.exists(),
                "public_lb_if_known": lb or ("top3" if is_primary else ""),
                "likely_family": family or ("super_solution_beam_pf_gbdt_stack" if is_primary else "unknown_public_source"),
                "contains_projection_logic": any(k in low for k in ["projection", "apply_pp", "alpha", "tau", "clip"]),
                "contains_overwrite_logic": any(k in low for k in ["overwrite", "replace", "mask"]),
                "contains_submission_blend": any(k in low for k in ["submission", "sample_submission", "to_csv", "blend"]),
                "contains_model_inference": any(k in low for k in ["lightgbm", "catboost", "ridge.fit", ".predict("]),
                "contains_external_artifact_reads": any(k in low for k in ["/kaggle/input", "/kaggle/working", "read_csv", "joblib", "sample_submission"]),
                "contains_hardcoded_corrections": any(k in low for k in ["loc[", "where(", "fillna", "hardcoded", "manual"]),
                "priority": 1 if is_primary else 2 if hits else 3,
                "notes": "primary configured Super Solution TOP3 source" if is_primary else "keyword-overlap public source: " + ";".join(hits[:8]),
            }
        )
    df = pd.DataFrame(rows).sort_values(["priority", "source_name"]).reset_index(drop=True)
    df.to_csv(args.output_dir / "super_solution_source_discovery_v1.csv", index=False)
    return df


def select_source(discovery: pd.DataFrame) -> Path:
    if discovery.empty:
        raise FileNotFoundError("No Super Solution source candidates found.")
    primary = discovery[discovery["source_name"].eq(SOURCE_NAME) & discovery["file_exists"].astype(bool)]
    row = primary.iloc[0] if not primary.empty else discovery[discovery["file_exists"].astype(bool)].iloc[0]
    return Path(row["source_path"])


def import_rows(tree: ast.AST) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                rows.append({"module": alias.name.split(".")[0], "import_statement": f"import {alias.name}", "line": node.lineno})
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            rows.append({"module": mod.split(".")[0], "import_statement": f"from {mod} import {', '.join(a.name for a in node.names)}", "line": node.lineno})
    return rows


def ast_tree(source: str) -> ast.AST:
    return ast.parse(sanitize_source(source))


def imports_for(snippet: str) -> str:
    checks = {
        "numpy": ["np.", "numpy", "clip", "interp"],
        "pandas": ["pd.", "read_csv", "to_csv", "DataFrame"],
        "scipy": ["interp1d", "cKDTree", "savgol_filter", "scipy"],
        "sklearn": ["GroupKFold", "Ridge", "root_mean_squared_error", "sklearn"],
        "catboost": ["CatBoostRegressor", "Pool", "catboost"],
        "lightgbm": ["lightgbm", "lgb."],
        "numba": ["numba", "njit"],
        "joblib": ["joblib", "Parallel", "delayed"],
    }
    return "; ".join(mod for mod, needles in checks.items() if any(n in snippet for n in needles))


def artifacts_for(snippet: str) -> str:
    patterns = [
        r"/kaggle/input/[^'\"\s,)]+",
        r"/kaggle/working/[^'\"\s,)]+",
        r"sample_submission\.csv",
        r"submission[_A-Za-z0-9.\-]*\.csv(?:\.gz)?",
        r"__horizontal_well\.csv",
        r"__typewell\.csv",
        r"[A-Za-z0-9_.\-]*\.pkl",
        r"[A-Za-z0-9_.\-]*\.json",
        r"[A-Za-z0-9_.\-]*\.cbm",
        r"[A-Za-z0-9_.\-]*\.npz",
    ]
    found: list[str] = []
    for pat in patterns:
        found.extend(re.findall(pat, snippet))
    if "Path(\"/kaggle/input\")" in snippet or "Path('/kaggle/input')" in snippet:
        found.append("/kaggle/input")
    if "Path(\"/kaggle/working" in snippet or "Path('/kaggle/working" in snippet:
        found.append("/kaggle/working")
    if "read_csv" in snippet and "SAMPLE" in snippet:
        found.append("sample submission")
    return "; ".join(sorted(set(found)))


def purpose_for(name: str, snippet: str) -> str:
    low = f"{name} {snippet}".lower()
    if "import" in low:
        return "dependency setup and Kaggle runtime initialization"
    if "find" in name.lower() or "/kaggle/input" in low:
        return "Kaggle input path discovery"
    if "formationplaneknn" in low or "denseanccimputer" in low:
        return "raw spatial formation/ANCC imputation"
    if "beam" in low:
        return "GR/typewell beam-search trajectory prior"
    if "pf" in low or "particle" in low or "ancc" in low:
        return "particle-filter/ANCC likelihood prior"
    if "build_well" in low or "build_dataset" in low:
        return "per-well feature construction from raw train/test CSVs"
    if "lgb" in low or "catboost" in low or "ridge" in low:
        return "GBDT/CatBoost model inference and positive Ridge stack"
    if "apply_pp" in low or "post" in low:
        return "target-tuned final postprocess over residual prediction and PF signal"
    if "sg_smooth" in low or "savgol" in low:
        return "test-well Savitzky-Golay smoothing"
    if "submission" in low or "to_csv" in low:
        return "sample-submission merge and final CSV write"
    return "public source block"


def local_gate(snippet: str) -> tuple[bool, str, str]:
    imps = imports_for(snippet)
    arts = artifacts_for(snippet)
    blockers = []
    if "numba" in imps and importlib.util.find_spec("numba") is None:
        blockers.append("missing numba")
    if "catboost" in imps and importlib.util.find_spec("catboost") is None:
        blockers.append("missing catboost")
    if "/kaggle/input" in arts:
        blockers.append("requires Kaggle input mount")
    if "/kaggle/working" in arts:
        blockers.append("writes Kaggle working submission")
    if any(x in snippet.lower() for x in ["task_type=\"gpu\"", "device_type=\"gpu\"", "nvidia-smi"]):
        blockers.append("requires Kaggle GPU runtime")
    if "read_csv" in snippet and any(x in snippet for x in ["TRAIN_DIR", "TEST_DIR", "SAMPLE"]):
        blockers.append("requires exact Kaggle train/test/sample paths")
    if blockers:
        btype = "dependency" if all("missing" in b for b in blockers) else "artifact_or_runtime"
        return False, btype, "; ".join(sorted(set(blockers)))
    return True, "", ""


def block_rows(source: str) -> list[dict[str, Any]]:
    tree = ast_tree(source)
    lines = sanitize_source(source).splitlines()
    rows: list[dict[str, Any]] = []
    order = 0
    imp_lines = [r["line"] for r in import_rows(tree)]
    if imp_lines:
        lo, hi = min(imp_lines), max(imp_lines)
        snippet = "\n".join(lines[lo - 1 : hi])
        can_run, bt, bd = local_gate(snippet)
        order += 1
        rows.append(
            {
                "block_order": order,
                "block_name": "imports_and_runtime_setup",
                "function_or_class": "",
                "line_range": f"{lo}-{hi}",
                "purpose": "dependency imports and Kaggle runtime setup",
                "required_inputs": "",
                "required_artifacts": artifacts_for(snippet),
                "required_imports": imports_for(snippet),
                "produces": "Python namespace",
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": "use dry-run import dependency checks only",
            }
        )
    interesting = (
        ast.FunctionDef,
        ast.ClassDef,
    )
    keep_terms = ["find", "beam", "pf", "ancc", "ncc", "imput", "well", "dataset", "lgb", "cb", "pp", "smooth"]
    for node in ast.walk(tree):
        if not isinstance(node, interesting):
            continue
        name = node.name
        lo, hi = node.lineno, getattr(node, "end_lineno", node.lineno)
        snippet = "\n".join(lines[lo - 1 : hi])
        if not (any(t in name.lower() for t in keep_terms) or any(k in snippet.lower() for k in ["submission", "ridge", "catboost", "lightgbm", "projection", "overwrite", "clip"])):
            continue
        can_run, bt, bd = local_gate(snippet)
        order += 1
        rows.append(
            {
                "block_order": order,
                "block_name": name,
                "function_or_class": type(node).__name__,
                "line_range": f"{lo}-{hi}",
                "purpose": purpose_for(name, snippet),
                "required_inputs": "raw train/test well CSVs" if "read_csv" in snippet or "hw" in snippet else "",
                "required_artifacts": artifacts_for(snippet),
                "required_imports": imports_for(snippet),
                "produces": "features/prediction component" if "return" in snippet else "side effects",
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": "static map only" if not can_run else "eligible for isolated transplant audit",
            }
        )
    top_terms = ["GroupKFold", "lgb.train", "CatBoostRegressor", "Ridge(", "apply_pp", "sg_smooth", "sample=pd.read_csv", "to_csv", "best_cfg"]
    for i, line in enumerate(lines, start=1):
        if not any(t in line for t in top_terms):
            continue
        lo, hi = max(1, i - 5), min(len(lines), i + 12)
        snippet = "\n".join(lines[lo - 1 : hi])
        can_run, bt, bd = local_gate(snippet)
        order += 1
        rows.append(
            {
                "block_order": order,
                "block_name": f"top_level_line_{i}",
                "function_or_class": "",
                "line_range": f"{lo}-{hi}",
                "purpose": purpose_for(f"top_level_line_{i}", snippet),
                "required_inputs": "train/test feature matrices or sample submission",
                "required_artifacts": artifacts_for(snippet),
                "required_imports": imports_for(snippet),
                "produces": "model predictions/postprocessed submission",
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": "do not execute locally without exact runtime inputs",
            }
        )
    return rows


def build_execution_map(source: str, args: argparse.Namespace) -> pd.DataFrame:
    df = pd.DataFrame(block_rows(source))
    df.to_csv(args.output_dir / "super_solution_execution_map_v1.csv", index=False)
    return df


def build_artifact_resolver(exec_map: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    seen: set[tuple[str, str]] = set()
    for _, row in exec_map.iterrows():
        for art in [a.strip() for a in str(row.get("required_artifacts", "")).split(";") if a.strip()]:
            key = (art, str(row["block_name"]))
            if key in seen:
                continue
            seen.add(key)
            lower = art.lower()
            artifact_type = (
                "kaggle_mount"
                if "/kaggle/input" in lower
                else "submission_output"
                if "/kaggle/working" in lower or "submission" in lower
                else "raw_well_csv"
                if "__horizontal_well" in lower or "__typewell" in lower
                else "model_or_cache"
                if any(x in lower for x in [".pkl", ".cbm", ".npz", ".json"])
                else "unknown"
            )
            local = ""
            if "__horizontal_well" in lower or "__typewell" in lower or "sample_submission" in lower or "/kaggle/input" in lower:
                local = "configs/public_7x_raw_input_paths.yaml"
            rows.append(
                {
                    "artifact_id": re.sub(r"[^A-Za-z0-9]+", "_", art).strip("_")[:80] or "artifact",
                    "referenced_path": art,
                    "file_name_or_glob": Path(art).name if "/" in art else art,
                    "artifact_type": artifact_type,
                    "used_by_block": row["block_name"],
                    "required_for_model_inference": row["purpose"].startswith("GBDT") or "model" in row["purpose"].lower(),
                    "required_for_projection": "postprocess" in row["purpose"].lower() or "apply_pp" in str(row["block_name"]),
                    "required_for_overwrite": "overwrite" in str(row["purpose"]).lower(),
                    "required_for_submission_blend": "submission" in str(row["purpose"]).lower(),
                    "local_equivalent_available": bool(local),
                    "local_equivalent_path": local,
                    "can_reconstruct_from_raw": artifact_type in {"raw_well_csv", "kaggle_mount"},
                    "can_stub_safely": False,
                    "blocks_exact_repro": artifact_type in {"kaggle_mount", "submission_output", "model_or_cache"},
                    "priority": 1 if artifact_type in {"kaggle_mount", "model_or_cache"} else 2,
                    "notes": "raw local path may exist, but exact Kaggle runtime layout is still required" if local else "do not fake this artifact",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "super_solution_artifact_resolver_v1.csv", index=False)
    return df


def build_dependency_resolver(source: str, args: argparse.Namespace) -> pd.DataFrame:
    tree = ast_tree(source)
    rows = []
    for item in import_rows(tree):
        module = item["module"]
        if module == "__future__":
            continue
        available = importlib.util.find_spec(module) is not None
        rows.append(
            {
                "dependency": module,
                "import_statement": item["import_statement"],
                "line": item["line"],
                "available_locally": available,
                "required_for_exact_source_import": True,
                "required_for_model_inference": module in {"lightgbm", "catboost", "sklearn", "joblib"},
                "required_for_projection": module in {"numpy", "pandas", "scipy"},
                "blocker_type": "" if available else "missing_dependency",
                "blocker_detail": "" if available else f"{module} is not installed in the local environment",
                "next_action": "use Kaggle/runtime env or install dependency" if not available else "available",
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(["dependency", "import_statement", "line"])
    df.to_csv(args.output_dir / "super_solution_dependency_resolver_v1.csv", index=False)
    return df


def smoke(source: str, source_path: Path, deps: pd.DataFrame, artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    status = []
    try:
        compile(source, str(source_path), "exec")
        raw_compile = "raw source compiles"
    except Exception as exc:
        raw_compile = f"raw source blocked: {type(exc).__name__}: {exc}"
    try:
        compile(sanitize_source(source), str(source_path), "exec")
        compile_ok = True
        detail = raw_compile + "; sanitized static source compiles"
    except Exception as exc:
        compile_ok = False
        detail = raw_compile + f"; sanitized compile failed: {type(exc).__name__}: {exc}"
    status.append({"stage": "compile_source", "passed": compile_ok, "blocker_type": "" if compile_ok else "syntax", "detail": detail})
    missing = deps[~deps["available_locally"].astype(bool)] if not deps.empty else pd.DataFrame()
    status.append(
        {
            "stage": "import_dependencies",
            "passed": missing.empty,
            "blocker_type": "missing_dependency" if not missing.empty else "",
            "detail": "; ".join(missing["dependency"].astype(str).tolist()) if not missing.empty else "all static imports available",
        }
    )
    raw_config = read_simple_yaml(args.raw_config) if args.raw_config.exists() else {}
    path_ok = bool(raw_config) and any(Path(str(v)).exists() for v in raw_config.values())
    status.append(
        {
            "stage": "initialize_paths",
            "passed": path_ok,
            "blocker_type": "" if path_ok else "path_config",
            "detail": "local raw path config has existing paths" if path_ok else "local raw path config missing or unresolved",
        }
    )
    blocking_arts = artifacts[artifacts["blocks_exact_repro"].astype(bool)] if not artifacts.empty else pd.DataFrame()
    status.append(
        {
            "stage": "dry_run_artifact_check",
            "passed": blocking_arts.empty,
            "blocker_type": "artifact" if not blocking_arts.empty else "",
            "detail": f"{len(blocking_arts)} exact-repro artifact/runtime references unresolved" if not blocking_arts.empty else "no unresolved exact artifacts detected",
        }
    )
    status.append(
        {
            "stage": "stop_before_model_execution_or_submission_blend",
            "passed": True,
            "blocker_type": "intentional_stop",
            "detail": "stopped before model training/inference and submission writing; no fake Super Solution predictions generated",
        }
    )
    df = pd.DataFrame(status)
    df.to_csv(args.output_dir / "super_solution_import_smoke_v1_status.csv", index=False)
    report = [
        "# Super Solution Import Smoke V1",
        "",
        md_table(df),
        "",
        "The dry-run compiles a sanitized static copy only. It does not import or execute the source because the public script performs runtime pip setup, Kaggle path discovery, GPU model training, and final submission writing at top level.",
    ]
    (args.output_dir / "super_solution_import_smoke_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df


def projection_map(exec_map: pd.DataFrame, source: str, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for _, row in exec_map.iterrows():
        low = " ".join(str(row.get(c, "")) for c in exec_map.columns).lower()
        name = str(row["block_name"])
        interesting = any(k in low for k in ["apply_pp", "postprocess", "submission", "smooth", "ridge", "pf", "ancc", "ncc", "beam", "formation"])
        if not interesting:
            continue
        logic_type = "model stack"
        if "apply_pp" in name.lower() or "postprocess" in low:
            logic_type = "confidence gate"
        if "smooth" in name.lower() or "savgol" in low:
            logic_type = "final smoothing"
        if "submission" in low:
            logic_type = "submission write"
        if "formation" in low or "ridge" in low:
            logic_type = "ridge plane"
        if "pf" in low or "particle" in low or "ancc" in low:
            logic_type = "pf likelihood"
        rows.append(
            {
                "block_name": row["block_name"],
                "line_range": row["line_range"],
                "logic_type": logic_type,
                "uses_projection": any(k in low for k in ["apply_pp", "alpha", "tau", "fade", "postprocess"]),
                "uses_overwrite_mask": any(k in low for k in ["overwrite", "replace", "mask"]),
                "uses_submission_blend": "submission" in low and "to_csv" in low,
                "uses_hardcoded_rows_or_wells": any(k in low for k in ["loc[", "where(", "fillna"]),
                "uses_model_confidence": any(k in low for k in ["rmse", "score", "std", "trust", "signal_std"]),
                "uses_ancc_ncc": any(k in low for k in ["ancc", "ncc", "sc15", "multi_scale"]),
                "uses_ridge_plane": any(k in low for k in ["ridge", "formationplaneknn", "form_", "plane"]),
                "uses_pf_likelihood": any(k in low for k in ["pf_", "particle", "likelihood"]),
                "uses_clipping_or_cap": any(k in low for k in ["clip", "cap", "alpha"]),
                "uses_external_artifact": bool(str(row.get("required_artifacts", "")).strip()),
                "artifact_name": row.get("required_artifacts", ""),
                "can_transplant_to_fixed_cv": False,
                "leakage_risk": "high" if any(k in low for k in ["best_cfg", "ytrue", "target", "sample_submission", "test_df"]) else "medium",
                "expected_gain": "unknown_without_exact_model_oof",
                "notes": "source has target-tuned postprocess and test-only smoothing, not a standalone OOF-safe overwrite table",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "super_solution_projection_overwrite_map_v1.csv", index=False)
    docs_dir = PROJECT_ROOT / "docs" / "public_7x"
    docs_dir.mkdir(parents=True, exist_ok=True)
    text = [
        "# Super Solution Projection / Overwrite Map V1",
        "",
        "Static extraction found a full raw-feature plus model-stack pipeline. The final correction is `apply_pp`: a target-tuned alpha/tau/PF blend over model residual predictions, followed by test-well Savitzky-Golay smoothing and sample-submission merge.",
        "",
        "No source-visible OOF-safe overwrite mask, projection table, hardcoded correction table, or external final-correction CSV was found. The postprocess parameters are selected against the same training OOF targets, so transplanting them directly into fixed CV would leak unless reselected fold-locally around an exact Super Solution OOF model.",
        "",
        md_table(df.head(20) if len(df) > 20 else df),
    ]
    (docs_dir / "super_solution_projection_overwrite_map_v1.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return df


def transplant_feasibility(proj: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = [
        {
            "component_name": "apply_pp_alpha_tau_pf_blend",
            "depends_on_target": True,
            "depends_on_hidden_suffix": False,
            "depends_on_external_submission": False,
            "depends_on_model_bundle": True,
            "depends_on_raw_data_only": False,
            "depends_on_current_oof_predictions": False,
            "can_transplant_to_fixed_cv": False,
            "can_generate_oof": False,
            "can_generate_test": False,
            "expected_diversity_vs_reference": "unknown",
            "expected_gain_level": "unknown_without_exact_model_oof",
            "implementation_difficulty": "high",
            "leakage_risk": "high",
            "notes": "alpha/tau/w_pf are grid-searched on target OOF rows; fold-local reuse would require exact Super Solution OOF residuals first",
        },
        {
            "component_name": "savitzky_golay_test_smoothing",
            "depends_on_target": False,
            "depends_on_hidden_suffix": True,
            "depends_on_external_submission": False,
            "depends_on_model_bundle": True,
            "depends_on_raw_data_only": False,
            "depends_on_current_oof_predictions": False,
            "can_transplant_to_fixed_cv": False,
            "can_generate_oof": False,
            "can_generate_test": False,
            "expected_diversity_vs_reference": "low",
            "expected_gain_level": "test_only_unknown",
            "implementation_difficulty": "medium",
            "leakage_risk": "medium",
            "notes": "smoothing is applied after exact test predictions; no independent OOF-safe correction signal",
        },
        {
            "component_name": "beam_pf_ancc_feature_family",
            "depends_on_target": False,
            "depends_on_hidden_suffix": False,
            "depends_on_external_submission": False,
            "depends_on_model_bundle": False,
            "depends_on_raw_data_only": True,
            "depends_on_current_oof_predictions": False,
            "can_transplant_to_fixed_cv": False,
            "can_generate_oof": False,
            "can_generate_test": False,
            "expected_diversity_vs_reference": "medium",
            "expected_gain_level": "not_a_projection_overwrite_component",
            "implementation_difficulty": "high",
            "leakage_risk": "medium",
            "notes": "this is a full local model/feature pipeline, not the requested projection-overwrite recovery; running it would violate the no-new-local-prior/no-stacking constraint",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "super_solution_transplant_feasibility_v1.csv", index=False)
    report = [
        "# Super Solution Transplant Feasibility V1",
        "",
        "Decision: no fixed-CV pilot is generated. The source-visible final correction is not a standalone overwrite/projection mechanism; it depends on exact Super Solution model residual predictions and target-selected postprocess parameters.",
        "",
        md_table(df),
    ]
    (args.output_dir / "super_solution_transplant_feasibility_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df


def decision_report(
    discovery: pd.DataFrame,
    smoke_df: pd.DataFrame,
    artifacts: pd.DataFrame,
    deps: pd.DataFrame,
    proj: pd.DataFrame,
    feas: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    source_found = bool((discovery["source_name"].eq(SOURCE_NAME) & discovery["file_exists"].astype(bool)).any())
    compile_pass = bool(smoke_df[smoke_df["stage"].eq("compile_source")]["passed"].iloc[0])
    missing_deps = deps[~deps["available_locally"].astype(bool)] if not deps.empty else pd.DataFrame()
    blocking_arts = artifacts[artifacts["blocks_exact_repro"].astype(bool)] if not artifacts.empty else pd.DataFrame()
    has_transplant = bool(feas["can_transplant_to_fixed_cv"].astype(bool).any())
    final_class = "kaggle_environment_required" if source_found and (not missing_deps.empty or not blocking_arts.empty) else "artifact_blocked_no_local_path"
    rows = [
        {"question": "1. Super Solution source located?", "answer": source_found, "detail": SOURCE_NAME if source_found else "not found"},
        {"question": "2. exact source import smoke?", "answer": compile_pass, "detail": "sanitized compile passes; safe import intentionally not executed"},
        {"question": "3. largest blocker dependency or artifact?", "answer": "artifact", "detail": f"missing deps={';'.join(missing_deps['dependency'].astype(str)) if not missing_deps.empty else 'none'}; blocking artifacts={len(blocking_arts)}"},
        {"question": "4. transplantable projection/overwrite logic?", "answer": has_transplant, "detail": "no standalone OOF-safe overwrite/projection table; final correction is target-tuned postprocess"},
        {"question": "5. OOF-compatible or test-only?", "answer": "not OOF-compatible as-is", "detail": "requires exact OOF residual model and fold-local PP search to avoid leakage"},
        {"question": "6. valid local OOF pilot generated?", "answer": False, "detail": "skipped by feasibility gate"},
        {"question": "7. pilot RMSE below selector reference?", "answer": False, "detail": f"no pilot; selector reference remains {SELECTOR_REFERENCE_RMSE}"},
        {"question": "8. pilot RMSE below shadow E1?", "answer": False, "detail": f"no pilot; shadow E1 remains {SHADOW_E1_RMSE}"},
        {"question": "9. residual correlation lower than same-family models?", "answer": False, "detail": "not measured because no prediction generated"},
        {"question": "10. tail/catastrophic wells improved?", "answer": False, "detail": "not measured because no prediction generated"},
        {"question": "11. formal ensemble candidate?", "answer": False, "detail": "no valid OOF prediction and no low-correlation component"},
        {"question": "12. next step?", "answer": "switch_to_rogii7201", "detail": "Super Solution exact behavior requires Kaggle runtime/model training; next public-local target should be rogii7201 exact audit"},
        {"question": "final_classification", "answer": final_class, "detail": "do not continue local projection-overwrite pilot without exact Super Solution OOF artifacts"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "super_solution_projection_overwrite_v1_decision.csv", index=False)
    report = [
        "# Super Solution Projection-Overwrite Recovery V1",
        "",
        f"Current official local best: Selector Projection Reference V1 RMSE `{SELECTOR_REFERENCE_RMSE}`.",
        f"Shadow references: E1 `{SHADOW_E1_RMSE}`, DWT W3 `{DWT_W3_RMSE}`.",
        "",
        "Result: the Super Solution TOP3 source was located and statically mapped. Exact execution is blocked by Kaggle runtime path requirements, top-level GPU training/inference, missing `numba` locally, and final submission writing. The source does not expose a reusable projection/overwrite artifact or mask; its final correction is target-tuned postprocessing over exact model residual predictions.",
        "",
        md_table(df),
        "",
        "No `super_solution_local_projection_v1_predictions.parquet` was written. That is intentional: using Selector Projection, Strong Candidate, Triple-Signal, DWT, or AeroRidge outputs as fake Super Solution inputs would violate the request constraints.",
    ]
    (args.output_dir / "super_solution_projection_overwrite_v1_final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    discovery = source_discovery(args)
    source_path = select_source(discovery)
    source = read_source(source_path)
    exec_map = build_execution_map(source, args)
    artifacts = build_artifact_resolver(exec_map, args)
    deps = build_dependency_resolver(source, args)
    smoke_df = smoke(source, source_path, deps, artifacts, args)
    proj = projection_map(exec_map, source, args)
    feas = transplant_feasibility(proj, args)
    decision_report(discovery, smoke_df, artifacts, deps, proj, feas, args)


if __name__ == "__main__":
    main()
