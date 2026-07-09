from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table
from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, read_simple_yaml


MODEL_NAME = "rogii_LB_7201"
SOURCE_NAME = "baidalinadilzhan__rogii-lb-7-201.py"
RUN_ID = "rogii7201_exact_audit_v1"
PUBLIC_LB = "7.201"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="rogii LB 7.201 exact audit V1.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "public_sources" / SOURCE_NAME)
    parser.add_argument(
        "--triage-source",
        type=Path,
        default=PROJECT_ROOT
        / "runs"
        / "public_7x_replication_triage_v1"
        / "20260706T090827_public_7x_replication_triage_v1"
        / "sources"
        / SOURCE_NAME,
    )
    parser.add_argument("--raw-config", type=Path, default=PROJECT_ROOT / "configs" / "public_7x_raw_input_paths.yaml")
    parser.add_argument("--registry-v7", type=Path, default=DEFAULT_OUTPUT_DIR / "public_prediction_registry_v7.csv")
    parser.add_argument("--aevion-artifacts", type=Path, default=DEFAULT_OUTPUT_DIR / "aevion_artifact_resolver_v1.csv")
    parser.add_argument("--aevion-deps", type=Path, default=DEFAULT_OUTPUT_DIR / "aevion_dependency_resolver_v1.csv")
    parser.add_argument("--aevion-smoke", type=Path, default=DEFAULT_OUTPUT_DIR / "aevion_import_smoke_v1_status.csv")
    parser.add_argument("--aevion-oof", type=Path, default=DEFAULT_OUTPUT_DIR / "aevion_oof_feasibility_v1.csv")
    return parser.parse_args()


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""


def select_source(args: argparse.Namespace) -> Path:
    if args.source.exists():
        return args.source
    if args.triage_source.exists():
        return args.triage_source
    raise FileNotFoundError(f"Missing {SOURCE_NAME}")


def strip_notebook_magic(source: str) -> str:
    kept = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            kept.append("# stripped notebook magic: " + line)
        else:
            kept.append(line)
    return "\n".join(kept) + "\n"


def parse_tree(source: str) -> ast.AST:
    return ast.parse(strip_notebook_magic(source))


def import_rows(tree: ast.AST) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                rows.append(
                    {
                        "import_name": alias.name.split(".")[0],
                        "import_statement": f"import {alias.name}",
                        "line": node.lineno,
                    }
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            rows.append(
                {
                    "import_name": mod.split(".")[0],
                    "import_statement": f"from {mod} import {', '.join(a.name for a in node.names)}",
                    "line": node.lineno,
                }
            )
    return rows


def imports_for(snippet: str) -> str:
    checks = {
        "koolbox": ["koolbox", "Trainer"],
        "numpy": ["np.", "numpy", "clip", "interp"],
        "pandas": ["pd.", "read_csv", "to_csv", "DataFrame"],
        "scipy": ["cKDTree", "savgol_filter", "scipy"],
        "sklearn": ["GroupKFold", "Ridge", "root_mean_squared_error", "sklearn"],
        "lightgbm": ["LGBMRegressor", "lightgbm", "lgb"],
        "catboost": ["CatBoostRegressor", "catboost"],
        "numba": ["numba", "njit"],
        "joblib": ["joblib", "Parallel", "delayed", "joblib.load"],
        "seaborn": ["seaborn", "sns."],
        "matplotlib": ["matplotlib", "plt."],
    }
    return "; ".join(mod for mod, needles in checks.items() if any(n in snippet for n in needles))


def artifacts_for(snippet: str) -> str:
    patterns = [
        r"/kaggle/input/[^'\"\s,)]+",
        r"/kaggle/working/[^'\"\s,)]+",
        r"/kaggle/input/\*\*/[^'\"\s,)]+",
        r"sample_submission\.csv",
        r"submission[_A-Za-z0-9.\-]*\.csv(?:\.gz)?",
        r"sp45_projection_submission\.csv",
        r"fleongg_pretrained_submission\.csv",
        r"gold_prefix_[A-Za-z0-9_.\-]+\.csv",
        r"version2_submission_audit\.json",
        r"gold_prefix_submission_audit\.json",
        r"features\.json",
        r"lgb\*\.pkl",
        r"\*\.pkl",
        r"[A-Za-z0-9_.\-/{}+]*\.pkl",
        r"[A-Za-z0-9_.\-/{}+]*\.parquet",
        r"[A-Za-z0-9_.\-/{}+]*\.npz",
        r"models/[A-Za-z0-9_.\-/{}+]+",
        r"__horizontal_well\.csv",
        r"__typewell\.csv",
        r"CFG\.artifacts_path",
        r"koolbox-offline",
    ]
    found: list[str] = []
    for pat in patterns:
        found.extend(re.findall(pat, snippet))
    if "Path(\"/kaggle/input\")" in snippet or "glob('/kaggle/input" in snippet or 'glob("/kaggle/input' in snippet:
        found.append("/kaggle/input")
    if "CFG.dataset_path" in snippet or "CFG.DATA" in snippet:
        found.append("CFG.dataset_path")
    if "CFG.artifacts_path" in snippet:
        found.append("CFG.artifacts_path")
    if "joblib.load" in snippet:
        found.append("joblib model bundle")
    if "read_csv" in snippet and "submission.csv" in snippet:
        found.append("submission.csv")
    return "; ".join(sorted(set(x for x in found if x)))


def purpose_for(name: str, snippet: str) -> str:
    low = f"{name} {snippet}".lower()
    if "koolbox setup" in low or "import koolbox" in low:
        return "koolbox runtime setup and import"
    if "class cfg" in low or "dataset_path" in low or "artifacts_path" in low:
        return "path definitions and CV configuration"
    if "read_csv" in low and "__horizontal_well" in low:
        return "raw well CSV loading"
    if "joblib.load" in low or "features.json" in low or "lgb*.pkl" in low:
        return "pretrained model/cache artifact loading"
    if "run_particle_filter" in low or "lik" in low or "pf_" in low:
        return "particle-filter likelihood prediction"
    if "beam" in low or "_beam_jit" in low:
        return "beam-search trajectory prior"
    if "multi_scale_ncc" in low or "ncc" in low:
        return "multi-scale NCC prior"
    if "formationplaneknn" in low or "denseanccimputer" in low:
        return "spatial formation/ANCC imputation"
    if "trainer(" in low or "lgbmregressor" in low or "catboostregressor" in low:
        return "LightGBM/CatBoost training or inference"
    if "ridge_test_preds" in low or "ridge_trainer" in low:
        return "Ridge stacking over model predictions"
    if "selector" in low and ("variant" in low or "bin" in low):
        return "selector variant logic"
    if "apply_pp" in low or "make_prediction" in low or "warmup" in low:
        return "final postprocess/projection"
    if "overwrite" in low or "override" in low:
        return "guarded overwrite logic"
    if "gold" in low:
        return "gold visible-prefix calibration overlay"
    if "submission" in low or "to_csv" in low:
        return "submission generation or blend"
    return "public source block"


def local_gate(snippet: str) -> tuple[bool, str, str]:
    imps = imports_for(snippet)
    arts = artifacts_for(snippet)
    blockers = []
    for mod in [m.strip() for m in imps.split(";") if m.strip()]:
        if importlib.util.find_spec(mod) is None:
            blockers.append(f"missing dependency {mod}")
    low = snippet.lower()
    if "koolbox" in low:
        blockers.append("koolbox is artifact-bound and imported at top level")
    if "/kaggle/input" in arts or "CFG.dataset_path" in arts:
        blockers.append("requires Kaggle input/data mount")
    if "CFG.artifacts_path" in arts or "models/" in arts or "features.json" in arts or "joblib model bundle" in arts:
        blockers.append("requires model/cache artifact bundle")
    if "submission.csv" in arts or "/kaggle/working" in arts:
        blockers.append("requires existing/generated submission artifact")
    if any(x in low for x in ['device_type="gpu"', "task_type=\"gpu\"", "device='gpu'", "nvidia-smi"]):
        blockers.append("requires Kaggle GPU runtime for exact training")
    if blockers:
        btype = "dependency" if all(b.startswith("missing dependency") for b in blockers) else "artifact_or_runtime"
        return False, btype, "; ".join(sorted(set(blockers)))
    return True, "", ""


def build_execution_map(source: str, args: argparse.Namespace) -> pd.DataFrame:
    tree = parse_tree(source)
    lines = strip_notebook_magic(source).splitlines()
    rows: list[dict[str, Any]] = []
    order = 0
    first_body_line = min(
        (node.lineno for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))),
        default=10**9,
    )
    imp_lines = [int(r["line"]) for r in import_rows(tree) if int(r["line"]) < first_body_line]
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
                "purpose": "imports, koolbox setup, and dependency initialization",
                "required_inputs": "",
                "required_artifacts": artifacts_for(snippet),
                "required_imports": imports_for(snippet),
                "produces": "Python namespace",
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": "dry-run only; do not import source directly",
            }
        )
    keep_terms = [
        "cfg",
        "load_well",
        "particle",
        "pf",
        "beam",
        "ncc",
        "formation",
        "dense",
        "selector",
        "build",
        "train",
        "prediction",
        "models",
        "submission",
        "blend",
        "override",
        "gold",
        "apply_pp",
        "smooth",
        "main",
    ]
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        name = node.name
        lo, hi = node.lineno, getattr(node, "end_lineno", node.lineno)
        snippet = "\n".join(lines[lo - 1 : hi])
        if not (any(k in name.lower() for k in keep_terms) or any(k in snippet.lower() for k in ["submission", "joblib", "trainer", "catboost", "lightgbm", "selector", "gold"])):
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
                "required_inputs": "raw train/test CSVs or model prediction inputs" if any(k in snippet for k in ["read_csv", "hw", "test_df", "train_df"]) else "",
                "required_artifacts": artifacts_for(snippet),
                "required_imports": imports_for(snippet),
                "produces": "prediction features/component" if "return" in snippet else "submission/report artifact" if "to_csv" in snippet else "side effects",
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": "static audit only" if not can_run else "eligible for isolated code review",
            }
        )
    top_terms = [
        "CFG.artifacts_path",
        "pd.read_csv",
        "joblib.load",
        "Trainer(",
        "ridge_test_preds",
        "apply_pp",
        "sample_submission",
        "submission.csv",
        "sp45_projection_submission",
        "gold_prefix",
        "to_csv",
    ]
    for i, line in enumerate(lines, start=1):
        if not any(t in line for t in top_terms):
            continue
        lo, hi = max(1, i - 6), min(len(lines), i + 10)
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
                "required_inputs": "source-level runtime objects, raw paths, or existing submissions",
                "required_artifacts": artifacts_for(snippet),
                "required_imports": imports_for(snippet),
                "produces": "model/cache/submission side effect",
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": "do not execute until artifacts are present",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_execution_map_v1.csv", index=False)
    return df


def artifact_type(art: str) -> str:
    low = art.lower()
    if "koolbox" in low:
        return "custom_package"
    if "/kaggle/input" in low or "dataset_path" in low:
        return "kaggle_input_mount"
    if "artifacts_path" in low or "models/" in low or ".pkl" in low or "features.json" in low:
        return "model_or_cache_bundle"
    if "submission" in low or "gold_prefix" in low or "audit.json" in low:
        return "submission_or_report_artifact"
    if "__horizontal_well" in low or "__typewell" in low or "sample_submission" in low:
        return "raw_competition_data"
    if ".parquet" in low or ".npz" in low:
        return "cache_artifact"
    return "unknown"


def build_artifact_resolver(exec_map: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    seen: set[tuple[str, str]] = set()
    for _, row in exec_map.iterrows():
        for art in [a.strip() for a in str(row.get("required_artifacts", "")).split(";") if a.strip()]:
            key = (art, str(row["block_name"]))
            if key in seen:
                continue
            seen.add(key)
            at = artifact_type(art)
            local_equiv = ""
            if at in {"raw_competition_data", "kaggle_input_mount"}:
                local_equiv = "configs/public_7x_raw_input_paths.yaml"
            rows.append(
                {
                    "artifact_id": re.sub(r"[^A-Za-z0-9]+", "_", art).strip("_")[:96] or "artifact",
                    "referenced_path": art,
                    "file_name_or_glob": Path(art).name if "/" in art else art,
                    "artifact_type": at,
                    "used_by_block": row["block_name"],
                    "required_for_import": "koolbox" in art.lower(),
                    "required_for_feature_construction": at in {"raw_competition_data", "kaggle_input_mount"},
                    "required_for_model_inference": at == "model_or_cache_bundle",
                    "required_for_projection_or_overwrite": any(k in str(row["purpose"]).lower() for k in ["projection", "overwrite", "gold", "selector"]),
                    "required_for_submission_generation": at == "submission_or_report_artifact",
                    "local_equivalent_available": bool(local_equiv),
                    "local_equivalent_path": local_equiv,
                    "can_reconstruct_from_raw": at in {"raw_competition_data", "kaggle_input_mount"},
                    "can_stub_safely": False if at in {"custom_package", "model_or_cache_bundle", "submission_or_report_artifact"} else True,
                    "blocks_exact_repro": at in {"custom_package", "model_or_cache_bundle", "submission_or_report_artifact", "kaggle_input_mount"},
                    "priority": 1 if at in {"custom_package", "model_or_cache_bundle"} else 2,
                    "notes": "local raw data mapping may support feature rebuild, but exact Kaggle artifact layout is still required" if local_equiv else "do not fake this artifact",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_artifact_resolver_v1.csv", index=False)
    return df


def dependency_resolver(source: str, args: argparse.Namespace) -> pd.DataFrame:
    tree = parse_tree(source)
    rows = []
    pip_names = {
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
        "catboost",
        "numba",
        "joblib",
        "matplotlib",
        "seaborn",
    }
    for item in import_rows(tree):
        name = item["import_name"]
        if not name:
            continue
        available = importlib.util.find_spec(name) is not None
        artifact_bound = name == "koolbox"
        notes = ""
        if artifact_bound:
            notes = "Imported at top level and Trainer is used for model fitting/loading; not utility-only and not safe to stub for exact execution."
        rows.append(
            {
                "import_name": name,
                "available_locally": available,
                "pip_installable": name in pip_names,
                "local_stub_possible": False if artifact_bound else (not available and name not in pip_names),
                "artifact_bound_dependency": artifact_bound,
                "blocks_execution": (not available) or artifact_bound,
                "notes": notes or (f"{name} missing locally" if not available else "available locally"),
            }
        )
    df = pd.DataFrame(rows).drop_duplicates("import_name").sort_values("import_name")
    df.to_csv(args.output_dir / "rogii7201_dependency_resolver_v1.csv", index=False)
    docs_dir = PROJECT_ROOT / "docs" / "public_7x"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "rogii7201_dependency_resolution_v1.md").write_text(
        "\n".join(
            [
                "# rogii7201 Dependency Resolution V1",
                "",
                "The key dependency is `koolbox`: the source imports `Trainer` at top level and uses it to load/train LightGBM, CatBoost, and Ridge components. It is artifact-bound to `/kaggle/input/koolbox-offline` or another Kaggle-mounted koolbox folder, so a local stub would only prove syntax and would not reproduce execution.",
                "",
                md_table(df),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return df


def smoke(source: str, source_path: Path, deps: pd.DataFrame, artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    try:
        compile(source, str(source_path), "exec")
        compile_ok = True
        detail = "raw source compiles"
    except Exception as exc:
        try:
            compile(strip_notebook_magic(source), str(source_path), "exec")
            compile_ok = True
            detail = f"raw compile blocked by {type(exc).__name__}: {exc}; sanitized source compiles"
        except Exception as exc2:
            compile_ok = False
            detail = f"raw compile blocked by {type(exc).__name__}: {exc}; sanitized compile blocked by {type(exc2).__name__}: {exc2}"
    rows.append({"stage": "compile_source", "passed": compile_ok, "blocker_type": "" if compile_ok else "syntax", "detail": detail})
    missing = deps[deps["blocks_execution"].astype(bool)] if not deps.empty else pd.DataFrame()
    rows.append(
        {
            "stage": "import_dependencies",
            "passed": missing.empty,
            "blocker_type": "dependency" if not missing.empty else "",
            "detail": "; ".join(missing["import_name"].astype(str).tolist()) if not missing.empty else "all imports available and non-artifact-bound",
        }
    )
    raw_config = read_simple_yaml(args.raw_config) if args.raw_config.exists() else {}
    path_ok = bool(raw_config) and any(Path(str(v)).exists() for v in raw_config.values())
    rows.append(
        {
            "stage": "initialize_paths",
            "passed": path_ok,
            "blocker_type": "" if path_ok else "path_config",
            "detail": "local raw path config has existing paths" if path_ok else "local raw path config missing or unresolved",
        }
    )
    blocking = artifacts[artifacts["blocks_exact_repro"].astype(bool)] if not artifacts.empty else pd.DataFrame()
    rows.append(
        {
            "stage": "dry_run_artifact_check",
            "passed": blocking.empty,
            "blocker_type": "artifact" if not blocking.empty else "",
            "detail": f"{len(blocking)} artifact/runtime references block exact reproduction" if not blocking.empty else "no blocking artifacts",
        }
    )
    rows.append(
        {
            "stage": "stop_before_model_execution",
            "passed": True,
            "blocker_type": "intentional_stop",
            "detail": "stopped before top-level koolbox import, model training/loading, submission blend, and gold calibration",
        }
    )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_import_smoke_v1_status.csv", index=False)
    (args.output_dir / "rogii7201_import_smoke_v1_report.md").write_text(
        "\n".join(
            [
                "# rogii7201 Import Smoke V1",
                "",
                md_table(df),
                "",
                "Safe import was not attempted because the source imports `koolbox`, discovers Kaggle input paths, trains or loads model bundles, blends submissions, and writes `submission.csv` at top level.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return df


def exact_inference_smoke(artifacts: pd.DataFrame, deps: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    blocks = []
    if not deps.empty:
        blocks.extend(deps.loc[deps["blocks_execution"].astype(bool), "import_name"].astype(str).tolist())
    if not artifacts.empty:
        blocks.extend(artifacts.loc[artifacts["blocks_exact_repro"].astype(bool), "referenced_path"].astype(str).head(20).tolist())
    can_run = not blocks
    rows = [
        {
            "stage": "artifact_gate",
            "passed": can_run,
            "blocker_type": "" if can_run else "artifact_or_dependency",
            "detail": "all required artifacts resolved" if can_run else "; ".join(blocks[:30]),
        },
        {
            "stage": "test_prediction",
            "passed": False,
            "blocker_type": "skipped",
            "detail": "no exact inference executed; no rogii7201_test_predictions.parquet generated",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_exact_inference_smoke_v1_status.csv", index=False)
    (args.output_dir / "rogii7201_exact_inference_smoke_v1_report.md").write_text(
        "\n".join(["# rogii7201 Exact Inference Smoke V1", "", md_table(df), "", "Prediction statistics are unavailable because no real test prediction was generated."])
        + "\n",
        encoding="utf-8",
    )
    return df


def oof_feasibility(args: argparse.Namespace) -> pd.DataFrame:
    rows = [
        {
            "can_generate_oof": False,
            "can_use_fixed_folds": False,
            "needs_training": True,
            "needs_pretrained_models": True,
            "needs_public_submission_artifacts": True,
            "needs_cache_artifacts": True,
            "required_code_changes": "safe import guard plus exact Kaggle artifact/path mirror; fixed-CV port would require rewriting top-level GroupKFold/koolbox Trainer flow",
            "estimated_runtime": "high: PF/beam feature build plus GPU GBDT/CatBoost training",
            "leakage_risk_points": "public source uses its own GroupKFold and later test-only submission/gold overlays; cannot attach to fixed folds without separating train/test/OOP layers",
            "next_action": "Kaggle environment reproduction or artifact mirroring; no local OOF pilot",
        }
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_oof_feasibility_v1.csv", index=False)
    return df


def projection_selector_map(exec_map: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for _, row in exec_map.iterrows():
        low = " ".join(str(row.get(c, "")) for c in ["block_name", "purpose", "required_artifacts", "required_imports"]).lower()
        if not any(k in low for k in ["projection", "overwrite", "selector", "blend", "apply_pp", "make_prediction", "gold", "pf", "ancc", "ncc", "ridge", "clip", "submission"]):
            continue
        if "gold" in low:
            logic_type = "postprocess mask"
        elif "overwrite" in low or "override" in low:
            logic_type = "overwrite"
        elif "selector" in low:
            logic_type = "selector"
        elif "apply_pp" in low or "make_prediction" in low or "projection" in low:
            logic_type = "projection"
        elif "blend" in low or "submission" in low:
            logic_type = "submission blend"
        elif "pf" in low or "particle" in low or "lik" in low:
            logic_type = "pf likelihood"
        elif "ancc" in low or "ncc" in low:
            logic_type = "ancc/ncc prior"
        elif "ridge" in low:
            logic_type = "ridge/model stack"
        else:
            logic_type = "public source block"
        rows.append(
            {
                "block_name": row["block_name"],
                "line_range": row["line_range"],
                "logic_type": logic_type,
                "uses_projection": any(k in low for k in ["projection", "apply_pp", "make_prediction", "poly", "warmup"]),
                "uses_overwrite_mask": any(k in low for k in ["overwrite", "override", "guarded"]),
                "uses_selector": "selector" in low,
                "uses_submission_blend": "blend" in low or "submission" in low,
                "uses_hardcoded_rows_or_wells": any(k in low for k in ["loc[", "map(", "dict(", "row_idx"]),
                "uses_model_confidence": any(k in low for k in ["score", "rmse", "overall_score", "fold_scores", "gain", "consistency"]),
                "uses_ancc_ncc": any(k in low for k in ["ancc", "ncc"]),
                "uses_ridge_plane": "ridge" in low,
                "uses_pf_likelihood": "pf" in low or "particle" in low or "lik" in low,
                "uses_clipping_or_cap": "clip" in low or "cap" in low,
                "uses_external_artifact": bool(str(row.get("required_artifacts", "")).strip()),
                "artifact_name": row.get("required_artifacts", ""),
                "can_transplant_to_fixed_cv": False,
                "leakage_risk": "high" if any(k in low for k in ["submission.csv", "gold", "test", "target", "sample_submission"]) else "medium",
                "expected_gain": "unknown_without_exact_artifacts",
                "notes": "logic is auditable, but coupled to exact model outputs, public submissions, or test-only overlays; no local fixed-CV transplant is run",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_projection_overwrite_selector_map_v1.csv", index=False)
    docs_dir = PROJECT_ROOT / "docs" / "public_7x"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "rogii7201_projection_overwrite_selector_map_v1.md").write_text(
        "\n".join(
            [
                "# rogii7201 Projection / Overwrite / Selector Map V1",
                "",
                "The source contains auditable selector and projection logic, but it is intertwined with exact model outputs, generated submission files, guarded contact overrides, and the test-only gold visible-prefix calibration overlay. None of these blocks are transplanted into fixed CV in this audit.",
                "",
                md_table(df.head(30) if len(df) > 30 else df),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return df


def compare_aevion(deps: pd.DataFrame, artifacts: pd.DataFrame, smoke_df: pd.DataFrame, oof_df: pd.DataFrame, proj: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    aevion_deps = pd.read_csv(args.aevion_deps) if args.aevion_deps.exists() else pd.DataFrame()
    aevion_art = pd.read_csv(args.aevion_artifacts) if args.aevion_artifacts.exists() else pd.DataFrame()
    aevion_smoke = pd.read_csv(args.aevion_smoke) if args.aevion_smoke.exists() else pd.DataFrame()
    aevion_oof = pd.read_csv(args.aevion_oof) if args.aevion_oof.exists() else pd.DataFrame()
    def has(df: pd.DataFrame, text: str) -> bool:
        return (not df.empty) and df.astype(str).apply(lambda c: c.str.contains(text, case=False, regex=False)).any().any()
    rows = [
        {"aspect": "koolbox dependency", "aevion_status": "present" if has(aevion_deps, "koolbox") else "not recorded", "rogii_status": "present and artifact-bound", "rogii_easier_than_aevion": False, "notes": "both rely on koolbox/Trainer-style execution boundaries"},
        {"aspect": "model bundle dependency", "aevion_status": "present" if has(aevion_art, "model") or has(aevion_art, "pkl") else "unknown", "rogii_status": "present: models/lightgbm-*, models/catboost-*, features.json/lgb*.pkl", "rogii_easier_than_aevion": False, "notes": "rogii has train-from-scratch fallback but exact LB path still depends on GPU/runtime and artifacts"},
        {"aspect": "cache artifact dependency", "aevion_status": "present" if has(aevion_art, "cache") else "unknown", "rogii_status": "present: CFG.artifacts_path data/train.csv and model caches", "rogii_easier_than_aevion": False, "notes": "raw rebuild possible but not exact/local cheap"},
        {"aspect": "projection artifact dependency", "aevion_status": "present/unknown", "rogii_status": "generated submission layers, sp45_projection_submission.csv, gold reports", "rogii_easier_than_aevion": False, "notes": "later layers depend on earlier generated real submissions"},
        {"aspect": "submission artifact dependency", "aevion_status": "blocked" if has(aevion_art, "submission") else "unknown", "rogii_status": "blocked: multiple submission.csv reads/writes", "rogii_easier_than_aevion": False, "notes": "cannot fake submissions"},
        {"aspect": "can import smoke", "aevion_status": str(not aevion_smoke.empty), "rogii_status": str(bool(smoke_df.loc[smoke_df.stage.eq('compile_source'), 'passed'].iloc[0])), "rogii_easier_than_aevion": True, "notes": "rogii raw source compiles, but safe import is blocked"},
        {"aspect": "can generate test prediction", "aevion_status": "no", "rogii_status": "no", "rogii_easier_than_aevion": False, "notes": "no real artifact-resolved prediction produced"},
        {"aspect": "can generate OOF", "aevion_status": "no" if aevion_oof.empty else str(aevion_oof.iloc[0].to_dict()), "rogii_status": str(oof_df.iloc[0].to_dict()), "rogii_easier_than_aevion": False, "notes": "fixed-CV OOF requires major separation from source top-level flow"},
        {"aspect": "can transplant logic", "aevion_status": "limited/blocked", "rogii_status": "auditable but not transplanted", "rogii_easier_than_aevion": False, "notes": "selector/gold logic is test/submission coupled"},
        {"aspect": "next action", "aevion_status": "Kaggle/artifact required", "rogii_status": "stop public-local reconstruction", "rogii_easier_than_aevion": False, "notes": "rogii is not a shorter local path"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_vs_aevion_comparison_v1.csv", index=False)
    (args.output_dir / "rogii7201_vs_aevion_comparison_v1.md").write_text("# rogii7201 vs Aevion Comparison V1\n\n" + md_table(df) + "\n", encoding="utf-8")
    return df


def maybe_registry(args: argparse.Namespace) -> None:
    return None


def final_report(smoke_df: pd.DataFrame, deps: pd.DataFrame, artifacts: pd.DataFrame, oof_df: pd.DataFrame, proj: pd.DataFrame, comp: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    missing_deps = deps[deps["blocks_execution"].astype(bool)] if not deps.empty else pd.DataFrame()
    blocking_art = artifacts[artifacts["blocks_exact_repro"].astype(bool)] if not artifacts.empty else pd.DataFrame()
    raw_rebuild = artifacts[artifacts["can_reconstruct_from_raw"].astype(bool)] if not artifacts.empty else pd.DataFrame()
    koolbox = deps[deps["import_name"].eq("koolbox")] if not deps.empty else pd.DataFrame()
    can_test = False
    can_oof = bool(oof_df["can_generate_oof"].iloc[0])
    has_transplant = bool(proj["can_transplant_to_fixed_cv"].astype(bool).any()) if not proj.empty else False
    final_class = "stop_public_local_reconstruction"
    rows = [
        {"question": "1. rogii7201 source compile/import smoke?", "answer": "compile yes; safe import no", "detail": str(smoke_df.to_dict("records"))},
        {"question": "2. largest blocker dependency or artifact?", "answer": "artifact plus artifact-bound dependency", "detail": f"deps={';'.join(missing_deps['import_name'].astype(str))}; blocking_artifacts={len(blocking_art)}"},
        {"question": "3. koolbox stub?", "answer": False, "detail": "koolbox Trainer is used for model fit/load; utility-only stub is not exact-safe"},
        {"question": "4. missing artifacts?", "answer": len(blocking_art), "detail": "; ".join(blocking_art["referenced_path"].astype(str).head(20))},
        {"question": "5. reconstructable from raw?", "answer": len(raw_rebuild), "detail": "; ".join(raw_rebuild["referenced_path"].astype(str).head(20))},
        {"question": "6. can generate test prediction?", "answer": can_test, "detail": "no real prediction generated; exact artifact/runtime gate failed"},
        {"question": "7. can generate OOF?", "answer": can_oof, "detail": oof_df.iloc[0].to_json()},
        {"question": "8. can attach to fixed CV?", "answer": False, "detail": "requires separating source-specific GroupKFold/koolbox/top-level submission layers"},
        {"question": "9. transplantable projection/overwrite/selector logic?", "answer": has_transplant, "detail": "auditable selector/gold/projection blocks exist but are submission/test/exact-output coupled"},
        {"question": "10. easier than Aevion?", "answer": False, "detail": "raw compile is easier, but exact blocker class is same or worse because the source chains public submissions and gold overlay"},
        {"question": "11. continue rogii or end public-local reconstruction?", "answer": "end public-local reconstruction", "detail": "shortest path is Kaggle environment reproduction/artifact mirroring"},
        {"question": "12. shortest next path?", "answer": "Kaggle environment reproduction / artifact mirroring", "detail": "mirror koolbox-offline, model/cache bundle, generated submission chain, and sample submission shape checks"},
        {"question": "final_classification", "answer": final_class, "detail": "no public-local exact/test/OOF path without Kaggle artifacts"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "rogii7201_exact_audit_v1_decision.csv", index=False)
    (args.output_dir / "rogii7201_exact_audit_v1_final_report.md").write_text(
        "\n".join(
            [
                "# rogii LB 7.201 Exact Audit V1",
                "",
                "Result: rogii raw source compiles, but exact import/execution is blocked by artifact-bound `koolbox`, Kaggle input/model/cache mounts, generated submission layers, and GPU training/runtime expectations. No fake rogii prediction or registry row was created.",
                "",
                md_table(df),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return df


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_path = select_source(args)
    source = read_source(source_path)
    exec_map = build_execution_map(source, args)
    artifacts = build_artifact_resolver(exec_map, args)
    deps = dependency_resolver(source, args)
    smoke_df = smoke(source, source_path, deps, artifacts, args)
    exact_inference_smoke(artifacts, deps, args)
    oof_df = oof_feasibility(args)
    proj = projection_selector_map(exec_map, args)
    comp = compare_aevion(deps, artifacts, smoke_df, oof_df, proj, args)
    maybe_registry(args)
    final_report(smoke_df, deps, artifacts, oof_df, proj, comp, args)


if __name__ == "__main__":
    main()
