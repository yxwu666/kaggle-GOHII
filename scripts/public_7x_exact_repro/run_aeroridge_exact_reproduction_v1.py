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


MODEL_NAME = "AeroRidge"
SOURCE_NAME = "svanikkolli__aeroridge-engine-v3.py"
RUN_ID = "aeroridge_exact_reproduction_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AeroRidge exact reproduction and transplant audit V1.")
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
    parser.add_argument("--prediction-registry-v3", type=Path, default=DEFAULT_OUTPUT_DIR / "public_prediction_registry_v3.csv")
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_OUTPUT_DIR / "public_model_family_taxonomy_v1.csv")
    return parser.parse_args()


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def strip_notebook_magic(source: str) -> str:
    kept = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            kept.append("# stripped notebook magic: " + line)
        else:
            kept.append(line)
    return "\n".join(kept) + "\n"


def candidate_sources(args: argparse.Namespace) -> list[Path]:
    roots = [args.public_sources_dir, args.triage_sources_dir]
    paths: list[Path] = []
    for root in roots:
        if root.exists():
            paths.extend(sorted(root.rglob("*.py")))
    return paths


def source_discovery(args: argparse.Namespace) -> pd.DataFrame:
    taxonomy = pd.read_csv(args.taxonomy) if args.taxonomy.exists() else pd.DataFrame()
    rows = []
    for path in candidate_sources(args):
        text = read_source(path)
        low = text.lower()
        source_name = path.name
        tax_row = taxonomy[taxonomy["source_name"].eq(source_name)] if not taxonomy.empty else pd.DataFrame()
        public_lb = tax_row["public_lb_if_known"].iloc[0] if not tax_row.empty else ""
        family = tax_row["family_id"].iloc[0] if not tax_row.empty else ""
        contains_ridge = bool("ridge" in low or "ridge_test_preds" in low)
        contains_plane = bool("formationplaneknn" in low or "formation_plane" in low or "plane-fit" in low)
        contains_ruler = bool("ruler" in low or "formation" in low)
        contains_model = bool(any(k in low for k in ["lightgbm", "catboost", "histgradientboosting", "xgboost", "ridge.fit", "model.fit"]))
        contains_projection = bool(any(k in low for k in ["projection", "overwrite", "submission", "clip", "blend"]))
        contains_external = bool(any(k in low for k in ["/kaggle/input", "read_csv", "read_pickle", "joblib", "np.load", "submission.csv"]))
        is_aeroridge = source_name == SOURCE_NAME or "aeroridge" in low
        score = sum([is_aeroridge, contains_ridge, contains_plane, contains_ruler, contains_model, contains_projection])
        if score == 0:
            continue
        rows.append(
            {
                "source_name": source_name,
                "source_path": str(path),
                "file_exists": path.exists(),
                "public_lb_if_known": public_lb,
                "likely_family": family or ("ridge_plane_ruler_family" if is_aeroridge or contains_plane else "unknown_or_fork"),
                "contains_ridge_logic": contains_ridge,
                "contains_plane_logic": contains_plane,
                "contains_ruler_logic": contains_ruler,
                "contains_model_inference": contains_model,
                "contains_submission_projection": contains_projection,
                "contains_external_artifact_reads": contains_external,
                "priority": 1 if source_name == SOURCE_NAME else 2 if is_aeroridge else 3,
                "notes": "primary AeroRidge source" if source_name == SOURCE_NAME else "candidate source with overlapping ridge/plane/submission terms",
            }
        )
    df = pd.DataFrame(rows).sort_values(["priority", "source_name"]).reset_index(drop=True)
    df.to_csv(args.output_dir / "aeroridge_source_discovery_v1.csv", index=False)
    return df


def select_source(discovery: pd.DataFrame) -> Path:
    if discovery.empty:
        raise FileNotFoundError("No AeroRidge source candidates found.")
    primary = discovery[discovery["source_name"].eq(SOURCE_NAME)]
    row = primary.iloc[0] if not primary.empty else discovery.iloc[0]
    return Path(row["source_path"])


def import_names(tree: ast.AST) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                rows.append({"module": alias.name.split(".")[0], "import_statement": f"import {alias.name}", "line": node.lineno})
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            rows.append({"module": mod.split(".")[0], "import_statement": f"from {mod} import {', '.join(a.name for a in node.names)}", "line": node.lineno})
    return rows


def required_imports(snippet: str) -> str:
    checks = {
        "pandas": ["pd.", "read_csv", "read_pickle", "to_csv"],
        "numpy": ["np.", "np.load", "polyfit", "interp"],
        "scipy": ["cKDTree", "savgol_filter", "scipy"],
        "sklearn": ["Ridge", "GroupKFold", "HistGradientBoostingRegressor", "sklearn"],
        "lightgbm": ["lightgbm", "LGBMRegressor", "lgb."],
        "catboost": ["catboost", "CatBoostRegressor", "Pool"],
        "xgboost": ["xgboost", "XGBRegressor"],
        "joblib": ["joblib", "Parallel", "delayed"],
        "numba": ["numba", "njit"],
        "bokeh": ["bokeh"],
        "seaborn": ["seaborn", "sns."],
        "IPython": ["display(", "IPython"],
    }
    mods = [mod for mod, needles in checks.items() if any(n in snippet for n in needles)]
    return "; ".join(mods)


def required_artifacts(snippet: str) -> str:
    patterns = [
        r"/kaggle/input/[^'\"\s,)]+",
        r"/kaggle/working/[^'\"\s,)]+",
        r"submission[_A-Za-z0-9.\-]*\.csv(?:\.gz)?",
        r"cross\.csv",
        r"tida_desc\.csv",
        r"[A-Za-z0-9_.\-]*\.pkl",
        r"[A-Za-z0-9_.\-]*\.cbm",
        r"[A-Za-z0-9_.\-]*\.json",
        r"[A-Za-z0-9_.\-]*\.npz",
        r"__horizontal_well\.csv",
        r"__typewell\.csv",
        r"sample_submission\.csv",
        r"train_features\.pkl",
        r"test_features\.pkl",
        r"models/[A-Za-z0-9_.\-/{}+]+",
    ]
    found: list[str] = []
    for pat in patterns:
        found.extend(re.findall(pat, snippet))
    if "joblib.load" in snippet:
        found.append("joblib model bundle")
    if "read_pickle" in snippet or ".to_pickle" in snippet:
        found.append("pickle feature/cache artifact")
    if "np.load" in snippet:
        found.append("numpy feature/context artifact")
    if "ARTIFACT_DIR" in snippet:
        found.append("ARTIFACT_DIR")
    return "; ".join(sorted(set(str(x) for x in found)))


def required_inputs(snippet: str) -> str:
    inputs = []
    low = snippet.lower()
    if "__horizontal_well" in low or "train_dir" in low or "test_dir" in low:
        inputs.append("raw train/test horizontal well CSVs")
    if "__typewell" in low:
        inputs.append("raw typewell CSVs")
    if "sample_submission" in low:
        inputs.append("sample_submission.csv")
    if "submission" in low and "read_csv" in low:
        inputs.append("public/intermediate submission CSVs")
    if "model.fit" in low or ".fit(" in low:
        inputs.append("training rows/features")
    return "; ".join(sorted(set(inputs)))


def block_purpose(name: str, snippet: str) -> str:
    low = f"{name}\n{snippet}".lower()
    if "import" in low and name == "imports":
        return "imports"
    if "find" in name.lower() or "path" in name.lower() or "sample_submission" in low:
        return "path definitions and data discovery"
    if "formationplaneknn" in low or "formation_plane" in low or "plane-fit" in low:
        return "ridge/plane/ruler construction"
    if "denseancc" in low or "beam_search" in low or "run_pf" in low:
        return "PF/beam/ANCC feature construction"
    if "ridge" in low and ("fit" in low or "predict" in low or "coef" in low):
        return "ridge stacking/model inference"
    if any(k in low for k in ["lightgbm", "catboost", "xgboost", "histgradient"]):
        return "GBDT model training/inference"
    if "joblib.load" in low or "read_pickle" in low or "np.load" in low:
        return "external model/cache artifact loading"
    if any(k in low for k in ["h_blend", "tida_desc", "cross.csv"]):
        return "external submission blend"
    if any(k in low for k in ["projection", "overwrite", "gate", "clip", "postprocess"]):
        return "projection/overwrite/clipping logic"
    if "to_csv" in low and "submission" in low:
        return "final submission writing"
    if "read_csv" in low:
        return "CSV input read"
    return "public source block"


def produced_outputs(snippet: str) -> str:
    outputs = []
    for match in re.findall(r"to_csv\(([^)\n]+)", snippet):
        outputs.append(match.strip()[:120])
    if "return" in snippet:
        outputs.append("return value")
    if "submission" in snippet.lower():
        outputs.append("submission/prediction candidate")
    return "; ".join(sorted(set(outputs)))


def local_run_gate(snippet: str) -> tuple[bool, str, str, str]:
    arts = required_artifacts(snippet)
    low = snippet.lower()
    blockers: list[str] = []
    blocker_type: list[str] = []
    if "/kaggle/input" in arts or "/kaggle/working" in arts:
        blockers.append("Kaggle path mount required by original source")
        blocker_type.append("kaggle_path")
    if any(x in arts for x in ["cross.csv", "tida_desc.csv"]) or ("h_blend" in low and "read_csv" in low):
        blockers.append("external submission blend inputs missing")
        blocker_type.append("submission_artifact")
    if any(x in arts for x in [".cbm", ".pkl", ".npz", "joblib model bundle", "pickle feature/cache artifact", "numpy feature/context artifact", "ARTIFACT_DIR"]):
        blockers.append("model/cache artifact may be required")
        blocker_type.append("model_or_cache_artifact")
    if "catboostregressor" in low or "lgbmregressor" in low or "histgradientboosting" in low:
        blockers.append("heavy model training/inference path; dry-run only")
        blocker_type.append("model_execution")
    if "formationplaneknn" in low or "formation_plane_tvt_formula" in low:
        if not blockers:
            return True, "", "", "transplant_candidate"
        return False, "; ".join(sorted(set(blocker_type))), "; ".join(sorted(set(blockers))), "transplant_candidate"
    if blockers:
        return False, "; ".join(sorted(set(blocker_type))), "; ".join(sorted(set(blockers))), "resolve artifacts before exact execution"
    return True, "", "", "eligible for guarded dry-run"


def ast_blocks(source: str) -> list[dict[str, Any]]:
    tree = ast.parse(source)
    lines = source.splitlines()
    rows: list[dict[str, Any]] = []
    order = 0
    imports = import_names(tree)
    if imports:
        order += 1
        lo, hi = min(int(x["line"]) for x in imports), max(int(x["line"]) for x in imports)
        snip = "\n".join(lines[lo - 1 : hi])
        can_run, bt, bd, action = local_run_gate(snip)
        rows.append(
            {
                "block_order": order,
                "block_name": "imports",
                "function_or_class": "",
                "line_range": f"{lo}-{hi}",
                "purpose": "imports",
                "required_inputs": "",
                "required_artifacts": required_artifacts(snip),
                "required_imports": required_imports(snip),
                "produces": "Python namespace",
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": action,
            }
        )
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        name = node.name
        lo, hi = int(node.lineno), int(getattr(node, "end_lineno", node.lineno))
        snip = "\n".join(lines[lo - 1 : hi])
        low = f"{name}\n{snip}".lower()
        interesting = any(
            k in low
            for k in [
                "read_csv",
                "read_pickle",
                "joblib",
                "np.load",
                "parquet",
                "ridge",
                "plane",
                "ruler",
                "formation",
                "beam",
                "pf_",
                "lightgbm",
                "catboost",
                "xgboost",
                "projection",
                "overwrite",
                "clip",
                "submission",
                "h_blend",
                "train_and_predict",
            ]
        )
        if not interesting:
            continue
        order += 1
        can_run, bt, bd, action = local_run_gate(snip)
        rows.append(
            {
                "block_order": order,
                "block_name": name,
                "function_or_class": type(node).__name__,
                "line_range": f"{lo}-{hi}",
                "purpose": block_purpose(name, snip),
                "required_inputs": required_inputs(snip),
                "required_artifacts": required_artifacts(snip),
                "required_imports": required_imports(snip),
                "produces": produced_outputs(snip),
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": action,
            }
        )
    return rows


def top_level_blocks(source: str, start_order: int) -> list[dict[str, Any]]:
    lines = source.splitlines()
    rows: list[dict[str, Any]] = []
    order = start_order
    keys = [
        "read_csv",
        "read_pickle",
        "joblib.load",
        "np.load",
        "read_parquet",
        "to_parquet",
        "to_csv",
        "submission",
        "FormationPlaneKNN",
        "formation_plane",
        "ridge_test",
        "Ridge(",
        "h_blend",
        "cross.csv",
        "tida_desc",
        "overwrite",
        "projection",
        "clip",
    ]
    for i, line in enumerate(lines, start=1):
        if not any(k in line for k in keys):
            continue
        lo, hi = max(1, i - 2), min(len(lines), i + 2)
        snip = "\n".join(lines[lo - 1 : hi])
        order += 1
        can_run, bt, bd, action = local_run_gate(snip)
        rows.append(
            {
                "block_order": order,
                "block_name": f"top_level_line_{i}",
                "function_or_class": "top_level",
                "line_range": f"{lo}-{hi}",
                "purpose": block_purpose("top_level", snip),
                "required_inputs": required_inputs(snip),
                "required_artifacts": required_artifacts(snip),
                "required_imports": required_imports(snip),
                "produces": produced_outputs(snip),
                "can_run_locally": can_run,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": action,
            }
        )
    return rows


def build_execution_map(source: str, output_dir: Path) -> pd.DataFrame:
    rows = ast_blocks(source)
    rows.extend(top_level_blocks(source, len(rows)))
    df = pd.DataFrame(rows).drop_duplicates(["block_name", "line_range"]).sort_values("block_order")
    df.to_csv(output_dir / "aeroridge_execution_map_v1.csv", index=False)
    return df


def raw_dirs(args: argparse.Namespace) -> list[Path]:
    cfg = read_simple_yaml(args.raw_config) if args.raw_config.exists() else {}
    return [Path(v) for k, v in cfg.items() if k.endswith("_dir")]


def artifact_kind(artifact: str) -> str:
    low = artifact.lower()
    if "__horizontal_well" in low or "__typewell" in low or "sample_submission" in low:
        return "raw_data"
    if "submission" in low or "cross.csv" in low or "tida_desc" in low or low.endswith(".csv"):
        return "submission_or_prediction"
    if any(x in low for x in [".pkl", ".cbm", ".npz", "joblib", "model", "artifact_dir"]):
        return "model_bundle"
    if low.endswith(".json"):
        return "feature_or_manifest"
    if "/kaggle/input" in low:
        return "kaggle_path"
    return "other"


def build_artifact_resolver(execution: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    dirs = raw_dirs(args)
    rows = []
    seen = set()
    for _, block in execution.iterrows():
        for art in [x.strip() for x in str(block["required_artifacts"]).split(";") if x.strip()]:
            key = (str(block["block_name"]), art)
            if key in seen:
                continue
            seen.add(key)
            kind = artifact_kind(art)
            low = art.lower()
            local_path = ""
            local_available = False
            if kind == "raw_data":
                for d in dirs:
                    if d.exists():
                        local_available = True
                        local_path = str(d)
                        break
            can_reconstruct = bool(
                kind == "raw_data"
                or (
                    any(x in str(block["purpose"]).lower() for x in ["ridge/plane/ruler", "projection/overwrite/clipping"])
                    and not any(x in low for x in ["submission", ".pkl", ".cbm", ".npz", "joblib"])
                )
            )
            blocks = bool(kind in {"submission_or_prediction", "model_bundle", "feature_or_manifest", "kaggle_path"} and not local_available)
            rows.append(
                {
                    "artifact_id": f"AER{len(rows)+1:03d}",
                    "referenced_path": art,
                    "file_name_or_glob": Path(art).name if "/" in art or "\\" in art else art,
                    "artifact_type": kind,
                    "used_by_block": block["block_name"],
                    "required_for_import": False,
                    "required_for_ridge_plane_logic": bool("formation" in low or "plane" in low or "ridge" in low or "ruler" in low or "horizontal_well" in low or "typewell" in low),
                    "required_for_model_inference": bool(kind in {"model_bundle", "feature_or_manifest"} or "model" in low),
                    "required_for_submission_projection": bool("submission" in low or "projection" in str(block["purpose"]).lower() or "overwrite" in str(block["purpose"]).lower()),
                    "local_equivalent_available": local_available,
                    "local_equivalent_path": local_path,
                    "can_reconstruct_from_raw": can_reconstruct,
                    "can_stub_safely": False,
                    "blocks_exact_repro": blocks,
                    "priority": "P0" if kind in {"submission_or_prediction", "model_bundle"} else "P1" if kind in {"kaggle_path", "feature_or_manifest"} else "P2",
                    "notes": "Exact artifact required; do not fake." if blocks else "Local raw mapping can satisfy this artifact." if local_available else "Raw-data reconstructable logic candidate." if can_reconstruct else "",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aeroridge_artifact_resolver_v1.csv", index=False)
    return df


def dependency_resolver(source: str, output_dir: Path) -> pd.DataFrame:
    tree = ast.parse(source)
    rows = []
    optional_or_display = {"bokeh", "IPython", "seaborn", "matplotlib", "xgboost", "tabicl"}
    pip_installable = {"lightgbm", "catboost", "numba", "seaborn", "sklearn", "scipy", "pandas", "numpy", "joblib", "matplotlib", "bokeh", "IPython", "xgboost"}
    seen = set()
    for imp in import_names(tree):
        mod = imp["module"]
        if not mod or mod in seen:
            continue
        seen.add(mod)
        avail = importlib.util.find_spec(mod) is not None
        artifact_bound = mod == "koolbox"
        blocks = bool((not avail) and (artifact_bound or mod not in optional_or_display) and mod not in pip_installable)
        note = ""
        if mod == "koolbox":
            note = "koolbox import found; treat as artifact-bound unless source inspection proves utility-only."
        elif mod == "tabicl":
            note = "optional TabICL branch with ROGII_RUN_TABICL=0 skip path; exact TabICL inference still requires wheel/checkpoint artifacts."
        elif mod in optional_or_display:
            note = "display or optional experiment dependency; not needed for static audit."
        elif mod in {"lightgbm", "catboost", "xgboost"}:
            note = "model dependency; exact model path may still be blocked by runtime/artifacts."
        elif mod == "numba":
            note = "AeroRidge has fallback-style JIT sections; missing numba is lighter than Aevion koolbox."
        rows.append(
            {
                "import_name": mod,
                "available_locally": avail,
                "pip_installable": mod in pip_installable,
                "local_stub_possible": mod in optional_or_display,
                "artifact_bound_dependency": artifact_bound,
                "blocks_execution": blocks,
                "notes": note,
            }
        )
    df = pd.DataFrame(rows).sort_values("import_name")
    df.to_csv(output_dir / "aeroridge_dependency_resolver_v1.csv", index=False)
    return df


def smoke(source: str, source_path: Path, deps: pd.DataFrame, artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    try:
        compile(source, str(source_path), "exec")
        rows.append({"stage": "compile_source", "status": "pass", "detail": "source compiles after magic-strip guard"})
    except Exception as exc:
        rows.append({"stage": "compile_source", "status": "fail", "detail": repr(exc)})
    dep_blockers = deps[deps["blocks_execution"].eq(True)]
    rows.append(
        {
            "stage": "import_dependencies",
            "status": "blocked" if not dep_blockers.empty else "pass",
            "detail": "; ".join(dep_blockers["import_name"].tolist()) if not dep_blockers.empty else "no hard import blockers in static audit",
        }
    )
    dirs = raw_dirs(args)
    rows.append(
        {
            "stage": "initialize_paths",
            "status": "pass" if dirs and all(d.exists() for d in dirs) else "blocked",
            "detail": "; ".join(str(d) for d in dirs),
        }
    )
    blockers = artifacts[artifacts["blocks_exact_repro"].eq(True)]
    rows.append(
        {
            "stage": "dry_run_artifact_check",
            "status": "blocked" if not blockers.empty else "pass",
            "detail": f"{len(blockers)} blocking exact artifacts" if not blockers.empty else "all exact artifacts available",
        }
    )
    rows.append({"stage": "stop_before_model_execution", "status": "stopped", "detail": "static audit only; original model/submission source not executed"})
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aeroridge_import_smoke_v1_status.csv", index=False)
    (args.output_dir / "aeroridge_import_smoke_v1_report.md").write_text("# AeroRidge Import Smoke V1\n\n" + md_table(df) + "\n", encoding="utf-8")
    return df


def exact_inference_smoke(artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    blockers = artifacts[artifacts["blocks_exact_repro"].eq(True)]
    if blockers.empty:
        detail = "all artifacts appear available, but exact execution is intentionally not launched by audit runner"
        status = "ready_not_run"
    else:
        detail = f"{len(blockers)} exact blockers; no AeroRidge test prediction generated"
        status = "blocked"
    rows = [
        {"stage": "artifact_gate", "status": status, "detail": detail},
        {"stage": "test_prediction_generated", "status": False, "detail": "no fake AeroRidge prediction generated"},
        {"stage": "prediction_contract", "status": "not_written", "detail": "aeroridge_test_predictions.parquet absent by design while blocked"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aeroridge_exact_inference_smoke_v1_status.csv", index=False)
    report = [
        "# AeroRidge Exact Inference Smoke V1",
        "",
        "Exact AeroRidge inference was not executed because the original source still has unresolved artifact/model/submission gates.",
        "No `aeroridge_test_predictions.parquet` was generated.",
        "",
        md_table(df),
    ]
    (args.output_dir / "aeroridge_exact_inference_smoke_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df


def oof_feasibility(execution: pd.DataFrame, artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    has_raw_plane = execution["purpose"].astype(str).str.contains("ridge/plane/ruler", case=False, regex=False).any()
    has_training = execution["purpose"].astype(str).str.contains("model training|ridge stacking|GBDT", case=False, regex=True).any()
    has_model_artifact = artifacts["artifact_type"].astype(str).isin(["model_bundle", "feature_or_manifest"]).any()
    has_submission_artifact = artifacts["artifact_type"].astype(str).eq("submission_or_prediction").any()
    can_reconstruct_plane = bool(has_raw_plane)
    rows = [
        {
            "can_generate_oof": False,
            "can_use_fixed_folds": bool(can_reconstruct_plane),
            "needs_training": bool(has_training),
            "needs_pretrained_models": bool(has_model_artifact),
            "needs_public_submission_artifacts": bool(has_submission_artifact),
            "can_reconstruct_ridge_plane_from_raw": can_reconstruct_plane,
            "required_code_changes": "extract formation-plane/ruler raw-data component into fixed-CV runner; do not run full AeroRidge bundle",
            "estimated_runtime": "medium for raw formation-plane component; high for full model/CV",
            "leakage_risk_points": "formation imputer must fit on train-fold wells only; no validation/test target use; public submissions cannot train weights",
            "next_action": "local_ridge_reconstruction_next" if can_reconstruct_plane else "switch_to_dwt",
        }
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aeroridge_oof_feasibility_v1.csv", index=False)
    return df


def transplant_feasibility(execution: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    text = "\n".join(execution["block_name"].astype(str) + " " + execution["purpose"].astype(str))
    candidates = [
        ("ridge-plane prior", "FormationPlaneKNN / formation_plane_tvt_formula", True, "high"),
        ("formation ruler", "FORMATION columns and typewell alignment blocks", True, "medium"),
        ("geometric projection", "formation_plane_gate / slope_clip_absolute_candidate", True, "medium"),
        ("overwrite mask", "submission/projection/overwrite top-level blocks", False, "low"),
        ("clipping / cap logic", "clip_delta_by_train_quantiles / causal_slope_clip_by_well", True, "medium"),
        ("confidence score", "formation_plane_prefix_rmse / min_dist gate", True, "medium"),
        ("fallback rule", "write_constant_anchor_fallback_submission", True, "low"),
        ("full GBDT residual model", "LightGBM/CatBoost/HGB/XGBoost model blocks", False, "medium"),
        ("external h_blend", "h_blend / cross.csv / tida_desc.csv", False, "unknown"),
    ]
    rows = []
    for name, block, raw_only, gain in candidates:
        present = any(token.lower() in text.lower() for token in name.replace("/", " ").split()) or block.split()[0].lower() in text.lower()
        rows.append(
            {
                "component_name": name,
                "source_function_or_block": block,
                "depends_on_target": bool(name in {"full GBDT residual model"} or "CV" in block),
                "depends_on_test_submission": bool(name in {"overwrite mask", "external h_blend"}),
                "depends_on_model_bundle": bool(name in {"full GBDT residual model"}),
                "depends_on_raw_data_only": bool(raw_only),
                "can_transplant_to_fixed_cv": bool(raw_only and present),
                "expected_diversity_vs_selector_projection": "high" if name in {"ridge-plane prior", "formation ruler"} else "medium" if raw_only else "low",
                "expected_gain_level": gain,
                "implementation_difficulty": "medium" if raw_only else "high",
                "leakage_risk": "medium: must build fold-local formation imputers" if raw_only else "high: submission/model artifact coupling",
                "notes": "source-present" if present else "not clearly isolated in source map",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aeroridge_transplant_feasibility_v1.csv", index=False)
    report = [
        "# AeroRidge Transplant Feasibility V1",
        "",
        "AeroRidge exact full inference is artifact/runtime blocked, but the formation-plane/ruler component is visible and appears raw-data reconstructable.",
        "The transplant path should extract only fold-local formation-plane/ruler features and evaluate them against Selector Projection Reference V1.",
        "",
        md_table(df),
    ]
    (args.output_dir / "aeroridge_transplant_feasibility_v1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df


def local_reconstruction_prompt(transplant: pd.DataFrame, inference: pd.DataFrame, args: argparse.Namespace) -> bool:
    exact_blocked = inference["status"].astype(str).str.contains("blocked", case=False, regex=False).any()
    feasible = transplant["can_transplant_to_fixed_cv"].eq(True).any()
    medium_high = transplant.loc[transplant["can_transplant_to_fixed_cv"].eq(True), "expected_diversity_vs_selector_projection"].isin(["medium", "high"]).any()
    trigger = bool(exact_blocked and feasible and medium_high)
    if trigger:
        lines = [
            "# AeroRidge Local Reconstruction Next Prompt",
            "",
            "Start `AeroRidge Local Ridge-Plane Reconstruction V1`.",
            "",
            "Requirements:",
            "1. Do not reproduce the full AeroRidge model bundle.",
            "2. Recover only the raw-data ridge-plane/ruler component: FormationPlaneKNN, formation-plane TVT formula, confidence/gate, and slope/clipping guard.",
            "3. Fit all formation imputers fold-locally with frozen fixed CV train wells only.",
            "4. Compare against Selector Projection Reference V1.",
            "5. Output OOF predictions under the public prediction contract.",
            "6. Report RMSE, residual correlation, top10 catastrophic mean, and whether the signal enters the formal ensemble pool.",
            "7. Do not use S6, Triple-Signal, Strong Candidate, or public submissions as AeroRidge substitutes.",
        ]
        (args.output_dir / "aeroridge_local_reconstruction_next_prompt.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return trigger


def update_registry(args: argparse.Namespace, inference: pd.DataFrame) -> pd.DataFrame:
    reg = pd.read_csv(args.prediction_registry_v3) if args.prediction_registry_v3.exists() else pd.DataFrame()
    # No AeroRidge row is added while exact prediction is absent.
    reg.to_csv(args.output_dir / "public_prediction_registry_v4.csv", index=False)
    return reg


def decision_report(
    args: argparse.Namespace,
    source_path: Path,
    discovery: pd.DataFrame,
    smoke_df: pd.DataFrame,
    artifacts: pd.DataFrame,
    deps: pd.DataFrame,
    oof: pd.DataFrame,
    transplant: pd.DataFrame,
    local_prompt_written: bool,
) -> str:
    blockers = artifacts[artifacts["blocks_exact_repro"].eq(True)]
    missing = blockers["referenced_path"].drop_duplicates().head(40).tolist()
    raw_rebuild = artifacts[artifacts["can_reconstruct_from_raw"].eq(True)]["referenced_path"].drop_duplicates().head(40).tolist()
    source_found = source_path.exists()
    import_status = smoke_df.loc[smoke_df["stage"].eq("import_dependencies"), "status"].iloc[0]
    artifact_status = smoke_df.loc[smoke_df["stage"].eq("dry_run_artifact_check"), "status"].iloc[0]
    max_blocker = "artifact" if artifact_status == "blocked" else "dependency" if import_status == "blocked" else "none"
    can_test = False
    can_oof = bool(oof["can_generate_oof"].iloc[0])
    fixed_cv = bool(oof["can_use_fixed_folds"].iloc[0])
    transplantable = bool(transplant["can_transplant_to_fixed_cv"].eq(True).any())
    if local_prompt_written:
        final_class = "local_ridge_reconstruction_next"
    elif transplantable:
        final_class = "artifact_blocked_but_transplantable"
    elif not blockers.empty:
        final_class = "switch_to_dwt"
    else:
        final_class = "test_prediction_generated" if can_test else "oof_feasible_next" if fixed_cv else "stop"
    lines = [
        "# AeroRidge Exact Reproduction V1 Report",
        "",
        f"1. AeroRidge source located: `{source_found}` at `{source_path}`.",
        f"2. Import smoke: compile `{smoke_df.loc[smoke_df['stage'].eq('compile_source'), 'status'].iloc[0]}`; dependencies `{import_status}`.",
        f"3. Largest blocker: `{max_blocker}`.",
        f"4. Missing artifacts: `{missing}`.",
        f"5. Raw-reconstructable ridge-plane/ruler artifacts: `{raw_rebuild}`.",
        f"6. Test prediction generated: `{can_test}`; no fake AeroRidge prediction was written.",
        f"7. OOF generated: `{can_oof}`.",
        f"8. Fixed CV possible: `{fixed_cv}` for extracted raw ridge-plane/ruler component, not the full public bundle.",
        f"9. Ridge-plane/ruler transplant feasible: `{transplantable}`.",
        "10. Decision: stop hard exact AeroRidge until artifacts are mirrored; continue with local raw-data ridge-plane/ruler reconstruction.",
        "11. If AeroRidge transplant fails, next target: `DWT-based 9.251`.",
        "",
        f"Final classification: `{final_class}`",
    ]
    (args.output_dir / "aeroridge_exact_reproduction_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if final_class in {"switch_to_dwt", "artifact_blocked_no_path"}:
        (args.output_dir / "aeroridge_stop_and_switch_note.md").write_text(
            "# AeroRidge Stop And Switch Note\n\nAeroRidge exact reproduction and transplant are both blocked. Switch to `DWT-based 9.251` next.\n",
            encoding="utf-8",
        )
        (args.output_dir / "dwt_next_prompt.md").write_text(
            "# DWT Next Prompt Draft\n\nStart `DWT-based 9.251 Exact Reproduction V1`. Focus on dtw_dwt_waveform_family waveform-alignment diversity, artifact resolution, OOF/test feasibility, and no substitution with current S6/Triple/Strong predictions.\n",
            encoding="utf-8",
        )
    return final_class


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    discovery = source_discovery(args)
    src = select_source(discovery)
    source = strip_notebook_magic(read_source(src))
    execution = build_execution_map(source, args.output_dir)
    artifacts = build_artifact_resolver(execution, args)
    deps = dependency_resolver(source, args.output_dir)
    smoke_df = smoke(source, src, deps, artifacts, args)
    inference = exact_inference_smoke(artifacts, args)
    oof = oof_feasibility(execution, artifacts, args)
    transplant = transplant_feasibility(execution, args)
    local_prompt_written = local_reconstruction_prompt(transplant, inference, args)
    update_registry(args, inference)
    decision_report(args, src, discovery, smoke_df, artifacts, deps, oof, transplant, local_prompt_written)


if __name__ == "__main__":
    main()
