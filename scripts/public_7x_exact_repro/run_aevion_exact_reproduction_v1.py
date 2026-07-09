from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, read_simple_yaml
from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table


MODEL_NAME = "Aevion_LB_7159"
SOURCE_NAME = "aevionlabs__public-score-rogii-lb-7-159.py"
PUBLIC_LB = "7.159"
RUN_ID = "aevion_exact_reproduction_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aevion LB 7.159 exact reproduction audit V1.")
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
    parser.add_argument("--prediction-registry-v1", type=Path, default=DEFAULT_OUTPUT_DIR / "public_prediction_registry_v1.csv")
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_OUTPUT_DIR / "public_model_family_taxonomy_v1.csv")
    return parser.parse_args()


def source_path(args: argparse.Namespace) -> Path:
    return args.source if args.source.exists() else args.triage_source


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def line_range(node: ast.AST) -> str:
    return f"{getattr(node, 'lineno', 1)}-{getattr(node, 'end_lineno', getattr(node, 'lineno', 1))}"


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


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def literal_path(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "<f-string>"
    if isinstance(node, ast.BinOp):
        return f"{literal_path(node.left)}/{literal_path(node.right)}"
    return ""


def purpose_for(name: str, text: str) -> str:
    low = f"{name} {text}".lower()
    if "import" in low:
        return "imports and dependency setup"
    if "cfg" in low or "path" in low:
        return "path/configuration setup"
    if "read_csv" in low:
        return "dataframe input loading"
    if "joblib.load" in low or "catboost" in low or "lgbm" in low or "trainer" in low:
        return "model loading/training/inference"
    if "particle" in low or "pf_lik" in low:
        return "particle-filter prediction"
    if "beam" in low:
        return "beam search prediction"
    if "multi_scale_ncc" in low or "denseancc" in low or "ancc" in low:
        return "ANCC/NCC feature construction"
    if "formationplaneknn" in low or "ridge" in low or "plane" in low:
        return "ridge-plane/ruler feature or stack"
    if "selector" in low:
        return "selector variant logic"
    if "projection" in low or "overwrite" in low or "submission" in low:
        return "final projection/overwrite/submission"
    return "public source block"


def required_imports_for(snippet: str) -> str:
    modules = []
    for mod, needles in {
        "pandas": ["pd.", "read_csv"],
        "numpy": ["np."],
        "joblib": ["joblib", "Parallel", "delayed"],
        "koolbox": ["koolbox", "Trainer"],
        "lightgbm": ["LGBMRegressor"],
        "catboost": ["CatBoostRegressor"],
        "numba": ["njit"],
        "scipy": ["cKDTree", "savgol_filter"],
    }.items():
        if any(n in snippet for n in needles):
            modules.append(mod)
    return "; ".join(modules)


def required_artifacts_for(snippet: str) -> str:
    arts = []
    for pattern in [
        r"/kaggle/input/[^'\"\s)]+",
        r"submission\.csv",
        r"\*\.pkl",
        r"lgb\*\.pkl",
        r"models/[A-Za-z0-9_\-{}+]+",
        r"train\.csv",
        r"sample_submission\.csv",
        r"__horizontal_well\.csv",
        r"__typewell\.csv",
        r"koolbox-offline",
    ]:
        arts.extend(re.findall(pattern, snippet))
    if "CFG.artifacts_path" in snippet:
        arts.append("CFG.artifacts_path")
    if "joblib.load" in snippet:
        arts.append("joblib model bundle")
    return "; ".join(sorted(set(arts)))


def can_run_locally(snippet: str) -> tuple[bool, str, str]:
    arts = required_artifacts_for(snippet)
    imports = required_imports_for(snippet)
    blockers = []
    if "koolbox" in imports:
        blockers.append("missing/import-bound koolbox")
    if any(x in arts for x in ["CFG.artifacts_path", "joblib model bundle", "*.pkl", "lgb*.pkl"]):
        blockers.append("missing pretrained model/artifact bundle")
    if "/kaggle/input" in arts or "koolbox-offline" in arts:
        blockers.append("missing Kaggle input mount")
    if "submission.csv" in arts:
        blockers.append("requires prior submission artifact")
    if blockers:
        return False, "artifact_or_dependency", "; ".join(sorted(set(blockers)))
    return True, "", ""


def build_execution_map(source: str, path: Path, output_dir: Path) -> pd.DataFrame:
    tree = ast.parse(source)
    lines = source.splitlines()
    blocks: list[dict[str, Any]] = []
    order = 0
    import_lines = [r["line"] for r in import_names(tree) if int(r["line"]) <= 60]
    if import_lines:
        order += 1
        snippet = "\n".join(lines[min(import_lines) - 1 : max(import_lines)])
        local, btype, bdetail = can_run_locally(snippet)
        blocks.append(
            {
                "block_order": order,
                "block_name": "imports",
                "function_or_class": "",
                "line_range": f"{min(import_lines)}-{max(import_lines)}",
                "purpose": "imports and dependency setup",
                "required_inputs": "",
                "required_artifacts": required_artifacts_for(snippet),
                "required_imports": required_imports_for(snippet),
                "produces": "Python namespace",
                "can_run_locally": local,
                "blocker_type": btype,
                "blocker_detail": bdetail,
                "next_action": "resolve missing imports before executing source",
            }
        )
    interesting = [
        "CFG",
        "run_particle_filter",
        "run_pf_lik_ensemble_scales",
        "beam_search",
        "_beam_jit",
        "multi_scale_ncc",
        "FormationPlaneKNN",
        "DenseANCCImputer",
        "selector_well_code",
        "apply_selector_variant",
        "build_well",
        "main",
        "_merge_blend_inputs",
        "_gold_candidate_pool",
        "_gold_reapply_guarded_contact_override",
        "xr_run",
    ]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and (node.name in interesting or any(k.lower() in node.name.lower() for k in ["beam", "selector", "gold", "ridge", "projection"])):
            order += 1
            lr = line_range(node)
            lo, hi = [int(x) for x in lr.split("-")]
            snippet = "\n".join(lines[lo - 1 : hi])
            local, btype, bdetail = can_run_locally(snippet)
            blocks.append(
                {
                    "block_order": order,
                    "block_name": node.name,
                    "function_or_class": type(node).__name__,
                    "line_range": lr,
                    "purpose": purpose_for(node.name, snippet),
                    "required_inputs": "raw well csvs" if "__horizontal_well" in snippet or "__typewell" in snippet else "",
                    "required_artifacts": required_artifacts_for(snippet),
                    "required_imports": required_imports_for(snippet),
                    "produces": "features/predictions/submission component" if "return" in snippet else "side effects",
                    "can_run_locally": local,
                    "blocker_type": btype,
                    "blocker_detail": bdetail,
                    "next_action": "map artifacts and run only after dependencies resolve" if not local else "eligible for dry-run after path guard",
                }
            )
    for i, line in enumerate(lines, start=1):
        if any(k in line for k in ["pd.read_csv", "joblib.load", "np.load", "pickle", ".parquet", "ridge_test_preds", "to_csv(\"submission.csv", "to_csv(\"submission.csv", "submission.csv"]):
            order += 1
            lo, hi = max(1, i - 2), min(len(lines), i + 2)
            snippet = "\n".join(lines[lo - 1 : hi])
            local, btype, bdetail = can_run_locally(snippet)
            blocks.append(
                {
                    "block_order": order,
                    "block_name": f"top_level_line_{i}",
                    "function_or_class": "top_level",
                    "line_range": f"{lo}-{hi}",
                    "purpose": purpose_for("top_level", snippet),
                    "required_inputs": "csv/parquet/model input",
                    "required_artifacts": required_artifacts_for(snippet),
                    "required_imports": required_imports_for(snippet),
                    "produces": "loaded artifact or written submission" if "to_csv" in snippet else "loaded dataframe/model",
                    "can_run_locally": local,
                    "blocker_type": btype,
                    "blocker_detail": bdetail,
                    "next_action": "resolve referenced artifact; do not fake",
                }
            )
    df = pd.DataFrame(blocks).drop_duplicates(["block_name", "line_range"]).sort_values("block_order")
    df.to_csv(output_dir / "aevion_execution_map_v1.csv", index=False)
    return df


def build_artifact_resolver(execution: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    raw_cfg = read_simple_yaml(args.raw_config)
    local_paths = [Path(v) for k, v in raw_cfg.items() if k.endswith("_dir")]
    rows = []
    seen: set[tuple[str, str]] = set()
    for _, block in execution.iterrows():
        arts = [a.strip() for a in str(block["required_artifacts"]).split(";") if a.strip()]
        for art in arts:
            key = (str(block["block_name"]), art)
            if key in seen:
                continue
            seen.add(key)
            is_raw = "__horizontal_well" in art or "__typewell" in art or "sample_submission" in art or "train.csv" in art
            local_equiv = ""
            local_available = False
            if is_raw:
                for lp in local_paths:
                    if lp.exists():
                        local_equiv = str(lp)
                        local_available = True
                        break
            is_model = any(x in art.lower() for x in ["pkl", "joblib", "model", "lgb", "catboost"])
            is_submission = "submission.csv" in art
            is_koolbox = "koolbox" in art.lower()
            rows.append(
                {
                    "artifact_id": f"A{len(rows)+1:03d}",
                    "referenced_path": art,
                    "file_name_or_glob": Path(art).name if "/" in art or "\\" in art else art,
                    "artifact_type": "raw_data" if is_raw else "model_bundle" if is_model else "submission_file" if is_submission else "koolbox" if is_koolbox else "kaggle_path",
                    "used_by_block": block["block_name"],
                    "required_for_import": bool(is_koolbox),
                    "required_for_feature_construction": bool(is_raw),
                    "required_for_model_inference": bool(is_model),
                    "required_for_submission_projection": bool(is_submission or "projection" in str(block["purpose"]).lower()),
                    "local_equivalent_available": local_available,
                    "local_equivalent_path": local_equiv,
                    "can_reconstruct_from_raw": bool(is_raw or ("FormationPlaneKNN" in str(block["block_name"]) or "DenseANCC" in str(block["block_name"]))),
                    "can_stub_safely": bool(is_koolbox and str(block["purpose"]) == "imports and dependency setup"),
                    "blocks_exact_repro": bool((is_model or is_submission or is_koolbox) and not local_available),
                    "priority": "P0" if is_model or is_koolbox else "P1" if is_submission else "P2",
                    "notes": "Do not fake pretrained/public artifact." if is_model or is_submission else "Local raw-data mapping may satisfy this input." if is_raw else "",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aevion_artifact_resolver_v1.csv", index=False)
    return df


def dependency_category(module: str, available: bool, source: str) -> str:
    if available:
        return "available"
    if module == "koolbox":
        return "artifact_bound_dependency"
    if module in {"lightgbm", "catboost", "numba", "sklearn", "scipy", "pandas", "numpy", "matplotlib", "seaborn", "joblib"}:
        return "pip_installable"
    if "/kaggle/input" in source:
        return "kaggle_environment_required"
    return "local_stub_possible"


def build_dependency_resolver(source: str, output_dir: Path) -> pd.DataFrame:
    tree = ast.parse(source)
    rows = []
    for imp in import_names(tree):
        mod = imp["module"]
        if not mod:
            continue
        available = importlib.util.find_spec(mod) is not None
        rows.append(
            {
                "module": mod,
                "import_statement": imp["import_statement"],
                "line": imp["line"],
                "local_available": available,
                "dependency_category": dependency_category(mod, available, source),
                "used_for": "koolbox Trainer wrapper/model training" if mod == "koolbox" else "public source import",
                "safe_to_stub": bool(mod == "koolbox"),
                "stub_scope": "import smoke only; not exact inference" if mod == "koolbox" else "",
                "exact_repro_blocker": bool(mod == "koolbox" and not available),
                "notes": "Trainer is used for LightGBM/CatBoost/ridge wrappers; cannot stub for exact model execution." if mod == "koolbox" else "",
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(["module", "import_statement", "line"])
    df.to_csv(output_dir / "aevion_dependency_resolver_v1.csv", index=False)
    kool = df[df["module"].eq("koolbox")]
    lines = [
        "# Aevion Koolbox Resolution V1",
        "",
        "- Import locations: `import koolbox` and `from koolbox import Trainer`.",
        "- Called classes/functions: `Trainer` at public source model wrapper blocks.",
        "- Usage: core model/artifact loading and training wrapper, not only display.",
        f"- Local availability: `{bool(kool['local_available'].any()) if not kool.empty else False}`",
        "- Safe to stub: `yes` for compile/import smoke only; `no` for exact inference or OOF.",
        "- Minimal stub plan if needed: define a `Trainer` class that raises immediately on `fit`, `predict`, or artifact access so dry-run can prove import boundaries without producing predictions.",
        "- Exact blocker: original Aevion expects Kaggle `koolbox-offline` or compatible package plus public model artifacts.",
    ]
    (PROJECT_ROOT / "docs" / "public_7x").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "docs" / "public_7x" / "aevion_koolbox_resolution_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def import_smoke(source: str, path: Path, deps: pd.DataFrame, artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    try:
        compile(source, str(path), "exec")
        rows.append({"stage": "compile_source", "status": "pass", "detail": "source compiles as Python"})
    except Exception as exc:
        rows.append({"stage": "compile_source", "status": "fail", "detail": repr(exc)})
    missing = deps[(~deps["local_available"]) & deps["exact_repro_blocker"]]
    rows.append(
        {
            "stage": "import_dependencies",
            "status": "blocked" if not missing.empty else "pass",
            "detail": "; ".join(missing["module"].drop_duplicates().tolist()) if not missing.empty else "all exact-critical imports available",
        }
    )
    raw_cfg = read_simple_yaml(args.raw_config)
    raw_dirs = [Path(v) for k, v in raw_cfg.items() if k.endswith("_dir")]
    raw_ok = all(p.exists() for p in raw_dirs) and bool(raw_dirs)
    rows.append({"stage": "initialize_paths", "status": "pass" if raw_ok else "blocked", "detail": "; ".join(str(p) for p in raw_dirs)})
    blocking = artifacts[artifacts["blocks_exact_repro"]]
    rows.append(
        {
            "stage": "dry_run_artifact_check",
            "status": "blocked" if not blocking.empty else "pass",
            "detail": f"{len(blocking)} blocking artifact references" if not blocking.empty else "no blocking artifacts found",
        }
    )
    rows.append(
        {
            "stage": "stop_before_model_execution",
            "status": "stopped",
            "detail": "stopped before executing Aevion model logic; exact artifacts are unresolved",
        }
    )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "aevion_import_smoke_v1_status.csv", index=False)
    lines = ["# Aevion Import Smoke V1", "", md_table(df)]
    (args.output_dir / "aevion_import_smoke_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def inference_and_oof(artifacts: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    blocking = artifacts[artifacts["blocks_exact_repro"]]
    status = pd.DataFrame(
        [
            {
                "stage": "artifact_gate",
                "status": "blocked" if not blocking.empty else "ready",
                "detail": f"{len(blocking)} exact-repro blockers; inference smoke not executed" if not blocking.empty else "all required artifacts resolved",
            },
            {
                "stage": "test_prediction_generated",
                "status": False,
                "detail": "no fake Aevion prediction generated",
            },
        ]
    )
    status.to_csv(args.output_dir / "aevion_inference_smoke_v1_status.csv", index=False)
    (args.output_dir / "aevion_inference_smoke_v1_report.md").write_text(
        "# Aevion Inference Smoke V1\n\n"
        "Inference smoke was not executed because exact public artifacts/dependencies are unresolved. No `aevion_test_predictions.parquet` was generated.\n",
        encoding="utf-8",
    )
    oof = pd.DataFrame(
        [
            {
                "can_generate_oof": False,
                "can_use_fixed_folds": False,
                "needs_training": True,
                "needs_pretrained_models": True,
                "needs_submission_only_artifacts": True,
                "required_code_changes": "Kaggle path adapter plus prediction-contract adapter after exact artifact resolution",
                "estimated_runtime": "high; full public pipeline plus 5 fixed folds if retraining",
                "leakage_risk_points": "public pretrained bundles and submission-only projections must not be reused as OOF without fold-safe reconstruction",
                "next_action": "resolve artifacts first; then decide exact test-only versus fold-safe OOF adapter",
            }
        ]
    )
    oof.to_csv(args.output_dir / "aevion_oof_feasibility_v1.csv", index=False)
    return status, oof


def update_registry(args: argparse.Namespace, artifacts: pd.DataFrame) -> pd.DataFrame:
    if args.prediction_registry_v1.exists():
        reg = pd.read_csv(args.prediction_registry_v1)
    else:
        reg = pd.DataFrame()
    reg["family_id"] = reg.get("family_id", "")
    reg["artifact_status"] = reg.get("artifact_status", "")
    reg["notes"] = reg.get("notes", "")
    for idx, row in reg.iterrows():
        name = str(row.get("model_name", ""))
        if "Selector Projection" in name or "Triple-Signal" in name or "Strong Candidate" in name:
            reg.at[idx, "family_id"] = "pf_beam_ancc_family"
            reg.at[idx, "artifact_status"] = "available_existing_oof"
            reg.at[idx, "notes"] = "Existing local OOF; not an Aevion prediction."
    out = reg.copy()
    out.to_csv(args.output_dir / "public_prediction_registry_v2.csv", index=False)
    return out


def write_decision(args: argparse.Namespace, deps: pd.DataFrame, artifacts: pd.DataFrame, smoke: pd.DataFrame, oof: pd.DataFrame) -> None:
    blocking = artifacts[artifacts["blocks_exact_repro"]]
    kool = deps[deps["module"].eq("koolbox")]
    missing_names = blocking["referenced_path"].drop_duplicates().head(30).tolist()
    raw_rebuild = artifacts[artifacts["can_reconstruct_from_raw"]]["referenced_path"].drop_duplicates().tolist()
    final_class = "kaggle_environment_required" if not blocking.empty else "oof_feasible_next"
    lines = [
        "# Aevion Exact Reproduction V1 Report",
        "",
        f"1. Import smoke: `{smoke.loc[smoke['stage'].eq('compile_source'), 'status'].iloc[0]}` for compile; dependency import is `{smoke.loc[smoke['stage'].eq('import_dependencies'), 'status'].iloc[0]}`.",
        "2. Largest blocker: `artifact` plus `koolbox` dependency; pretrained/public Kaggle bundles are missing.",
        f"3. Koolbox stub: `import-smoke-only`; exact inference stub is not safe because `Trainer` wraps core model logic.",
        f"4. Missing artifacts: `{missing_names}`.",
        f"5. Raw-reconstructable artifacts: `{raw_rebuild}`.",
        "6. Test prediction: `no`, blocked; no fake Aevion prediction generated.",
        "7. OOF: `no`, blocked until exact artifacts or fold-safe retraining path exists.",
        "8. Fixed CV: `not currently`, because public pretrained bundles/submission projections are not fold-local.",
        "9. Decision: switch to sp45-fleongg if Aevion artifacts cannot be acquired/mirrored.",
        "10. Shortest continue path: mirror Kaggle `/kaggle/input` artifacts including koolbox-offline and model bundles, run original source unchanged to produce test submission, then adapt output to prediction contract.",
        "",
        f"Final classification: `{final_class}`",
    ]
    (args.output_dir / "aevion_exact_reproduction_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not blocking.empty or (not kool.empty and bool(kool["exact_repro_blocker"].any())):
        (args.output_dir / "aevion_stop_and_switch_note.md").write_text(
            "# Aevion Stop And Switch Note\n\n"
            "Aevion exact reproduction is currently blocked by missing Kaggle artifacts/model bundles and artifact-bound `koolbox`. "
            "Do not keep hard-grinding local stubs or fake predictions. Switch the next target to `sp45-fleongg blend` unless the Aevion input bundle is acquired.\n",
            encoding="utf-8",
        )
        (args.output_dir / "sp45_fleongg_next_prompt.md").write_text(
            "# sp45-fleongg Next Prompt Draft\n\n"
            "Start `sp45-fleongg blend Exact Reproduction V1`. Use public source `pixiux__rogii-dual-pipeline-blend.py`, "
            "the public prediction contract, and the same artifact/dependency/execution-map workflow. Do not fabricate submissions; "
            "first resolve whether its required public submission inputs and projection/overwrite tables are present or can be mirrored.\n",
            encoding="utf-8",
        )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    src_path = source_path(args)
    source = read_source(src_path)
    execution = build_execution_map(source, src_path, args.output_dir)
    artifacts = build_artifact_resolver(execution, args)
    deps = build_dependency_resolver(source, args.output_dir)
    smoke = import_smoke(source, src_path, deps, artifacts, args)
    _, oof = inference_and_oof(artifacts, args)
    update_registry(args, artifacts)
    write_decision(args, deps, artifacts, smoke, oof)


if __name__ == "__main__":
    main()
