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

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR, read_simple_yaml
from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table


MODEL_NAME = "sp45_fleongg_blend"
SOURCE_NAME = "pixiux__rogii-dual-pipeline-blend.py"
RUN_ID = "sp45_fleongg_exact_reproduction_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="sp45-fleongg exact reproduction audit V1.")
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
    parser.add_argument("--prediction-registry-v2", type=Path, default=DEFAULT_OUTPUT_DIR / "public_prediction_registry_v2.csv")
    return parser.parse_args()


def source_path(args: argparse.Namespace) -> Path:
    return args.source if args.source.exists() else args.triage_source


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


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
    modules = []
    checks = {
        "pandas": ["pd.", "read_csv", "to_csv"],
        "numpy": ["np.", "rank", "clip"],
        "koolbox": ["koolbox", "Trainer"],
        "joblib": ["joblib", "Parallel", "delayed"],
        "lightgbm": ["LGBMRegressor", "lightgbm"],
        "catboost": ["CatBoostRegressor", "catboost"],
        "numba": ["njit"],
        "scipy": ["cKDTree", "savgol_filter"],
    }
    for mod, needles in checks.items():
        if any(n in snippet for n in needles):
            modules.append(mod)
    return "; ".join(modules)


def required_artifacts(snippet: str) -> str:
    arts = []
    patterns = [
        r"/kaggle/input/[^'\"\s,)]+",
        r"/kaggle/working/[^'\"\s,)]+",
        r"submission\.csv",
        r"sp45_projection_submission\.csv",
        r"fleongg_pretrained_submission\.csv",
        r"submission_sp45_fleongg_w[0-9.]+\.csv",
        r"sp45_fleongg_blend_report\.csv",
        r"features\.json",
        r"lgb\*\.pkl",
        r"\*\.pkl",
        r"__horizontal_well\.csv",
        r"__typewell\.csv",
        r"sample_submission\.csv",
        r"koolbox-offline",
    ]
    for pat in patterns:
        arts.extend(re.findall(pat, snippet))
    if "joblib.load" in snippet:
        arts.append("joblib model bundle")
    if "CFG.artifacts_path" in snippet:
        arts.append("CFG.artifacts_path")
    return "; ".join(sorted(set(arts)))


def purpose(name: str, snippet: str) -> str:
    low = f"{name} {snippet}".lower()
    if "import" in low:
        return "imports and dependency setup"
    if "submission_sp45_fleongg" in low or "_w_sp45" in low:
        return "arithmetic final blend over sp45 and fleongg submissions"
    if "sp45_projection_submission" in low:
        return "sp45 projection submission staging"
    if "guarded" in low or "override" in low or "overwrite" in low:
        return "guarded overwrite/mask logic"
    if "submission.csv" in low and "read_csv" in low:
        return "submission file read"
    if "to_csv" in low and "submission" in low:
        return "final submission writing"
    if "lgb" in low or "joblib.load" in low or "features.json" in low:
        return "pretrained model inference"
    if "beam" in low or "particle" in low or "pf" in low:
        return "model inference pipeline component"
    if "projection" in low:
        return "projection logic"
    return "public source block"


def can_run(snippet: str) -> tuple[bool, str, str]:
    arts = required_artifacts(snippet)
    imps = required_imports(snippet)
    blockers = []
    if "koolbox" in imps:
        blockers.append("missing artifact-bound koolbox")
    if any(x in arts for x in ["sp45_projection_submission.csv", "submission.csv", "fleongg_pretrained_submission.csv"]):
        blockers.append("missing public/intermediate submission artifact")
    if any(x in arts for x in ["features.json", "lgb*.pkl", "*.pkl", "joblib model bundle", "CFG.artifacts_path"]):
        blockers.append("missing pretrained model/prediction artifact")
    if "/kaggle/input" in arts or "koolbox-offline" in arts:
        blockers.append("missing Kaggle input mount")
    if blockers:
        return False, "artifact_or_dependency", "; ".join(sorted(set(blockers)))
    return True, "", ""


def build_execution_map(source: str, output_dir: Path) -> pd.DataFrame:
    tree = ast.parse(source)
    lines = source.splitlines()
    rows = []
    order = 0
    import_lines = [r["line"] for r in import_names(tree) if int(r["line"]) <= 60]
    if import_lines:
        order += 1
        snip = "\n".join(lines[min(import_lines) - 1 : max(import_lines)])
        local, bt, bd = can_run(snip)
        rows.append(
            {
                "block_order": order,
                "block_name": "imports",
                "function_or_class": "",
                "line_range": f"{min(import_lines)}-{max(import_lines)}",
                "purpose": "imports and dependency setup",
                "required_inputs": "",
                "required_artifacts": required_artifacts(snip),
                "required_imports": required_imports(snip),
                "produces": "Python namespace",
                "can_run_locally": local,
                "blocker_type": bt,
                "blocker_detail": bd,
                "next_action": "resolve imports or dry-run only",
            }
        )
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
            if any(k in name.lower() for k in ["blend", "submission", "override", "projection", "model", "beam", "pf", "ridge", "main", "find", "run"]):
                order += 1
                lo, hi = node.lineno, getattr(node, "end_lineno", node.lineno)
                snip = "\n".join(lines[lo - 1 : hi])
                local, bt, bd = can_run(snip)
                rows.append(
                    {
                        "block_order": order,
                        "block_name": name,
                        "function_or_class": type(node).__name__,
                        "line_range": f"{lo}-{hi}",
                        "purpose": purpose(name, snip),
                        "required_inputs": "raw data or prior submission" if "read_csv" in snip else "",
                        "required_artifacts": required_artifacts(snip),
                        "required_imports": required_imports(snip),
                        "produces": "submission/prediction component" if "to_csv" in snip or "return" in snip else "side effects",
                        "can_run_locally": local,
                        "blocker_type": bt,
                        "blocker_detail": bd,
                        "next_action": "resolve referenced artifacts before exact execution" if not local else "eligible for guarded dry-run",
                    }
                )
    interesting_lines = [
        "read_csv",
        "to_csv",
        "submission.csv",
        "sp45_projection_submission",
        "fleongg",
        "_w_sp45",
        "rank",
        "clip",
        "override",
        "joblib.load",
        "features.json",
    ]
    for i, line in enumerate(lines, start=1):
        if any(k in line for k in interesting_lines):
            order += 1
            lo, hi = max(1, i - 2), min(len(lines), i + 2)
            snip = "\n".join(lines[lo - 1 : hi])
            local, bt, bd = can_run(snip)
            rows.append(
                {
                    "block_order": order,
                    "block_name": f"top_level_line_{i}",
                    "function_or_class": "top_level",
                    "line_range": f"{lo}-{hi}",
                    "purpose": purpose("top_level", snip),
                    "required_inputs": "submission/prediction/model/raw input",
                    "required_artifacts": required_artifacts(snip),
                    "required_imports": required_imports(snip),
                    "produces": "loaded input or written submission",
                    "can_run_locally": local,
                    "blocker_type": bt,
                    "blocker_detail": bd,
                    "next_action": "resolve artifact; do not substitute S6/Triple/Strong",
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(["block_name", "line_range"]).sort_values("block_order")
    df.to_csv(output_dir / "sp45_execution_map_v1.csv", index=False)
    return df


def build_artifacts(execution: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    raw_cfg = read_simple_yaml(args.raw_config)
    raw_dirs = [Path(v) for k, v in raw_cfg.items() if k.endswith("_dir")]
    rows = []
    seen = set()
    for _, block in execution.iterrows():
        for art in [a.strip() for a in str(block["required_artifacts"]).split(";") if a.strip()]:
            key = (block["block_name"], art)
            if key in seen:
                continue
            seen.add(key)
            low = art.lower()
            is_raw = "__horizontal_well" in low or "__typewell" in low or "sample_submission" in low
            is_submission = "submission" in low
            is_model = "pkl" in low or "joblib" in low or "features.json" in low
            is_kaggle = "/kaggle/input" in low or "koolbox" in low
            local_equiv = ""
            local_available = False
            if is_raw:
                for p in raw_dirs:
                    if p.exists():
                        local_equiv = str(p)
                        local_available = True
                        break
            rows.append(
                {
                    "artifact_id": f"S{len(rows)+1:03d}",
                    "referenced_path": art,
                    "file_name_or_glob": Path(art).name if "/" in art or "\\" in art else art,
                    "artifact_type": "raw_data" if is_raw else "submission_or_prediction" if is_submission else "model_bundle" if is_model else "kaggle_path" if is_kaggle else "other",
                    "used_by_block": block["block_name"],
                    "required_for_import": bool("koolbox" in low),
                    "required_for_prediction_blend": bool(is_submission or "prediction" in low),
                    "required_for_submission_projection": bool(is_submission or "projection" in str(block["purpose"]).lower() or "override" in str(block["purpose"]).lower()),
                    "local_equivalent_available": local_available,
                    "local_equivalent_path": local_equiv,
                    "can_reconstruct_from_raw": bool(is_raw),
                    "can_stub_safely": False,
                    "blocks_exact_repro": bool((is_submission or is_model or is_kaggle) and not local_available),
                    "priority": "P0" if is_submission or is_model else "P1" if is_kaggle else "P2",
                    "notes": "Required public/intermediate artifact; do not fake." if is_submission or is_model else "Local raw mapping may satisfy this input." if is_raw else "",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "sp45_artifact_resolver_v1.csv", index=False)
    return df


def dependency_resolver(source: str, output_dir: Path) -> pd.DataFrame:
    tree = ast.parse(source)
    rows = []
    for imp in import_names(tree):
        mod = imp["module"]
        if not mod:
            continue
        avail = importlib.util.find_spec(mod) is not None
        artifact_bound = mod == "koolbox"
        rows.append(
            {
                "import_name": mod,
                "available_locally": avail,
                "pip_installable": bool(mod in {"lightgbm", "catboost", "numba", "seaborn", "sklearn", "scipy", "pandas", "numpy", "joblib", "matplotlib"}),
                "local_stub_possible": bool(mod == "koolbox"),
                "artifact_bound_dependency": artifact_bound,
                "blocks_execution": bool((not avail) and artifact_bound),
                "notes": "koolbox Trainer is core for Aevion-like model sections; import stub only, not exact execution." if mod == "koolbox" else "",
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(["import_name", "available_locally", "blocks_execution"])
    df.to_csv(output_dir / "sp45_dependency_resolver_v1.csv", index=False)
    return df


def smoke(source: str, path: Path, deps: pd.DataFrame, artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    try:
        compile(source, str(path), "exec")
        rows.append({"stage": "compile_source", "status": "pass", "detail": "source compiles"})
    except Exception as exc:
        rows.append({"stage": "compile_source", "status": "fail", "detail": repr(exc)})
    dep_block = deps[deps["blocks_execution"] == True]
    rows.append({"stage": "import_dependencies", "status": "blocked" if not dep_block.empty else "pass", "detail": "; ".join(dep_block["import_name"].tolist())})
    raw_cfg = read_simple_yaml(args.raw_config)
    raw_dirs = [Path(v) for k, v in raw_cfg.items() if k.endswith("_dir")]
    rows.append({"stage": "initialize_paths", "status": "pass" if raw_dirs and all(p.exists() for p in raw_dirs) else "blocked", "detail": "; ".join(str(p) for p in raw_dirs)})
    blockers = artifacts[artifacts["blocks_exact_repro"] == True]
    rows.append({"stage": "dry_run_artifact_check", "status": "blocked" if not blockers.empty else "pass", "detail": f"{len(blockers)} blocking artifacts" if not blockers.empty else "all artifacts available"})
    rows.append({"stage": "stop_before_blend_execution", "status": "stopped", "detail": "stopped before blend/projection execution"})
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "sp45_import_smoke_v1_status.csv", index=False)
    (args.output_dir / "sp45_import_smoke_v1_report.md").write_text("# sp45 Import Smoke V1\n\n" + md_table(df) + "\n", encoding="utf-8")
    return df


def exact_blend_and_oof(artifacts: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    blockers = artifacts[artifacts["blocks_exact_repro"] == True]
    status = pd.DataFrame(
        [
            {"stage": "artifact_gate", "status": "blocked" if not blockers.empty else "ready", "detail": f"{len(blockers)} blockers; exact blend not run" if not blockers.empty else "ready"},
            {"stage": "test_prediction_generated", "status": False, "detail": "no fake sp45 prediction generated"},
        ]
    )
    status.to_csv(args.output_dir / "sp45_exact_blend_smoke_v1_status.csv", index=False)
    (args.output_dir / "sp45_exact_blend_smoke_v1_report.md").write_text(
        "# sp45 Exact Blend Smoke V1\n\nExact blend smoke was not executed because required public/intermediate submission artifacts are unresolved. No `sp45_test_predictions.parquet` was generated.\n",
        encoding="utf-8",
    )
    oof = pd.DataFrame(
        [
            {
                "can_generate_oof": False,
                "can_use_fixed_folds": False,
                "is_test_only_submission_blend": True,
                "needs_component_oof": True,
                "needs_public_submission_artifacts": True,
                "required_code_changes": "prediction-contract adapter after exact submission artifacts are available",
                "estimated_runtime": "low if submissions exist; high if component models must be reconstructed",
                "leakage_risk_points": "public test-only submissions cannot be used for CV weight learning",
                "next_action": "acquire sp45_projection_submission.csv and fleongg submission.csv or switch to AeroRidge",
            }
        ]
    )
    oof.to_csv(args.output_dir / "sp45_oof_feasibility_v1.csv", index=False)
    return status, oof


def update_registry(args: argparse.Namespace) -> pd.DataFrame:
    reg = pd.read_csv(args.prediction_registry_v2) if args.prediction_registry_v2.exists() else pd.DataFrame()
    reg.to_csv(args.output_dir / "public_prediction_registry_v3.csv", index=False)
    return reg


def component_diversity(source: str, artifacts: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    components = [
        ("sp45_projection_submission", "projection_overwrite_family", "sp45 projected submission input"),
        ("fleongg_pretrained_submission", "pf_beam_ancc_family", "fleongg pretrained/model-generated submission"),
        ("submission_sp45_fleongg_w0.55", "public_submission_blend_family", "final arithmetic blend"),
        ("guarded_contact_override", "projection_overwrite_family", "known-prefix guarded overwrite"),
        ("pretrained_lgb_features", "pure_gbdt_feature_family", "pretrained LGBM/features.json path"),
    ]
    rows = []
    for name, fam, role in components:
        available = artifacts["referenced_path"].astype(str).str.contains(name.split("_")[0], case=False, regex=False).any()
        rows.append(
            {
                "component_name": name,
                "likely_source_family": fam,
                "artifact_available": False,
                "public_lb_if_known": "",
                "component_role": role,
                "can_extract_prediction": False,
                "can_compare_distribution": False,
                "notes": "Component referenced in source, but required artifact is not locally available." if available else "Component inferred from blend/projection source text.",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "sp45_component_diversity_v1.csv", index=False)
    lines = [
        "# sp45 Component Diversity V1",
        "",
        "1. sp45 is composed from `sp45_projection_submission.csv`, fleongg `submission.csv`, generated weighted submissions, and a guarded contact override block.",
        "2. It includes a fleongg independent/pretrained submission component if `submission.csv` exists before the final blend.",
        "3. It includes sp45 projection/overwrite logic via `sp45_projection_submission.csv` staging and guarded override code.",
        "4. It depends partly on Aevion/rogii/PF-family model sections and public submission artifacts, so exact component independence cannot be proven without artifacts.",
        "5. It may provide non-family test-only signal as a public submission blend, but only after exact artifacts are acquired.",
        "6. It is worth registering as a final submission blend candidate only if exact test predictions are generated with sane distribution.",
        "",
        md_table(df),
    ]
    (args.output_dir / "sp45_component_diversity_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def decision_report(args: argparse.Namespace, smoke_df: pd.DataFrame, artifacts: pd.DataFrame, deps: pd.DataFrame) -> None:
    blockers = artifacts[artifacts["blocks_exact_repro"] == True]
    missing = blockers["referenced_path"].drop_duplicates().head(30).tolist()
    local_equiv = artifacts[artifacts["local_equivalent_available"] == True]["referenced_path"].drop_duplicates().tolist()
    final_class = "switch_to_aeroridge" if not blockers.empty else "test_only_blend_candidate"
    lines = [
        "# sp45-fleongg Exact Reproduction V1 Report",
        "",
        f"1. Import smoke: compile `{smoke_df.loc[smoke_df['stage'].eq('compile_source'), 'status'].iloc[0]}`; dependency stage `{smoke_df.loc[smoke_df['stage'].eq('import_dependencies'), 'status'].iloc[0]}`.",
        "2. Largest blocker: artifact plus `koolbox` dependency in embedded Aevion/fleongg model sections.",
        f"3. Missing submission/prediction artifacts: `{missing}`.",
        f"4. Local equivalent artifacts: `{local_equiv}`.",
        "5. Test prediction: `no`, blocked; no fake sp45 prediction generated.",
        "6. OOF: `no`; sp45 is currently a test-only submission blend unless component OOFs can be traced.",
        "7. Final submission blend registry: `not yet`, because no valid test prediction was generated.",
        "8. Diversity: potentially non-family as a public submission blend, but artifact availability is required to prove distribution and signal.",
        "9. If blocked, next target: `AeroRidge`.",
        "10. Shortest path: acquire/mirror `sp45_projection_submission.csv`, fleongg `submission.csv`, and any guarded override inputs; then run exact blend and adapt to prediction contract.",
        "",
        f"Final classification: `{final_class}`",
    ]
    (args.output_dir / "sp45_fleongg_exact_reproduction_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not blockers.empty:
        (args.output_dir / "sp45_stop_and_switch_note.md").write_text(
            "# sp45 Stop And Switch Note\n\nsp45-fleongg is artifact-blocked: required public/intermediate submissions are not available locally. Do not fabricate inputs. Switch to `AeroRidge` next.\n",
            encoding="utf-8",
        )
        (args.output_dir / "aeroridge_next_prompt.md").write_text(
            "# AeroRidge Next Prompt Draft\n\nStart `AeroRidge Exact Reproduction V1`. Focus on ridge-plane/ruler family diversity. Build execution map, artifact resolver, dependency resolver, import smoke, inference feasibility, OOF feasibility, and decision report. Do not use current S6/Triple/Strong predictions as substitutes.\n",
            encoding="utf-8",
        )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    src = source_path(args)
    source = read_source(src)
    execution = build_execution_map(source, args.output_dir)
    artifacts = build_artifacts(execution, args)
    deps = dependency_resolver(source, args.output_dir)
    smoke_df = smoke(source, src, deps, artifacts, args)
    exact_blend_and_oof(artifacts, args)
    update_registry(args)
    component_diversity(source, artifacts, args)
    decision_report(args, smoke_df, artifacts, deps)


if __name__ == "__main__":
    main()
