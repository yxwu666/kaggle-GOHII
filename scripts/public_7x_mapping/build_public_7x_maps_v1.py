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
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "public_sources"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "public_7x_nextstep"


SOURCES = {
    "Aevion LB 7.159": "aevionlabs__public-score-rogii-lb-7-159.py",
    "rogii LB 7.201": "baidalinadilzhan__rogii-lb-7-201.py",
    "sp45-fleongg blend": "pixiux__rogii-dual-pipeline-blend.py",
    "Triple-Signal Beam Search + Dual PF + LightGBM": "shinyanagai123__triple-signal-beam-search-dual-pf-lightgbm.py",
}


CORE_NAMES = {
    "run_particle_filter": "particle_filter",
    "run_pf_lik_ensemble_scales": "particle_filter_ensemble",
    "beam_search": "beam_search",
    "_beam_jit": "beam_search_numba",
    "multi_scale_ncc": "ncc_alignment",
    "FormationPlaneKNN": "formation_ruler",
    "DenseANCCImputer": "dense_ancc_imputer",
    "run_pf_z_velocity": "tvt_particle_filter",
    "run_pf_ancc": "ancc_particle_filter",
    "SpatialANCCImputer": "spatial_ancc_imputer",
    "build_features": "feature_construction",
    "train_lightgbm": "gbdt_training_block",
    "train_catboost": "gbdt_training_block",
}


OPTIONAL_IMPORTS = {"matplotlib", "seaborn", "IPython", "bokeh", "optuna", "hill_climbing"}
STDLIB_IMPORTS = set(sys.stdlib_module_names)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build public 7.x dependency, artifact, and core-function maps.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def parse_tree(source: str, path: Path) -> ast.Module:
    return ast.parse(source, filename=str(path))


def import_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def import_available(name: str) -> bool:
    if name in STDLIB_IMPORTS:
        return True
    return importlib.util.find_spec(name) is not None


def dependency_rows(source_name: str, tree: ast.Module) -> list[dict[str, Any]]:
    rows = []
    for name in sorted(import_names(tree)):
        available = import_available(name)
        required = name not in OPTIONAL_IMPORTS
        if available:
            strategy = "available_locally"
        elif name == "koolbox":
            strategy = "needs Kaggle /kaggle/input/koolbox-offline artifact or local stub for exact public run"
        elif name in OPTIONAL_IMPORTS:
            strategy = "optional visualization/optimization dependency; skip or install only for notebook display"
        else:
            strategy = "install package or replace with local equivalent before exact execution"
        rows.append(
            {
                "source_name": source_name,
                "import_name": name,
                "required": required,
                "available_locally": available,
                "install_or_stub_strategy": strategy,
                "blocks_execution": bool(required and not available),
            }
        )
    return rows


def literal_paths(source: str) -> list[str]:
    patterns = [
        r"['\"]([^'\"]*/kaggle/input[^'\"]*)['\"]",
        r"['\"]([^'\"]*koolbox-offline[^'\"]*)['\"]",
        r"['\"]([^'\"]*sample_submission\.csv[^'\"]*)['\"]",
        r"['\"]([^'\"]*__horizontal_well\.csv[^'\"]*)['\"]",
        r"['\"]([^'\"]*__typewell\.csv[^'\"]*)['\"]",
        r"['\"]([^'\"]*models/[^'\"]*)['\"]",
        r"['\"]([^'\"]*data/[^'\"]*)['\"]",
        r"['\"]([^'\"]*\.pkl[^'\"]*)['\"]",
        r"['\"]([^'\"]*\.joblib[^'\"]*)['\"]",
    ]
    out: list[str] = []
    for pattern in patterns:
        out.extend(re.findall(pattern, source))
    for token in ["CFG.dataset_path", "CFG.artifacts_path", "DATA_DIR", "TRAIN_DIR", "TEST_DIR", "OUT_DIR"]:
        if token in source:
            out.append(token)
    return sorted(set(out))


def path_type(path: str) -> str:
    lower = path.lower()
    if "koolbox" in lower:
        return "python_package_artifact"
    if lower.endswith(".pkl") or lower.endswith(".joblib") or "models/" in lower:
        return "model_bundle"
    if "sample_submission" in lower:
        return "submission_template"
    if "__horizontal_well" in lower or "__typewell" in lower or "data_dir" in path or "train_dir" in path or "test_dir" in path:
        return "competition_raw_csv"
    if "artifact" in lower:
        return "public_artifact_dataset"
    return "path_or_directory"


def local_equivalent(path: str) -> str:
    lower = path.lower()
    if "koolbox" in lower:
        return "none; not present locally"
    if "artifact" in lower or "models/" in lower or lower.endswith(".pkl") or lower.endswith(".joblib"):
        return "none; public joblib/model artifacts not mirrored locally"
    if "sample_submission" in lower:
        return "processed/safe_data_v3/sample_submission.parquet if generated"
    if "__horizontal_well" in lower or "__typewell" in lower or path in {"DATA_DIR", "TRAIN_DIR", "TEST_DIR", "CFG.dataset_path"}:
        return "raw_data/ expected, but raw_data/ is absent in current workspace"
    return ""


def used_by(path: str, source: str) -> str:
    if "koolbox" in path:
        return "top-level import bootstrap"
    if "models/" in path or path.endswith(".pkl") or path.endswith(".joblib") or "artifacts" in path.lower():
        return "pretrained trainer/model loading"
    if "__horizontal_well" in path or "__typewell" in path or path in {"DATA_DIR", "TRAIN_DIR", "TEST_DIR", "CFG.dataset_path"}:
        return "load_well/build_features/train/test loops"
    if "sample_submission" in path:
        return "submission row/id validation"
    return "top-level path/config reference"


def artifact_rows(source_name: str, source: str) -> list[dict[str, Any]]:
    rows = []
    for path in literal_paths(source):
        ptype = path_type(path)
        rows.append(
            {
                "source_name": source_name,
                "referenced_path": path,
                "file_type": ptype,
                "used_by_function": used_by(path, source),
                "required_for_inference": ptype in {"python_package_artifact", "model_bundle", "competition_raw_csv", "submission_template", "public_artifact_dataset"},
                "required_for_training": ptype in {"competition_raw_csv", "public_artifact_dataset", "model_bundle"},
                "local_equivalent_if_available": local_equivalent(path),
                "missing_status": "missing_locally" if "none" in local_equivalent(path) or "absent" in local_equivalent(path) else "available_or_derivable",
            }
        )
    return rows


def line_range(node: ast.AST) -> str:
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", start)
    return f"{start}-{end}" if start is not None else ""


def core_rows(source_name: str, tree: ast.Module, source: str) -> list[dict[str, Any]]:
    rows = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in CORE_NAMES:
            text = ast.get_source_segment(source, node) or ""
            has_external = any(token in text for token in ["/kaggle/input", "CFG.", "DATA_DIR", "TRAIN_DIR", "TEST_DIR", "joblib.load", "pd.read_csv"])
            rows.append(
                {
                    "source_name": source_name,
                    "function_or_class_name": node.name,
                    "component_type": CORE_NAMES[node.name],
                    "line_range": line_range(node),
                    "depends_on_external_artifact": has_external,
                    "can_extract_standalone": not has_external or node.name in {"beam_search", "_beam_jit", "run_pf_z_velocity", "run_pf_ancc"},
                    "priority": "high" if node.name in {"beam_search", "run_pf_z_velocity", "run_pf_ancc", "build_features"} else "medium",
                }
            )
    for label, pattern, ctype in [
        ("selector variants", r"SELECTOR_(?:BIN_VARIANTS|GLOBAL_VARIANT|SCALES)", "selector_logic"),
        ("ridge_test_preds", r"ridge_test_preds", "meta_blend_prediction"),
        ("final submission overwrite/projection logic", r"submission\.csv|to_csv\(.+submission", "submission_projection_overwrite"),
    ]:
        matches = [i + 1 for i, line in enumerate(source.splitlines()) if re.search(pattern, line)]
        if matches:
            rows.append(
                {
                    "source_name": source_name,
                    "function_or_class_name": label,
                    "component_type": ctype,
                    "line_range": f"{min(matches)}-{max(matches)}",
                    "depends_on_external_artifact": "submission" in label or "ridge" in label,
                    "can_extract_standalone": label == "selector variants",
                    "priority": "high" if label != "ridge_test_preds" else "medium",
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dep: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    core: list[dict[str, Any]] = []
    for source_name, filename in SOURCES.items():
        path = args.source_dir / filename
        source = read_source(path)
        tree = parse_tree(source, path)
        dep.extend(dependency_rows(source_name, tree))
        artifacts.extend(artifact_rows(source_name, source))
        core.extend(core_rows(source_name, tree, source))
    pd.DataFrame(dep).to_csv(args.output_dir / "public_7x_dependency_map.csv", index=False)
    pd.DataFrame(artifacts).to_csv(args.output_dir / "public_7x_input_artifact_map.csv", index=False)
    pd.DataFrame(core).to_csv(args.output_dir / "public_7x_core_function_map.csv", index=False)
    print(args.output_dir)


if __name__ == "__main__":
    main()
