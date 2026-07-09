from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_RAW_CONFIG, read_simple_yaml


DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "public_7x_nextstep"
DEFAULT_DOC = PROJECT_ROOT / "docs" / "public_7x" / "public_7x_exact_repro_notes.md"

SOURCES = [
    {
        "source_name": "Aevion LB 7.159",
        "source_path": "public_sources/aevionlabs__public-score-rogii-lb-7-159.py",
        "priority": 1,
        "gpu_required": "no",
    },
    {
        "source_name": "rogii LB 7.201",
        "source_path": "public_sources/baidalinadilzhan__rogii-lb-7-201.py",
        "priority": 2,
        "gpu_required": "no",
    },
    {
        "source_name": "sp45-fleongg blend",
        "source_path": "public_sources/pixiux__rogii-dual-pipeline-blend.py",
        "priority": 3,
        "gpu_required": "no",
    },
    {
        "source_name": "Triple-Signal original full script",
        "source_path": "public_sources/shinyanagai123__triple-signal-beam-search-dual-pf-lightgbm.py",
        "priority": 4,
        "gpu_required": "no",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build public 7.x exact reproduction status tables.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--raw-path-config", type=Path, default=DEFAULT_RAW_CONFIG)
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    return parser.parse_args()


def read_maps(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    dep = pd.read_csv(run_dir / "public_7x_dependency_map.csv")
    art = pd.read_csv(run_dir / "public_7x_input_artifact_map.csv")
    return dep, art


def raw_available(config_path: Path) -> bool:
    cfg = read_simple_yaml(config_path)
    train_dir = Path(cfg.get("raw_train_dir", ""))
    test_dir = Path(cfg.get("raw_test_dir", ""))
    return bool(
        train_dir.exists()
        and test_dir.exists()
        and list(train_dir.glob("*__horizontal_well.csv"))
        and list(train_dir.glob("*__typewell.csv"))
        and list(test_dir.glob("*__horizontal_well.csv"))
        and list(test_dir.glob("*__typewell.csv"))
    )


def missing_join(values: list[str]) -> str:
    uniq = []
    for value in values:
        if value and value not in uniq:
            uniq.append(value)
    return "; ".join(uniq)


def source_alias(source_name: str) -> str:
    if source_name == "Triple-Signal original full script":
        return "Triple-Signal Beam Search + Dual PF + LightGBM"
    return source_name


def build_status(dep: pd.DataFrame, art: pd.DataFrame, has_raw: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for source in SOURCES:
        name = source["source_name"]
        alias = source_alias(name)
        source_path = PROJECT_ROOT / source["source_path"]
        d = dep[dep["source_name"] == alias]
        a = art[art["source_name"] == alias]
        missing_deps = d.loc[d["blocks_execution"].astype(bool), "import_name"].astype(str).tolist()
        missing_artifacts = a.loc[a["missing_status"].astype(str).eq("missing_locally"), "referenced_path"].astype(str).tolist()
        if has_raw:
            missing_artifacts = [
                item
                for item in missing_artifacts
                if "__horizontal_well.csv" not in item and "__typewell.csv" not in item and item not in {"CFG.dataset_path"}
            ]
        blocks = missing_deps or missing_artifacts
        if alias == "Triple-Signal Beam Search + Dual PF + LightGBM":
            status = "adapted_fullcv_completed"
            runs_original = False
            produces_submission = False
            modification = "Original full script uses all train wells and test submission path; local fixed-CV adapter is complete, exact submission run still separate."
            next_action = "Use adapter result; exact original submission run only after deciding final public-style submission path."
        elif blocks:
            status = "blocked_missing_artifacts"
            runs_original = False
            produces_submission = False
            modification = "Mirror Kaggle artifact paths or add local path adapter; do not rewrite model logic before exact artifact inventory is resolved."
            next_action = "Acquire or recreate listed artifacts, then run original source unchanged in a Kaggle-like input layout."
        else:
            status = "ready_for_original_smoke"
            runs_original = None
            produces_submission = None
            modification = "Path adapter only if local paths differ from Kaggle paths."
            next_action = "Run original source smoke and check submission row count."
        rows.append(
            {
                "source_name": name,
                "source_path": str(source_path.relative_to(PROJECT_ROOT)) if source_path.exists() else str(source_path),
                "runs_as_original": runs_original,
                "produces_submission": produces_submission,
                "observed_score_if_available": "",
                "runtime": "not_run" if status != "adapted_fullcv_completed" else "full fixed-CV adapter completed in staged runs",
                "gpu_required": source["gpu_required"],
                "missing_dependencies": missing_join(missing_deps),
                "missing_input_artifacts": missing_join(missing_artifacts),
                "modification_needed": modification,
                "status": status,
                "next_action": next_action,
            }
        )
    return pd.DataFrame(rows)


def build_artifacts(art: pd.DataFrame, has_raw: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in art.iterrows():
        path = str(row["referenced_path"])
        artifact_type = str(row["file_type"])
        available = str(row["missing_status"]) != "missing_locally"
        if has_raw and ("__horizontal_well.csv" in path or "__typewell.csv" in path or path == "CFG.dataset_path"):
            available = True
            local_path = "configs/public_7x_raw_input_paths.yaml"
            how = "raw data already prepared locally; use config path adapter"
        else:
            local_path = str(row.get("local_equivalent_if_available", ""))
            how = "already derivable locally" if available else "obtain from Kaggle input artifact or reproduce artifact generation locally"
        rows.append(
            {
                "source_name": row["source_name"],
                "referenced_path": path,
                "artifact_type": artifact_type,
                "required_for_training": row["required_for_training"],
                "required_for_inference": row["required_for_inference"],
                "artifact_available": available,
                "how_to_obtain": how,
                "local_or_kaggle_path": local_path,
                "blocks_reproduction": (not available) and (bool(row["required_for_training"]) or bool(row["required_for_inference"])),
            }
        )
    out = pd.DataFrame(rows).drop_duplicates()
    return out.sort_values(["blocks_reproduction", "source_name", "artifact_type", "referenced_path"], ascending=[False, True, True, True])


def write_notes(path: Path, status: pd.DataFrame, artifacts: pd.DataFrame) -> None:
    blocked = status[status["status"].eq("blocked_missing_artifacts")]
    lines = [
        "# Public 7.x Exact Reproduction Notes",
        "",
        "## Single-Worker Mode",
        "",
        "All exact reproduction work is now scheduled inside this repo. No partner handoff is assumed.",
        "",
        "## Priority Queue",
        "",
    ]
    for _, row in status.iterrows():
        lines.append(f"- `{row['source_name']}`: `{row['status']}`; next action: {row['next_action']}")
    lines.extend(["", "## Current Blockers", ""])
    if blocked.empty:
        lines.append("- none")
    else:
        for _, row in blocked.iterrows():
            deps = row["missing_dependencies"] or "none"
            arts = row["missing_input_artifacts"] or "none"
            lines.append(f"- `{row['source_name']}`: missing deps `{deps}`; missing artifacts `{arts}`")
    lines.extend(
        [
            "",
            "## Source-Not-Present References",
            "",
            "- Super Solution TOP3: keep as later acquisition target.",
            "- AeroRidge / DWT / h-blend: keep as read-only references until source is mirrored locally.",
            "",
            "## Artifact Table Summary",
            "",
            f"- rows: `{len(artifacts)}`",
            f"- blocking rows: `{int(artifacts['blocks_reproduction'].sum())}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    dep, art = read_maps(args.run_dir)
    has_raw = raw_available(args.raw_path_config)
    status = build_status(dep, art, has_raw)
    artifacts = build_artifacts(art, has_raw)
    status.to_csv(args.run_dir / "public_7x_exact_repro_status.csv", index=False)
    artifacts.to_csv(args.run_dir / "public_7x_required_artifacts.csv", index=False)
    write_notes(args.doc, status, artifacts)
    print(args.run_dir)


if __name__ == "__main__":
    main()
