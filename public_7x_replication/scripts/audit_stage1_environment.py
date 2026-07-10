from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PACKAGE_NAMES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "numba",
    "lightgbm",
    "catboost",
    "joblib",
    "optuna",
    "colorlog",
    "koolbox",
)

AEVION_MODEL_FILES = (
    "models/lightgbm-1/lgbmregressor_trainer_20260526182612.pkl",
    "models/lightgbm-2/lgbmregressor_trainer_20260526190415.pkl",
    "models/lightgbm-3/lgbmregressor_trainer_20260526192806.pkl",
    "models/catboost-1/catboostregressor_trainer_20260526193740.pkl",
    "models/catboost-2/catboostregressor_trainer_20260526194838.pkl",
)

CLAUDE_MODEL_FILES = ("lgb0.pkl", "lgb1.pkl", "lgb2.pkl")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shape_of(value: Any) -> list[int] | None:
    shape = getattr(value, "shape", None)
    return list(shape) if shape is not None else None


def sequence_length(value: Any) -> int | None:
    try:
        return len(value)
    except (TypeError, AttributeError):
        return None


def estimator_feature_names(estimator: Any) -> list[str]:
    for attribute in ("feature_name_", "feature_names_"):
        names = getattr(estimator, attribute, None)
        if names is not None and len(names) > 0:
            return [str(name) for name in names]
    return []


def audit_aevion_model(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    trainer = joblib.load(path)
    estimators = getattr(trainer, "estimators", getattr(trainer, "models", None))
    feature_names = estimator_feature_names(estimators[0]) if estimators else []
    result.update(
        {
            "class": f"{type(trainer).__module__}.{type(trainer).__name__}",
            "overall_score": float(trainer.overall_score),
            "fold_scores": [float(score) for score in trainer.fold_scores],
            "oof_shape": shape_of(trainer.oof_preds),
            "model_count": sequence_length(estimators),
            "feature_count": len(feature_names),
            "feature_names_sha256": hashlib.sha256(
                json.dumps(feature_names, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
    )
    del trainer
    gc.collect()
    return result


def audit_claude_model(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    model = joblib.load(path)
    result["class"] = f"{type(model).__module__}.{type(model).__name__}"
    result["feature_count"] = sequence_length(
        getattr(model, "feature_name_", None)
        or getattr(model, "feature_name", None)
    )
    del model
    gc.collect()
    return result


def audit_well_pair(horizontal_path: Path) -> dict[str, Any]:
    typewell_name = horizontal_path.name.replace(
        "__horizontal_well.csv", "__typewell.csv"
    )
    typewell_path = horizontal_path.with_name(typewell_name)
    horizontal = pd.read_csv(horizontal_path, nrows=5)
    typewell = pd.read_csv(typewell_path, nrows=5)
    return {
        "horizontal_path": str(horizontal_path.resolve()),
        "horizontal_columns": horizontal.columns.tolist(),
        "horizontal_rows_read": len(horizontal),
        "typewell_path": str(typewell_path.resolve()),
        "typewell_columns": typewell.columns.tolist(),
        "typewell_rows_read": len(typewell),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit public 7.x stage-1 inputs.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction"),
    )
    parser.add_argument(
        "--artifact-path",
        type=Path,
        default=Path(
            "/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts"
        ),
    )
    parser.add_argument(
        "--claude-path",
        type=Path,
        default=Path("/kaggle/input/datasets/fleongg/rogii-claude-models-pub"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/stage1_environment_audit.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report: dict[str, Any] = {
        "status": "running",
        "python": sys.version,
        "packages": {},
        "data": {},
        "aevion_models": [],
        "claude_models": [],
        "errors": [],
    }

    for package in PACKAGE_NAMES:
        try:
            report["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            report["packages"][package] = None
            report["errors"].append(f"Missing package: {package}")

    dataset_path = args.dataset_path.resolve()
    train_files = sorted((dataset_path / "train").glob("*__horizontal_well.csv"))
    test_files = sorted((dataset_path / "test").glob("*__horizontal_well.csv"))
    train_typewell_files = sorted((dataset_path / "train").glob("*__typewell.csv"))
    test_typewell_files = sorted((dataset_path / "test").glob("*__typewell.csv"))
    sample_path = dataset_path / "sample_submission.csv"
    report["data"] = {
        "dataset_path": str(dataset_path),
        "train_horizontal_wells": len(train_files),
        "train_typewells": len(train_typewell_files),
        "test_horizontal_wells": len(test_files),
        "test_typewells": len(test_typewell_files),
        "sample_submission_exists": sample_path.exists(),
    }
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        report["data"].update(
            {
                "sample_submission_rows": len(sample),
                "sample_submission_columns": sample.columns.tolist(),
            }
        )
    if len(train_files) != 483:
        report["errors"].append(f"Expected 483 train wells, found {len(train_files)}")
    if len(test_files) != 3:
        report["errors"].append(f"Expected 3 test wells, found {len(test_files)}")
    if len(train_typewell_files) != len(train_files):
        report["errors"].append(
            "Train horizontal/typewell file counts do not match: "
            f"{len(train_files)} vs {len(train_typewell_files)}"
        )
    if len(test_typewell_files) != len(test_files):
        report["errors"].append(
            "Test horizontal/typewell file counts do not match: "
            f"{len(test_files)} vs {len(test_typewell_files)}"
        )
    if not sample_path.exists():
        report["errors"].append("Missing sample_submission.csv")
    if train_files:
        try:
            report["data"]["train_pair_smoke"] = audit_well_pair(train_files[0])
        except Exception as exc:
            report["errors"].append(f"Train well-pair read failed: {exc!r}")
    if test_files:
        try:
            report["data"]["test_pair_smoke"] = audit_well_pair(test_files[0])
        except Exception as exc:
            report["errors"].append(f"Test well-pair read failed: {exc!r}")

    artifact_path = args.artifact_path.resolve()
    for relative_path in AEVION_MODEL_FILES:
        model_path = artifact_path / relative_path
        if not model_path.exists():
            report["errors"].append(f"Missing Aevion model: {model_path}")
            continue
        try:
            report["aevion_models"].append(audit_aevion_model(model_path))
        except Exception as exc:  # Audit must preserve all independent failures.
            report["errors"].append(f"Aevion load failed for {model_path}: {exc!r}")

    claude_path = args.claude_path.resolve()
    features_path = claude_path / "features.json"
    if features_path.exists():
        with features_path.open("r", encoding="utf-8") as handle:
            features = json.load(handle)
        report["claude_features"] = {
            "path": str(features_path),
            "count": len(features),
            "sha256": sha256_file(features_path),
        }
    else:
        report["errors"].append(f"Missing Claude features: {features_path}")

    for filename in CLAUDE_MODEL_FILES:
        model_path = claude_path / filename
        if not model_path.exists():
            report["errors"].append(f"Missing Claude model: {model_path}")
            continue
        try:
            report["claude_models"].append(audit_claude_model(model_path))
        except Exception as exc:
            report["errors"].append(f"Claude load failed for {model_path}: {exc!r}")

    report["status"] = "pass" if not report["errors"] else "fail"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True)

    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
