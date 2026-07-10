from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold

from koolbox import Trainer
from run_stage2_preprocessing import (
    audit_frame,
    build_dataset,
    initialize_runtime,
    load_feature_contract,
    paired_paths,
    sample_id_audit,
    sha256_file,
    write_json,
    write_parquet,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = (
    PROJECT_ROOT
    / "sources"
    / "aevionlabs_public-score-rogii-lb-7-159.json"
)
DEFAULT_DATASET = Path(
    "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
)
DEFAULT_ARTIFACTS = Path(
    "/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts"
)
DEFAULT_PREPROCESSING = PROJECT_ROOT / "artifacts" / "aevion_preprocessing"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "aevion_stage3"

MODEL_SPECS = (
    (
        "lightgbm-1",
        Path("models/lightgbm-1/lgbmregressor_trainer_20260526182612.pkl"),
    ),
    (
        "lightgbm-2",
        Path("models/lightgbm-2/lgbmregressor_trainer_20260526190415.pkl"),
    ),
    (
        "lightgbm-3",
        Path("models/lightgbm-3/lgbmregressor_trainer_20260526192806.pkl"),
    ),
    (
        "catboost-1",
        Path("models/catboost-1/catboostregressor_trainer_20260526193740.pkl"),
    ),
    (
        "catboost-2",
        Path("models/catboost-2/catboostregressor_trainer_20260526194838.pkl"),
    ),
)

RIDGE_PARAMS = {
    "random_state": 42,
    "alpha": 1.6602834637650032,
    "tol": 0.0005030247295617308,
    "positive": True,
    "fit_intercept": True,
}


def build_public_order_test(
    notebook_path: Path,
    dataset_path: Path,
    artifact_path: Path,
    expected_features: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    started = time.perf_counter()
    namespace, runtime = initialize_runtime(
        notebook_path, dataset_path, artifact_path
    )
    test_paths = paired_paths(
        sorted((dataset_path / "test").glob("*__horizontal_well.csv"))
    )
    frame, build_elapsed = build_dataset(
        namespace, test_paths, is_train=False, label="public-order-test"
    )
    audit = audit_frame(frame, expected_features, is_train=False)
    ids = sample_id_audit(frame, dataset_path / "sample_submission.csv")
    del namespace
    gc.collect()
    return frame, {
        "runtime": runtime,
        "build_elapsed_seconds": build_elapsed,
        "total_elapsed_seconds": time.perf_counter() - started,
        "audit": audit,
        "id_audit": ids,
    }


def compare_test_frames(
    first: pd.DataFrame, second: pd.DataFrame, features: list[str]
) -> dict[str, Any]:
    same_ids = first["id"].tolist() == second["id"].tolist()
    first_values = first[features].to_numpy(copy=False)
    second_values = second[features].to_numpy(copy=False)
    equal = np.array_equal(first_values, second_values)
    difference = np.abs(
        first_values.astype(np.float64) - second_values.astype(np.float64)
    )
    column_max = difference.max(axis=0)
    changed_columns = np.flatnonzero(column_max > 0)
    top_indexes = changed_columns[np.argsort(column_max[changed_columns])[-10:]][::-1]
    return {
        "same_ids": same_ids,
        "bitwise_equal_features": bool(equal),
        "changed_values": int(np.count_nonzero(difference)),
        "changed_columns": int(len(changed_columns)),
        "max_abs_difference": float(difference.max()),
        "mean_abs_difference": float(difference.mean()),
        "top_changed_features": [
            {"feature": features[index], "max_abs_difference": float(column_max[index])}
            for index in top_indexes
        ],
    }


def load_target_and_validate_reference_groups(
    train_parts: list[Path], reference_groups: pd.Series, expected_rows: int
) -> tuple[np.ndarray, dict[str, Any]]:
    target = np.empty(expected_rows, dtype=np.float64)
    offset = 0
    group_mismatches = 0
    part_rows = []
    for path in train_parts:
        frame = pd.read_parquet(path, columns=["well", "target"])
        rows = len(frame)
        end = offset + rows
        if end > expected_rows:
            raise RuntimeError(f"Train parts exceed expected rows at {path}")
        expected = reference_groups.iloc[offset:end].astype(str).to_numpy()
        actual = frame["well"].astype(str).to_numpy()
        group_mismatches += int(np.count_nonzero(actual != expected))
        target[offset:end] = frame["target"].to_numpy(np.float64, copy=False)
        part_rows.append(rows)
        offset = end
        del frame
    if offset != expected_rows:
        raise RuntimeError(f"Loaded {offset} train rows, expected {expected_rows}")
    return target, {
        "rows": offset,
        "parts": len(train_parts),
        "part_rows": part_rows,
        "group_mismatches": group_mismatches,
        "target_finite": bool(np.isfinite(target).all()),
    }


def recompute_fold_scores(
    trainer: Trainer, target: np.ndarray, groups: pd.Series, oof: np.ndarray
) -> list[float]:
    placeholder = np.zeros(len(target), dtype=np.uint8)
    scores = []
    for _, validation_index in trainer.cv.split(
        placeholder, target, groups=groups
    ):
        scores.append(
            float(root_mean_squared_error(target[validation_index], oof[validation_index]))
        )
    return scores


def replay_base_models(
    artifact_path: Path,
    features: list[str],
    test_features: pd.DataFrame,
    test_features_repeat: pd.DataFrame,
    target: np.ndarray,
    reference_groups: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    row_count = len(target)
    model_count = len(MODEL_SPECS)
    oof_matrix = np.empty((row_count, model_count), dtype=np.float64)
    test_matrix = np.empty((len(test_features), model_count), dtype=np.float64)
    test_repeat_matrix = np.empty(
        (len(test_features_repeat), model_count), dtype=np.float64
    )
    records = []

    for model_index, (name, relative_path) in enumerate(MODEL_SPECS):
        started = time.perf_counter()
        path = artifact_path / relative_path
        trainer: Trainer = joblib.load(path)
        estimator = trainer.estimators[0]
        raw_feature_names = getattr(
            estimator,
            "feature_name_",
            getattr(estimator, "feature_names_", None),
        )
        if raw_feature_names is None:
            raise RuntimeError(f"Estimator has no saved feature names for {name}")
        estimator_features = [str(value) for value in raw_feature_names]
        if estimator_features != features:
            raise RuntimeError(f"Feature order mismatch for {name}")
        groups = trainer.cv_args.get("groups")
        if groups is None or len(groups) != row_count:
            raise RuntimeError(f"Saved groups missing or wrong length for {name}")
        group_mismatches = int(
            np.count_nonzero(
                groups.astype(str).to_numpy()
                != reference_groups.astype(str).to_numpy()
            )
        )
        oof = np.asarray(trainer.oof_preds, dtype=np.float64)
        if len(oof) != row_count or not np.isfinite(oof).all():
            raise RuntimeError(f"Invalid OOF predictions for {name}")
        recomputed_overall = float(root_mean_squared_error(target, oof))
        recomputed_folds = recompute_fold_scores(
            trainer, target, reference_groups, oof
        )
        stored_folds = [float(value) for value in trainer.fold_scores]
        fold_max_delta = float(
            np.max(np.abs(np.asarray(recomputed_folds) - np.asarray(stored_folds)))
        )
        test_prediction = np.asarray(trainer.predict(test_features), dtype=np.float64)
        test_repeat_prediction = np.asarray(
            trainer.predict(test_features_repeat), dtype=np.float64
        )
        if len(test_prediction) != len(test_features) or not np.isfinite(test_prediction).all():
            raise RuntimeError(f"Invalid test predictions for {name}")
        if len(test_repeat_prediction) != len(test_features_repeat) or not np.isfinite(
            test_repeat_prediction
        ).all():
            raise RuntimeError(f"Invalid repeated test predictions for {name}")

        oof_matrix[:, model_index] = oof
        test_matrix[:, model_index] = test_prediction
        test_repeat_matrix[:, model_index] = test_repeat_prediction
        repeat_difference = np.abs(test_prediction - test_repeat_prediction)
        records.append(
            {
                "name": name,
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "estimators": len(trainer.estimators),
                "group_mismatches": group_mismatches,
                "stored_overall_rmse": float(trainer.overall_score),
                "recomputed_overall_rmse": recomputed_overall,
                "overall_rmse_delta": abs(
                    recomputed_overall - float(trainer.overall_score)
                ),
                "stored_fold_rmse": stored_folds,
                "recomputed_fold_rmse": recomputed_folds,
                "fold_rmse_max_delta": fold_max_delta,
                "oof_min": float(oof.min()),
                "oof_max": float(oof.max()),
                "test_min": float(test_prediction.min()),
                "test_max": float(test_prediction.max()),
                "test_mean": float(test_prediction.mean()),
                "test_repeat_max_abs_difference": float(repeat_difference.max()),
                "test_repeat_mean_abs_difference": float(repeat_difference.mean()),
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        print(
            f"[stage3] {name} OOF={recomputed_overall:.6f} "
            f"test_rows={len(test_prediction)}",
            flush=True,
        )
        del trainer, groups, oof, test_prediction, test_repeat_prediction
        gc.collect()

    return oof_matrix, test_matrix, test_repeat_matrix, records


def fit_ridge_stack(
    oof_matrix: np.ndarray,
    test_matrix: np.ndarray,
    target: np.ndarray,
    groups: pd.Series,
) -> tuple[Trainer, np.ndarray, np.ndarray, dict[str, Any]]:
    model_names = [name for name, _ in MODEL_SPECS]
    oof_frame = pd.DataFrame(oof_matrix, columns=model_names, copy=False)
    test_frame = pd.DataFrame(test_matrix, columns=model_names, copy=False)
    target_series = pd.Series(target, name="target", copy=False)
    trainer = Trainer(
        Ridge(**RIDGE_PARAMS),
        task="regression",
        metric=root_mean_squared_error,
        cv=GroupKFold(n_splits=5),
        cv_args={"groups": groups},
        verbose=True,
    )
    started = time.perf_counter()
    trainer.fit(oof_frame, target_series)
    test_prediction = np.asarray(trainer.predict(test_frame), dtype=np.float64)
    oof_prediction = np.asarray(trainer.oof_preds, dtype=np.float64)
    record = {
        "params": RIDGE_PARAMS,
        "overall_rmse": float(trainer.overall_score),
        "fold_rmse": [float(value) for value in trainer.fold_scores],
        "coefficients": [
            [float(value) for value in estimator.coef_]
            for estimator in trainer.estimators
        ],
        "intercepts": [
            float(estimator.intercept_) for estimator in trainer.estimators
        ],
        "test_min": float(test_prediction.min()),
        "test_max": float(test_prediction.max()),
        "test_mean": float(test_prediction.mean()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return trainer, oof_prediction, test_prediction, record


def write_oof_parts(
    train_parts: list[Path],
    output_dir: Path,
    oof_matrix: np.ndarray,
    ridge_oof: np.ndarray,
) -> list[dict[str, Any]]:
    columns = ["well", "id", "target", "last_known_tvt", "pf_ancc", "md_since"]
    model_names = [name for name, _ in MODEL_SPECS]
    records = []
    offset = 0
    parts_dir = output_dir / "oof_parts"
    for part_index, source_path in enumerate(train_parts):
        frame = pd.read_parquet(source_path, columns=columns)
        end = offset + len(frame)
        for model_index, name in enumerate(model_names):
            frame[name] = oof_matrix[offset:end, model_index]
        frame["ridge"] = ridge_oof[offset:end]
        output_path = parts_dir / f"part-{part_index:04d}.parquet"
        output = write_parquet(frame, output_path)
        output["rows"] = len(frame)
        records.append(output)
        offset = end
        del frame
        gc.collect()
    if offset != len(ridge_oof):
        raise RuntimeError(f"Wrote {offset} OOF rows, expected {len(ridge_oof)}")
    return records


def write_test_predictions(
    test_features: pd.DataFrame,
    output_dir: Path,
    test_matrix: np.ndarray,
    ridge_test: np.ndarray,
    filename: str = "test_predictions.parquet",
) -> dict[str, Any]:
    columns = ["well", "id", "last_known_tvt", "pf_ancc", "md_since"]
    frame = test_features[columns].copy()
    for model_index, (name, _) in enumerate(MODEL_SPECS):
        frame[name] = test_matrix[:, model_index]
    frame["ridge"] = ridge_test
    return write_parquet(frame, output_dir / filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay Aevion base Trainers and reproduce the public Ridge stack."
    )
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument(
        "--preprocessing-root", type=Path, default=DEFAULT_PREPROCESSING
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.notebook = args.notebook.resolve()
    args.dataset_path = args.dataset_path.resolve()
    args.artifact_path = args.artifact_path.resolve()
    args.preprocessing_root = args.preprocessing_root.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    warnings = []
    errors = []

    contract = load_feature_contract(args.artifact_path)
    features = contract["feature_names"]
    print("[stage3] building public-order test features (run 1)", flush=True)
    test_first, test_first_audit = build_public_order_test(
        args.notebook, args.dataset_path, args.artifact_path, features
    )
    print("[stage3] building public-order test features (run 2)", flush=True)
    test_second, test_second_audit = build_public_order_test(
        args.notebook, args.dataset_path, args.artifact_path, features
    )
    test_repeat = compare_test_frames(test_first, test_second, features)
    if test_first_audit["audit"]["errors"] or not test_first_audit["id_audit"]["same_set"]:
        errors.append(f"First public-order test build failed: {test_first_audit}")
    if test_second_audit["audit"]["errors"] or not test_second_audit["id_audit"]["same_set"]:
        errors.append(f"Second public-order test build failed: {test_second_audit}")
    if not test_repeat["bitwise_equal_features"]:
        warnings.append(
            "Public PF preprocessing is stochastic across fresh runtimes; run 1 is "
            "used for model replay and the measured variation is recorded."
        )
    test_first_output = write_parquet(
        test_first, args.output_root / "test_features_public_order.parquet"
    )
    test_second_output = write_parquet(
        test_second, args.output_root / "test_features_public_order_repeat.parquet"
    )
    train_parts = sorted(
        (args.preprocessing_root / "public_train_parts").glob("part-*.parquet")
    )
    if len(train_parts) != 38:
        errors.append(f"Expected 38 public train parts, found {len(train_parts)}")
    reference_path = args.artifact_path / MODEL_SPECS[0][1]
    reference_trainer: Trainer = joblib.load(reference_path)
    reference_groups = reference_trainer.cv_args["groups"].reset_index(drop=True)
    del reference_trainer
    gc.collect()
    target, alignment = load_target_and_validate_reference_groups(
        train_parts, reference_groups, contract["oof_rows"]
    )
    if alignment["group_mismatches"] or not alignment["target_finite"]:
        errors.append(f"Public train alignment failed: {alignment}")

    if errors:
        raise RuntimeError("; ".join(errors))

    test_model_features = test_first[features]
    oof_matrix, test_matrix, test_repeat_matrix, base_records = replay_base_models(
        args.artifact_path,
        features,
        test_model_features,
        test_second[features],
        target,
        reference_groups,
    )
    for record in base_records:
        if record["group_mismatches"]:
            errors.append(f"Group mismatch for {record['name']}")
        if record["overall_rmse_delta"] > 1e-10:
            errors.append(f"OOF RMSE mismatch for {record['name']}: {record}")
        if record["fold_rmse_max_delta"] > 1e-10:
            warnings.append(
                f"{record['name']} stored fold RMSE cannot be reproduced by the "
                "current GroupKFold implementation; overall OOF RMSE and row groups "
                "match exactly."
            )

    ridge_trainer, ridge_oof, ridge_test, ridge_record = fit_ridge_stack(
        oof_matrix, test_matrix, target, reference_groups
    )
    model_names = [name for name, _ in MODEL_SPECS]
    ridge_repeat = np.asarray(
        ridge_trainer.predict(
            pd.DataFrame(test_repeat_matrix, columns=model_names, copy=False)
        ),
        dtype=np.float64,
    )
    ridge_repeat_difference = np.abs(ridge_test - ridge_repeat)
    ridge_record["test_repeat_max_abs_difference"] = float(
        ridge_repeat_difference.max()
    )
    ridge_record["test_repeat_mean_abs_difference"] = float(
        ridge_repeat_difference.mean()
    )
    if not np.isfinite(ridge_oof).all() or not np.isfinite(ridge_test).all():
        errors.append("Ridge predictions contain non-finite values")

    oof_outputs = write_oof_parts(
        train_parts, args.output_root, oof_matrix, ridge_oof
    )
    test_predictions_output = write_test_predictions(
        test_first, args.output_root, test_matrix, ridge_test
    )
    test_predictions_repeat_output = write_test_predictions(
        test_second,
        args.output_root,
        test_repeat_matrix,
        ridge_repeat,
        filename="test_predictions_repeat.parquet",
    )
    ridge_artifact_path = args.output_root / "ridge_stack.joblib"
    joblib.dump(
        {
            "params": RIDGE_PARAMS,
            "feature_names": [name for name, _ in MODEL_SPECS],
            "estimators": ridge_trainer.estimators,
            "overall_score": ridge_trainer.overall_score,
            "fold_scores": ridge_trainer.fold_scores,
        },
        ridge_artifact_path,
    )

    manifest = {
        "status": "pass" if not errors else "fail",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "contract": contract,
        "test_regeneration": {
            "run_1": test_first_audit,
            "run_2": test_second_audit,
            "comparison": test_repeat,
            "run_1_output": test_first_output,
            "run_2_output": test_second_output,
        },
        "alignment": alignment,
        "base_models": base_records,
        "ridge": ridge_record,
        "outputs": {
            "oof_parts": oof_outputs,
            "test_predictions": test_predictions_output,
            "test_predictions_repeat": test_predictions_repeat_output,
            "ridge_stack": {
                "path": str(ridge_artifact_path.resolve()),
                "bytes": ridge_artifact_path.stat().st_size,
                "sha256": sha256_file(ridge_artifact_path),
            },
        },
        "warnings": warnings,
        "errors": errors,
    }
    write_json(args.output_root / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=True), flush=True)
    return 0 if manifest["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
