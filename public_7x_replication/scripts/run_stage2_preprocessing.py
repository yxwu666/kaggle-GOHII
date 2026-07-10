from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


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
REFERENCE_MODEL = Path(
    "models/lightgbm-1/lgbmregressor_trainer_20260526182612.pkl"
)
RUNTIME_CELL_INDEXES = (2, 3, 5)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_hash(features: list[str]) -> str:
    payload = json.dumps(features, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def cell_source(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def load_notebook(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        outer = json.load(handle)
    source = outer["blob"]["source"]
    return json.loads(source) if isinstance(source, str) else source


def load_feature_contract(artifact_path: Path) -> dict[str, Any]:
    model_path = artifact_path / REFERENCE_MODEL
    trainer = joblib.load(model_path)
    estimators = trainer.estimators
    features = [str(value) for value in estimators[0].feature_name_]
    contract = {
        "reference_model": str(model_path.resolve()),
        "reference_model_sha256": sha256_file(model_path),
        "feature_names": features,
        "feature_count": len(features),
        "feature_names_sha256": feature_hash(features),
        "oof_rows": len(trainer.oof_preds),
    }
    del trainer
    gc.collect()
    return contract


def initialize_runtime(
    notebook_path: Path, dataset_path: Path, artifact_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    notebook = load_notebook(notebook_path)
    cells = notebook["cells"]
    cell_records = []
    for index in RUNTIME_CELL_INDEXES:
        cell = cells[index]
        source = cell_source(cell)
        cell_records.append(
            {
                "index": index,
                "id": cell.get("id"),
                "execution_count": cell.get("execution_count"),
                "lines": len(source.splitlines()),
                "sha256": sha256_bytes(source.encode("utf-8")),
            }
        )

    generated_path = PROJECT_ROOT / "generated" / "aevion_preprocessing_runtime.py"
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    imports_source = cell_source(cells[2])
    cfg_source = cell_source(cells[3])
    preprocessing_source = cell_source(cells[5])
    path_override = """
# Local path override inserted between the public CFG and preprocessing cells.
CFG.dataset_path = Path(os.environ["AEVION_STAGE2_DATASET_PATH"])
CFG.artifacts_path = Path(os.environ["AEVION_STAGE2_ARTIFACT_PATH"])
"""
    generated_source = (
        "# Generated from the public Aevion notebook. Do not edit manually.\n"
        "# Source cell indexes: 2, 3, 5.\n\n"
        + imports_source
        + "\n\n"
        + cfg_source
        + path_override
        + "\n\n"
        + preprocessing_source
        + "\n"
    )
    generated_bytes = generated_source.encode("utf-8")
    if not generated_path.exists() or generated_path.read_bytes() != generated_bytes:
        generated_path.write_bytes(generated_bytes)

    os.environ["AEVION_STAGE2_DATASET_PATH"] = str(dataset_path)
    os.environ["AEVION_STAGE2_ARTIFACT_PATH"] = str(artifact_path)
    module_name = "aevion_public_preprocessing_runtime"
    spec = importlib.util.spec_from_file_location(module_name, generated_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {generated_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    import_started = time.perf_counter()
    spec.loader.exec_module(module)
    namespace = vars(module)
    runtime = {
        "notebook_path": str(notebook_path.resolve()),
        "notebook_sha256": sha256_file(notebook_path),
        "cells": cell_records,
        "generated_module_path": str(generated_path.resolve()),
        "generated_module_sha256": sha256_bytes(generated_bytes),
        "module_import_seconds": time.perf_counter() - import_started,
        "public_ncpu": namespace["NCPU"],
    }
    return namespace, runtime


def frame_features(frame: pd.DataFrame) -> list[str]:
    excluded = {"well", "id", "target"}
    return [column for column in frame.columns if column not in excluded]


def first_feature_mismatch(actual: list[str], expected: list[str]) -> dict[str, Any] | None:
    for index, (actual_name, expected_name) in enumerate(zip(actual, expected)):
        if actual_name != expected_name:
            return {
                "index": index,
                "actual": actual_name,
                "expected": expected_name,
            }
    if len(actual) != len(expected):
        return {
            "index": min(len(actual), len(expected)),
            "actual": actual[min(len(actual), len(expected)) :] or None,
            "expected": expected[min(len(actual), len(expected)) :] or None,
        }
    return None


def audit_frame(
    frame: pd.DataFrame, expected_features: list[str], is_train: bool
) -> dict[str, Any]:
    actual_features = frame_features(frame)
    numeric = frame[actual_features].select_dtypes(include=[np.number])
    numeric_values = numeric.to_numpy(copy=False)
    mismatch = first_feature_mismatch(actual_features, expected_features)
    errors = []
    if mismatch is not None:
        errors.append(f"Feature contract mismatch: {mismatch}")
    if frame.empty:
        errors.append("Frame is empty")
    if frame["id"].duplicated().any():
        errors.append("Duplicate IDs found")
    inf_count = int(np.isinf(numeric_values).sum())
    if inf_count:
        errors.append(f"Numeric infinity count is {inf_count}")
    if is_train:
        if "target" not in frame.columns:
            errors.append("Training frame has no target")
        elif not np.isfinite(frame["target"].to_numpy()).all():
            errors.append("Training target contains non-finite values")
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "wells": int(frame["well"].nunique()),
        "unique_ids": int(frame["id"].nunique()),
        "feature_count": len(actual_features),
        "feature_names_sha256": feature_hash(actual_features),
        "feature_contract_match": mismatch is None,
        "first_feature_mismatch": mismatch,
        "nan_count": int(np.isnan(numeric_values).sum()),
        "inf_count": inf_count,
        "dtype_counts": {
            str(dtype): int(count)
            for dtype, count in frame.dtypes.astype(str).value_counts().items()
        },
        "errors": errors,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)
    temporary.replace(path)


def write_parquet(frame: pd.DataFrame, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def paired_paths(paths: list[Path]) -> list[Path]:
    valid = []
    for path in paths:
        typewell = path.with_name(
            path.name.replace("__horizontal_well.csv", "__typewell.csv")
        )
        if typewell.exists():
            valid.append(path)
    return valid


def build_dataset(
    namespace: dict[str, Any], paths: list[Path], is_train: bool, label: str
) -> tuple[pd.DataFrame, float]:
    started = time.perf_counter()
    frame = namespace["build_dataset"](paths, is_train=is_train, label=label)
    return frame, time.perf_counter() - started


def sample_id_audit(frame: pd.DataFrame, sample_path: Path) -> dict[str, Any]:
    sample = pd.read_csv(sample_path)
    sample_ids = sample["id"].astype(str)
    frame_ids = frame["id"].astype(str)
    sample_set = set(sample_ids)
    frame_set = set(frame_ids)
    return {
        "sample_rows": len(sample),
        "frame_rows": len(frame),
        "sample_unique_ids": int(sample_ids.nunique()),
        "frame_unique_ids": int(frame_ids.nunique()),
        "missing_ids": len(sample_set - frame_set),
        "extra_ids": len(frame_set - sample_set),
        "same_set": sample_set == frame_set,
        "same_order": sample_ids.tolist() == frame_ids.tolist(),
    }


def base_manifest(
    args: argparse.Namespace,
    runtime: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    return {
        "status": "running",
        "mode": args.mode,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "dataset_path": str(args.dataset_path.resolve()),
        "artifact_path": str(args.artifact_path.resolve()),
        "runtime": runtime,
        "contract": contract,
        "errors": [],
    }


def run_one(
    args: argparse.Namespace,
    namespace: dict[str, Any],
    runtime: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    train_paths = paired_paths(
        sorted((args.dataset_path / "train").glob("*__horizontal_well.csv"))
    )
    if args.well_id:
        train_paths = [
            path
            for path in train_paths
            if path.stem.replace("__horizontal_well", "") == args.well_id
        ]
    if not train_paths:
        raise RuntimeError("No matching train well found")
    frame, elapsed = build_dataset(namespace, train_paths[:1], True, "one-well")
    audit = audit_frame(frame, contract["feature_names"], is_train=True)
    output_dir = args.output_root / "one_well"
    output = write_parquet(frame, output_dir / "train.parquet")
    manifest = base_manifest(args, runtime, contract)
    manifest.update(
        {
            "status": "pass" if not audit["errors"] else "fail",
            "elapsed_seconds": elapsed,
            "requested_wells": [train_paths[0].stem.replace("__horizontal_well", "")],
            "train": audit,
            "output": output,
            "errors": audit["errors"],
        }
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def run_small(
    args: argparse.Namespace,
    namespace: dict[str, Any],
    runtime: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    train_paths = paired_paths(
        sorted((args.dataset_path / "train").glob("*__horizontal_well.csv"))
    )[: args.train_count]
    test_paths = paired_paths(
        sorted((args.dataset_path / "test").glob("*__horizontal_well.csv"))
    )
    train, train_elapsed = build_dataset(namespace, train_paths, True, "small-train")
    test, test_elapsed = build_dataset(namespace, test_paths, False, "full-test")
    train_audit = audit_frame(train, contract["feature_names"], is_train=True)
    test_audit = audit_frame(test, contract["feature_names"], is_train=False)
    id_audit = sample_id_audit(test, args.dataset_path / "sample_submission.csv")
    errors = train_audit["errors"] + test_audit["errors"]
    if not id_audit["same_set"]:
        errors.append(f"Test/sample ID mismatch: {id_audit}")
    output_dir = args.output_root / "small_batch"
    outputs = {
        "train": write_parquet(train, output_dir / "train.parquet"),
        "test": write_parquet(test, output_dir / "test.parquet"),
    }
    manifest = base_manifest(args, runtime, contract)
    manifest.update(
        {
            "status": "pass" if not errors else "fail",
            "train_elapsed_seconds": train_elapsed,
            "test_elapsed_seconds": test_elapsed,
            "estimated_full_train_minutes": (
                train_elapsed / max(len(train_paths), 1) * 483 / 60
            ),
            "requested_train_wells": [
                path.stem.replace("__horizontal_well", "") for path in train_paths
            ],
            "train": train_audit,
            "test": test_audit,
            "test_id_audit": id_audit,
            "outputs": outputs,
            "errors": errors,
        }
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def read_existing_part(
    path: Path, expected_features: list[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_parquet(path)
    return frame, audit_frame(frame, expected_features, is_train=True)


def run_full(
    args: argparse.Namespace,
    namespace: dict[str, Any],
    runtime: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    train_paths = paired_paths(
        sorted((args.dataset_path / "train").glob("*__horizontal_well.csv"))
    )
    test_paths = paired_paths(
        sorted((args.dataset_path / "test").glob("*__horizontal_well.csv"))
    )
    output_dir = args.full_output_root
    parts_dir = output_dir / "train_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    existing_parts = sorted(parts_dir.glob("part-*.parquet"))
    if existing_parts and not args.resume:
        raise RuntimeError(
            f"Found {len(existing_parts)} existing parts; rerun with --resume or use a new output"
        )

    started = time.perf_counter()
    part_records = []
    total_rows = 0
    total_wells = 0
    total_nans = 0
    total_infs = 0
    errors = []
    batches = [
        train_paths[index : index + args.batch_size]
        for index in range(0, len(train_paths), args.batch_size)
    ]
    for batch_index, paths in enumerate(batches):
        part_path = parts_dir / f"part-{batch_index:04d}.parquet"
        batch_started = time.perf_counter()
        if part_path.exists() and args.resume:
            frame, audit = read_existing_part(part_path, contract["feature_names"])
            build_elapsed = 0.0
            reused = True
        else:
            frame, build_elapsed = build_dataset(
                namespace, paths, True, f"train-{batch_index:04d}"
            )
            audit = audit_frame(frame, contract["feature_names"], is_train=True)
            if audit["errors"]:
                raise RuntimeError(
                    f"Batch {batch_index} contract failed: {audit['errors']}"
                )
            write_parquet(frame, part_path)
            reused = False
        record = {
            "part": batch_index,
            "path": str(part_path.resolve()),
            "sha256": sha256_file(part_path),
            "bytes": part_path.stat().st_size,
            "requested_wells": [
                path.stem.replace("__horizontal_well", "") for path in paths
            ],
            "build_elapsed_seconds": build_elapsed,
            "total_elapsed_seconds": time.perf_counter() - batch_started,
            "reused": reused,
            "audit": audit,
        }
        part_records.append(record)
        total_rows += audit["rows"]
        total_wells += audit["wells"]
        total_nans += audit["nan_count"]
        total_infs += audit["inf_count"]
        del frame
        gc.collect()

        elapsed = time.perf_counter() - started
        completed = batch_index + 1
        eta = elapsed / completed * (len(batches) - completed)
        progress = {
            "status": "running",
            "completed_batches": completed,
            "total_batches": len(batches),
            "rows": total_rows,
            "wells": total_wells,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
            "last_part": record,
        }
        write_json(output_dir / "progress.json", progress)
        print(
            f"[stage2] batch {completed}/{len(batches)} rows={total_rows} "
            f"elapsed={elapsed / 60:.1f}m eta={eta / 60:.1f}m",
            flush=True,
        )

    test, test_elapsed = build_dataset(namespace, test_paths, False, "full-test")
    test_audit = audit_frame(test, contract["feature_names"], is_train=False)
    id_audit = sample_id_audit(test, args.dataset_path / "sample_submission.csv")
    if total_rows != contract["oof_rows"]:
        errors.append(
            f"Train row count {total_rows} != OOF row count {contract['oof_rows']}"
        )
    if total_wells != len(train_paths):
        errors.append(f"Built {total_wells} train wells, expected {len(train_paths)}")
    errors.extend(test_audit["errors"])
    if not id_audit["same_set"]:
        errors.append(f"Test/sample ID mismatch: {id_audit}")
    test_output = write_parquet(test, output_dir / "test.parquet")

    manifest = base_manifest(args, runtime, contract)
    manifest.update(
        {
            "status": "pass" if not errors else "fail",
            "elapsed_seconds": time.perf_counter() - started,
            "train": {
                "requested_wells": len(train_paths),
                "built_wells": total_wells,
                "rows": total_rows,
                "parts": len(part_records),
                "nan_count": total_nans,
                "inf_count": total_infs,
                "feature_count": contract["feature_count"],
                "feature_names_sha256": contract["feature_names_sha256"],
                "part_records": part_records,
            },
            "test": test_audit,
            "test_elapsed_seconds": test_elapsed,
            "test_id_audit": id_audit,
            "test_output": test_output,
            "errors": errors,
        }
    )
    write_json(output_dir / "manifest.json", manifest)
    write_json(
        output_dir / "progress.json",
        {
            "status": manifest["status"],
            "completed_batches": len(batches),
            "total_batches": len(batches),
            "rows": total_rows,
            "wells": total_wells,
            "elapsed_seconds": manifest["elapsed_seconds"],
        },
    )
    return manifest


def run_public_train(
    args: argparse.Namespace, contract: dict[str, Any]
) -> dict[str, Any]:
    csv_path = args.artifact_path / "data" / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    output_dir = args.full_output_root
    parts_dir = output_dir / "public_train_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    existing_parts = sorted(parts_dir.glob("part-*.parquet"))
    if existing_parts and not args.resume:
        raise RuntimeError(
            f"Found {len(existing_parts)} existing public parts; rerun with --resume "
            "or use a new output"
        )

    started = time.perf_counter()
    total_rows = 0
    total_nans = 0
    total_infs = 0
    public_wells: set[str] = set()
    part_records = []
    errors = []
    reader = pd.read_csv(
        csv_path,
        chunksize=args.csv_chunk_rows,
        low_memory=False,
    )
    for part_index, frame in enumerate(reader):
        part_path = parts_dir / f"part-{part_index:04d}.parquet"
        if part_path.exists() and args.resume:
            saved_frame = pd.read_parquet(part_path)
            audit = audit_frame(saved_frame, contract["feature_names"], is_train=True)
            if len(saved_frame) != len(frame):
                raise RuntimeError(
                    f"Existing part {part_index} has {len(saved_frame)} rows, "
                    f"CSV chunk has {len(frame)}"
                )
            del saved_frame
            reused = True
        else:
            audit = audit_frame(frame, contract["feature_names"], is_train=True)
            if audit["errors"]:
                raise RuntimeError(
                    f"Public CSV part {part_index} contract failed: {audit['errors']}"
                )
            write_parquet(frame, part_path)
            reused = False
        public_wells.update(frame["well"].astype(str).unique().tolist())
        total_rows += audit["rows"]
        total_nans += audit["nan_count"]
        total_infs += audit["inf_count"]
        record = {
            "part": part_index,
            "path": str(part_path.resolve()),
            "bytes": part_path.stat().st_size,
            "sha256": sha256_file(part_path),
            "reused": reused,
            "audit": audit,
        }
        part_records.append(record)
        elapsed = time.perf_counter() - started
        progress = {
            "status": "running",
            "parts": len(part_records),
            "rows": total_rows,
            "wells_seen": len(public_wells),
            "elapsed_seconds": elapsed,
            "last_part": record,
        }
        write_json(output_dir / "public_train_progress.json", progress)
        print(
            f"[stage2-public] part={part_index + 1} rows={total_rows} "
            f"wells={len(public_wells)} elapsed={elapsed / 60:.1f}m",
            flush=True,
        )
        del frame
        gc.collect()

    local_wells = {
        path.stem.replace("__horizontal_well", "")
        for path in (args.dataset_path / "train").glob("*__horizontal_well.csv")
    }
    public_only = sorted(public_wells - local_wells)
    local_only = sorted(local_wells - public_wells)
    if total_rows != contract["oof_rows"]:
        errors.append(
            f"Public train row count {total_rows} != OOF row count "
            f"{contract['oof_rows']}"
        )
    if total_infs:
        errors.append(f"Public train contains {total_infs} infinite feature values")

    manifest = {
        "status": "pass" if not errors else "fail",
        "mode": "public",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "dataset_path": str(args.dataset_path.resolve()),
        "artifact_path": str(args.artifact_path.resolve()),
        "contract": contract,
        "source_csv": {
            "path": str(csv_path.resolve()),
            "bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "public_train": {
            "rows": total_rows,
            "wells": len(public_wells),
            "parts": len(part_records),
            "nan_count": total_nans,
            "inf_count": total_infs,
            "feature_count": contract["feature_count"],
            "feature_names_sha256": contract["feature_names_sha256"],
            "part_records": part_records,
        },
        "coverage": {
            "local_wells": len(local_wells),
            "public_wells": len(public_wells),
            "overlap_wells": len(local_wells & public_wells),
            "public_only_wells": len(public_only),
            "local_only_wells": len(local_only),
            "public_only_ids": public_only,
            "local_only_ids": local_only,
        },
        "errors": errors,
    }
    write_json(output_dir / "public_train_manifest.json", manifest)
    write_json(
        output_dir / "public_train_progress.json",
        {
            "status": manifest["status"],
            "parts": len(part_records),
            "rows": total_rows,
            "wells_seen": len(public_wells),
            "elapsed_seconds": manifest["elapsed_seconds"],
        },
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run audited Aevion public preprocessing gates."
    )
    parser.add_argument(
        "--mode", choices=("one", "small", "full", "public"), required=True
    )
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "stage2_preprocessing",
    )
    parser.add_argument(
        "--full-output-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "aevion_preprocessing",
    )
    parser.add_argument("--well-id")
    parser.add_argument("--train-count", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--csv-chunk-rows", type=int, default=100_000)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.notebook = args.notebook.resolve()
    args.dataset_path = args.dataset_path.resolve()
    args.artifact_path = args.artifact_path.resolve()
    print(f"[stage2] mode={args.mode}", flush=True)
    print(f"[stage2] dataset={args.dataset_path}", flush=True)
    contract = load_feature_contract(args.artifact_path)
    print(
        f"[stage2] contract rows={contract['oof_rows']} "
        f"features={contract['feature_count']}",
        flush=True,
    )
    if args.mode == "public":
        manifest = run_public_train(args, contract)
        print(json.dumps(manifest, indent=2, ensure_ascii=True), flush=True)
        return 0 if manifest["status"] == "pass" else 1

    runtime_started = time.perf_counter()
    namespace, runtime = initialize_runtime(
        args.notebook, args.dataset_path, args.artifact_path
    )
    print(
        f"[stage2] public runtime initialized in "
        f"{time.perf_counter() - runtime_started:.1f}s",
        flush=True,
    )
    if args.mode == "one":
        manifest = run_one(args, namespace, runtime, contract)
    elif args.mode == "small":
        manifest = run_small(args, namespace, runtime, contract)
    else:
        manifest = run_full(args, namespace, runtime, contract)
    print(json.dumps(manifest, indent=2, ensure_ascii=True), flush=True)
    return 0 if manifest["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
