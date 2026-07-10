from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "aevion_stage4" / "stability_audit"
RUNNER = ROOT / "scripts" / "run_stage4_fleongg_overlays.py"
GOLDEN_ROOT = ROOT / "golden" / "aevion_kernel_output"
DATA_ROOT = (
    ROOT.parent / "input" / "competitions" / "rogii-wellbore-geology-prediction"
)

STAGES = {
    "00_sp45_projection": "sp45_projection_submission.csv",
    "01_fleongg_pretrained": "snapshot_01_fleongg.csv",
    "02_sp45_fleongg_w0.55": "snapshot_02_blend_w055.csv",
    "03_guarded_physical": "snapshot_03_guarded_physical.csv",
    "04_gold_prefix": "snapshot_04_gold_prefix.csv",
    "05_xr_recovery": "snapshot_05_xr_recovery_final.csv",
    "06_kaggle_lf_exact": "submission_public_7x_exact.csv",
}

GOLDEN_BY_STAGE = {
    "00_sp45_projection": "sp45_projection_submission.csv",
    "01_fleongg_pretrained": "fleongg_pretrained_submission.csv",
    "02_sp45_fleongg_w0.55": "submission_sp45_fleongg_w0.55.csv",
    "03_guarded_physical": "submission_public_self_verified.csv",
    "04_gold_prefix": "submission_gold_prefix_conservative.csv",
    "05_xr_recovery": "submission.csv",
    "06_kaggle_lf_exact": "submission.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run independent full processes and audit stochastic stability."
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runner", type=Path, default=RUNNER)
    parser.add_argument("--golden-root", type=Path, default=GOLDEN_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    if args.runs < 3:
        parser.error("At least three independent runs are required")
    return args


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def lf_normalized_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(bytes([13, 10]), bytes([10]))


def read_submission(path: Path, sample: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["id", "tvt"])
    if list(frame.columns) != ["id", "tvt"]:
        raise RuntimeError(f"Invalid columns in {path}")
    if len(frame) != len(sample) or frame["id"].nunique() != len(sample):
        raise RuntimeError(f"Invalid row or ID count in {path}")
    if not frame["id"].astype(str).equals(sample["id"].astype(str)):
        raise RuntimeError(f"ID order mismatch in {path}")
    if not np.isfinite(frame["tvt"].to_numpy(np.float64)).all():
        raise RuntimeError(f"Non-finite values in {path}")
    return frame


def difference_stats(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, Any]:
    aligned = left.merge(
        right,
        on="id",
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    difference = aligned["tvt_left"].to_numpy(np.float64) - aligned[
        "tvt_right"
    ].to_numpy(np.float64)
    absolute = np.abs(difference)
    return {
        "rows": len(aligned),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "mean_abs": float(np.mean(absolute)),
        "p95_abs": float(np.quantile(absolute, 0.95)),
        "max_abs": float(np.max(absolute)),
        "changed_rows": int(np.count_nonzero(difference)),
    }


def difference_by_well(
    left: pd.DataFrame, right: pd.DataFrame, stage: str, pair: str
) -> pd.DataFrame:
    aligned = left.merge(
        right,
        on="id",
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    aligned["well"] = aligned["id"].str[:8]
    aligned["error"] = aligned["tvt_left"] - aligned["tvt_right"]
    aligned["abs_error"] = aligned["error"].abs()
    aligned["sq_error"] = aligned["error"] ** 2
    grouped = aligned.groupby("well", sort=True, as_index=False).agg(
        rows=("id", "size"),
        mse=("sq_error", "mean"),
        mean_abs=("abs_error", "mean"),
        p95_abs=("abs_error", lambda value: float(np.quantile(value, 0.95))),
        max_abs=("abs_error", "max"),
        changed_rows=("error", lambda value: int(np.count_nonzero(value))),
    )
    grouped["rmse"] = np.sqrt(grouped.pop("mse"))
    grouped.insert(0, "pair", pair)
    grouped.insert(0, "stage", stage)
    return grouped


def run_process(
    run_index: int, run_dir: Path, runner: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    run_name = f"run_{run_index:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "process.log"
    command = [
        sys.executable,
        str(runner),
        "--output-root",
        str(run_dir),
    ]
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="backslashreplace",
            env=environment,
        )
        if process.stdout is None:
            raise RuntimeError("Subprocess stdout was not captured")
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(f"[{run_name}] {line}", end="", flush=True)
        return_code = process.wait()
    elapsed = time.perf_counter() - started
    if return_code != 0:
        raise RuntimeError(
            f"{run_name} failed with exit code {return_code}; see {log_path}"
        )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "pass":
        raise RuntimeError(f"{run_name} manifest did not pass")
    record = {
        "run": run_name,
        "elapsed_seconds": elapsed,
        "return_code": return_code,
        "manifest": file_record(manifest_path),
        "log": file_record(log_path),
    }
    return manifest, record


def frame_table(frame: pd.DataFrame, columns: list[str]) -> str:
    values = frame[columns].copy()
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    rows = [header, separator]
    for _, row in values.iterrows():
        rendered = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                rendered.append(f"{float(value):.6f}")
            else:
                rendered.append(str(value))
        rows.append("| " + " | ".join(rendered) + " |")
    return "\n".join(rows)


def upstream_evidence() -> list[dict[str, Any]]:
    ridge_manifest = json.loads(
        (
            ROOT
            / "artifacts"
            / "aevion_stage4"
            / "ridge_pp"
            / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    sp45_manifest = json.loads(
        (
            ROOT
            / "artifacts"
            / "aevion_stage4"
            / "sp45_chain"
            / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    rows = [
        {
            "stage": "aevion_ridge_pp",
            "evidence": "one saved pair",
            **ridge_manifest["test"]["stability"]["smoothed"],
        }
    ]
    rename = {
        "blend_0.3_0.7": "aevion_blend_0.3_0.7",
        "sp45_projection": "aevion_sp45_projection",
    }
    for item in sp45_manifest["stability"]:
        if item["stage"] in rename:
            rows.append(
                {
                    "stage": rename[item["stage"]],
                    "evidence": "one saved pair",
                    "rows": item["rows"],
                    "rmse": item["rmse"],
                    "mean_abs": item["mean_abs"],
                    "p95_abs": item["p95_abs"],
                    "max_abs": item["max_abs"],
                    "changed_rows": item["changed_rows"],
                }
            )
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    runs_root = args.output_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(args.data_root / "sample_submission.csv", usecols=["id"])

    run_manifests: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    for run_index in range(1, args.runs + 1):
        manifest, record = run_process(
            run_index, runs_root / f"run_{run_index:02d}", args.runner
        )
        run_manifests.append(manifest)
        run_records.append(record)

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    for run_index in range(1, args.runs + 1):
        run_name = f"run_{run_index:02d}"
        run_dir = runs_root / run_name
        frames[run_name] = {
            stage: read_submission(run_dir / filename, sample)
            for stage, filename in STAGES.items()
        }

    pairwise_rows: list[dict[str, Any]] = []
    by_well_frames: list[pd.DataFrame] = []
    run_names = sorted(frames)
    for left_name, right_name in itertools.combinations(run_names, 2):
        pair = f"{left_name}__{right_name}"
        for stage in STAGES:
            left = frames[left_name][stage]
            right = frames[right_name][stage]
            pairwise_rows.append(
                {
                    "pair": pair,
                    "stage": stage,
                    **difference_stats(left, right),
                }
            )
            by_well_frames.append(difference_by_well(left, right, stage, pair))
    pairwise = pd.DataFrame(pairwise_rows)
    pairwise_path = args.output_root / "pairwise_stability.csv"
    pairwise.to_csv(pairwise_path, index=False)
    by_well = pd.concat(by_well_frames, ignore_index=True)
    by_well_path = args.output_root / "pairwise_stability_by_well.csv"
    by_well.to_csv(by_well_path, index=False)

    summary = pairwise.groupby("stage", sort=False, as_index=False).agg(
        pairs=("pair", "size"),
        max_pair_rmse=("rmse", "max"),
        mean_pair_rmse=("rmse", "mean"),
        max_pair_mean_abs=("mean_abs", "max"),
        max_pair_p95_abs=("p95_abs", "max"),
        max_abs=("max_abs", "max"),
        max_changed_rows=("changed_rows", "max"),
    )
    summary["stage_order"] = summary["stage"].map(
        {stage: index for index, stage in enumerate(STAGES)}
    )
    summary = summary.sort_values("stage_order").drop(columns="stage_order")
    summary_path = args.output_root / "stage_stability_summary.csv"
    summary.to_csv(summary_path, index=False)

    attenuation_rows = []
    for pair in sorted(pairwise["pair"].unique()):
        selected = pairwise.loc[pairwise["pair"] == pair].set_index("stage")
        fleongg = selected.loc["01_fleongg_pretrained"]
        blend = selected.loc["02_sp45_fleongg_w0.55"]
        attenuation_rows.append(
            {
                "pair": pair,
                "rmse_ratio_blend_to_fleongg": float(blend["rmse"] / fleongg["rmse"]),
                "mean_abs_ratio_blend_to_fleongg": float(
                    blend["mean_abs"] / fleongg["mean_abs"]
                ),
                "max_abs_ratio_blend_to_fleongg": float(
                    blend["max_abs"] / fleongg["max_abs"]
                ),
            }
        )
    attenuation = pd.DataFrame(attenuation_rows)
    attenuation_path = args.output_root / "blend_attenuation.csv"
    attenuation.to_csv(attenuation_path, index=False)
    ratio_error = float(
        np.max(
            np.abs(
                attenuation[
                    [
                        "rmse_ratio_blend_to_fleongg",
                        "mean_abs_ratio_blend_to_fleongg",
                        "max_abs_ratio_blend_to_fleongg",
                    ]
                ].to_numpy(np.float64)
                - 0.45
            )
        )
    )
    if ratio_error > 1e-9:
        raise RuntimeError(f"0.55/0.45 blend attenuation failed: {ratio_error}")

    golden_frames = {
        stage: read_submission(args.golden_root / filename, sample)
        for stage, filename in GOLDEN_BY_STAGE.items()
    }
    vs_golden_rows: list[dict[str, Any]] = []
    for run_name in run_names:
        run_dir = runs_root / run_name
        for stage, filename in STAGES.items():
            local_path = run_dir / filename
            golden_path = args.golden_root / GOLDEN_BY_STAGE[stage]
            vs_golden_rows.append(
                {
                    "run": run_name,
                    "stage": stage,
                    **difference_stats(frames[run_name][stage], golden_frames[stage]),
                    "local_sha256": sha256_file(local_path),
                    "golden_sha256": sha256_file(golden_path),
                    "hash_equal": sha256_file(local_path) == sha256_file(golden_path),
                    "lf_normalized_hash_equal": (
                        sha256_bytes(lf_normalized_bytes(local_path))
                        == sha256_file(golden_path)
                    ),
                }
            )
    vs_golden = pd.DataFrame(vs_golden_rows)
    vs_golden_path = args.output_root / "run_vs_golden.csv"
    vs_golden.to_csv(vs_golden_path, index=False)

    golden_final_path = args.golden_root / "submission.csv"
    golden_final_bytes = golden_final_path.read_bytes()
    final_rows = []
    for run_name in run_names:
        run_dir = runs_root / run_name
        exact_path = run_dir / "submission_public_7x_exact.csv"
        raw_path = run_dir / "submission.csv"
        final_rows.append(
            {
                "run": run_name,
                "raw_sha256": sha256_file(raw_path),
                "kaggle_lf_sha256": sha256_file(exact_path),
                "golden_sha256": sha256_file(golden_final_path),
                "byte_equal_to_golden": exact_path.read_bytes() == golden_final_bytes,
                "rows": len(read_submission(exact_path, sample)),
            }
        )
    final_hashes = pd.DataFrame(final_rows)
    final_hashes_path = args.output_root / "final_hashes.csv"
    final_hashes.to_csv(final_hashes_path, index=False)
    if not final_hashes["byte_equal_to_golden"].all():
        raise RuntimeError("At least one final run is not byte-identical to golden")

    invariant_stages = [
        "03_guarded_physical",
        "04_gold_prefix",
        "05_xr_recovery",
        "06_kaggle_lf_exact",
    ]
    invariant = summary.loc[summary["stage"].isin(invariant_stages)]
    if len(invariant) != len(invariant_stages) or float(invariant["max_abs"].max()) != 0.0:
        raise RuntimeError("Post-guard stages are not invariant across processes")

    upstream_rows = upstream_evidence()
    end_to_end_rows = list(upstream_rows)
    for _, row in summary.iterrows():
        if row["stage"] == "00_sp45_projection":
            continue
        end_to_end_rows.append(
            {
                "stage": row["stage"],
                "evidence": f"max across {int(row['pairs'])} independent pairs",
                "rows": len(sample),
                "rmse": float(row["max_pair_rmse"]),
                "mean_abs": float(row["max_pair_mean_abs"]),
                "p95_abs": float(row["max_pair_p95_abs"]),
                "max_abs": float(row["max_abs"]),
                "changed_rows": int(row["max_changed_rows"]),
            }
        )
    end_to_end = pd.DataFrame(end_to_end_rows)
    end_to_end_path = args.output_root / "end_to_end_stability_summary.csv"
    end_to_end.to_csv(end_to_end_path, index=False)

    report_path = args.output_root / "STABILITY_AUDIT.md"
    report = "\n".join(
        [
            "# Stage 4 Stochastic Stability Audit",
            "",
            "**Status: PASS**",
            "",
            f"- Independent full processes: {args.runs}",
            f"- Pairwise comparisons: {len(list(itertools.combinations(run_names, 2)))}",
            f"- Final rows per run: {len(sample):,}",
            f"- Golden final SHA-256: `{sha256_file(golden_final_path)}`",
            "- Every Kaggle-LF final file is byte-identical to the golden public output.",
            "",
            "```mermaid",
            "flowchart LR",
            '    A["Stochastic Fleongg"] --> B["0.55 SP45 + 0.45 Fleongg"]',
            '    B --> C["Guarded physical override"]',
            '    C --> D["Gold-prefix"]',
            '    D --> E["XR same-ID recovery"]',
            '    C -. "pairwise difference = 0" .-> E',
            "```",
            "",
            "## Maximum Pairwise Differences",
            "",
            frame_table(
                summary,
                [
                    "stage",
                    "pairs",
                    "max_pair_rmse",
                    "max_pair_mean_abs",
                    "max_abs",
                    "max_changed_rows",
                ],
            ),
            "",
            "## Final Hashes",
            "",
            frame_table(
                final_hashes,
                ["run", "kaggle_lf_sha256", "byte_equal_to_golden", "rows"],
            ),
            "",
            "The model-facing intermediate is stochastic. The guarded physical layer is the first deterministic reset; Gold-prefix preserves it, and XR recovery produces the exact public final file.",
            "",
        ]
    )
    report_path.write_text(report, encoding="utf-8", newline="\n")

    manifest = {
        "status": "pass",
        "elapsed_seconds": time.perf_counter() - started,
        "script": file_record(Path(__file__)),
        "runner": file_record(args.runner),
        "runs": run_records,
        "golden_final": file_record(golden_final_path),
        "gates": {
            "minimum_independent_runs": args.runs >= 3,
            "blend_attenuation_is_exactly_0.45": ratio_error <= 1e-9,
            "post_guard_pairwise_max_abs_zero": float(invariant["max_abs"].max()) == 0.0,
            "all_final_files_byte_equal_golden": bool(
                final_hashes["byte_equal_to_golden"].all()
            ),
        },
        "stage_summary": summary.to_dict(orient="records"),
        "blend_attenuation": attenuation.to_dict(orient="records"),
        "final_hashes": final_hashes.to_dict(orient="records"),
        "upstream_existing_evidence": upstream_rows,
        "outputs": {
            "pairwise": file_record(pairwise_path),
            "pairwise_by_well": file_record(by_well_path),
            "stage_summary": file_record(summary_path),
            "blend_attenuation": file_record(attenuation_path),
            "run_vs_golden": file_record(vs_golden_path),
            "final_hashes": file_record(final_hashes_path),
            "end_to_end_summary": file_record(end_to_end_path),
            "report": file_record(report_path),
        },
    }
    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=True,
            default=lambda value: value.item()
            if isinstance(value, np.generic)
            else str(value),
        ),
        encoding="utf-8",
        newline="\n",
    )

    print(
        json.dumps(
            {
                "status": manifest["status"],
                "gates": manifest["gates"],
                "stage_summary": manifest["stage_summary"],
                "final_hashes": manifest["final_hashes"],
                "manifest": str(manifest_path.resolve()),
                "report": str(report_path.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
