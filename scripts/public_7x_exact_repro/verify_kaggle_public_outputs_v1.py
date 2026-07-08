from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "public_7x_nextstep"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify Kaggle public prediction/submission outputs V1.")
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, default=PROJECT_ROOT / "raw data" / "rogii-wellbore-geology-prediction" / "sample_submission.csv")
    parser.add_argument("--model-name", default="Aevion_LB_7159")
    parser.add_argument("--source-name", default="aevionlabs__public-score-rogii-lb-7-159")
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_DIR / "aevion_kaggle_output_verification_v1")
    return parser.parse_args()


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    sub = pd.read_csv(args.submission)
    sample = pd.read_csv(args.sample_submission) if args.sample_submission.exists() else pd.DataFrame()
    required_cols = {"id", "tvt"}
    has_cols = required_cols.issubset(sub.columns)
    pred = pd.to_numeric(sub["tvt"], errors="coerce") if "tvt" in sub.columns else pd.Series(dtype=float)
    row_align = False
    sample_rows = None
    if not sample.empty and "id" in sample.columns and "id" in sub.columns:
        sample_rows = int(len(sample))
        row_align = len(sample) == len(sub) and sample["id"].astype(str).reset_index(drop=True).equals(sub["id"].astype(str).reset_index(drop=True))
    pass_check = bool(
        has_cols
        and len(sub) > 0
        and int(sub["id"].nunique()) == len(sub)
        and int(pred.isna().sum()) == 0
        and (row_align if sample_rows is not None else True)
    )
    rows = [
        {
            "model_name": args.model_name,
            "source_name": args.source_name,
            "prediction_path": str(args.submission),
            "prediction_type": "test",
            "row_count": int(len(sub)),
            "unique_row_id_count": int(sub["id"].nunique()) if "id" in sub.columns else 0,
            "sample_submission_rows": sample_rows if sample_rows is not None else "",
            "missing_prediction_count": int(pred.isna().sum()) if len(pred) else "",
            "duplicate_row_id_count": int(len(sub) - sub["id"].nunique()) if "id" in sub.columns else "",
            "prediction_dtype": str(pred.dtype) if len(pred) else "",
            "prediction_mean": float(pred.mean()) if len(pred) else "",
            "prediction_std": float(pred.std()) if len(pred) else "",
            "prediction_min": float(pred.min()) if len(pred) else "",
            "prediction_max": float(pred.max()) if len(pred) else "",
            "sample_shape_matches": bool(row_align),
            "row_id_alignment": bool(row_align),
            "has_target": False,
            "has_fold": False,
            "eligible_for_registry": pass_check,
            "eligible_for_cv_ensemble": False,
            "eligible_for_final_submission_blend": pass_check,
            "failure_reason": "" if pass_check else "submission columns/shape/id alignment/predictions failed verification",
        }
    ]
    df = pd.DataFrame(rows)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_prefix.with_suffix(".csv"), index=False)
    report = [
        "# Aevion Kaggle Output Verification V1",
        "",
        "This verifies a real Kaggle output file. It does not score against public LB and does not create CV weights.",
        "",
        md_table(df),
    ]
    args.output_prefix.with_suffix(".md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
