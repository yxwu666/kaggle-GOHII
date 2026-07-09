from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.triple_signal_fixedcv.run_triple_signal_fixedcv_v1 import DEFAULT_OUTPUT_DIR
from scripts.public_7x_exact_repro.run_public_selector_projection_recovery_v1 import md_table


CURRENT_BEST_RMSE = 12.312890344479419
SHADOW_E1_RMSE = 12.25635356895602
CURRENT_MIN_CORR = 0.9999773047601931


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public model family discovery and diversity audit V1.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_OUTPUT_DIR / "public_model_reproduction_inventory_v1.csv")
    parser.add_argument("--gap", type=Path, default=DEFAULT_OUTPUT_DIR / "public_7x_missing_component_gap_v1.csv")
    parser.add_argument("--source-map", type=Path, default=DEFAULT_OUTPUT_DIR / "public_selector_projection_source_map_v1.csv")
    parser.add_argument("--overwrite-map", type=Path, default=DEFAULT_OUTPUT_DIR / "public_overwrite_projection_logic_v2.csv")
    parser.add_argument("--exact-overwrite-map", type=Path, default=DEFAULT_OUTPUT_DIR / "public_projection_overwrite_exact_map_v1.csv")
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
    return parser.parse_args()


def read_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def find_source(args: argparse.Namespace, source_name: str) -> Path | None:
    for base in [args.public_sources_dir, args.triage_sources_dir]:
        path = base / source_name
        if path.exists():
            return path
    return None


def has_any(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return any(n.lower() in low for n in needles)


def family_for(model_name: str, source_name: str, text: str) -> tuple[str, str, str]:
    name = f"{model_name} {source_name}".lower()
    if "triple-signal" in name or "aevion" in name or "rogii lb 7.201" in name:
        return "pf_beam_ancc_family", "PF/beam/ANCC high-score public family", "Triple-Signal Beam Search + Dual PF + LightGBM"
    if "aeroridge" in name:
        return "ridge_plane_ruler_family", "Ridge-plane / ruler family", ""
    if "sp45" in name or "fleongg" in name or "h-blend" in name:
        return "public_submission_blend_family", "Public submission blend / final blend", ""
    if "super solution" in name:
        return "projection_overwrite_family", "Projection/overwrite public solution family", ""
    if "dwt" in name or has_any(text, ["dwt", "wavelet", "dtw"]):
        return "dtw_dwt_waveform_family", "DTW/DWT waveform alignment", ""
    if "blend" in name or has_any(text, ["sp45", "fleongg", "submission.csv", "merge_blend_inputs"]):
        return "public_submission_blend_family", "Public submission blend / final blend", ""
    if "aeroridge" in name or has_any(text, ["ridge", "formationplaneknn", "plane", "ruler"]):
        if has_any(text, ["run_pf_lik_ensemble_scales", "run_beam", "ancc"]):
            return "pf_beam_ancc_family", "PF/beam/ANCC with ridge-plane/projection extensions", "Triple-Signal Beam Search + Dual PF + LightGBM"
        return "ridge_plane_ruler_family", "Ridge-plane / ruler family", ""
    if has_any(text, ["run_pf_lik_ensemble_scales", "run_beam", "ancc", "particle"]):
        return "pf_beam_ancc_family", "PF/beam/ANCC family", "Triple-Signal Beam Search + Dual PF + LightGBM"
    if has_any(text, ["catboost", "lgb", "lightgbm", "xgboost"]):
        return "pure_gbdt_feature_family", "GBDT feature/model family", ""
    return "unknown_or_fork", "Unknown or forked public family", ""


def core_components(text: str) -> str:
    checks = [
        ("PF", ["particle", "run_pf", "pf_by_scale"]),
        ("beam", ["run_beam", "beam_search"]),
        ("ANCC/NCC", ["ancc", "ncc", "denseancc"]),
        ("ridge/plane", ["ridge", "plane", "formationplaneknn", "ruler"]),
        ("DTW/DWT", ["dtw", "dwt", "wavelet"]),
        ("projection/overwrite", ["projection", "overwrite", "override", "submission.csv"]),
        ("GBDT", ["lightgbm", "lgb", "catboost"]),
        ("external blend", ["blend", "submission", "sp45", "fleongg"]),
    ]
    return "; ".join(label for label, needles in checks if has_any(text, needles))


def build_taxonomy(args: argparse.Namespace) -> pd.DataFrame:
    inv = pd.read_csv(args.inventory)
    rows: list[dict[str, Any]] = []
    for _, row in inv.iterrows():
        source = find_source(args, str(row["source_name"]))
        text = read_text(source)
        family_id, family_name, likely_fork = family_for(str(row["model_name"]), str(row["source_name"]), text)
        uses_pf = has_any(text, ["particle", "run_pf", "pf_by_scale", "beam_search", "run_beam"])
        uses_ancc = has_any(text, ["ancc", "ncc", "denseancc", "multi_scale_ncc"])
        uses_ridge = has_any(text, ["ridge", "plane", "formationplaneknn", "ruler"])
        uses_dwt = has_any(text, ["dtw", "dwt", "wavelet"])
        uses_projection = has_any(text, ["projection", "overwrite", "override", "submission.csv"])
        uses_gbdt = has_any(text, ["catboost", "lightgbm", "lgb"])
        uses_ext_blend = has_any(text, ["blend", "sp45", "fleongg", "submission"])
        independence_triple = (
            "low"
            if family_id == "pf_beam_ancc_family"
            else "high"
            if family_id in {"dtw_dwt_waveform_family", "public_submission_blend_family"}
            else "medium"
        )
        selector_independence_by_family = {
            "pf_beam_ancc_family": "low",
            "ridge_plane_ruler_family": "medium",
            "projection_overwrite_family": "medium",
            "dtw_dwt_waveform_family": "high",
            "public_submission_blend_family": "high",
            "pure_gbdt_feature_family": "medium",
            "unknown_or_fork": "unknown",
        }
        independence_selector = selector_independence_by_family.get(family_id, "unknown")
        priority = int(row["priority"])
        if family_id == "dtw_dwt_waveform_family":
            priority -= 1
        if "7.159" in str(row["public_lb_if_known"]):
            priority = 1
        rows.append(
            {
                "model_name": row["model_name"],
                "source_name": row["source_name"],
                "public_lb_if_known": row["public_lb_if_known"],
                "family_id": family_id,
                "family_name": family_name,
                "likely_fork_of": likely_fork,
                "core_components": core_components(text),
                "uses_pf_beam": uses_pf,
                "uses_ancc_ncc": uses_ancc,
                "uses_ridge_plane": uses_ridge,
                "uses_dtw_dwt": uses_dwt,
                "uses_submission_projection": uses_projection,
                "uses_catboost_lgbm": uses_gbdt,
                "uses_external_submission_blend": uses_ext_blend,
                "expected_independence_vs_triple_signal": independence_triple,
                "expected_independence_vs_selector_projection": independence_selector,
                "priority_for_reproduction": priority,
                "notes": f"tier={row['reproduction_tier']}; blockers={row.get('artifact_blockers', '')}",
            }
        )
    tax = pd.DataFrame(rows).sort_values(["priority_for_reproduction", "model_name"])
    tax.to_csv(args.output_dir / "public_model_family_taxonomy_v1.csv", index=False)
    return tax


def build_priority(tax: pd.DataFrame, inv: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    joined = tax.merge(inv[["model_name", "artifact_blockers", "reproduction_tier", "can_generate_oof", "can_generate_test_prediction"]], on="model_name", how="left")
    selected: list[pd.Series] = []
    for family_id, group in joined.groupby("family_id", sort=False):
        group = group.copy()
        group["lb_rank"] = group["public_lb_if_known"].astype(str).str.extract(r"([0-9.]+)", expand=False).astype(float)
        group["lb_rank"] = group["lb_rank"].fillna(99.0)
        group["div_rank"] = group["expected_independence_vs_selector_projection"].map({"high": 0, "medium": 1, "low": 2}).fillna(2)
        selected.append(group.sort_values(["priority_for_reproduction", "lb_rank", "div_rank"]).iloc[0])
    rows = []
    for rank, row in enumerate(sorted(selected, key=lambda s: int(s["priority_for_reproduction"])), start=1):
        mode = "exact_oof_adapter" if row["can_generate_oof"] else "exact_test_first_then_oof" if row["can_generate_test_prediction"] else "artifact_resolution_first"
        effort = "high" if row["reproduction_tier"] == "blocked_missing_artifacts" else "medium"
        rows.append(
            {
                "priority_rank": rank,
                "selected_model": row["model_name"],
                "family_id": row["family_id"],
                "why_selected": f"representative for {row['family_name']}; public_lb={row['public_lb_if_known']}; diversity={row['expected_independence_vs_selector_projection']}",
                "expected_public_strength": row["public_lb_if_known"] if str(row["public_lb_if_known"]) else "unknown",
                "expected_diversity": row["expected_independence_vs_selector_projection"],
                "artifact_blockers": row["artifact_blockers"],
                "estimated_effort": effort,
                "reproduction_mode": mode,
                "next_action": "resolve artifacts and run exact public path; do not tune local ensemble",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(output_dir / "nonfamily_reproduction_priority_v1.csv", index=False)
    return out


def artifact_resolution(priority: pd.DataFrame, tax: pd.DataFrame, inv: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []
    for _, row in priority.iterrows():
        model = row["selected_model"]
        inv_row = inv[inv["model_name"].eq(model)].iloc[0]
        blockers = str(inv_row.get("artifact_blockers", ""))
        rows.append(
            {
                "family_id": row["family_id"],
                "representative_model": model,
                "required_artifacts": blockers,
                "missing_dependencies": str(inv_row.get("missing_dependencies", "")),
                "missing_model_bundles": "; ".join(x for x in ["*.pkl", "joblib", "lgb", "catboost", "models/"] if x.lower() in blockers.lower()),
                "missing_submission_files": "submission.csv" if "submission.csv" in blockers.lower() else "",
                "can_reconstruct_from_raw": row["family_id"] in {"dtw_dwt_waveform_family", "ridge_plane_ruler_family"},
                "can_run_in_kaggle": True,
                "can_run_locally": inv_row["reproduction_tier"] != "blocked_missing_artifacts",
                "can_generate_oof": bool(inv_row["can_generate_oof"]),
                "can_generate_test": bool(inv_row["can_generate_test_prediction"]),
                "shortest_path_to_prediction": "mirror Kaggle inputs/artifacts, run original source, then adapt output to prediction contract",
                "recommended_environment": "Kaggle-like local input mount or Kaggle notebook" if inv_row["reproduction_tier"] == "blocked_missing_artifacts" else "local fixed-CV adapter",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(output_dir / "family_artifact_resolution_v1.csv", index=False)
    return out


def write_diversity_criteria() -> None:
    path = PROJECT_ROOT / "docs" / "public_7x" / "prediction_diversity_criteria_v1.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Prediction Diversity Criteria V1",
        "",
        "A public model can enter the formal ensemble candidate pool only if at least one condition holds:",
        "",
        "1. OOF RMSE is lower than the current best by at least `0.10`.",
        "2. Residual correlation with the current best is below `0.85`.",
        "3. Top10 catastrophic mean improves by at least `1.0` without overall worsening.",
        "4. `family_id` differs from the current available OOF family.",
        "5. A test-only public model has public LB `<= 8.0` and a sane prediction distribution.",
        "",
        "Highly correlated same-family models may only be used for shadow blends. They do not enter formal stacking or weight tuning.",
        "",
        "A test-only model cannot be used for CV weight learning. It can only be registered as a final submission blend candidate.",
        "",
        "A non-family model with valid OOF predictions has the highest reproduction priority because it can prove both score and residual diversity under fixed CV.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_next_target(priority: pd.DataFrame, resolution: pd.DataFrame, tax: pd.DataFrame, output_dir: Path) -> None:
    target = priority.iloc[0]
    res = resolution[resolution["representative_model"].eq(target["selected_model"])].iloc[0]
    next_candidate = priority.iloc[1]["selected_model"] if len(priority) > 1 else ""
    lines = [
        "# Next Exact Reproduction Target V1",
        "",
        f"1. Next model: `{target['selected_model']}`.",
        f"2. Family: `{target['family_id']}`.",
        f"3. Non-family vs current Triple-Signal/S6: `{target['expected_diversity']}` expected diversity; Aevion likely shares PF/ANCC core but includes stronger exact public projection/overwrite stack.",
        f"4. Prediction mode: `{target['reproduction_mode']}`; current local state is not OOF-ready until artifacts are resolved.",
        f"5. Largest blocker: `{target['artifact_blockers']}`.",
        f"6. Shortest execution path: `{res['shortest_path_to_prediction']}`.",
        f"7. If it fails, next candidate: `{next_candidate}`.",
    ]
    (output_dir / "next_exact_reproduction_target_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_stop_note(output_dir: Path) -> None:
    lines = [
        "# Current Ensemble Expansion Stop Note",
        "",
        f"- Current three OOF predictions have minimum correlation `{CURRENT_MIN_CORR}`, effectively same-family.",
        f"- `E1_equal_weight` at RMSE `{SHADOW_E1_RMSE}` was an ensemble plumbing smoke test, not the formal fusion direction.",
        "- Do not run stacking, constrained weight tuning, ridge stacking, or further local ensemble searches on these three OOF predictions.",
        "- Restart formal ensemble only after at least one non-family OOF model or high-quality test-only public prediction is added.",
    ]
    (output_dir / "current_ensemble_expansion_stop_note.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(args.inventory)
    tax = build_taxonomy(args)
    priority = build_priority(tax, inv, args.output_dir)
    resolution = artifact_resolution(priority, tax, inv, args.output_dir)
    write_diversity_criteria()
    write_next_target(priority, resolution, tax, args.output_dir)
    write_stop_note(args.output_dir)


if __name__ == "__main__":
    main()
