from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


RAW_DIR_NAME = "raw_data"
TRAIN_SPLIT = "train"
TEST_SPLIT = "test"

HORIZONTAL_REQUIRED_COLUMNS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]
TYPEWELL_REQUIRED_COLUMNS = ["TVT", "GR"]

FORBIDDEN_MODEL_COLUMNS = [
    "TVT",
    "target_tvt",
    "target_residual",
    "Geology",
    "ANCC",
    "ASTNL",
    "ASTNU",
    "BUDA",
    "EGFDL",
    "EGFDU",
]

IDENTITY_COLUMNS = ["id", "well_name", "row_index", "split"]


def project_root_from_script(script_file: str) -> Path:
    return Path(script_file).resolve().parents[1]


def raw_path_from_root(root: Path) -> Path:
    return root / RAW_DIR_NAME


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    return str(value)


def write_json(data: Any, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, default=json_default), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    if path.suffix == ".csv":
        df.to_csv(path, index=False)
        return
    if path.suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
            marker = path.with_suffix(path.suffix + ".format.json")
            if marker.exists():
                marker.unlink()
            return
        except Exception as exc:
            df.to_pickle(path)
            write_json(
                {
                    "declared_path": str(path),
                    "actual_format": "pickle",
                    "reason": f"{type(exc).__name__}: {exc}",
                },
                path.with_suffix(path.suffix + ".format.json"),
            )
            return
    if path.suffix in {".pkl", ".pickle"}:
        df.to_pickle(path)
        return
    raise ValueError(f"Unsupported table path: {path}")


def read_table(path: Path) -> pd.DataFrame:
    marker = path.with_suffix(path.suffix + ".format.json")
    if marker.exists() and read_json(marker).get("actual_format") == "pickle":
        return pd.read_pickle(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".parquet":
        try:
            return pd.read_parquet(path)
        except Exception:
            return pd.read_pickle(path)
    if path.suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported table path: {path}")


def list_well_ids(raw_path: Path, split: str) -> list[str]:
    split_dir = raw_path / split
    return sorted(path.name.replace("__horizontal_well.csv", "") for path in split_dir.glob("*__horizontal_well.csv"))


def horizontal_path(raw_path: Path, split: str, well_name: str) -> Path:
    return raw_path / split / f"{well_name}__horizontal_well.csv"


def typewell_path(raw_path: Path, split: str, well_name: str) -> Path:
    return raw_path / split / f"{well_name}__typewell.csv"


def read_horizontal(raw_path: Path, split: str, well_name: str) -> pd.DataFrame:
    return pd.read_csv(horizontal_path(raw_path, split, well_name))


def read_typewell(raw_path: Path, split: str, well_name: str) -> pd.DataFrame:
    return pd.read_csv(typewell_path(raw_path, split, well_name))


def require_columns(df: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def to_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def prediction_start_index(horizontal: pd.DataFrame) -> int:
    mask = horizontal["TVT_input"].isna().to_numpy()
    if not mask.any():
        return len(horizontal)
    return int(np.flatnonzero(mask)[0])


def tvt_prefix_is_separated(horizontal: pd.DataFrame) -> bool:
    mask = horizontal["TVT_input"].isna().to_numpy()
    if not mask.any():
        return True
    first = int(np.flatnonzero(mask)[0])
    return not horizontal.loc[first:, "TVT_input"].notna().any()


def max_true_run(mask: pd.Series | np.ndarray) -> int:
    arr = np.asarray(mask, dtype=bool)
    best = 0
    current = 0
    for value in arr:
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((true[mask] - pred[mask]) ** 2)))


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 5:
        return float("nan")
    x = a[mask]
    y = b[mask]
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def typewell_profile(typewell: pd.DataFrame) -> pd.DataFrame:
    require_columns(typewell, TYPEWELL_REQUIRED_COLUMNS, "typewell")
    tw = to_numeric(typewell, TYPEWELL_REQUIRED_COLUMNS)
    return (
        tw[["TVT", "GR"]]
        .dropna(subset=["TVT", "GR"])
        .groupby("TVT", as_index=False)["GR"]
        .mean()
        .sort_values("TVT")
        .reset_index(drop=True)
    )


def interp_typewell_gr(tvt_values: pd.Series | np.ndarray, profile: pd.DataFrame) -> np.ndarray:
    tvt = np.asarray(tvt_values, dtype=float)
    if len(profile) < 2:
        return np.full(len(tvt), np.nan)
    return np.interp(
        tvt,
        profile["TVT"].to_numpy(dtype=float),
        profile["GR"].to_numpy(dtype=float),
        left=np.nan,
        right=np.nan,
    )


def nearest_typewell_tvt_by_gr(gr_values: pd.Series | np.ndarray, profile: pd.DataFrame) -> np.ndarray:
    gr = np.asarray(gr_values, dtype=float)
    if len(profile) == 0:
        return np.full(len(gr), np.nan)
    sorted_profile = profile.dropna(subset=["GR", "TVT"]).sort_values("GR")
    if len(sorted_profile) == 0:
        return np.full(len(gr), np.nan)
    gr_sorted = sorted_profile["GR"].to_numpy(dtype=float)
    tvt_sorted = sorted_profile["TVT"].to_numpy(dtype=float)
    pos = np.searchsorted(gr_sorted, gr, side="left")
    left = np.clip(pos - 1, 0, len(gr_sorted) - 1)
    right = np.clip(pos, 0, len(gr_sorted) - 1)
    left_diff = np.abs(gr - gr_sorted[left])
    right_diff = np.abs(gr - gr_sorted[right])
    pick_right = right_diff < left_diff
    nearest = np.where(pick_right, tvt_sorted[right], tvt_sorted[left])
    nearest[~np.isfinite(gr)] = np.nan
    return nearest


def slope_from_prefix(prefix: pd.DataFrame) -> tuple[float, float]:
    clean = prefix[["MD", "TVT_input"]].dropna()
    if len(clean) < 2:
        return 0.0, 0.0
    md = clean["MD"].to_numpy(dtype=float)
    tvt = clean["TVT_input"].to_numpy(dtype=float)
    total_den = md[-1] - md[0]
    total_slope = (tvt[-1] - tvt[0]) / total_den if total_den != 0 else 0.0
    recent = clean.tail(min(300, len(clean))).copy()
    dmd = recent["MD"].diff().to_numpy(dtype=float)
    dtvt = recent["TVT_input"].diff().to_numpy(dtype=float)
    valid = np.isfinite(dmd) & np.isfinite(dtvt) & (np.abs(dmd) > 1e-9)
    robust_slope = float(np.nanmedian(dtvt[valid] / dmd[valid])) if valid.any() else float(total_slope)
    return float(total_slope), robust_slope


def build_safe_rows_for_well(
    raw_path: Path,
    split: str,
    well_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    horizontal = read_horizontal(raw_path, split, well_name).reset_index(drop=True)
    typewell = read_typewell(raw_path, split, well_name)
    require_columns(horizontal, HORIZONTAL_REQUIRED_COLUMNS, f"{split}/{well_name}/horizontal")
    horizontal = to_numeric(horizontal, HORIZONTAL_REQUIRED_COLUMNS + (["TVT"] if "TVT" in horizontal.columns else []))

    row_index = np.arange(len(horizontal), dtype=np.int32)
    horizontal["row_index"] = row_index
    horizontal["id"] = well_name + "_" + horizontal["row_index"].astype(str)

    ps_idx = prediction_start_index(horizontal)
    hidden_mask = horizontal["TVT_input"].isna()
    hidden_count = int(hidden_mask.sum())
    prefix = horizontal.iloc[:ps_idx].copy()
    prefix_clean = prefix.dropna(subset=["TVT_input"])

    ps_context_idx = max(ps_idx - 1, 0)
    last_known_tvt = float(prefix_clean["TVT_input"].iloc[-1]) if len(prefix_clean) else np.nan
    last_known_md = float(horizontal.loc[ps_context_idx, "MD"]) if len(horizontal) else np.nan
    last_known_x = float(horizontal.loc[ps_context_idx, "X"]) if len(horizontal) else np.nan
    last_known_y = float(horizontal.loc[ps_context_idx, "Y"]) if len(horizontal) else np.nan
    last_known_z = float(horizontal.loc[ps_context_idx, "Z"]) if len(horizontal) else np.nan

    gr_interp = horizontal["GR"].interpolate(limit_direction="both")
    gr_filled = gr_interp.fillna(float(horizontal["GR"].mean()) if horizontal["GR"].notna().any() else 0.0)
    horizontal["GR_filled"] = gr_filled
    horizontal["gr_missing"] = horizontal["GR"].isna().astype(np.int8)
    for window in (5, 21, 101):
        rolling = horizontal["GR_filled"].rolling(window=window, center=True, min_periods=1)
        horizontal[f"gr_mean_{window}"] = rolling.mean()
        horizontal[f"gr_std_{window}"] = rolling.std(ddof=0).fillna(0.0)

    total_slope, robust_slope = slope_from_prefix(prefix)
    last_known_gr = float(horizontal.loc[ps_context_idx, "GR_filled"]) if len(horizontal) else np.nan

    profile = typewell_profile(typewell)
    typewell_gr_at_last = interp_typewell_gr(np.asarray([last_known_tvt]), profile)[0] if len(profile) else np.nan
    tw_numeric = to_numeric(typewell, TYPEWELL_REQUIRED_COLUMNS)
    tw_stats = {
        "typewell_rows": float(len(tw_numeric)),
        "typewell_tvt_min": float(tw_numeric["TVT"].min()),
        "typewell_tvt_max": float(tw_numeric["TVT"].max()),
        "typewell_gr_mean": float(tw_numeric["GR"].mean()),
        "typewell_gr_std": float(tw_numeric["GR"].std(ddof=0)),
    }

    rows = horizontal.loc[hidden_mask, :].copy()
    rows.insert(0, "split", split)
    rows.insert(0, "well_name", well_name)
    rows["prefix_count"] = int(len(prefix_clean))
    rows["hidden_count"] = hidden_count
    rows["ps_row_index"] = int(ps_idx)
    rows["row_from_ps"] = rows["row_index"] - ps_idx
    rows["last_known_tvt"] = last_known_tvt
    rows["last_known_md"] = last_known_md
    rows["last_known_gr"] = last_known_gr
    rows["md_from_ps"] = rows["MD"] - last_known_md
    rows["x_from_ps"] = rows["X"] - last_known_x
    rows["y_from_ps"] = rows["Y"] - last_known_y
    rows["z_from_ps"] = rows["Z"] - last_known_z
    rows["xy_distance_from_ps"] = np.hypot(rows["x_from_ps"], rows["y_from_ps"])
    rows["xyz_distance_from_ps"] = np.sqrt(
        rows["x_from_ps"] ** 2 + rows["y_from_ps"] ** 2 + rows["z_from_ps"] ** 2
    )
    rows["prefix_slope"] = total_slope
    rows["prefix_robust_slope"] = robust_slope
    rows["prefix_tvt_min"] = float(prefix_clean["TVT_input"].min()) if len(prefix_clean) else np.nan
    rows["prefix_tvt_max"] = float(prefix_clean["TVT_input"].max()) if len(prefix_clean) else np.nan
    rows["prefix_tvt_range"] = rows["prefix_tvt_max"] - rows["prefix_tvt_min"]
    rows["prefix_gr_missing_rate"] = float(prefix["GR"].isna().mean()) if len(prefix) else np.nan
    rows["hidden_gr_missing_rate"] = float(rows["GR"].isna().mean()) if len(rows) else np.nan
    rows["typewell_gr_at_last_known_tvt"] = typewell_gr_at_last
    rows["last_gr_minus_typewell"] = last_known_gr - typewell_gr_at_last if np.isfinite(typewell_gr_at_last) else np.nan
    for name, value in tw_stats.items():
        rows[name] = value

    safe_columns = [
        "id",
        "well_name",
        "split",
        "row_index",
        "MD",
        "X",
        "Y",
        "Z",
        "GR",
        "TVT_input",
        "prefix_count",
        "hidden_count",
        "ps_row_index",
        "row_from_ps",
        "last_known_tvt",
        "last_known_md",
        "last_known_gr",
        "md_from_ps",
        "x_from_ps",
        "y_from_ps",
        "z_from_ps",
        "xy_distance_from_ps",
        "xyz_distance_from_ps",
        "prefix_slope",
        "prefix_robust_slope",
        "prefix_tvt_min",
        "prefix_tvt_max",
        "prefix_tvt_range",
        "prefix_gr_missing_rate",
        "hidden_gr_missing_rate",
        "gr_missing",
        "GR_filled",
        "gr_mean_5",
        "gr_std_5",
        "gr_mean_21",
        "gr_std_21",
        "gr_mean_101",
        "gr_std_101",
        "typewell_gr_at_last_known_tvt",
        "last_gr_minus_typewell",
        "typewell_rows",
        "typewell_tvt_min",
        "typewell_tvt_max",
        "typewell_gr_mean",
        "typewell_gr_std",
    ]
    safe_rows = rows[safe_columns].reset_index(drop=True)

    targets = None
    if split == TRAIN_SPLIT and "TVT" in horizontal.columns:
        targets = horizontal.loc[hidden_mask, ["id", "row_index", "TVT"]].copy()
        targets.insert(1, "well_name", well_name)
        targets = targets.rename(columns={"TVT": "target_tvt"}).reset_index(drop=True)
    return safe_rows, targets


def discover_raw_schema(raw_path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"splits": {}}
    for split in (TRAIN_SPLIT, TEST_SPLIT):
        split_report: dict[str, Any] = {"horizontal": {}, "typewell": {}, "file_count": 0}
        for well_name in list_well_ids(raw_path, split):
            split_report["file_count"] += 1
            for kind, path in {
                "horizontal": horizontal_path(raw_path, split, well_name),
                "typewell": typewell_path(raw_path, split, well_name),
            }.items():
                df = pd.read_csv(path, nrows=200)
                key = "|".join(df.columns)
                entry = split_report[kind].setdefault(
                    key,
                    {"columns": list(df.columns), "dtypes": {}, "files": 0, "examples": []},
                )
                entry["files"] += 1
                if len(entry["examples"]) < 5:
                    entry["examples"].append(path.name)
                for column, dtype in df.dtypes.astype(str).items():
                    entry["dtypes"].setdefault(column, dtype)
        report["splits"][split] = split_report
    return report


def well_audit_row(raw_path: Path, split: str, well_name: str) -> dict[str, Any]:
    h = read_horizontal(raw_path, split, well_name).reset_index(drop=True)
    tw = read_typewell(raw_path, split, well_name)
    h = to_numeric(h, [column for column in h.columns if column != "id"])
    tw = to_numeric(tw, TYPEWELL_REQUIRED_COLUMNS)
    row_index = np.arange(len(h))
    ps_idx = prediction_start_index(h)
    hidden_mask = h["TVT_input"].isna()
    prefix = h.iloc[:ps_idx]
    hidden = h.loc[hidden_mask]
    ids = pd.Series(well_name + "_" + pd.Series(row_index, dtype=str))
    tvt_target = h["TVT"] if "TVT" in h.columns else pd.Series([np.nan] * len(h))
    return {
        "split": split,
        "well_name": well_name,
        "horizontal_rows": int(len(h)),
        "typewell_rows": int(len(tw)),
        "prefix_count": int(prefix["TVT_input"].notna().sum()),
        "hidden_count": int(hidden_mask.sum()),
        "ps_row_index": int(ps_idx),
        "row_index_continuous": bool(np.array_equal(row_index, np.arange(len(h)))),
        "id_unique": bool(ids.is_unique),
        "md_monotonic_increasing": bool(h["MD"].is_monotonic_increasing),
        "tvt_input_prefix_separated": bool(tvt_prefix_is_separated(h)),
        "hidden_has_target_tvt": bool(tvt_target.loc[hidden_mask].notna().all()) if split == TRAIN_SPLIT else False,
        "md_min": float(h["MD"].min()),
        "md_max": float(h["MD"].max()),
        "target_tvt_min": float(tvt_target.loc[hidden_mask].min()) if split == TRAIN_SPLIT else np.nan,
        "target_tvt_max": float(tvt_target.loc[hidden_mask].max()) if split == TRAIN_SPLIT else np.nan,
        "gr_missing_rate": float(h["GR"].isna().mean()),
        "prefix_gr_missing_rate": float(prefix["GR"].isna().mean()) if len(prefix) else np.nan,
        "hidden_gr_missing_rate": float(hidden["GR"].isna().mean()) if len(hidden) else np.nan,
        "gr_min": float(h["GR"].min()),
        "gr_max": float(h["GR"].max()),
        "gr_longest_missing_run": max_true_run(h["GR"].isna()),
        "typewell_tvt_min": float(tw["TVT"].min()),
        "typewell_tvt_max": float(tw["TVT"].max()),
        "typewell_gr_missing_rate": float(tw["GR"].isna().mean()),
    }


def build_all_safe_rows(raw_path: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    rows = []
    targets = []
    for well_name in list_well_ids(raw_path, split):
        safe_rows, target_rows = build_safe_rows_for_well(raw_path, split, well_name)
        rows.append(safe_rows)
        if target_rows is not None:
            targets.append(target_rows)
    all_rows = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    all_targets = pd.concat(targets, ignore_index=True) if targets else None
    return all_rows, all_targets


def project_root_from_safe_data(safe_data: Path) -> Path:
    safe_data = safe_data.resolve()
    if safe_data.name == "safe_data_v3" and safe_data.parent.name == "processed":
        return safe_data.parents[1]
    return safe_data.parents[1]


def make_feature_matrix(
    train_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
    extra_train: pd.DataFrame | None = None,
    extra_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, float]]:
    train = train_rows.copy()
    test = test_rows.copy()
    if extra_train is not None:
        train = train.merge(extra_train, on=["id", "well_name", "row_index"], how="left", validate="one_to_one")
    if extra_test is not None:
        test = test.merge(extra_test, on=["id", "well_name", "row_index"], how="left", validate="one_to_one")

    excluded = set(IDENTITY_COLUMNS + ["TVT_input"] + FORBIDDEN_MODEL_COLUMNS)
    candidate_columns = [column for column in train.columns if column not in excluded]
    feature_columns = [
        column
        for column in candidate_columns
        if column in test.columns and pd.api.types.is_numeric_dtype(train[column])
    ]
    train_features = train[IDENTITY_COLUMNS + feature_columns].copy()
    test_features = test[IDENTITY_COLUMNS + feature_columns].copy()

    fill_values: dict[str, float] = {}
    for column in feature_columns:
        values = pd.to_numeric(train_features[column], errors="coerce")
        finite = values[np.isfinite(values)]
        fill = float(finite.median()) if len(finite) else 0.0
        fill_values[column] = fill
        train_features[column] = pd.to_numeric(train_features[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(fill)
        test_features[column] = pd.to_numeric(test_features[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(fill)
    return train_features, test_features, feature_columns, fill_values


def per_well_baseline_candidates(
    raw_path: Path,
    rows: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    frames = []
    for well_name, well_rows in rows.groupby("well_name", sort=True):
        typewell = read_typewell(raw_path, split, well_name)
        profile = typewell_profile(typewell)
        out = well_rows[["id", "well_name", "row_index"]].copy()
        last_known = well_rows["last_known_tvt"].to_numpy(dtype=float)
        md_from_ps = well_rows["md_from_ps"].to_numpy(dtype=float)
        slope = well_rows["prefix_slope"].to_numpy(dtype=float)
        robust = well_rows["prefix_robust_slope"].to_numpy(dtype=float)
        gr = well_rows["GR_filled"].to_numpy(dtype=float)
        conservative_limit = 90.0
        wide_limit = 140.0
        out["baseline_0_last_known"] = last_known
        out["baseline_1_prefix_slope"] = last_known + np.clip(
            slope * md_from_ps,
            -conservative_limit,
            conservative_limit,
        )
        out["baseline_2_prefix_robust_slope"] = last_known + np.clip(
            robust * md_from_ps,
            -conservative_limit,
            conservative_limit,
        )
        nearest = nearest_typewell_tvt_by_gr(gr, profile)
        last_gr_tvt = nearest_typewell_tvt_by_gr(
            np.asarray([float(well_rows["last_known_gr"].iloc[0])]),
            profile,
        )[0]
        offset = float(well_rows["last_known_tvt"].iloc[0] - last_gr_tvt) if np.isfinite(last_gr_tvt) else 0.0
        typewell_projection = nearest + offset
        typewell_projection = np.where(
            np.isfinite(typewell_projection),
            np.clip(typewell_projection, last_known - wide_limit, last_known + wide_limit),
            out["baseline_2_prefix_robust_slope"].to_numpy(dtype=float),
        )
        out["baseline_3_typewell_projection"] = typewell_projection

        horizontal = read_horizontal(raw_path, split, well_name).reset_index(drop=True)
        horizontal = to_numeric(horizontal, HORIZONTAL_REQUIRED_COLUMNS)
        prefix = horizontal.iloc[: prediction_start_index(horizontal)].dropna(subset=["TVT_input", "GR"])
        best_offset = 0.0
        best_corr = float("nan")
        if len(prefix) >= 30 and len(profile) >= 2:
            offsets = np.arange(-120.0, 121.0, 2.0)
            prefix_tvt = prefix["TVT_input"].to_numpy(dtype=float)
            prefix_gr = prefix["GR"].to_numpy(dtype=float)
            best_score = -np.inf
            for candidate_offset in offsets:
                tw_gr = interp_typewell_gr(prefix_tvt + candidate_offset, profile)
                corr = safe_corr(prefix_gr, tw_gr)
                if np.isfinite(corr) and corr > best_score:
                    best_score = corr
                    best_offset = float(candidate_offset)
                    best_corr = float(corr)
        alignment_projection = nearest - best_offset
        alignment_projection = np.where(
            np.isfinite(alignment_projection),
            np.clip(alignment_projection, last_known - wide_limit, last_known + wide_limit),
            out["baseline_3_typewell_projection"].to_numpy(dtype=float),
        )
        out["baseline_4_gr_alignment_projection"] = alignment_projection
        confidence = 0.0 if not np.isfinite(best_corr) else max(0.0, min(1.0, best_corr))
        out["alignment_best_offset"] = best_offset
        out["alignment_best_corr"] = best_corr
        out["alignment_confidence"] = confidence
        if confidence >= 0.35:
            blend = (
                0.45 * out["baseline_0_last_known"]
                + 0.20 * out["baseline_2_prefix_robust_slope"]
                + 0.35 * out["baseline_4_gr_alignment_projection"]
            )
        else:
            blend = (
                0.70 * out["baseline_0_last_known"]
                + 0.20 * out["baseline_2_prefix_robust_slope"]
                + 0.10 * out["baseline_3_typewell_projection"]
            )
        out["baseline_5_blend_baseline"] = np.clip(
            blend,
            last_known - conservative_limit,
            last_known + conservative_limit,
        )
        frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_fold_balance(train_targets: pd.DataFrame, train_rows: pd.DataFrame, folds: pd.DataFrame) -> dict[str, Any]:
    rows = train_rows.merge(train_targets, on=["id", "well_name", "row_index"], how="left")
    rows = rows.merge(folds[["well_name", "fold"]], on="well_name", how="left")
    report: dict[str, Any] = {}
    for fold, fold_rows in rows.groupby("fold"):
        report[str(int(fold))] = {
            "n_wells": int(fold_rows["well_name"].nunique()),
            "n_rows": int(len(fold_rows)),
            "target_mean": float(fold_rows["target_tvt"].mean()),
            "target_std": float(fold_rows["target_tvt"].std(ddof=0)),
            "target_min": float(fold_rows["target_tvt"].min()),
            "target_max": float(fold_rows["target_tvt"].max()),
            "hidden_length_mean": float(fold_rows.groupby("well_name")["hidden_count"].first().mean()),
            "prefix_length_mean": float(fold_rows.groupby("well_name")["prefix_count"].first().mean()),
            "gr_missingness_mean": float(fold_rows["gr_missing"].mean()),
            "alignment_confidence_mean": None,
        }
    return report


def numeric_drift_report(train_features: pd.DataFrame, test_features: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in feature_columns:
        train_col = pd.to_numeric(train_features[column], errors="coerce")
        test_col = pd.to_numeric(test_features[column], errors="coerce")
        train_std = float(train_col.std(ddof=0))
        mean_diff_std = (
            float((test_col.mean() - train_col.mean()) / train_std)
            if train_std and np.isfinite(train_std)
            else 0.0
        )
        rows.append(
            {
                "feature": column,
                "train_mean": float(train_col.mean()),
                "test_mean": float(test_col.mean()),
                "train_std": train_std,
                "test_std": float(test_col.std(ddof=0)),
                "mean_diff_in_train_std": mean_diff_std,
                "train_nan_rate": float(train_col.isna().mean()),
                "test_nan_rate": float(test_col.isna().mean()),
            }
        )
    return pd.DataFrame(rows)
