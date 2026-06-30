from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


HORIZONTAL_REQUIRED_COLUMNS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]
TYPEWELL_REQUIRED_COLUMNS = ["TVT", "GR"]


@dataclass(frozen=True)
class PipelineConfig:
    root: Path
    raw_dir: str = "raw_data"
    processed_dir: str = "processed_data"
    output_format: str = "pickle"
    write_full_features: bool = False

    @property
    def raw_path(self) -> Path:
        return self.root / self.raw_dir

    @property
    def processed_path(self) -> Path:
        return self.root / self.processed_dir


def _well_id_from_horizontal(path: Path) -> str:
    return path.name.replace("__horizontal_well.csv", "")


def list_well_ids(raw_path: Path, split: str) -> list[str]:
    split_dir = raw_path / split
    paths = sorted(split_dir.glob("*__horizontal_well.csv"))
    return [_well_id_from_horizontal(path) for path in paths]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def read_well_pair(raw_path: Path, split: str, well_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_dir = raw_path / split
    horizontal = _read_csv(split_dir / f"{well_id}__horizontal_well.csv")
    typewell = _read_csv(split_dir / f"{well_id}__typewell.csv")
    return horizontal, typewell


def _require_columns(df: pd.DataFrame, columns: Iterable[str], file_kind: str, well_id: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{well_id} {file_kind} missing columns: {missing}")


def _numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def _typewell_profile(typewell: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    typewell = _numeric(typewell, TYPEWELL_REQUIRED_COLUMNS)
    profile = (
        typewell[["TVT", "GR"]]
        .dropna(subset=["TVT", "GR"])
        .groupby("TVT", as_index=False)["GR"]
        .mean()
        .sort_values("TVT")
        .reset_index(drop=True)
    )
    stats = {
        "typewell_rows": float(len(typewell)),
        "typewell_tvt_min": float(typewell["TVT"].min()),
        "typewell_tvt_max": float(typewell["TVT"].max()),
        "typewell_gr_mean": float(typewell["GR"].mean()),
        "typewell_gr_std": float(typewell["GR"].std(ddof=0)),
    }
    return profile, stats


def _interp_typewell_gr(tvt_values: pd.Series, profile: pd.DataFrame) -> np.ndarray:
    if len(profile) < 2:
        return np.full(len(tvt_values), np.nan)
    return np.interp(
        tvt_values.to_numpy(dtype=float),
        profile["TVT"].to_numpy(dtype=float),
        profile["GR"].to_numpy(dtype=float),
        left=np.nan,
        right=np.nan,
    )


def make_well_features(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
    well_id: str,
    split: str,
) -> pd.DataFrame:
    _require_columns(horizontal, HORIZONTAL_REQUIRED_COLUMNS, "horizontal", well_id)
    _require_columns(typewell, TYPEWELL_REQUIRED_COLUMNS, "typewell", well_id)

    horizontal = horizontal.reset_index(drop=True).copy()
    numeric_columns = HORIZONTAL_REQUIRED_COLUMNS + (["TVT"] if "TVT" in horizontal.columns else [])
    horizontal = _numeric(horizontal, numeric_columns)
    profile, typewell_stats = _typewell_profile(typewell)

    out = pd.DataFrame(index=horizontal.index)
    out["well_id"] = well_id
    out["split"] = split
    out["row_idx"] = np.arange(len(horizontal), dtype=np.int32)
    out["id"] = well_id + "_" + out["row_idx"].astype(str)

    for column in ["MD", "X", "Y", "Z", "GR", "TVT_input"]:
        out[column] = horizontal[column]
    out["target_tvt"] = horizontal["TVT"] if "TVT" in horizontal.columns else np.nan

    pred_mask = out["TVT_input"].isna()
    first_pred_idx = int(np.flatnonzero(pred_mask.to_numpy())[0]) if pred_mask.any() else len(out)
    ps_context_idx = max(first_pred_idx - 1, 0)

    ps_md = out.loc[ps_context_idx, "MD"] if len(out) else np.nan
    ps_x = out.loc[ps_context_idx, "X"] if len(out) else np.nan
    ps_y = out.loc[ps_context_idx, "Y"] if len(out) else np.nan
    ps_z = out.loc[ps_context_idx, "Z"] if len(out) else np.nan

    known_tvt_before_ps = out.loc[:ps_context_idx, "TVT_input"].dropna()
    ps_tvt = known_tvt_before_ps.iloc[-1] if len(known_tvt_before_ps) else np.nan

    out["is_prediction_row"] = pred_mask.astype(np.int8)
    out["ps_row_idx"] = first_pred_idx
    out["row_from_ps"] = out["row_idx"] - first_pred_idx
    out["md_from_ps"] = out["MD"] - ps_md
    out["x_from_ps"] = out["X"] - ps_x
    out["y_from_ps"] = out["Y"] - ps_y
    out["z_from_ps"] = out["Z"] - ps_z
    out["xy_distance_from_ps"] = np.hypot(out["x_from_ps"], out["y_from_ps"])
    out["xyz_distance_from_ps"] = np.sqrt(
        out["x_from_ps"] ** 2 + out["y_from_ps"] ** 2 + out["z_from_ps"] ** 2
    )
    azimuth = np.arctan2(out["y_from_ps"], out["x_from_ps"])
    out["azimuth_sin_from_ps"] = np.sin(azimuth).fillna(0.0)
    out["azimuth_cos_from_ps"] = np.cos(azimuth).fillna(1.0)

    out["path_d_md"] = out["MD"].diff().fillna(0.0)
    out["path_d_x"] = out["X"].diff().fillna(0.0)
    out["path_d_y"] = out["Y"].diff().fillna(0.0)
    out["path_d_z"] = out["Z"].diff().fillna(0.0)
    out["path_step_3d"] = np.sqrt(out["path_d_x"] ** 2 + out["path_d_y"] ** 2 + out["path_d_z"] ** 2)

    out["last_known_tvt"] = out["TVT_input"].ffill().fillna(ps_tvt)
    out["tvt_from_ps_known"] = out["last_known_tvt"] - ps_tvt

    out["gr_missing"] = out["GR"].isna().astype(np.int8)
    gr_filled = out["GR"].interpolate(limit_direction="both")
    out["GR_filled"] = gr_filled.fillna(typewell_stats["typewell_gr_mean"])
    for window in (5, 21, 101):
        rolling = out["GR_filled"].rolling(window=window, min_periods=1, center=True)
        out[f"gr_mean_{window}"] = rolling.mean()
        out[f"gr_std_{window}"] = rolling.std(ddof=0).fillna(0.0)

    out["typewell_gr_at_last_known_tvt"] = _interp_typewell_gr(out["last_known_tvt"], profile)
    out["gr_minus_typewell_known"] = out["GR_filled"] - out["typewell_gr_at_last_known_tvt"]

    for name, value in typewell_stats.items():
        out[name] = value

    return out


def build_split_features(raw_path: Path, split: str) -> pd.DataFrame:
    frames = []
    for well_id in list_well_ids(raw_path, split):
        horizontal, typewell = read_well_pair(raw_path, split, well_id)
        frames.append(make_well_features(horizontal, typewell, well_id, split))
    if not frames:
        raise ValueError(f"No wells found for split: {split}")
    return pd.concat(frames, ignore_index=True)


def build_split_prediction_rows(raw_path: Path, split: str) -> pd.DataFrame:
    frames = []
    for well_id in list_well_ids(raw_path, split):
        horizontal, typewell = read_well_pair(raw_path, split, well_id)
        features = make_well_features(horizontal, typewell, well_id, split)
        frames.append(features.loc[features["is_prediction_row"] == 1].copy())
    if not frames:
        raise ValueError(f"No wells found for split: {split}")
    return pd.concat(frames, ignore_index=True)


def _table_path(processed_path: Path, name: str, output_format: str) -> Path:
    if output_format == "pickle":
        return processed_path / f"{name}.pkl"
    if output_format == "csv":
        return processed_path / f"{name}.csv"
    raise ValueError("output_format must be 'pickle' or 'csv'")


def _write_table(df: pd.DataFrame, path: Path, output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "pickle":
        df.to_pickle(path)
    elif output_format == "csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError("output_format must be 'pickle' or 'csv'")


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _manifest_from_prediction_rows(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["split", "well_id"], as_index=False)
        .agg(
            n_prediction_rows=("row_idx", "size"),
            first_prediction_row=("row_idx", "min"),
            last_prediction_row=("row_idx", "max"),
            ps_row_idx=("ps_row_idx", "first"),
        )
        .sort_values(["split", "well_id"])
        .reset_index(drop=True)
    )
    return grouped


def build_processed_data(config: PipelineConfig) -> dict[str, Path]:
    raw_path = config.raw_path
    processed_path = config.processed_path
    processed_path.mkdir(parents=True, exist_ok=True)

    train_prediction_rows = build_split_prediction_rows(raw_path, "train")
    test_prediction_rows = build_split_prediction_rows(raw_path, "test")

    sample_path = raw_path / "sample_submission.csv"
    sample = _read_csv(sample_path)
    expected_ids = set(sample["id"])
    actual_ids = set(test_prediction_rows["id"])
    if expected_ids != actual_ids:
        missing = sorted(expected_ids - actual_ids)[:10]
        extra = sorted(actual_ids - expected_ids)[:10]
        raise ValueError(
            "Test prediction rows do not match sample_submission ids. "
            f"missing={missing}, extra={extra}"
        )

    submission_template = sample[["id"]].merge(
        test_prediction_rows[["id", "well_id", "row_idx"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    submission_template["tvt"] = 0.0

    outputs = {
        "train_prediction_rows": _table_path(
            processed_path, "train_prediction_rows", config.output_format
        ),
        "test_prediction_rows": _table_path(
            processed_path, "test_prediction_rows", config.output_format
        ),
        "submission_template": processed_path / "submission_template.csv",
        "well_manifest": processed_path / "well_manifest.csv",
    }
    _write_table(train_prediction_rows, outputs["train_prediction_rows"], config.output_format)
    _write_table(test_prediction_rows, outputs["test_prediction_rows"], config.output_format)
    _write_csv(submission_template, outputs["submission_template"])

    manifest = pd.concat(
        [
            _manifest_from_prediction_rows(train_prediction_rows),
            _manifest_from_prediction_rows(test_prediction_rows),
        ],
        ignore_index=True,
    )
    _write_csv(manifest, outputs["well_manifest"])

    if config.write_full_features:
        train = build_split_features(raw_path, "train")
        test = build_split_features(raw_path, "test")
        outputs["train_features"] = _table_path(
            processed_path, "train_features", config.output_format
        )
        outputs["test_features"] = _table_path(
            processed_path, "test_features", config.output_format
        )
        _write_table(train, outputs["train_features"], config.output_format)
        _write_table(test, outputs["test_features"], config.output_format)

    return outputs
