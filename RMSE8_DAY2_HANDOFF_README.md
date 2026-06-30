# RMSE 8 Day 2 Handoff

## Objective

The 7-day target is to reach about `RMSE <= 8` on strict well-level validation for the ROGII wellbore TVT task.

Day 1 showed that the main bottleneck is not row-level noise. It is well-level calibration:

| Metric | RMSE |
| --- | ---: |
| `last_known` baseline | 16.240068 |
| oracle well bias | 9.124426 |
| oracle bias+slope | 6.607529 |

Error decomposition:

| Component | Share of baseline SSE |
| --- | ---: |
| Whole-well bias | 68.43% |
| Whole-well slope/trend | 15.01% |
| Remaining row residual | 16.55% |

Day 1 sanity models using current well-level features only improved row RMSE from `16.24` to `15.89`, so Day 2 must create stronger features rather than tune the same models.

## Project State

Run from the project root.

Important existing artifacts:

- `processed/safe_data_v3/train_rows.parquet`
- `processed/safe_data_v3/train_targets.parquet`
- `processed/audited_data_v3/cv/stratified_well_folds.csv`
- `processed/model_features/rmse8_day1/well_targets.parquet`
- `runs/rmse8_day1/day1_report.md`
- `runs/rmse8_day1/well_sanity_metrics.json`

Important scripts:

- `scripts/rmse8_error_decomposition.py`
- `scripts/rmse8_build_well_targets.py`
- `scripts/rmse8_train_well_sanity.py`
- `scripts/build_geo_alignment_features_v3.py`

## Day 2 Goal

Build features that can actually predict `well_bias_target` and `well_slope_target`.

Target Day 2 outcome:

| Stage | Target |
| --- | ---: |
| bias-only row RMSE | `< 14` |
| bias+slope row RMSE | `< 12.5` |
| if strong features work | prepare Day 3 row residual model |

If Day 2 cannot beat `15`, the feature strategy is still missing the real geologic offset signal.

## Day 2 Workflow

### 1. Re-check Day 1 Baseline

Run:

```powershell
python .\scripts\rmse8_error_decomposition.py --output-dir runs\rmse8_day1
python .\scripts\rmse8_train_well_sanity.py `
  --well-targets processed\model_features\rmse8_day1\well_targets.parquet `
  --output-dir runs\rmse8_day1 `
  --feature-output-dir processed\model_features\rmse8_day1
```

Expected best sanity result from Day 1:

```text
best bias+slope: random_forest row RMSE about 15.89
```

### 2. Build Geo Alignment v4

Create:

```text
scripts/rmse8_build_geo_alignment_v4.py
processed/model_features/rmse8_day2/geo_alignment_v4_well_features.parquet
processed/model_features/rmse8_day2/geo_alignment_v4_row_features.parquet
```

Required well-level features:

- prefix GR vs typewell GR best TVT offset
- best correlation
- second-best correlation
- margin between best and second-best
- offset search MAE
- number of valid prefix GR points
- prefix GR missing rate
- hidden GR missing rate
- alignment confidence
- candidate offset spread
- typewell TVT coverage around last known TVT

Implementation detail:

For each train well, only use `TVT_input` prefix to search offset. Do not use hidden `TVT`.

Suggested offset grid:

```text
-150 ft to +150 ft, step 1 or 2 ft
```

Compute:

```text
typewell_gr_at_tvt = interp(typewell.TVT, typewell.GR, prefix_TVT_input + offset)
corr(prefix_GR, typewell_gr_at_tvt)
mae(prefix_GR, typewell_gr_at_tvt)
```

Save top offsets, not just the best one.

### 3. Build Fold-Safe Neighbor Features

Create:

```text
scripts/rmse8_build_neighbor_features.py
processed/model_features/rmse8_day2/neighbor_well_features.parquet
```

Goal:

Use nearby training wells to estimate local geologic bias/slope, but do it fold-safely.

For each validation fold:

- validation wells may only look at training-fold wells
- training wells may use out-of-fold neighbor statistics
- never use the same fold's target-derived bias/slope when creating validation features

Candidate features:

- nearest 3/5/10 well bias mean
- inverse-distance weighted bias
- nearest 3/5/10 slope mean
- inverse-distance weighted slope
- nearest distance
- neighbor count within radius
- local bias std
- local slope std

Coordinates:

Use PS or last-known coordinates from `well_targets.parquet` / safe rows.

### 4. Merge Day 2 Well Features

Create:

```text
scripts/rmse8_merge_day2_well_features.py
processed/model_features/rmse8_day2/well_targets_day2.parquet
```

Input:

- `processed/model_features/rmse8_day1/well_targets.parquet`
- `geo_alignment_v4_well_features.parquet`
- `neighbor_well_features.parquet`

Output:

One row per train well, with all Day 1 + Day 2 features.

Quality checks:

- 483 rows
- no duplicate `well_name`
- no target leakage columns used as model inputs
- no validation fold leakage for neighbor features
- report NaN rates

### 5. Re-run Well Sanity Models

Run:

```powershell
python .\scripts\rmse8_train_well_sanity.py `
  --well-targets processed\model_features\rmse8_day2\well_targets_day2.parquet `
  --output-dir runs\rmse8_day2 `
  --feature-output-dir processed\model_features\rmse8_day2
```

Compare to Day 1:

```text
Day 1 best bias+slope row RMSE: 15.89
Day 2 target: below 14, ideally below 12.5
```

### 6. Decision Gate

If Day 2 best row RMSE is:

```text
< 12.5:
  Day 3 starts row residual model.

12.5 - 14:
  Day 3 strengthens alignment and starts residual model in parallel.

14 - 15:
  Day 3 focuses on neighbor features, spatial trend surfaces, and alignment confidence.

> 15:
  Current feature approach is not capturing geologic offset. Revisit target definition, typewell matching, and data split assumptions.
```

## Required Day 2 Outputs

- `processed/model_features/rmse8_day2/geo_alignment_v4_well_features.parquet`
- `processed/model_features/rmse8_day2/neighbor_well_features.parquet`
- `processed/model_features/rmse8_day2/well_targets_day2.parquet`
- `runs/rmse8_day2/well_sanity_metrics.json`
- `runs/rmse8_day2/well_sanity_row_metrics.csv`
- `runs/rmse8_day2/day2_report.md`

## Hardcoded Path Review

Current Python scripts use:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
```

This is portable as long as scripts remain under `scripts/`.

Hardcoded local path found and fixed:

- `configs/data_pipeline_v3.yaml` now uses `root: "."`

Documentation examples now say "from the project root" instead of requiring `D:\kaggle\GOH II new`.

The old handoff file `DATA_PIPELINE_V3_HANDOFF.md` still contains historical example paths. Treat it as background notes, not executable configuration.

## Do Not Do On Day 2

- Do not use local example test overlap.
- Do not use hidden target `TVT` as model input.
- Do not use row-level random CV.
- Do not tune Kaggle leaderboard.
- Do not start neural networks before well bias/slope improves.
