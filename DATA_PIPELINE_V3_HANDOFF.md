# GOH II Data Pipeline v3 Handoff

## Background

This project is a Kaggle ROGII / GOH II wellbore TVT prediction task. The current pipeline reached a practical RMSE bottleneck around `15.4-15.6` under strict well-level CV, which is close to the earlier baseline. Multiple model families were tested, including neural networks, ExtraTrees, CatBoost, LightGBM, ensembling, geo alignment features, smoothing, and residual correction.

Current best strict full-CV evidence:

- Previous baseline: `M03_sgd_huber = 15.450863`
- Current best full 3-fold OOF after ensemble + residual correction: about `15.445060`

Important discovery:

- Diagnostic found that the 3 test wells appear to have `100%` row overlap with train targets by id / well / row mapping.
- This may explain why leaderboard scores can be much lower than strict CV.
- However, normal modeling should keep this overlap information out of training features unless explicitly doing a leakage/leaderboard diagnostic.

The new goal is to rebuild the data pipeline from raw files, not continue tuning the old model stack blindly.

## High-Level Goal

Build a clean, auditable `data_pipeline_v3` that can answer:

1. What exactly is the prediction task?
2. Are train/test ids, wells, row indices, and sample submission aligned correctly?
3. Is the current RMSE bottleneck caused by data processing, CV design, geologic alignment, or model capacity?
4. Can stronger non-leaky baseline features break the `15` RMSE wall before trying larger models?

## Recommended Directory Structure

Create a separate v3 pipeline without overwriting old outputs:

```text
D:\kaggle\GOH II\
  configs\
    data_pipeline_v3.yaml
    cv_strict_v3.yaml

  processed\
    audited_data_v3\
    safe_data_v3\
    model_features\
      baseline_v3\
      geo_align_v3\

  runs\
    data_pipeline_v3\
    baseline_v3\
    geo_align_v3\
```

## Core Pipeline Layers

### 1. Raw Data Audit

Create:

```text
scripts/audit_raw_data_v3.py
```

This script should only inspect and report. It should not modify raw data and should not train models.

Expected outputs:

```text
processed/audited_data_v3/
  raw_schema_report.json
  id_overlap_report.json
  well_profile.csv
  train_test_mapping_report.csv
  missingness_report.csv
  md_tvt_consistency_report.csv
```

Required checks:

- Raw file list and schema.
- Column dtypes and missingness.
- `well_name + row_index` uniqueness.
- `id` uniqueness.
- Whether test ids appear in train targets.
- Whether test `well_name + row_index` appears in train targets.
- Whether `sample_submission` ids exactly match test rows and ordering.
- Whether each well has continuous row indices.
- Whether `MD` is monotonic within each well.
- Whether `TVT_input` prefix length is valid and clearly separated from hidden suffix.
- Whether hidden region contains true `TVT` values.
- GR missing rate, extreme values, and long missing runs.
- Per-well row counts, prefix counts, hidden counts, target range, GR quality, and MD range.

Key question this stage must answer:

```text
Are we predicting truly unseen well rows, or are some test rows already present in train targets?
```

### 2. Safe Data Builder

Create:

```text
scripts/build_safe_data_v3.py
```

Expected outputs:

```text
processed/safe_data_v3/
  train_rows.parquet
  train_targets.parquet
  test_rows.parquet
  sample_submission.parquet
  feature_policy.json
  data_manifest.json
```

This stage must explicitly separate two modes:

```text
strict_mode:
  No hidden target TVT.
  No test-target overlap usage.
  No leakage columns.
  Used for true generalization CV.

leaderboard_diagnostic_mode:
  May report overlap.
  Must not silently inject overlap target values into normal features.
  Should not generate oracle submissions unless the user explicitly requests it and accepts the competition-risk implications.
```

Forbidden model input columns:

```text
TVT
target_tvt
target_residual
Geology
ANCC
ASTNL
ASTNU
BUDA
EGFDL
EGFDU
```

### 3. Baseline Feature Pipeline

Create:

```text
scripts/build_baseline_features_v3.py
```

The goal is to build strong non-ML baselines before training CatBoost, NN, or ensembles.

Baseline candidates:

```text
baseline_0_last_known:
  Predict all hidden rows as the last known prefix TVT.

baseline_1_prefix_slope:
  Extrapolate TVT using prefix TVT-vs-MD slope.

baseline_2_prefix_robust_slope:
  Use robust prefix slope from recent windows and median trend.

baseline_3_typewell_projection:
  Project horizontal well rows onto typewell TVT/GR using prefix calibration.

baseline_4_gr_alignment_projection:
  Align horizontal GR suffix to typewell GR using rolling correlation / offset search.

baseline_5_blend_baseline:
  Blend last_known, prefix slope, typewell projection, and GR alignment candidates using confidence scores.
```

Expected outputs:

```text
processed/model_features/baseline_v3/
  train_features.parquet
  train_targets.parquet
  test_features.parquet
  test_ids.parquet
  feature_columns.json
  baseline_predictions_oof.parquet
  baseline_metrics.json
```

Decision rule:

- If v3 baselines cannot beat RMSE `15`, the main bottleneck is likely data definition or geologic alignment.
- If v3 baselines reach `10-12`, then ML models may have useful signal to learn.

### 4. Geo Alignment v3

Create:

```text
scripts/build_geo_alignment_features_v3.py
```

The old geo alignment helped, but worst-well analysis showed many large errors were whole-well offsets, not local row noise. v3 should model well-level alignment explicitly.

Feature groups:

```text
prefix calibration:
  Use known TVT_input prefix to search best typewell TVT offset.
  Save best offset, best corr, second corr, margin, MAE, valid flag, confidence.

suffix GR alignment:
  Use full horizontal GR sequence versus typewell GR.
  Try wider offset grids and multiple windows.
  Optionally evaluate DTW-like alignment or coarse-to-fine search.

well-level calibration:
  Produce one summary row per well:
  offset candidates, confidence, GR quality, prefix length, hidden length, alignment ambiguity.

row-level projection:
  Produce one feature row per original row:
  candidate_tvt, delta_from_last_known, candidate_spread, typewell_gr, gr_diff, derivative_diff, alignment_confidence.
```

Expected outputs:

```text
processed/model_features/geo_align_v3/
  well_features.parquet
  row_features.parquet
  train_features.parquet
  test_features.parquet
  feature_columns.json
  feature_summary.json
```

Important:

- Save both `well_features.parquet` and `row_features.parquet`.
- Whole-well bias is a known failure mode, so well-level features are mandatory.

### 5. CV Design

Do not let training scripts randomly create folds. Build and freeze fold files first.

Create:

```text
scripts/build_cv_folds_v3.py
```

Recommended CV files:

```text
processed/audited_data_v3/cv/
  strict_unseen_well_folds.csv
  stratified_well_folds.csv
  leaderboard_like_diagnostic_folds.csv
  fold_balance_report.json
```

CV modes:

```text
cv_strict_unseen_well_v3:
  Group by well.
  Validation wells are completely unseen.
  Main metric for true generalization.

cv_stratified_well_v3:
  Group by well.
  Stratify by target mean/range, hidden length, prefix length, GR missingness, and typewell alignment confidence.
  Main model-selection CV.

cv_leaderboard_like_v3:
  Diagnostic only.
  Used to understand public/private leaderboard behavior.
  Should not be used as the main model-selection metric.
```

Fold balance report should include:

- Number of wells per fold.
- Number of rows per fold.
- Target mean/std/min/max per fold.
- Hidden length distribution per fold.
- Prefix length distribution per fold.
- GR missingness per fold.
- Typewell alignment confidence distribution per fold.

### 6. Quality Gates

Create:

```text
scripts/validate_pipeline_v3.py
```

Run this after every feature build.

Required gates:

```text
train/test feature columns exactly match
forbidden columns are absent
id order matches sample_submission for test
no inf values
NaN rates are reported and bounded
well_name + row_index uniqueness holds
hidden rows are continuous per well
folds have no well leakage
feature summary is saved
train/test distribution drift report is saved
```

Expected output:

```text
runs/data_pipeline_v3/validation_report.json
runs/data_pipeline_v3/validation_report.md
```

Training should not start if quality gates fail.

## Training Order

Do not start with neural networks or RL.

Recommended order:

```text
1. last_known / prefix_slope baselines
2. typewell + GR alignment baselines
3. ExtraTrees / CatBoost
4. model ensemble
5. residual correction
6. NN only as a supplementary model
```

RL should remain paused. This is a supervised regression problem, and RL is unlikely to fix data alignment or whole-well offset problems.

## Main Metrics

Primary metric:

```text
OOF RMSE on TVT, evaluated with well-level CV
```

Always save:

```text
runs/<run_name>/
  metrics.json
  oof.parquet
  per_well_rmse.csv
  fold_distribution.csv
  model_manifest.json
```

Required per-well diagnostics:

- RMSE.
- Bias.
- Absolute bias.
- Target range.
- Prefix length.
- Hidden length.
- GR missingness.
- Alignment confidence.

Known current failure pattern:

```text
Worst wells often show whole-well bias of 30-65 ft.
This suggests geologic offset/calibration errors, not just local sequence modeling errors.
```

## Acceptance Criteria for v3

The v3 pipeline is not considered ready until it produces:

```text
processed/audited_data_v3/id_overlap_report.json
processed/audited_data_v3/well_profile.csv
processed/audited_data_v3/cv/fold_balance_report.json
processed/safe_data_v3/feature_policy.json
processed/model_features/baseline_v3/baseline_metrics.json
runs/data_pipeline_v3/validation_report.json
```

Before training strong models, answer:

1. Does test overlap train targets?
2. Is the overlap accidental, intentional, or a competition artifact?
3. What is strict no-leakage baseline RMSE?
4. What is leaderboard-like diagnostic RMSE?
5. Which wells dominate RMSE?
6. Are the worst wells caused by local row errors or whole-well bias?

## Suggested First Commands

After implementing scripts:

```powershell
cd "D:\kaggle\GOH II"
.\.venv-local\Scripts\Activate.ps1

python scripts\audit_raw_data_v3.py `
  --output-dir processed\audited_data_v3

python scripts\build_safe_data_v3.py `
  --audit-dir processed\audited_data_v3 `
  --output-dir processed\safe_data_v3 `
  --mode strict

python scripts\build_cv_folds_v3.py `
  --safe-data processed\safe_data_v3 `
  --output-dir processed\audited_data_v3\cv `
  --folds 5

python scripts\build_baseline_features_v3.py `
  --safe-data processed\safe_data_v3 `
  --cv processed\audited_data_v3\cv\stratified_well_folds.csv `
  --output-dir processed\model_features\baseline_v3

python scripts\validate_pipeline_v3.py `
  --feature-cache processed\model_features\baseline_v3 `
  --safe-data processed\safe_data_v3 `
  --cv processed\audited_data_v3\cv\stratified_well_folds.csv `
  --output-dir runs\data_pipeline_v3
```

## Lessons Learned

1. Do not tune models before auditing raw data.
2. A strong CV score and leaderboard score may measure different things if train/test overlap exists.
3. Neural networks did not fix the problem because the main error appears to be geologic position offset.
4. Whole-well bias must be diagnosed separately from row-level RMSE.
5. Every pipeline stage should save reports, manifests, and validation artifacts.
6. If RMSE plateaus near a simple baseline, the next step is data and target-definition audit, not bigger models.

