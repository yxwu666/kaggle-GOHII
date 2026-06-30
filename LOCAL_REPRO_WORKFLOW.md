# Local Repro Workflow

This document is the handoff workflow for reproducing the local GOH II / ROGII wellbore TVT prediction environment and current experiment state.

If the receiver only has raw Kaggle data and no generated `processed/` or `runs/` folders, use `RAW_ONLY_REPRO_WORKFLOW.md` first.

Run every command from the project root, the folder that contains:

```text
raw_data/
scripts/
src/
configs/
processed/
runs/
```

Do not rely on a hardcoded local path. The scripts infer the project root from their own location.

## 1. Python Environment

Current local environment:

```text
Python: 3.13.9
numpy: 2.3.5
pandas: 2.3.3
pyarrow: 21.0.0
scikit-learn: 1.7.2
lightgbm: 4.6.0
catboost: 1.2.10
xgboost: 2.1.1
scipy: 1.16.3
```

Suggested setup:

```powershell
conda create -n goh-rmse8 python=3.13 -y
conda activate goh-rmse8
pip install numpy pandas pyarrow scikit-learn lightgbm catboost xgboost scipy
```

Verify:

```powershell
python - <<'PY'
import numpy, pandas, pyarrow, sklearn, lightgbm, catboost, xgboost, scipy
print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("pyarrow", pyarrow.__version__)
print("sklearn", sklearn.__version__)
print("lightgbm", lightgbm.__version__)
print("catboost", catboost.__version__)
print("xgboost", xgboost.__version__)
print("scipy", scipy.__version__)
PY
```

If PowerShell does not support heredoc syntax in the current terminal, use:

```powershell
python -c "import numpy,pandas,pyarrow,sklearn,lightgbm,catboost,xgboost,scipy; print('ok')"
```

## 2. Raw Data Layout

The project expects this layout:

```text
raw_data/
  sample_submission.csv
  train/
    {well_id}__horizontal_well.csv
    {well_id}__typewell.csv
    {well_id}.png
  test/
    {well_id}__horizontal_well.csv
    {well_id}__typewell.csv
```

Important: the visible `test/` folder from Kaggle contains example wells. Kaggle hidden scoring replaces it during submission rerun.

## 3. Rebuild v3 Pipeline From Raw Data

Run these in order:

```powershell
python .\scripts\audit_raw_data_v3.py --output-dir processed\audited_data_v3

python .\scripts\build_safe_data_v3.py `
  --audit-dir processed\audited_data_v3 `
  --output-dir processed\safe_data_v3 `
  --mode strict

python .\scripts\build_cv_folds_v3.py `
  --safe-data processed\safe_data_v3 `
  --output-dir processed\audited_data_v3\cv `
  --folds 5

python .\scripts\build_baseline_features_v3.py `
  --safe-data processed\safe_data_v3 `
  --cv processed\audited_data_v3\cv\stratified_well_folds.csv `
  --output-dir processed\model_features\baseline_v3

python .\scripts\validate_pipeline_v3.py `
  --feature-cache processed\model_features\baseline_v3 `
  --safe-data processed\safe_data_v3 `
  --cv processed\audited_data_v3\cv\stratified_well_folds.csv `
  --output-dir runs\data_pipeline_v3
```

Optional initial geo alignment cache:

```powershell
python .\scripts\build_geo_alignment_features_v3.py `
  --safe-data processed\safe_data_v3 `
  --output-dir processed\model_features\geo_align_v3
```

Expected v3 acceptance files:

```text
processed/audited_data_v3/id_overlap_report.json
processed/audited_data_v3/well_profile.csv
processed/audited_data_v3/cv/fold_balance_report.json
processed/safe_data_v3/feature_policy.json
processed/model_features/baseline_v3/baseline_metrics.json
runs/data_pipeline_v3/validation_report.json
```

The validation report should have:

```text
passed: true
```

## 4. Reproduce Day 1 RMSE-8 Work

Day 1 goal was not to reach RMSE 8. It was to prove where the error comes from.

Run:

```powershell
python .\scripts\rmse8_error_decomposition.py --output-dir runs\rmse8_day1

python .\scripts\rmse8_build_well_targets.py `
  --output-dir processed\model_features\rmse8_day1 `
  --run-dir runs\rmse8_day1

python .\scripts\rmse8_train_well_sanity.py `
  --well-targets processed\model_features\rmse8_day1\well_targets.parquet `
  --output-dir runs\rmse8_day1 `
  --feature-output-dir processed\model_features\rmse8_day1
```

Expected Day 1 files:

```text
runs/rmse8_day1/metric_board.json
runs/rmse8_day1/error_decomposition.json
runs/rmse8_day1/per_well_error_report.csv
runs/rmse8_day1/worst_30_wells.csv
runs/rmse8_day1/well_target_report.json
runs/rmse8_day1/well_sanity_metrics.json
runs/rmse8_day1/day1_report.md
processed/model_features/rmse8_day1/well_targets.parquet
processed/model_features/rmse8_day1/well_sanity_oof.parquet
```

Expected Day 1 metrics:

```text
last_known RMSE: 16.240068
oracle well bias RMSE: 9.124426
oracle bias+slope RMSE: 6.607529
best Day 1 sanity row RMSE: about 15.89
```

Interpretation:

```text
Whole-well bias explains about 68.43% of baseline SSE.
Whole-well slope/trend explains about 15.01%.
Remaining row residual explains about 16.55%.
```

Therefore, do not start with neural networks or row-level residual modeling. The next priority is stronger features for well-level bias and slope.

## 5. Current Day 2 Direction

Read:

```text
RMSE8_DAY2_HANDOFF_README.md
```

Day 2 target:

```text
Create features that can predict well_bias_target and well_slope_target.
```

Required Day 2 work:

```text
1. Build geo_alignment_v4 features.
2. Build fold-safe neighbor well features.
3. Merge Day 2 well feature table.
4. Rerun rmse8_train_well_sanity.py.
5. Decide whether to proceed to row residual modeling.
```

Day 2 expected outputs:

```text
processed/model_features/rmse8_day2/geo_alignment_v4_well_features.parquet
processed/model_features/rmse8_day2/neighbor_well_features.parquet
processed/model_features/rmse8_day2/well_targets_day2.parquet
runs/rmse8_day2/well_sanity_metrics.json
runs/rmse8_day2/day2_report.md
```

Decision gate:

```text
If bias+slope row RMSE < 12.5:
  proceed to row residual model.

If 12.5 <= RMSE < 14:
  strengthen alignment and start residual model in parallel.

If 14 <= RMSE < 15:
  focus on neighbor features and spatial trend surfaces.

If RMSE > 15:
  revisit typewell matching / target definition / alignment design.
```

## 6. Important Modeling Rules

Do not:

```text
- use local example test overlap
- use hidden target TVT as a feature
- use row-level random CV
- tune directly against Kaggle leaderboard
- start neural networks before well bias/slope improves
```

Use strict well-level folds:

```text
processed/audited_data_v3/cv/stratified_well_folds.csv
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

## 7. Path Portability

Executable code and configs were checked for hardcoded local absolute paths.

Current status:

```text
scripts/: no hardcoded D:/ or C:/ local paths
src/: no hardcoded D:/ or C:/ local paths
configs/: no hardcoded D:/ or C:/ local paths
```

Scripts use:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
```

So another person should be able to place the project anywhere and run from the project root.

Historical note files may still mention local paths as examples, but they are not executable configuration.

## 8. Minimal Smoke Test

After setup, run:

```powershell
python .\scripts\validate_pipeline_v3.py `
  --feature-cache processed\model_features\baseline_v3 `
  --safe-data processed\safe_data_v3 `
  --cv processed\audited_data_v3\cv\stratified_well_folds.csv `
  --output-dir runs\data_pipeline_v3
```

Then check:

```text
runs/data_pipeline_v3/validation_report.json
```

It should say:

```json
{
  "passed": true
}
```
