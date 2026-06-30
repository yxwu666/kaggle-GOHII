# Data Pipeline v3

This pipeline follows `DATA_PIPELINE_V3_HANDOFF.md` and keeps v3 outputs separate from the earlier `processed_data/` cache.

## Run Order

From the project root:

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

Optional geo alignment cache:

```powershell
python .\scripts\build_geo_alignment_features_v3.py `
  --safe-data processed\safe_data_v3 `
  --output-dir processed\model_features\geo_align_v3
```

## Key Outputs

- `processed/audited_data_v3/id_overlap_report.json`
- `processed/audited_data_v3/well_profile.csv`
- `processed/audited_data_v3/cv/fold_balance_report.json`
- `processed/safe_data_v3/feature_policy.json`
- `processed/model_features/baseline_v3/baseline_metrics.json`
- `runs/data_pipeline_v3/validation_report.json`

## Current Findings

- Test hidden ids match `sample_submission.csv`.
- All 14151 test hidden ids also appear in train hidden targets.
- Strict safe data reports this overlap but does not inject overlapped target TVT into model features.
- The current best non-leaky baseline is `baseline_0_last_known`.
