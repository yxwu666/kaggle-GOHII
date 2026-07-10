# Exact Public 7.x Replication

This directory contains the code and audit evidence used to reproduce the final output of the public Kaggle notebook `aevionlabs/public-score-rogii-lb-7-159`.

## Result

- Final data rows: 14,151
- Public output SHA-256: `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec`
- Three independent full-process runs produced byte-identical final files.
- The packaged submission is in `submissions/`.

The file reproduces the public notebook output associated with public score 7.159. It is not a guarantee of a future or private leaderboard score.

## Included

- `scripts/`: staged environment, preprocessing, model replay, postprocessing, stability, and submission audits.
- `sources/`: public notebook source in JSON and Python forms.
- `reports/`: small machine-readable manifests and the stability report.
- `submissions/`: final submission plus schema and per-well audits.
- `PUBLIC_7X_EXECUTION_PLAN.md`: complete execution history and measured results.

## Excluded

The repository intentionally excludes all database-sized or machine-local inputs:

- Raw Kaggle competition data
- The 7.39 GB public train feature table
- Parquet preprocessing/model outputs
- Aevion Trainer pickle files
- Fleongg/Claude LightGBM model files
- Virtual environments, Numba caches, generated runtime modules, and full run directories
- Downloaded Kaggle kernel outputs

No Kaggle credentials or API tokens are stored in this repository.

## Expected External Layout

The scripts use project-relative defaults and also expose CLI path arguments. With this directory located at `<repo>/public_7x_replication`, the default external layout is:

```text
<repo>/
  input/
    competitions/rogii-wellbore-geology-prediction/
      train/
      test/
      sample_submission.csv
    datasets/ravaghi/wellbore-geology-prediction-artifacts/
      data/train.csv
      models/
    datasets/fleongg/rogii-claude-models-pub/
      features.json
      lgb*.pkl
  public_7x_replication/
```

Paths can be overridden with each script's `--help` options.

## Environment

The verified environment used Python 3.13.9. Install the pinned packages:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r public_7x_replication\requirements.txt
```

`koolbox==0.1.3` must deserialize the public Trainer artifacts. If it is unavailable from the configured package index, restore the same offline package before running Stage 1.

## Recover Public Kernel Outputs

The golden output directory is excluded from Git. Recover it with Kaggle CLI:

```powershell
kaggle kernels output aevionlabs/public-score-rogii-lb-7-159 `
  -p public_7x_replication\golden\aevion_kernel_output
```

## Execution Order

Run scripts from the repository root. Inspect `--help` before changing paths.

```text
1. audit_stage1_environment.py
2. run_stage2_preprocessing.py
3. run_stage3_model_replay.py
4. run_stage4_ridge_pp.py
5. run_stage4_sp45_chain.py
6. run_stage4_fleongg_overlays.py
7. run_stage4_stability_audit.py
8. run_stage5_submission_audit.py
```

Stage 2 supports gated modes `one`, `small`, `full`, and `public`. The exact pretrained OOF replay requires the public 3,783,989-row train feature artifact; the local raw folder alone contains only 483 of the 773 wells represented in that artifact.

## Important Finding

Fleongg and PF intermediates are stochastic. The public notebook then validates and applies a deterministic physical override to all three test wells, followed by same-ID recovery. Formal three-process testing showed:

- Maximum Fleongg pairwise RMSE: 0.817867
- Maximum 0.55 blend pairwise RMSE: 0.368040
- Pairwise difference after guarded physical override: 0
- Final SHA-256 in every run: `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec`

See `reports/STABILITY_AUDIT.md` and `PUBLIC_7X_EXECUTION_PLAN.md` for the complete evidence.
