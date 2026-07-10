# Project Overview

This repository contains a local Kaggle experimentation pipeline for the GOHII wellbore TVT prediction task. The current strict validation protocol uses the frozen well-level CV file at `processed/audited_data_v3/cv/stratified_well_folds.csv`.

## Module Map

- `src/goh_pipeline/v3.py`: raw data resolution, safe row construction, baseline feature utilities, table IO.
- `src/goh_pipeline/modeling.py`: feature groups, fold-local preprocessing, RMSE/per-well metrics, run utilities.
- `src/goh_pipeline/ensemble.py`: cross-fitted constant blend and paired well bootstrap utilities.
- `src/goh_pipeline/trajectory_modeling.py`: incremental trajectory helpers and reconstruction utilities.
- `src/goh_pipeline/catastrophic_well.py`: RMSE7 feasibility, catastrophic-well metrics, well weighting, gate/correction helpers.
- `src/goh_pipeline/prefix_adaptation.py`: prefix-conditioned calibration helpers, pseudo-cut episodes, shrinkage, and correction evaluation.
- `src/goh_pipeline/rolling_cut_prediction.py`: raw-row cut masking, arbitrary-cut safe feature reconstruction, bundle-backed A2/incremental replay, blend-weight helpers, and zero-default correction guards.
- `src/goh_pipeline/spatial_offset.py`: target-free spatial/typewell descriptors, fold-safe neighbor retrieval, per-well dip coefficient fitting, coefficient transfer, and local 3D surface helpers.
- `src/goh_pipeline/gr_alignment.py`: bounded NCC/DTW primitives, anchored TVT transfer, confidence fallback, and coverage-frontier utilities for strict GR alignment validation.
- `src/goh_pipeline/sequence_episodes.py`: masked suffix episode cuts, well-level inner split assignment, coarse-grid resampling, integrated correction helpers, and episode feature contracts.
- `src/goh_pipeline/models/anchor_trajectory_tcn.py`: optional PyTorch TCN skeleton with zero-initialized correction heads and checkpoint helpers.
- `src/goh_pipeline/model_bundle.py`: replayable fold bundle serialization, hash validation, and bundle-backed prediction.
- `scripts/run_reference_failure_mining_v1.py`: strict reference failure mining, residual feature table export, high-error segment audit, and minimal residual LightGBM sanity check.
- `scripts/run_reference_protected_residual_v1.py`: inference-safe residual feature construction and reference-protected minimal residual sanity models.
- `scripts/run_rmse7_public_method_assimilation_v1.py`: public 7.x-method metadata dissection plus low-cost target-free alignment, wavelet/DTW proxy, and domain-aware GBDT pilots; entry point `main()` starts at `scripts/run_rmse7_public_method_assimilation_v1.py:662`.
- `scripts/run_public_7x_replication_triage_v1.py`: downloads public Kaggle notebook source through `api/v1/kernels/pull`, extracts code cells, performs component/static-smoke/CV-feasibility triage, and writes the public 7.x replication reports; entry point `main()` starts at `scripts/run_public_7x_replication_triage_v1.py:441`.
- `scripts/`: runnable audits, model training scripts, submission writing, and phase-specific experiments.
- `tests/`: synthetic unit tests for leakage guards, merge contracts, weighting, rescue curves, and submission safety.

## Current Strict Reference

The current reference for tail-risk experiments is the strict cross-fitted A2 plus incremental constant blend:

- OOF: `runs/a2_incremental_blend_v2_replayable/20260701T162719_a2_incremental_blend_v2_replayable/oof_predictions.parquet`
- Test candidate: `runs/a2_incremental_blend_v2_replayable/20260701T162719_a2_incremental_blend_v2_replayable/test_predictions_candidate.parquet`
- Strict OOF RMSE: `13.657023641381686`

## Safety Rules

- Do not modify the frozen CV file.
- Do not use validation targets for validation descriptors, gates, weights, thresholds, clipping, preprocessing, or model selection.
- Do not use train/test overlap targets in strict modeling.
- Learned preprocessing must be fold-local.
- OOF prediction files must be merged by stable keys, preferably `id`.
- Well-level analyses that claim confidence use well-level bootstrap, not row bootstrap.
- Prefix adaptation may use validation-well `TVT_input` prefix rows for that well's calibration, but hidden validation targets remain scoring-only.
- Rolling pseudo-cut calibration must use raw-row masking before feature construction; after-cut `TVT`/`TVT_input` may only be used for scoring and transfer diagnostics.
- Replayable v2 A2/incremental bundles pass independent CLI replay and raw true-cut feature/prediction reproduction. The 58-well raw pseudo-cut transfer pilot found absent transfer signal, so zero-default/no adaptive correction remains the safe decision.
- Spatial offset experiments must keep outer-validation wells out of neighbor pools, coefficient fitting, distance normalization, inner configuration selection, and blend-weight selection. Test spatial transfer excludes same-name train wells to avoid overlap-target transfer.
- GR alignment results must report full OOF RMSE with fallback rows included. The previous `1.155` pilot is diagnostic-only because it used 50 easy reference-fallback rows, not a strict full-row alignment result.
- Masked suffix and true arbitrary-cut sequence experiments require PyTorch/CUDA for formal TCN training. CUDA readiness has passed in the current environment, but the executed True Arbitrary-Cut Sequence Pilot V2 run `runs/true_arbitrary_cut_sequence_pilot_v2/20260705T160936_true_arbitrary_cut_sequence_pilot_v2` failed its modeling gate: best protected RMSE `13.440137439466866` was worse than the pilot reference `13.432746804184191`, residual correlation was `0.9998994725384998`, and RMSE7 remains unsupported by the sequence route.
- Reference failure mining may use hidden validation targets only for diagnostics and scoring. Target-derived summaries such as target mean/range/slope/curvature must not become train-time residual model features.
- The first reference failure mining run `runs/reference_failure_mining_v1/20260706T015946_reference_failure_mining_v1` found that suffix/depth position and A2/incremental disagreement are the strongest audited row-level failure signals, but minimal residual LightGBM variants did not beat the strict reference.
- Reference-protected residual V1 exports only inference-safe model features and blocks diagnostic target/error/RMSE columns. Its first run `runs/reference_protected_residual_v1/20260706T023012_reference_protected_residual_v1` did not beat the strict reference with M1 no-gate, M2 rule-gate, or M3 suffix-gate shrinkage variants, so this family should not be expanded without a new signal source.
- Residual failure autopsy for that run found the residual gate non-selective, but fold-safe dynamic A2/incremental blend fallback is promising: suffix-bin lambda achieved overall RMSE `13.521992188617592` versus fixed reference `13.657023641381686`.
- Dynamic Blend V2 kept the search low-dimensional and improved the dynamic fallback to overall RMSE `13.515787111706278` with `D2_suffix_bin_20_smoothed`.
- Dynamic Reference V2 is frozen at `runs/dynamic_reference_v2/20260706T040425_dynamic_reference_v2`; future model comparisons should use RMSE `13.515787111706278` as the baseline. Analog Retrieval Signal V1 did not produce a stronger standalone candidate.
- Dynamic Blend V3 found only a tiny analog ensemble gain (`13.51358298686655`), below the `0.01` continuation threshold.
- Base Signal Discovery V1 found a new weak direct base signal: `blend_D2_direct_w0.05` reaches RMSE `13.502578576893395`, exceeding the `0.01` continuation threshold over Dynamic Reference V2, but it worsens top10 catastrophic mean and requires tail-risk caution.
- Direct Ensemble V2 selected `Direct_LGBM_A_tailcap_d2_direct_top10_riskw0.00` as the non-shadow candidate: RMSE `13.500932268787553`, improvement `0.0148548429187265`, and top10 catastrophic delta `0.0083371151018667`; the lower-RMSE C blend remains shadow-only due tail degradation.
- RMSE7 Public Method Assimilation V1 is frozen at `runs/rmse7_public_method_assimilation_v1/20260706T084728_rmse7_public_method_assimilation_v1`. No local pilot met high-potential criteria: target-free geosteering and wavelet/DTW proxies were stopped, while domain-aware GBDT was only medium potential with a small 2% blend gain (`13.507583780842197` vs Dynamic Reference V2 `13.515787111706278`). Partner should prioritize public 7.x pipeline replication rather than scaling the local 13.50 ensemble.
- Public 7.x Replication Triage V1 is frozen at `runs/public_7x_replication_triage_v1/20260706T090827_public_7x_replication_triage_v1`. All ten requested public notebooks were downloaded. Aevion LB 7.159, rogii LB 7.201, and sp45-fleongg blend are classified `immediate_partner_replication`; original short smoke for the top two fails before data loading because `koolbox` and Kaggle input artifacts are missing locally. Code dissection confirms the public gap is PF/beam/ruler/NCC/GBDT/artifact replication, not another local direct-ensemble tweak.

## Verification

Use:

```powershell
& ".\.venv\Scripts\python.exe" -m compileall scripts src
& ".\.venv\Scripts\python.exe" -m pytest tests -q
```

`tmp_wheels/` contains temporary CUDA wheel verification material and should not be collected as project tests.
