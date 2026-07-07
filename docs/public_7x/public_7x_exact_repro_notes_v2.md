# Public 7.x Exact Reproduction Notes

## Single-Worker Mode

All exact reproduction work is now scheduled inside this repo. No partner handoff is assumed.

## Priority Queue

- `Aevion LB 7.159`: `blocked_missing_artifacts`; next action: Acquire or recreate listed artifacts, then run original source unchanged in a Kaggle-like input layout.
- `rogii LB 7.201`: `blocked_missing_artifacts`; next action: Acquire or recreate listed artifacts, then run original source unchanged in a Kaggle-like input layout.
- `sp45-fleongg blend`: `blocked_missing_artifacts`; next action: Acquire or recreate listed artifacts, then run original source unchanged in a Kaggle-like input layout.
- `Triple-Signal original full script`: `adapted_fullcv_completed`; next action: Use adapter result; exact original submission run only after deciding final public-style submission path.

## Current Blockers

- `Aevion LB 7.159`: missing deps `koolbox; numba`; missing artifacts `*.pkl; /kaggle/input/**/koolbox*; /kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts; /kaggle/input/koolbox-offline; CFG.artifacts_path; lgb*.pkl; models/catboost-{i+1}; models/lightgbm-{i+1}`
- `rogii LB 7.201`: missing deps `koolbox; numba`; missing artifacts `*.pkl; /kaggle/input/**/koolbox*; /kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts; /kaggle/input/koolbox-offline; CFG.artifacts_path; lgb*.pkl; models/catboost-{i+1}; models/lightgbm-{i+1}`
- `sp45-fleongg blend`: missing deps `koolbox; numba`; missing artifacts `*.pkl; /kaggle/input/**/koolbox*; /kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts; /kaggle/input/koolbox-offline; CFG.artifacts_path; lgb*.pkl; models/catboost-{i+1}; models/lightgbm-{i+1}`

## Source-Not-Present References

- Super Solution TOP3: keep as later acquisition target.
- AeroRidge / DWT / h-blend: keep as read-only references until source is mirrored locally.

## Artifact Table Summary

- rows: `91`
- blocking rows: `24`

Version: `v2 refreshed during exact component recovery V1`.
