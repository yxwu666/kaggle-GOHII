# Partner Public 7.x Replication Handoff

## Why We Stop Scaling The Local 13.50 Ensemble

The official local baseline is `Ensemble Reference V1` with RMSE `13.500932268787553`. Local low-cost public-method proxies did not meet high-potential criteria:

- target-free geosteering alignment stopped.
- wavelet/DTW alignment stopped.
- domain-aware geosteering GBDT was only medium potential with a tiny blend gain.

The public 7.x notebooks show that the missing gap is not another direct ensemble tweak. The high-scoring pipelines add particle filters, beam search, typewell/GR alignment, NCC/ANCC, formation/ruler logic, public artifacts, model bundles, and final projection/overwrite steps.

## Partner Exact-Replication Priorities

1. `ROGII Aevion LB 7.159 CPU/GPU Submit`
2. `rogii [lb: 7.201]`
3. `sp45-fleongg blend`

These are the only paths with visible public-LB evidence close to the RMSE7 target. They should be reproduced exactly in Kaggle before spending compute on local variants.

## Known Blockers

- `koolbox`: Aevion and rogii short-run smoke fails locally before data loading with `ModuleNotFoundError: No module named koolbox`.
- `/kaggle/input` artifacts: public notebooks reference Kaggle input mounts and artifact datasets not mirrored locally.
- joblib bundles: several public paths load pretrained trainer/model bundles.
- projection / overwrite logic: Aevion/rogii write a blended submission and then may overwrite it with projected submission logic.

## Downloaded Source Paths

- `public_sources/aevionlabs__public-score-rogii-lb-7-159.py`
- `public_sources/baidalinadilzhan__rogii-lb-7-201.py`
- `public_sources/pixiux__rogii-dual-pipeline-blend.py`
- `public_sources/shinyanagai123__triple-signal-beam-search-dual-pf-lightgbm.py`

Original triage copies are also under:

- `runs/public_7x_replication_triage_v1/20260706T090827_public_7x_replication_triage_v1/sources/`

## Partner Expected Outputs

- Runnable Kaggle notebook for Aevion 7.159 and/or rogii 7.201.
- Reproduced 7.x-style `submission.csv`.
- Complete required input dataset/artifact list.
- Explicit note on `koolbox`, joblib bundles, and final projection/overwrite logic.
- Optional OOF or local validation proxy if the public pipeline can be safely adapted.

## Local Team Responsibility

- Triple-Signal Beam Search + Dual PF + LightGBM fixed-CV adaptation.
- Public component extraction and dependency/artifact/function mapping.
- Gap analysis against the local 13.50 framework.

## Current Local Status

The local Triple-Signal adapter is implemented as a gated fixed-CV scaffold. In this workspace it is blocked before smoke training because `raw_data/train/*__horizontal_well.csv` and `raw_data/train/*__typewell.csv` are absent. It writes formal blocked outputs rather than substituting a simplified proxy.
