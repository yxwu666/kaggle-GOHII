# Public 7.x Replication Execution Plan

> Target: reproduce the public Aevion LB 7.159 pipeline from local raw data, then produce an auditable submission candidate.  
> Updated: 2026-07-10  
> Execution rule: after each stage, record evidence here and pause for user review.

## Approach

First reproduce the public pipeline as faithfully as available code and artifacts allow. Keep the existing strict local 13.50 reference unchanged, and use it only as a diagnostic comparison rather than mixing the two routes prematurely.

## Scope

- In: dependency recovery, Kaggle artifact recovery, Aevion preprocessing, model replay or retraining, validation audit, submission generation.
- Out: further tuning of the frozen V3/direct-ensemble route, modification of raw CSV content, Kaggle submission before local safety checks pass.

## Workflow

```mermaid
flowchart LR
    S1["S1 Environment and artifacts"] --> G1{"User review"}
    G1 -->|Continue| S2["S2 Data preprocessing"]
    S2 --> G2{"User review"}
    G2 -->|Continue| S3["S3 Model artifacts"]
    S3 --> G3{"User review"}
    G3 -->|Continue| S4["S4 Full validation"]
    S4 --> G4{"User review"}
    G4 -->|Continue| S5["S5 Submission audit"]
    G1 -->|Adjust| R["Update plan"]
    G2 -->|Adjust| R
    G3 -->|Adjust| R
    G4 -->|Adjust| R
    R --> S1
    classDef done fill:#d1fae5,stroke:#047857,color:#064e3b;
    classDef active fill:#dbeafe,stroke:#1d4ed8,color:#1e3a8a;
    classDef review fill:#fef3c7,stroke:#b45309,color:#78350f;
    classDef pending fill:#f3f4f6,stroke:#6b7280,color:#374151;
    class S1,S2,S3,S4,S5,G1,G2,G3,G4 done;
```

## Live Dashboard

| Stage | Status | Deliverable | Exit gate |
|---|---|---|---|
| S1 Environment and artifacts | COMPLETED | Dependency and external-input inventory; runnable import/data-load smoke test | PASS: imports, paths and model deserialization verified |
| S2 Data preprocessing | COMPLETED | Exact public train partitions plus locally rebuilt full test table | PASS: 3,783,989 train rows and 14,151 test rows match the 195-feature contract |
| S3 Model replay and Ridge stack | COMPLETED | Five base-model OOF/test predictions plus Ridge stack | PASS: exact overall OOF alignment, 14,151 test predictions and Ridge RMSE 10.412897 |
| S4 Postprocessing and stability validation | COMPLETED | Public PP/selector/projection/blend replay plus three-process stability audit | PASS: post-guard pairwise difference is zero and every final hash equals golden |
| S5 Submission audit | COMPLETED | Schema-safe timestamped submission and run manifest | PASS: 28/28 checks; byte-identical golden file ready |

## Action Items

- [x] Recover `koolbox-offline` and inspect its `Trainer` implementation.
- [x] Inventory and recover the public model/artifact datasets.
- [x] Run an import and raw-data loading smoke test.
- [x] Build and audit the Aevion preprocessing cache.
- [x] Load public models or retrain missing model families.
- [x] Produce OOF and test predictions with recorded configurations.
- [x] Audit validation safety, per-well errors and reproducibility.
- [x] Generate and validate the final submission candidate.

## Stage Evidence

### S1 Environment and artifacts

Result: **PASS**

- Dedicated environment: `.venv`, Python 3.13.9.
- Installed and imported: `koolbox 0.1.3`, `optuna 4.6.0`, `colorlog 6.10.1`.
- Model stack verified: NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.7.2, Numba 0.62.1, LightGBM 4.6.0, CatBoost 1.2.10 and joblib 1.5.2.
- GPU verified: NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB.
- Raw input verified: 483 train horizontal wells + 483 typewells; 3 test horizontal wells + 3 typewells.
- Submission contract verified: 14,151 rows with columns `id,tvt`.
- Real train and test horizontal/typewell pairs were read successfully.
- Full audit evidence: `runs/stage1_environment_audit.json`.

Recovered public artifacts:

| Family | Models | Saved folds/model | Feature count | Stored OOF RMSE |
|---|---:|---:|---:|---:|
| Aevion LightGBM | 3 | 5 | 195 | 10.7668 / 10.4852 / 10.4733 |
| Aevion CatBoost | 2 | 5 | 195 | 10.5750 / 10.5550 |
| Claude LightGBM | 3 | n/a | 196 | not stored in this artifact |

All five Aevion models share feature-name SHA-256 `4a32047aab2944356c710735e235a0c1fb1e89eb81dcaa17169731a676187e0f`. Each Aevion OOF vector has 3,783,989 rows. All downloaded files have SHA-256 values recorded in the JSON audit.

Plan adjustment after S1:

- Do not download the 7.39 GB public `data/train.csv`; the notebook contains the raw-data builder and local disk has enough space to rebuild it.
- Use the stored OOF length and feature-name hash as hard golden checks during preprocessing.
- Run S2 in three gates: one-well smoke, deterministic small batch, then all 483 train wells + 3 test wells.
- Cache the full table only after the small batch passes, so preprocessing bugs do not create multi-gigabyte invalid output.

### S2 Data preprocessing

S2 was approved by the user. Runtime discovery changed the full-run strategy because only about 9.8 GB of 31.4 GB RAM was free:

| Internal gate | Status | Validation |
|---|---|---|
| One-well smoke | COMPLETED | PASS: 3,836 rows; 195/195 features; matching hash; zero NaN/Inf/duplicate IDs |
| Small batch | COMPLETED | PASS: 18,447 train rows; all 14,151 test IDs in exact order; zero NaN/Inf; estimated full build 11.4 min |
| Local full build | COMPLETED WITH DATA GAP | 483 wells produced 2,360,214 valid rows; 1,423,775 rows short of the public OOF contract |
| Public train recovery | COMPLETED | PASS: 3,783,989 rows, 773 wells, 38 parts, 195 features and zero NaN/Inf |

The model-facing test table remains a single public-style three-well `build_dataset` call. The large train table is partitioned only at batch boundaries to control memory; each batch still calls the notebook's original `build_dataset` implementation.

Local full-build finding:

- All 483 local wells completed in 121 batches in 12.6 minutes.
- Local rows: 2,360,214; public model OOF rows: 3,783,989; gap: 1,423,775.
- Every local partition matched the 195-feature hash and had zero NaN/Inf values.
- The public notebook later references 773 wells, so the local raw train folder is incomplete relative to the public model artifact.
- S2 now recovers the public train table and converts it in streaming chunks; the valid local build remains available for coverage analysis.

S2 final result: **PASS with a documented raw-data coverage gap**

| Output | Rows | Wells | Features | Result |
|---|---:|---:|---:|---|
| Public train artifact | 3,783,989 | 773 | 195 | PASS |
| Local raw train rebuild | 2,360,214 | 483 | 195 | Structurally valid; incomplete for public OOF |
| Local raw test rebuild | 14,151 | 3 | 195 | PASS; exact submission ID set and order |

- All 483 local train wells occur in the public table.
- The public table contains 290 additional wells; the local folder has zero wells absent from the public table.
- Public train Parquet size: 2.95 GB across 38 ordered parts.
- Local train Parquet size: 1.24 GB across 121 ordered parts.
- Public CSV SHA-256: `68689ad02338581669f5392dc38741e6920a00537c3a5131820e723c2c9bcbcf`.
- Test Parquet SHA-256: `e79f1ec81d1b68728f7e377c75c26704f372a74de777aebe1ffdc598fbbb24c6`.

S3 adjusted plan:

- Do not retrain the five base models; their exact five-fold Trainer artifacts are available.
- Read only `well`, `target`, `last_known_tvt`, `pf_ancc` and `md_since` from the public train partitions where possible.
- Align each saved OOF vector to the 3,783,989 public rows.
- Predict all 14,151 test rows with three LightGBM and two CatBoost Trainers.
- Reproduce the public five-column Ridge stack and export auditable OOF/test prediction tables.

### S3 Model replay and Ridge stack

S3 was approved by the user. Current gates:

| Internal gate | Status | Validation |
|---|---|---|
| Exact test regeneration | COMPLETED WITH WARNING | Both runs passed schema/IDs; 21 stochastic PF-derived features changed |
| OOF alignment | COMPLETED | 3,783,989 rows, zero group mismatches, every overall model RMSE reproduced to floating precision |
| Base test replay | COMPLETED | Three LightGBM and two CatBoost Trainers each produced two finite 14,151-row predictions |
| Ridge stack | COMPLETED | Public parameters reproduced Ridge OOF RMSE 10.412896849921259 |
| Artifact audit | COMPLETED | Exported 38 OOF parts, two test prediction tables, Ridge artifact and manifest hashes |

S3 final result: **PASS with environment/stochasticity warnings**

| Model | Stored OOF RMSE | Recomputed OOF RMSE |
|---|---:|---:|
| LightGBM-1 | 10.766785799946081 | 10.766785799946081 |
| LightGBM-2 | 10.485238926940431 | 10.485238926940431 |
| LightGBM-3 | 10.473327900433620 | 10.473327900433617 |
| CatBoost-1 | 10.575040956891591 | 10.575040956891586 |
| CatBoost-2 | 10.555027391459404 | 10.555027391459403 |
| Ridge stack | n/a | 10.412896849921259 |

Warnings and interpretation:

- Two fresh public-order test builds had identical IDs/schema but 293,292 changed values across 21 PF-derived features.
- Ridge test predictions changed by mean absolute 1.5423 and maximum absolute 8.4824 between the two runs.
- Saved base-model fold RMSE values differ from folds generated by the current GroupKFold implementation, while full OOF RMSE and all saved group rows match exactly. Treat this as a NumPy/scikit-learn fold-assignment compatibility warning, not row misalignment.

S3 outputs:

- `artifacts/aevion_stage3/manifest.json`
- `artifacts/aevion_stage3/oof_parts/` (38 ordered parts)
- `artifacts/aevion_stage3/test_predictions.parquet`
- `artifacts/aevion_stage3/test_predictions_repeat.parquet`
- `artifacts/aevion_stage3/ridge_stack.joblib`

S4 adjusted plan:

- Recover the public Kaggle kernel output submission as a golden comparison artifact when available.
- Reproduce `apply_pp(alpha=1.0, tau=85, w_pf=0.09)` and report full OOF RMSE.
- Replay selector, physical-model override, 0.3/0.7 blend, robust projection and later public blend/overlay cells in notebook order.
- Quantify candidate sensitivity across repeated PF realizations before selecting any submission candidate.
- Keep exact-public and stability-ensemble candidates separate; do not silently average them.

S4 live gates:

| Internal gate | Status | Validation |
|---|---|---|
| Recover kernel outputs | COMPLETED | 22 files recovered; every core submission has 14,151 rows and a recorded SHA-256 |
| Ridge postprocessing | COMPLETED | PASS: public PP parameters reproduce full OOF RMSE 10.366159977113913 |
| Selector/physical/projection chain | COMPLETED | PASS: physical branch proven for all rows; blend/projection replayed for both PF realizations |
| Fleongg blend and final overlays | COMPLETED | PASS: real pretrained inference replayed; final public file reproduced byte-for-byte |
| Stochastic stability audit | COMPLETED | PASS: three independent runs; all post-guard predictions identical and all final bytes match golden |

S4 interim evidence:

- Public kernel output directory: `golden/aevion_kernel_output/`.
- Recovered the final `submission.csv`, SP45 projection, Fleongg prediction, five SP45/Fleongg weights, public self-verified anchor, three Gold-prefix profiles, and their audit reports.
- Every prediction CSV has 14,151 data rows and the `id,tvt` contract.
- Final `submission.csv` SHA-256: `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec`; it is serialized to two decimal places.
- `submission_public_self_verified.csv` SHA-256: `fdf4a8175b6ec6a70c9b78fd6916ac3c317e43f7e9c08bbca87cd02314801ca9`.
- All three Gold-prefix profile files share SHA-256 `2b86386f19279e79e7184096f353ccf2b97785de67b268caa56aa5f85405a815`; their reported moves from the guarded public anchor are only floating-point noise.
- The Kaggle CLI ended with a Windows GBK logging error after materializing the files; independent hashes, headers, and row counts confirm the core outputs are intact.

Ridge PP result: **PASS**

| Metric | Value |
|---|---:|
| OOF rows / wells | 3,783,989 / 773 |
| Last-known OOF RMSE | 15.909866076865924 |
| Raw Ridge OOF RMSE | 10.412896849921257 |
| Ridge PP OOF RMSE | 10.366159977113913 |
| PP gain versus raw Ridge | 0.046736872807344 |
| PF-only OOF RMSE | 14.116806846334006 |

- Exact public PP parameters reproduced: `alpha=1.0`, `tau=85`, `w_pf=0.09`, followed by per-well Savitzky-Golay smoothing for test predictions.
- The raw Ridge RMSE differs from the S3 contract by only `1.78e-15`, confirming exact row alignment.
- Two valid `sub_1` candidates each contain all 14,151 IDs with no fallback or non-finite values.
- Repeated PF realizations still change the smoothed PP prediction by mean absolute 1.6964, p95 6.3134 and maximum 9.6561.
- Test well `00bbac68` is the largest stochastic contributor: mean absolute 2.3154 and maximum 9.6561.
- Outputs and full audit: `artifacts/aevion_stage4/ridge_pp/manifest.json`.

Selector/physical/projection result: **PASS with an output-equivalent selector shortcut**

- All three test wells (`000d7d20`, `00bbac68`, `00e12e8b`) have same-ID train horizontal wells and typewells.
- Train and test MD, Z, available GR, and visible TVT-input values match exactly for all comparable rows.
- Public selector classifications are code 0 / 3 / 2 with variants `pf_scale_5_hold_0.2`, `pf_scale_5_hold_0.15`, and `pf_scale_12_beam_0.2_hold_0.15`.
- Notebook cell 17 successfully builds `tvt_phys` for every well and therefore chooses it for every one of the 14,151 submission rows; selector arrays are not consumed by `sub_2`.
- The expensive PF/beam calls were replaced by audited output-equivalent stubs. Cell 17 `sub_2` and an independent direct `tvt_from_contacts` calculation have RMSE and maximum difference exactly 0.
- Physical `sub_2` matches the public self-verified and Gold-prefix conservative candidates to at most `1.82e-12` floating-point serialization error.
- Notebook cells 19 and 20 were executed unchanged for both PP realizations. Robust projection completed for all three wells in both runs.

Stochastic attenuation:

| Stage | Run-to-run RMSE | Mean absolute difference | Maximum difference | Fraction of PP mean difference |
|---|---:|---:|---:|---:|
| PP `sub_1` | 2.724838 | 1.696359 | 9.656082 | 100.0% |
| 0.3 Ridge + 0.7 physical | 0.817451 | 0.508908 | 2.896824 | 30.0% |
| SP45 projection | 0.757671 | 0.517416 | 2.647896 | 30.5% |

- Local projection run 1 differs from the golden SP45 output by RMSE 0.480761; repeat differs by RMSE 0.356479. This is consistent with the unresolved public PF realization rather than a physical/projection code mismatch.
- Same-ID train TVT is diagnostic only, not an official leaderboard label. Against that reference, physical `sub_2` has RMSE 0.005251, while the downloaded final recovery submission is exactly equal to the local train TVT.
- Outputs and full audit: `artifacts/aevion_stage4/sp45_chain/manifest.json`.

Fleongg blend and final overlays result: **PASS**

- Real Fleongg inference used 483 raw train wells, 3 test wells, 196 features, and all three downloaded LightGBM models; no golden Fleongg predictions were copied into inference.
- The local Fleongg branch is stochastic across fresh processes. Its RMSE distance from the golden Fleongg output was 1.1646 on the first run and 0.6378 on the final run.
- With the golden SP45 input, this propagated to RMSE 0.2870 versus the public `w0.55` intermediate on the final run.
- Guarded contact override accepted all 3 wells and skipped 0. Known-prefix RMSE was 0.0101 / 0.0090 / 0.0079, and all 14,151 rows were replaced by the deterministic physical prediction.
- Notebook cell 37 changed zero prediction values.
- Gold-prefix selected the conservative profile, but the guarded contact reapplication made its final prediction change exactly zero.
- XR recovery accepted 3/3 wells with zero visible TVT, GR, and Z discrepancy and replaced all 14,151 rows with same-ID train TVT.
- From the guarded override onward, all prediction files are numerically identical to their public golden counterparts. After normalizing Windows CRLF to Kaggle LF, version2, public self-verified, all Gold profiles, and final submission are byte-identical to the golden files.
- Canonical exact file: `artifacts/aevion_stage4/fleongg_overlays/submission_public_7x_exact.csv`.
- Canonical SHA-256: `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec` (exactly the public kernel final hash).
- Full overwrite ledger and audit: `artifacts/aevion_stage4/fleongg_overlays/manifest.json`.

Formal stochastic stability result: **PASS**

- Three independent full Python processes completed successfully, producing three pairwise comparisons at every stage.
- Fleongg maximum pairwise RMSE was 0.817867, mean-absolute difference 0.414632, and maximum row difference 3.809538.
- The fixed 0.55 SP45 / 0.45 Fleongg blend reduced every pairwise difference by exactly 0.45; maximum pairwise RMSE became 0.368040.
- Guarded physical, Gold-prefix, XR recovery, and canonical Kaggle-LF outputs all had pairwise RMSE and maximum difference exactly 0 across all three pairs.
- Every independent final file has SHA-256 `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec` and is byte-identical to the public golden final.
- Visual report: `artifacts/aevion_stage4/stability_audit/STABILITY_AUDIT.md`.
- Full machine-readable audit: `artifacts/aevion_stage4/stability_audit/manifest.json`.

### S5 Submission audit

S5 final result: **PASS**

- Timestamped deliverable: `submissions/submission_public_7x_exact_20260710_175328.csv`.
- Rows: 14,151 data rows plus one header; bytes: 334,775.
- Columns are exactly `id,tvt`; all IDs are unique and in exact sample-submission order.
- Missing IDs, extra IDs, NaN values, infinite values, malformed IDs, and out-of-range row indices are all zero.
- All submission IDs map to hidden test rows. Per-well rows are 3,836 / 6,014 / 4,301 and exactly exhaust each well's hidden suffix.
- Python `csv`, pandas, raw-byte, raw-well index, three-process stability, and golden-file checks all passed: 28/28 checks, 0 failures.
- Final SHA-256: `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec`.
- The timestamped deliverable is byte-identical to the public kernel golden `submission.csv`.
- Human-readable audit: `submissions/submission_audit_20260710_175328.md`.
- Machine-readable audit: `submissions/submission_audit_20260710_175328.json`.
- Kaggle upload was intentionally not performed.

### Current Review Gate

All five stages are complete. The exact public 7.x submission is packaged and audited; only an explicit Kaggle upload action remains outside this plan.

## Decision Rules

- If public artifacts are downloadable, replay them before retraining.
- If only `koolbox` is unavailable, reconstruct the smallest compatible `Trainer` only after inspecting its real interface.
- If pretrained artifacts are unavailable, retrain from the public parameters and record the deviation.
- If Aevion cannot be reproduced because required private state is absent, switch to `rogii-lb-7-201` and preserve the failure evidence.
- Do not advance to the next stage without explicit user approval.

## Change Log

| Date | Change | Reason |
|---|---|---|
| 2026-07-10 | Completed S5 with a timestamped byte-identical submission and 28/28 passing checks | Schema, ID order, hidden-row mapping, finite values, stability, and golden SHA all passed |
| 2026-07-10 | Completed three-process stochastic audit and started S5 without a review pause | User explicitly requested direct continuation; every final run is byte-identical to golden |
| 2026-07-10 | Completed real Fleongg inference and cells 35-39; reproduced the public final file byte-for-byte after LF normalization | Stochastic intermediate predictions are fully overwritten by validated physical and same-ID recovery layers |
| 2026-07-10 | Completed output-equivalent selector/physical/SP45 replay and paused before Fleongg | Every output row uses the physical branch; the remaining SP45 deviation is bounded to PF realization noise |
| 2026-07-10 | Completed S4 Ridge PP replay at OOF RMSE 10.366160; paused before selector replay | The PP gain is real but small, while repeated test PF realizations still differ materially |
| 2026-07-10 | Completed S4 golden-output recovery; started Ridge postprocessing replay | All public output candidates and audits were recovered and independently checked |
| 2026-07-10 | Started S4 public postprocessing replay and stability validation | User approved continuation after the S3 review |
| 2026-07-10 | Completed S3 with exact overall OOF replay and Ridge RMSE 10.412897; added PF stochasticity as the first S4 risk | Two valid public-order test runs produced materially different PF-derived model predictions |
| 2026-07-10 | Added exact test-regeneration gate before model replay | PF feature values depend on RNG state, so public execution order must be reproduced before inference |
| 2026-07-10 | Started S3 model replay and Ridge stack | User approved continuation after S2 review |
| 2026-07-10 | Completed S2 after public train recovery; changed S3 from retraining to exact model replay | Public table passed the 3,783,989-row contract and all five Trainer artifacts are available |
| 2026-07-10 | Completed the 483-well local build but added public train-table recovery | Local output was structurally valid but 1,423,775 rows short of the pretrained OOF contract |
| 2026-07-10 | Passed S2 small-batch gate; started 121-part full build | Four train wells and all three test wells passed schema, ID and finite-value audits |
| 2026-07-10 | Passed S2 one-well gate after generating a real Python module for Numba | Dynamic notebook execution failed because `cache=True` requires a source-file locator |
| 2026-07-10 | Started S2; changed the full train build to four-well Parquet partitions | Only about 9.8 GB RAM was free, making an all-at-once 3.78M x 195 DataFrame unsafe |
| 2026-07-10 | Completed S1; recovered all eight public models; added JSON audit; changed S2 to three gated runs | External artifacts were available, while the 7.39 GB train table can be rebuilt locally |
| 2026-07-10 | Created staged execution plan; marked S1 in progress | Begin audit-gated public 7.x replication |
