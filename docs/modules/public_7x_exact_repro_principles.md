# Public 7.x Exact Repro Principles

## Responsibility

The public 7.x exact-repro scripts separate exact public artifact reproduction from local fixed-CV diagnostics. They may inspect public source code and frozen OOF artifacts, but they should not invent unrestricted ensemble tweaks or generate Kaggle submission packages while running diagnostics.

## Invariants

- Strong Candidate Reference V1 remains the baseline for this recovery branch: RMSE `12.393716111365437`.
- Formation oracle labels are diagnostic and threshold-search labels only. They must not become validation/test inference features.
- Fold-local gates may use training folds to estimate thresholds or suffix win rates, then apply those choices to the held-out fold.
- Validation targets may be used for scoring and oracle localization reports, not for validation-fold feature construction.
- Raw formation/ruler predictions are unsafe as direct global predictions. They must be clipped, projected, gated, or overwritten only under source-grounded and fold-safe rules.
- Exact public reproduction remains required for Aevion/rogii/sp45-fleongg behavior that depends on `/kaggle/input`, koolbox, joblib bundles, or precomputed projection/overwrite artifacts.
- sp45-fleongg blend inputs must be the exact public/intermediate submissions named by the source. S6, Triple-Signal, Strong Candidate, or other local OOF predictions are not valid substitutes for `sp45_projection_submission.csv`, fleongg `submission.csv`, or guarded overwrite artifacts.
- AeroRidge exact inference must not be approximated with local S6, Triple-Signal, Strong Candidate, or public blend submissions. If the full public bundle is artifact-blocked, only source-visible raw-data ridge-plane/ruler logic may be transplanted into fixed CV.
- AeroRidge local reconstruction may use Selector Projection Reference V1 only as a comparison/fallback baseline for OOF projection candidates. It must not present that fallback as standalone AeroRidge test inference, because no allowed test reference substitute exists.
- DWT local waveform reconstruction may use validation-well raw GR, typewell GR/TVT, and validation-well `TVT_input` prefix calibration, because those are inference-available. Hidden validation target TVT is scoring-only. A tiny OOF gain with residual correlation above `0.98` is shadow-only even when the oracle-with-reference diagnostic is strong.

## Current Findings

Formation/ruler has strong localized oracle value but weak direct prediction value. In V1, raw formation RMSE is `44.04325798216205`, row-wise oracle RMSE is `9.845394231500547`, and the best deterministic selector candidate reaches RMSE `12.312890344479419`.

The best local deterministic result improves the frozen baseline by `0.08082576688601861`, so it is evidence of usable signal but does not satisfy the stronger requested continuation thresholds. Further formation/ruler work should be limited to clearer public source-grounded projection/overwrite recovery or a very small fold-safe selector pilot.

V2 freezes `S6_conf_weighted_projection` as Selector Projection Reference V1. The narrow learned selector pilot did not improve it: `L0_S6_reference` remains best at RMSE `12.312890344479419`, while `L3_lightgbm_row_P2` is the strongest non-reference learned candidate at `12.343238182957567`. The selector gap is not absence of oracle signal; it is failure to isolate that signal with safe local features. V2 therefore classifies the path as `exact_public_repro_required` unless a clearer public overwrite/projection block can be reimplemented without external artifacts.

Multi-Public Reproduction V1 moves the main effort away from local selector tuning and toward exact reproduction of multiple public high-score pipelines. Current OOF ensembling can use only three highly correlated local/public-derived predictions: Selector Projection Reference V1, Triple-Signal standalone, and Strong Candidate Reference V1. The equal-weight OOF blend improves to `12.25635356895602`, but this is not enough to meet the requested continuation gates because available prediction correlation is still `0.9999773047601931` at minimum and catastrophic-tail mean worsens. The correct next step is to resolve artifacts for additional public models, starting with Aevion LB 7.159, not to tune the local blend family.

Family Discovery V1 makes that stop explicit. E1 is a shadow smoke test only. The current three OOF predictions are same-family and too correlated for formal stacking or weight tuning. A model enters formal ensemble consideration only if it has meaningful OOF improvement, low residual correlation, catastrophic-tail improvement, a different family id, or high-quality test-only public LB with sane distribution. Non-family OOF reproduction has highest priority; test-only public models remain final-submission blend candidates only.

Aevion V1 confirms that exact public reproduction cannot proceed by local stubbing. `koolbox` may be stubbed only to prove import boundaries, not for exact inference, because `Trainer` wraps core model logic. Missing model bundles and submission/projection artifacts block both test prediction and OOF. Local raw CSVs can support raw reconstruction experiments, but they cannot replace pretrained public artifacts or submission-only projection inputs. The safe decision is `kaggle_environment_required` and fallback to sp45-fleongg unless the Aevion Kaggle input bundle is acquired.

sp45-fleongg V1 confirms that the source is a public submission-blend/projection path, but it is not locally reproducible without exact public/intermediate submissions. The required inputs include `sp45_projection_submission.csv`, fleongg `submission.csv`, `fleongg_pretrained_submission.csv`, `submission_sp45_fleongg_w0.55.csv`, and guarded override inputs, plus artifact-bound `koolbox`/model-bundle sections embedded in the same source. No sp45 test prediction or OOF is generated, and test-only public blends cannot be used for CV weight learning. The safe decision is `switch_to_aeroridge`, because AeroRidge is the next likely non-family ridge-plane/ruler candidate.

AeroRidge V1 confirms that exact source import/path smoke is lighter than Aevion/sp45: compile passes, no hard import dependency blocks execution, and optional TabICL/display/JIT branches are not treated like `koolbox`. Exact full inference is still blocked by Kaggle mounts, model/cache artifacts, TabICL contexts/manifests, and external blend submissions. The useful next path is not to keep forcing exact artifacts locally; it is to transplant only the raw-data ridge-plane/ruler pieces (`FormationPlaneKNN`, formation-plane TVT formula, confidence/gate, and slope/clipping guards) into fold-local fixed CV. That transplant must fit formation imputers using train-fold wells only and compare against Selector Projection Reference V1 before any ensemble admission.

AeroRidge Local Reconstruction V1 successfully ports the raw-data ridge-plane/ruler component and passes leakage checks, but direct candidates do not beat Selector Projection Reference V1. The best non-reference candidate is `R4_alpha0.05_cap5` at RMSE `12.317083712056483`, with residual correlation `0.9998347550576402`; it is not a direct standalone improvement and it does not beat the shadow E1 smoke. The important finding is the oracle-with-reference RMSE `10.24556611654395`: the source-derived ridge-plane signal is real but needs better fold-safe selector/gating before it can become a useful prediction. V1 is therefore an `ensemble_candidate` only through the oracle/diversity gate, not a test prediction path.

AeroRidge Gate / Selector V1 tests that selector hypothesis and fails to exploit the oracle with the available inference-safe features. The candidate-set row-wise oracle reaches RMSE `10.074426403875307`, and `R4_alpha0.05_cap5` wins about 46% of rows/segments/wells, but deterministic suffix/disagreement gates and narrow learned row gates all fail to beat the S6 reference. The best non-reference deterministic gate is only `12.312933744939675`; the best non-reference learned gate is `12.312957712990983`. This should be treated as `selector_failed_oracle_unexploited`, not as ensemble progress. Since no formal gate passes, no test prediction is generated and the next non-family route should switch to DWT-based 9.251.

DWT-based 9.251 V1 confirms the public source has a distinct waveform/DTW family, but exact public inference is blocked by Kaggle/cache/model/submission artifacts. The local downsampled Sakoe-Chiba reconstruction passes leakage audit and produces a small best OOF gain: `W3_alpha0.05_cap10` reaches RMSE `12.303905519096247` versus Selector Projection Reference V1 `12.312890344479419`. It does not beat shadow E1 (`12.25635356895602`), residual correlation with S6 is still `0.9999474764787215`, and tail gates fail. Oracle-with-reference RMSE is strong at `10.034461556453965`, so the signal is real but not directly formal-ensemble-ready. Classification is `shadow_only_minor_gain`; no DWT test prediction is generated.

## Verification

Use the focused recovery command:

```powershell
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_public_selector_projection_recovery_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_public_selector_projection_recovery_v2.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_multi_public_repro_ensemble_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_public_model_family_discovery_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_aevion_exact_reproduction_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_sp45_fleongg_exact_reproduction_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_aeroridge_exact_reproduction_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_aeroridge_local_reconstruction_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_aeroridge_gate_selector_v1.py
& ".\.venv\Scripts\python.exe" scripts\public_7x_exact_repro\run_dwt_based_reconstruction_v1.py
```

Use compile verification after script edits:

```powershell
& ".\.venv\Scripts\python.exe" -m compileall scripts\public_7x_exact_repro
```
