# Public 7.x Exact Repro Implementation

This module contains the local runners that inspect public 7.x notebook sources and convert them into fixed-CV diagnostics without generating submissions, zips, raw data exports, or model bundles.

## Selector / Projection Recovery V1

- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:21`: `BASELINE_RMSE` pins Strong Candidate Reference V1 at `12.393716111365437`.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:22`: `N_SUFFIX_BINS` defines the 20 within-well suffix bins used as the shared segment/suffix axis.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:50`: `md_table` renders reports without optional `tabulate`.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:66`: `parse_args` wires the frozen `runs/public_7x_nextstep` artifacts and public source directories.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:84`: `load_predictions` merges formation/ridge-plane full-CV predictions with Triple-Signal fold metadata and computes row-level diagnostic errors.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:101`: `add_position_features` adds within-well suffix fraction, suffix bin, and segment id.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:116`: `score_prediction` computes overall, per-well, catastrophic-well, usage, and residual-correlation metrics.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:158`: `aggregate_win_labels` builds diagnostic segment and well oracle labels from target-derived errors.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:174`: `write_localization` writes `formation_oracle_localization_v1.csv` and its report.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:308`: `write_source_map` scans public source blocks into `public_selector_projection_source_map_v1.csv`.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:350`: `fold_suffix_rates` estimates suffix win rates from training folds only.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:355`: `choose_fold_threshold` selects deterministic thresholds on training folds only.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:373`: `evaluate_projection_candidates` scores P0-P4 projection-safe formation variants.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:435`: `evaluate_selector_candidates` scores S0-S7 deterministic selector/projection variants.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:531`: `write_exact_repro_checkpoint` refreshes v3 exact-repro status/artifact tables and notes.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:560`: `write_final_report` writes the final ten-answer recovery report.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v1.py:612`: `main` runs localization, source mapping, projection scoring, selector scoring, v3 checkpointing, and final reporting.

## Outputs

- `runs/public_7x_nextstep/formation_oracle_localization_v1.csv`
- `runs/public_7x_nextstep/formation_oracle_localization_v1_report.md`
- `runs/public_7x_nextstep/public_selector_projection_source_map_v1.csv`
- `runs/public_7x_nextstep/projection_safe_formation_v1_scores.csv`
- `runs/public_7x_nextstep/projection_safe_formation_v1_predictions.parquet`
- `runs/public_7x_nextstep/projection_safe_formation_v1_report.md`
- `runs/public_7x_nextstep/selector_projection_v1_scores.csv`
- `runs/public_7x_nextstep/selector_projection_v1_predictions.parquet`
- `runs/public_7x_nextstep/selector_projection_v1_report.md`
- `runs/public_7x_nextstep/public_7x_exact_repro_status_v3.csv`
- `runs/public_7x_nextstep/public_7x_required_artifacts_v3.csv`
- `docs/public_7x/public_7x_exact_repro_notes_v3.md`
- `runs/public_7x_nextstep/public_selector_projection_recovery_v1_report.md`

## Selector / Projection Recovery V2

- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:31`: `STRONG_RMSE` pins the previous Strong Candidate Reference V1 baseline.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:32`: `SELECTOR_REFERENCE_RMSE` pins Selector Projection Reference V1 at `12.312890344479419`.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:41`: `parse_args` wires V1 selector, projection, formation, Triple-Signal, and public-source inputs.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:61`: `add_position_features` recreates suffix bins, segment ids, and segment lengths.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:75`: `load_base` builds the V2 working frame with Strong, S6, P2, raw formation, fold, and safe selector features.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:105`: `freeze_reference` writes Selector Projection Reference V1 score/config/report files.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:150`: `well_rmse` computes per-well RMSE columns for diagnostics and scoring.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:157`: `score_candidate` scores learned selector candidates against Selector Projection Reference V1.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:217`: `write_failure_analysis` writes binned selector failure diagnostics and well-level miss tables.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:292`: `feature_frame` builds the inference-safe learned-selector feature matrix.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:311`: `choose_threshold` selects probability thresholds from training folds only.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:323`: `fit_predict_oof` trains fold-local logistic or shallow LightGBM selectors and emits OOF predictions.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:378`: `evaluate_learned_selectors` scores L0-L5 learned selector candidates and writes learned-selector outputs.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:463`: `write_public_logic_v2` extracts public overwrite/projection logic blocks into CSV and docs.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:528`: `write_final_report` writes the final V2 decision report.
- `scripts/public_7x_exact_repro/run_public_selector_projection_recovery_v2.py:565`: `main` runs freeze, failure analysis, learned selector, public logic extraction, and final reporting.

## V2 Outputs

- `runs/public_7x_nextstep/selector_projection_reference_v1_scores.csv`
- `runs/public_7x_nextstep/selector_projection_reference_v1_config.json`
- `runs/public_7x_nextstep/selector_projection_reference_v1_report.md`
- `runs/public_7x_nextstep/selector_failure_analysis_v1.csv`
- `runs/public_7x_nextstep/selector_failure_analysis_v1_report.md`
- `runs/public_7x_nextstep/learned_selector_v1_scores.csv`
- `runs/public_7x_nextstep/learned_selector_v1_predictions.parquet`
- `runs/public_7x_nextstep/learned_selector_v1_report.md`
- `runs/public_7x_nextstep/public_overwrite_projection_logic_v2.csv`
- `docs/public_7x/public_overwrite_projection_logic_v2.md`
- `runs/public_7x_nextstep/public_selector_projection_recovery_v2_report.md`

## Multi-Public Reproduction / Ensemble V1

- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:27`: `CURRENT_BEST_NAME` and `CURRENT_BEST_RMSE` define Selector Projection Reference V1 as the comparison baseline.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:32`: `CONTRACT_PATH` points to the unified prediction contract YAML.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:36`: `PUBLIC_MODELS` lists the high-score public pipelines and reproduction priority order.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:104`: `parse_args` wires public sources, V3 exact-repro status/artifact tables, and existing OOF prediction files.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:124`: `find_source` resolves a public source from `public_sources/` or the triage source cache.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:138`: `source_blockers` scans source text for dependency/artifact blockers.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:154`: `write_contract` writes `configs/public_model_prediction_contract_v1.yaml` and its documentation.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:201`: `build_inventory` writes the public model reproduction tier inventory.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:248`: `write_repro_queue` creates per-model script/config/run queue scaffolds and blocker reports.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:328`: `load_oof_models` loads aligned Selector Projection, Triple-Signal, and Strong Candidate OOF predictions.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:359`: `score_ensemble` computes OOF ensemble metrics against the current best.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:378`: `optimize_weights` fits nonnegative sum-to-one blend weights.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:393`: `rank_blend` builds the rank/percentile blend candidate.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:403`: `run_oof_ensemble` evaluates E0-E4 and writes score, weight, prediction, and report outputs.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:465`: `write_prediction_registry` records available OOF predictions.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:496`: `write_test_only_registry` records generated test-only predictions when available.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:535`: `write_final_report` answers the multi-public reproduction focus questions.
- `scripts/public_7x_exact_repro/run_multi_public_repro_ensemble_v1.py:581`: `main` runs contract, inventory, queue, ensemble, registry, and report generation.

## Multi-Public V1 Outputs

- `configs/public_model_prediction_contract_v1.yaml`
- `docs/public_7x/public_model_prediction_contract_v1.md`
- `runs/public_7x_nextstep/public_model_reproduction_inventory_v1.csv`
- `configs/public_model_repro/*.yaml`
- `scripts/public_model_repro/<model_slug>/README.md`
- `runs/public_model_repro/<model_slug>/*_repro_status.csv`
- `runs/public_model_repro/<model_slug>/*_artifact_map.csv`
- `runs/public_model_repro/<model_slug>/*_repro_report.md`
- `runs/public_7x_nextstep/public_prediction_registry_v1.csv`
- `runs/public_7x_nextstep/public_model_ensemble_v1_scores.csv`
- `runs/public_7x_nextstep/public_model_ensemble_v1_weights.csv`
- `runs/public_7x_nextstep/public_model_ensemble_v1_predictions.parquet`
- `runs/public_7x_nextstep/public_model_ensemble_v1_report.md`
- `runs/public_7x_nextstep/test_only_public_submission_registry_v1.csv`
- `runs/public_7x_nextstep/multi_public_reproduction_ensemble_v1_report.md`

## Public Model Family Discovery V1

- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:19`: `CURRENT_BEST_RMSE` pins Selector Projection Reference V1 as the local best.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:20`: `SHADOW_E1_RMSE` records the same-family E1 smoke result without promoting it to mainline.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:21`: `CURRENT_MIN_CORR` records the near-perfect current OOF correlation.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:24`: `parse_args` wires family-discovery inputs and optional maps.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:51`: `find_source` resolves sources from local public source directories.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:64`: `family_for` assigns model families with explicit overrides for known public pipelines.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:89`: `core_components` summarizes source-level component signals.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:103`: `build_taxonomy` writes `public_model_family_taxonomy_v1.csv`.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:166`: `build_priority` selects one reproduction representative per family.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:198`: `artifact_resolution` writes family-level blocker and shortest-path diagnostics.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:226`: `write_diversity_criteria` writes formal ensemble admission criteria.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:249`: `write_next_target` chooses the next exact reproduction target.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:267`: `write_stop_note` freezes the decision to stop current same-family ensemble expansion.
- `scripts/public_7x_exact_repro/run_public_model_family_discovery_v1.py:279`: `main` runs taxonomy, priority, artifact-resolution, criteria, target, and stop-note generation.

## Family Discovery Outputs

- `runs/public_7x_nextstep/public_model_family_taxonomy_v1.csv`
- `runs/public_7x_nextstep/nonfamily_reproduction_priority_v1.csv`
- `runs/public_7x_nextstep/family_artifact_resolution_v1.csv`
- `docs/public_7x/prediction_diversity_criteria_v1.md`
- `runs/public_7x_nextstep/next_exact_reproduction_target_v1.md`
- `runs/public_7x_nextstep/current_ensemble_expansion_stop_note.md`

## Aevion Exact Reproduction V1

- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:22`: `MODEL_NAME` pins the Aevion prediction-contract model name.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:28`: `parse_args` wires Aevion source paths, raw path config, registry, and taxonomy inputs.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:60`: `import_names` extracts import statements for dependency resolution.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:91`: `purpose_for` classifies execution blocks.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:116`: `required_imports_for` detects module dependencies per block.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:133`: `required_artifacts_for` extracts Kaggle paths, model bundles, and submission artifacts.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:155`: `can_run_locally` marks local execution blockers for a source snippet.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:172`: `build_execution_map` writes `aevion_execution_map_v1.csv`.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:269`: `build_artifact_resolver` writes `aevion_artifact_resolver_v1.csv`.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:330`: `build_dependency_resolver` writes dependency CSV and the koolbox resolution doc.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:371`: `import_smoke` performs compile/dependency/path/artifact dry-run checks and writes smoke outputs.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:412`: `inference_and_oof` records that inference and OOF are blocked until artifacts resolve.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:453`: `update_registry` writes `public_prediction_registry_v2.csv` without adding fake Aevion predictions.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:472`: `write_decision` writes the Aevion report, stop-and-switch note, and sp45 prompt draft.
- `scripts/public_7x_exact_repro/run_aevion_exact_reproduction_v1.py:512`: `main` runs execution mapping, artifact/dependency resolution, smoke, feasibility, registry, and decision reporting.

## Aevion V1 Outputs

- `runs/public_7x_nextstep/aevion_execution_map_v1.csv`
- `runs/public_7x_nextstep/aevion_artifact_resolver_v1.csv`
- `runs/public_7x_nextstep/aevion_dependency_resolver_v1.csv`
- `docs/public_7x/aevion_koolbox_resolution_v1.md`
- `runs/public_7x_nextstep/aevion_import_smoke_v1_status.csv`
- `runs/public_7x_nextstep/aevion_import_smoke_v1_report.md`
- `runs/public_7x_nextstep/aevion_inference_smoke_v1_status.csv`
- `runs/public_7x_nextstep/aevion_inference_smoke_v1_report.md`
- `runs/public_7x_nextstep/aevion_oof_feasibility_v1.csv`
- `runs/public_7x_nextstep/public_prediction_registry_v2.csv`
- `runs/public_7x_nextstep/aevion_exact_reproduction_v1_report.md`
- `runs/public_7x_nextstep/aevion_stop_and_switch_note.md`
- `runs/public_7x_nextstep/sp45_fleongg_next_prompt.md`

## sp45-fleongg Exact Reproduction V1

- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:21`: `MODEL_NAME` pins the sp45-fleongg prediction-contract model name.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:26`: `parse_args` wires the public source, raw path config, and registry inputs.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:53`: `import_names` extracts source imports for dependency resolution.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:65`: `required_imports` detects block-level imports.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:83`: `required_artifacts` extracts Kaggle paths, model bundles, and public/intermediate submission inputs.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:110`: `purpose` classifies source blocks into import, model, projection, final blend, and guarded overwrite purposes.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:133`: `can_run` marks exact local execution blockers instead of proxy-filling missing artifacts.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:150`: `build_execution_map` writes `sp45_execution_map_v1.csv`.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:243`: `build_artifacts` writes `sp45_artifact_resolver_v1.csv`.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:291`: `dependency_resolver` writes `sp45_dependency_resolver_v1.csv`.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:316`: `smoke` performs compile, dependency, raw-path, artifact, and stop-before-blend checks.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:337`: `exact_blend_and_oof` records that exact test prediction and OOF are blocked until public blend inputs are available.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:369`: `update_registry` carries the registry forward without adding fake sp45 predictions.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:375`: `component_diversity` classifies unavailable sp45/fleongg/overwrite components for diversity auditing.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:416`: `decision_report` writes the final classification, stop note, and AeroRidge prompt.
- `scripts/public_7x_exact_repro/run_sp45_fleongg_exact_reproduction_v1.py:449`: `main` runs mapping, dependency/artifact resolution, smoke checks, feasibility reports, registry carry-forward, and decision reporting.

## sp45-fleongg V1 Outputs

- `runs/public_7x_nextstep/sp45_execution_map_v1.csv`
- `runs/public_7x_nextstep/sp45_artifact_resolver_v1.csv`
- `runs/public_7x_nextstep/sp45_dependency_resolver_v1.csv`
- `runs/public_7x_nextstep/sp45_import_smoke_v1_status.csv`
- `runs/public_7x_nextstep/sp45_import_smoke_v1_report.md`
- `runs/public_7x_nextstep/sp45_exact_blend_smoke_v1_status.csv`
- `runs/public_7x_nextstep/sp45_exact_blend_smoke_v1_report.md`
- `runs/public_7x_nextstep/sp45_oof_feasibility_v1.csv`
- `runs/public_7x_nextstep/public_prediction_registry_v3.csv`
- `runs/public_7x_nextstep/sp45_component_diversity_v1.csv`
- `runs/public_7x_nextstep/sp45_component_diversity_v1_report.md`
- `runs/public_7x_nextstep/sp45_fleongg_exact_reproduction_v1_report.md`
- `runs/public_7x_nextstep/sp45_stop_and_switch_note.md`
- `runs/public_7x_nextstep/aeroridge_next_prompt.md`

## AeroRidge Exact Reproduction V1

- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:22`: `MODEL_NAME` pins the AeroRidge prediction-contract model name.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:27`: `parse_args` wires source roots, raw path config, taxonomy, and registry inputs.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:50`: `strip_notebook_magic` guards compile smoke against notebook shell/magic syntax.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:61`: `candidate_sources` lists local public and triage-cache source candidates.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:70`: `source_discovery` writes `aeroridge_source_discovery_v1.csv`.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:112`: `select_source` chooses the primary AeroRidge source.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:120`: `import_names` extracts import statements for dependency resolution.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:132`: `required_imports` classifies block-level dependencies.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:151`: `required_artifacts` extracts Kaggle paths, model/cache bundles, raw CSVs, and submission artifacts.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:199`: `block_purpose` labels path, model, ridge-plane, submission, projection, and clipping blocks.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:237`: `local_run_gate` prevents exact execution when artifacts/model/submission gates remain unresolved.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:263`: `ast_blocks` maps source functions/classes into the execution map.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:347`: `top_level_blocks` maps source-level reads, writes, blends, and model artifacts.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:398`: `build_execution_map` writes `aeroridge_execution_map_v1.csv`.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:426`: `build_artifact_resolver` writes `aeroridge_artifact_resolver_v1.csv`.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:479`: `dependency_resolver` writes dependency status and treats TabICL as optional/artifact-bound, not a hard import blocker.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:520`: `smoke` writes compile/import/path/artifact dry-run smoke outputs.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:558`: `exact_inference_smoke` records that exact test prediction is blocked and no fake parquet is written.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:585`: `oof_feasibility` separates full public-bundle OOF from raw ridge-plane/ruler fixed-CV feasibility.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:610`: `transplant_feasibility` classifies transplantable ridge-plane/ruler components.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:656`: `local_reconstruction_prompt` writes the next prompt when exact inference is blocked but transplant is feasible.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:680`: `update_registry` carries the prediction registry forward without adding fake AeroRidge rows.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:687`: `decision_report` writes the final eleven-answer AeroRidge report.
- `scripts/public_7x_exact_repro/run_aeroridge_exact_reproduction_v1.py:747`: `main` runs discovery, mapping, resolver, smoke, feasibility, registry, and decision reporting.

## AeroRidge V1 Outputs

- `runs/public_7x_nextstep/aeroridge_source_discovery_v1.csv`
- `runs/public_7x_nextstep/aeroridge_execution_map_v1.csv`
- `runs/public_7x_nextstep/aeroridge_artifact_resolver_v1.csv`
- `runs/public_7x_nextstep/aeroridge_dependency_resolver_v1.csv`
- `runs/public_7x_nextstep/aeroridge_import_smoke_v1_status.csv`
- `runs/public_7x_nextstep/aeroridge_import_smoke_v1_report.md`
- `runs/public_7x_nextstep/aeroridge_exact_inference_smoke_v1_status.csv`
- `runs/public_7x_nextstep/aeroridge_exact_inference_smoke_v1_report.md`
- `runs/public_7x_nextstep/aeroridge_oof_feasibility_v1.csv`
- `runs/public_7x_nextstep/aeroridge_transplant_feasibility_v1.csv`
- `runs/public_7x_nextstep/aeroridge_transplant_feasibility_v1_report.md`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_next_prompt.md`
- `runs/public_7x_nextstep/public_prediction_registry_v4.csv`
- `runs/public_7x_nextstep/aeroridge_exact_reproduction_v1_report.md`

## AeroRidge Local Reconstruction V1

- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:36`: `MODEL_NAME` pins the locally reconstructed AeroRidge component name.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:48`: `FoldBuildStats` records per-fold train/valid/reference/fallback counts.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:60`: `parse_args` wires raw paths, fixed folds, selector reference OOF, Triple-Signal OOF, source, and registry inputs.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:82`: `rmse` computes finite-row RMSE.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:89`: `residual_corr` computes residual correlation against reference models.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:106`: `source_line_map` extracts source line ranges for component mapping.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:116`: `component_extraction` writes `aeroridge_component_extraction_v1.csv`.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:151`: `load_inputs` loads fixed folds, Selector Projection Reference V1 OOF, and raw path config.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:162`: `FormationPlaneKNN` ports the AeroRidge train-well formation-plane imputer.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:242`: `slope_bounds_for_wells` estimates train-fold slope bounds only from training wells.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:264`: `slope_clip_by_well` applies a causal slope guard within each well.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:288`: `build_well_predictions` builds validation hidden-suffix ridge-plane predictions from raw prefix and train-fold plane references.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:341`: `build_fold_artifacts` creates fold-local imputer artifacts and writes `aeroridge_local_reconstruction_v1_fold_artifacts.csv`.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:391`: `segment_median_projection` builds segment-smoothed correction candidates.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:399`: `candidate_predictions` generates R0-R8 OOF candidate predictions.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:438`: `score_candidates` writes scores and diagnostics, including tail, residual-correlation, oracle, suffix, confidence, disagreement, and failure-mode views.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:508`: `write_predictions_parquet` writes selected OOF candidates in prediction-contract format.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:542`: `leakage_audit` writes CSV/Markdown inference-safety checks.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:559`: `diversity_decision` applies formal ensemble admission gates to the best non-reference reconstruction candidate.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:597`: `maybe_test_prediction` carries `public_prediction_registry_v5.csv` forward without adding a test row.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:606`: `final_reports` writes the reconstruction and final decision reports.
- `scripts/public_7x_exact_repro/run_aeroridge_local_reconstruction_v1.py:656`: `main` runs component extraction, fold-local reconstruction, scoring, parquet writing, leakage audit, diversity decision, and final reporting.

## AeroRidge Local Reconstruction V1 Outputs

- `runs/public_7x_nextstep/aeroridge_component_extraction_v1.csv`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_fold_artifacts.csv`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_predictions.parquet`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_scores.csv`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_diagnostics.csv`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_report.md`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_leakage_audit.csv`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_leakage_audit.md`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_diversity_decision.csv`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_diversity_decision.md`
- `runs/public_7x_nextstep/public_prediction_registry_v5.csv`
- `runs/public_7x_nextstep/aeroridge_local_reconstruction_v1_final_report.md`

## AeroRidge Gate Selector V1

- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:35`: `MODEL_NAME` pins the gate-selector model name.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:46`: `parse_args` wires local reconstruction predictions/scores/diagnostics, registry, and output paths.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:72`: `read_candidate` reads one candidate slice from the reconstruction OOF parquet.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:77`: `load_wide_predictions` builds the wide candidate matrix aligned by row id.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:90`: `add_gate_features` derives inference-safe gate features from candidate predictions and row metadata.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:109`: `score_prediction` computes RMSE, well, tail, usage, residual-correlation, and oracle-gap metrics.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:141`: `oracle_localization` writes `aeroridge_oracle_localization_v1.csv` and report.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:181`: `feature_audit` writes the allowed/forbidden gate feature audit.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:204`: `suffix_win_rate` computes fold-local training win rates for suffix-bin gates.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:213`: `deterministic_gates` builds G0-G8 deterministic gates with fold-local thresholds.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:269`: `learned_gates` runs the narrow logistic, ridge-classifier, shallow LightGBM, and hybrid gate pilots.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:310`: `score_gate_set` scores deterministic or learned gates.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:317`: `write_gate_parquet` writes selected gate OOF predictions in prediction-contract format.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:349`: `leakage_audit` writes gate-level leakage checks.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:365`: `diversity_decision` applies formal continuation gates.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:388`: `carry_registry` writes `public_prediction_registry_v6.csv` without adding fake AeroRidge rows.
- `scripts/public_7x_exact_repro/run_aeroridge_gate_selector_v1.py:393`: `main` runs localization, feature audit, deterministic gates, learned gates, leakage audit, diversity decision, registry carry-forward, and final reporting.

## AeroRidge Gate Selector V1 Outputs

- `runs/public_7x_nextstep/aeroridge_oracle_localization_v1.csv`
- `runs/public_7x_nextstep/aeroridge_oracle_localization_v1_report.md`
- `runs/public_7x_nextstep/aeroridge_gate_feature_audit_v1.csv`
- `runs/public_7x_nextstep/aeroridge_gate_v1_scores.csv`
- `runs/public_7x_nextstep/aeroridge_gate_v1_predictions.parquet`
- `runs/public_7x_nextstep/aeroridge_gate_v1_report.md`
- `runs/public_7x_nextstep/aeroridge_learned_gate_v1_scores.csv`
- `runs/public_7x_nextstep/aeroridge_learned_gate_v1_predictions.parquet`
- `runs/public_7x_nextstep/aeroridge_learned_gate_v1_report.md`
- `runs/public_7x_nextstep/aeroridge_gate_v1_leakage_audit.csv`
- `runs/public_7x_nextstep/aeroridge_gate_v1_leakage_audit.md`
- `runs/public_7x_nextstep/aeroridge_gate_v1_diversity_decision.csv`
- `runs/public_7x_nextstep/aeroridge_gate_v1_diversity_decision.md`
- `runs/public_7x_nextstep/public_prediction_registry_v6.csv`
- `runs/public_7x_nextstep/aeroridge_gate_selector_v1_final_report.md`

## DWT-based Reconstruction V1

- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:31`: `MODEL_NAME` pins the local DWT waveform reconstruction prediction-contract name.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:40`: `WaveformResult` carries per-well DTW prior, nearest waveform prior, cost, confidence, fallback, and runtime metadata.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:54`: `parse_args` wires public source, raw path config, fixed folds, Selector Projection Reference V1, Triple-Signal OOF, taxonomy/priority/artifact inputs, and registry V6.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:120`: `source_discovery` writes `dwt_source_discovery_v1.csv`.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:164`: `build_dependency_resolver` writes `dwt_dependency_resolver_v1.csv`.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:205`: `build_execution_map` maps source-visible DWT/DTW/model/postprocess blocks into `dwt_execution_map_v1.csv`.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:225`: `build_artifact_resolver` writes exact artifact blockers into `dwt_artifact_resolver_v1.csv`.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:273`: `smoke` performs compile/import/path/artifact dry-run gates and writes `dwt_import_smoke_v1_status.csv` plus report.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:299`: `transplant_feasibility` classifies constrained DTW, Sakoe-Chiba, stochastic DTW, beam/path search, waveform misfit, lag/shift, confidence, and fallback components.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:355`: `dtw_sakoe_chiba` implements the low-cost pure-NumPy constrained DTW used for local OOF reconstruction.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:447`: `build_waveform_for_well` builds one validation well's raw GR/typewell DTW prior without reading hidden target values.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:493`: `build_local_waveform` traverses fixed folds and writes `dwt_local_reconstruction_v1_fold_artifacts.csv`.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:561`: `candidate_predictions` creates W0-W5 DWT projection candidates.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:595`: `score_candidates` writes OOF scores, tail metrics, residual correlations, and diagnostics.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:673`: `write_predictions` writes `dwt_local_reconstruction_v1_predictions.parquet` in the public prediction contract.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:705`: `leakage_audit` writes CSV/Markdown checks for target usage, row alignment, external submissions, and model bundles.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:722`: `diversity_decision` applies direct formal gates and the high-correlation small-gain shadow-only override.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:784`: `registry_update` carries V6 into `public_prediction_registry_v7.csv` without adding fake DWT test rows.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:790`: `final_report` writes the fourteen-answer DWT final report.
- `scripts/public_7x_exact_repro/run_dwt_based_reconstruction_v1.py:834`: `main` runs source audit, resolvers, smoke, feasibility, local waveform OOF, scoring, leakage audit, diversity decision, registry carry-forward, and final reporting.

## DWT-based Reconstruction V1 Outputs

- `runs/public_7x_nextstep/dwt_source_discovery_v1.csv`
- `runs/public_7x_nextstep/dwt_execution_map_v1.csv`
- `runs/public_7x_nextstep/dwt_artifact_resolver_v1.csv`
- `runs/public_7x_nextstep/dwt_dependency_resolver_v1.csv`
- `runs/public_7x_nextstep/dwt_import_smoke_v1_status.csv`
- `runs/public_7x_nextstep/dwt_import_smoke_v1_report.md`
- `runs/public_7x_nextstep/dwt_transplant_feasibility_v1.csv`
- `runs/public_7x_nextstep/dwt_transplant_feasibility_v1_report.md`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_fold_artifacts.csv`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_predictions.parquet`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_scores.csv`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_diagnostics.csv`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_report.md`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_leakage_audit.csv`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_leakage_audit.md`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_diversity_decision.csv`
- `runs/public_7x_nextstep/dwt_local_reconstruction_v1_diversity_decision.md`
- `runs/public_7x_nextstep/public_prediction_registry_v7.csv`
- `runs/public_7x_nextstep/dwt_based_reconstruction_v1_final_report.md`
