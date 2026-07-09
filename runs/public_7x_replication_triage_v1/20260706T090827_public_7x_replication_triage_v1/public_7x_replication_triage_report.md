# Public 7.x Pipeline Replication Triage V1

## Acquisition
source_name,accessible_status,local_source_path
ROGII Aevion LB 7.159 CPU/GPU Submit,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\aevionlabs__public-score-rogii-lb-7-159.py
rogii [lb: 7.201],source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\baidalinadilzhan__rogii-lb-7-201.py
"Fork the ruler, not the model",source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\georgymamarin__fork-the-ruler-not-the-model.py
ROGII DWT-based 9.251,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\nihilisticneuralnet__9-251-rogii-wellbore-geology-prediction-dwt-based.py
Target-Free Alignment for TVT,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\pilkwang__rogii-eda-target-free-alignment-for-tvt.py
Triple-Signal Beam Search + Dual PF + LightGBM,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\shinyanagai123__triple-signal-beam-search-dual-pf-lightgbm.py
Super Solution TOP3,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\romantamrazov__rogii-super-solution-lb-top-3.py
AeroRidge Engine,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\svanikkolli__aeroridge-engine-v3.py
h-blend v2,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\nina2025__rogii-h-blend-v2.py
sp45-fleongg blend,source_downloaded_via_public_api_pull,runs\public_7x_replication_triage_v1\20260706T090827_public_7x_replication_triage_v1\sources\pixiux__rogii-dual-pipeline-blend.py

## Code Evidence Highlights

- `ROGII Aevion LB 7.159` / `rogii [lb: 7.201]`: full pipelines with `run_particle_filter`, `run_pf_lik_ensemble_scales`, `beam_search`, `_beam_jit`, `multi_scale_ncc`, `FormationPlaneKNN`, `DenseANCCImputer`, LightGBM/CatBoost trainers, `ridge_test_preds`, selector variants, and final submission overwrite/projection logic.
- `Triple-Signal Beam Search + Dual PF + LightGBM`: compact 913-line script with explicit beam search, TVT particle filter, ANCC particle filter, spatial/dense ANCC imputers, feature construction, and full-data LightGBM training.
- `ROGII DWT-based 9.251`: downloaded code is DTW-heavy in practice: constrained Sakoe-Chiba DTW, stochastic DTW, beam paths, DTW features, LightGBM/CatBoost ensemble training.
- `Fork the ruler, not the model`: analysis notebook showing GR misfit can prefer the wrong depth and arguing that the error lives in datum/ruler localization rather than plain model capacity.

## Component Summary
source_name,public_lb_if_known,hidden_core_component,expected_rmse_gain_vs_our_pipeline,priority_rank,final_classification
ROGII Aevion LB 7.159 CPU/GPU Submit,7.159,beam search; particle filter; formation ruler; ridge/plane prior; NCC alignment; submission/model blend,very_high_if_exactly_replicated,1,immediate_partner_replication
rogii [lb: 7.201],7.201,beam search; particle filter; formation ruler; ridge/plane prior; NCC alignment; submission/model blend,very_high_if_exactly_replicated,2,immediate_partner_replication
"Fork the ruler, not the model",,NCC alignment,high,4,local_reimplementation_first
ROGII DWT-based 9.251,9.251,beam search; formation ruler; ridge/plane prior; DTW alignment; NCC alignment,high,8,local_reimplementation_first
Target-Free Alignment for TVT,8.0,beam search; particle filter; self-correlation TVT estimator; formation ruler; ridge/plane prior; DTW alignment,high,5,local_reimplementation_first
Triple-Signal Beam Search + Dual PF + LightGBM,,beam search; particle filter; ridge/plane prior; NCC alignment,high,3,local_reimplementation_first
Super Solution TOP3,,beam search; particle filter; formation ruler; ridge/plane prior; NCC alignment; submission/model blend,high,6,local_reimplementation_first
AeroRidge Engine,9.609,beam search; particle filter; self-correlation TVT estimator; formation ruler; ridge/plane prior; NCC alignment,high,7,local_reimplementation_first
h-blend v2,,beam search; particle filter; self-correlation TVT estimator; formation ruler; ridge/plane prior; NCC alignment,high,9,local_reimplementation_first
sp45-fleongg blend,7.5,beam search; particle filter; formation ruler; ridge/plane prior; NCC alignment; submission/model blend,very_high_if_exactly_replicated,10,immediate_partner_replication

## Smoke Status
source_name,selected_for_smoke,whether_original_code_runs,smoke_mode,static_compile_status,runtime_estimate,required_data_files,required_dependencies,failure_reason_if_failed
ROGII Aevion LB 7.159 CPU/GPU Submit,True,False,original_python_short_run_plus_static_source_scan,python_compile_ok_after_magic_strip,"unknown; likely minutes if inference-only, longer if bundled model/data reconstruction is required",/kaggle/input;read_csv;joblib.load;lightgbm;catboost;numba,catboost;glob;hashlib;joblib;json;koolbox;lightgbm;matplotlib;multiprocessing;numba;numpy;os;pandas;pathlib;scipy;seaborn;sklearn;subprocess;sys;time;warnings,actual original short-run fails before data loading without Kaggle input artifact: ModuleNotFoundError: No module named koolbox
rogii [lb: 7.201],True,False,original_python_short_run_plus_static_source_scan,python_compile_ok_after_magic_strip,"unknown; likely minutes if inference-only, longer if bundled model/data reconstruction is required",/kaggle/input;read_csv;joblib.load;lightgbm;catboost;numba,catboost;glob;hashlib;joblib;json;koolbox;lightgbm;matplotlib;multiprocessing;numba;numpy;os;pandas;pathlib;scipy;seaborn;sklearn;subprocess;sys;time;warnings,actual original short-run fails before data loading without Kaggle input artifact: ModuleNotFoundError: No module named koolbox

## CV Feasibility
source_name,can_generate_oof,can_use_our_fixed_folds,expected_time_to_local_cv,handoff_to_partner_recommended
ROGII Aevion LB 7.159 CPU/GPU Submit,True,False,1-2 days after component inputs are identified,True
rogii [lb: 7.201],True,False,1-2 days after component inputs are identified,True
Triple-Signal Beam Search + Dual PF + LightGBM,True,True,0.5-1 day,False
"Fork the ruler, not the model",True,True,0.5-1 day,False
Target-Free Alignment for TVT,True,True,0.5-1 day,False
Super Solution TOP3,True,False,1-2 days after component inputs are identified,False
AeroRidge Engine,True,True,0.5-1 day,False
ROGII DWT-based 9.251,True,True,0.5-1 day,False
h-blend v2,True,True,0.5-1 day,False
sp45-fleongg blend,True,False,1-2 days after component inputs are identified,True

## Decision
Prioritize exact public 7.x pipeline replication. Do not scale the local 13.50 ensemble family.
