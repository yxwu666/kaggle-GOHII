# RMSE7 Public Method Assimilation V1

Official local baseline: `13.500932268787553`.
OOF proxy used for row-level blend/correlation diagnostics: `dynamic_reference_v2`, RMSE `13.515787111706278`.

## Direction Summary
direction,best_overall_rmse,best_blend_improvement_vs_reference_proxy,diagnostic_oracle_rmse,residual_corr_with_reference_proxy,classification
target_free_geosteering_alignment,13.555385217482062,-0.039598105775784376,12.077392421257755,0.31983160555184476,stop
wavelet_dtw_alignment,13.51865071876911,-0.002863607062831619,11.847939694032723,0.8508339481695171,stop
domain_aware_geosteering_gbdt,13.507583780842197,0.008203330864080982,11.448962468454305,0.5389290976259141,medium_potential_needs_more_signal

## Final Classification

No direction meets the high-potential criteria. The current local feature/model framework still lacks a credible RMSE7 path; partner should prioritize public 7.x pipeline replication rather than scaling the existing 13.50 ensemble.

## Important Caveat

The public-method table is based on visible Kaggle metadata/search results and component-level inference where full notebook source was not available through the static page. The local pilots are method-validation probes, not final replicated 7.x systems.
