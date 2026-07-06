# Domain-Aware Geosteering Feature Model V1

Classification: `medium_potential_needs_more_signal`

This is a direct target LightGBM expert using domain-aware trajectory, ruler, typewell, self-correlation, and prediction-disagreement features. It is intentionally a low-cost sampled fixed-fold pilot, not a residual LightGBM or a large grid search.

## Scores
model,overall_rmse,well_mean_rmse,p90_well_rmse,p95_well_rmse,worst_well_rmse,top10_catastrophic_mean,reference_proxy_rmse,improvement_vs_reference_proxy,residual_corr_with_reference_proxy,reference_top10_mean,candidate_on_reference_top10_mean,reference_top10_improvement,diagnostic_oracle_rmse,improved_well_count,worsened_well_count,blend_weight
domain_geosteering_gbdt_v1,23.76665736682023,18.779442417551373,33.94152431099954,40.45488323395341,170.0937626543603,86.57329131796004,13.515787111706278,-10.250870255113952,0.5389290976259141,44.952836472993866,47.70985274849783,-2.7570162755039647,11.448962468454305,177.0,596.0,
domain_geosteering_gbdt_v1_blend_reference_proxy_w0.02,13.507583780842197,,,,,,13.515787111706278,0.008203330864080982,,,,,,,,0.02
domain_geosteering_gbdt_v1_blend_reference_proxy_w0.05,13.51755259332445,,,,,,13.515787111706278,-0.0017654816181718047,,,,,,,,0.05
domain_geosteering_gbdt_v1_blend_reference_proxy_w0.10,13.593321581920069,,,,,,13.515787111706278,-0.07753447021379145,,,,,,,,0.1
domain_geosteering_gbdt_v1_blend_reference_proxy_w0.20,13.960874923067099,,,,,,13.515787111706278,-0.4450878113608212,,,,,,,,0.2

## Top Feature Importance
feature,gain,split
last_known_tvt,314432375958.3805,352.0
typewell_tvt_max,104576838894.15938,158.6
prediction_incremental,74380607014.74297,470.6
baseline_0_last_known,60432803559.94063,48.8
prediction_a2,58673484517.25938,243.8
baseline_1_prefix_slope,56765025973.31797,74.2
baseline_5_blend_baseline,53311180286.859375,28.6
prediction_reference,38204458616.32188,384.8
baseline_2_prefix_robust_slope,37881364065.54297,93.0
lateral_structural_baseline,1614227261.7445312,39.8
baseline_4_gr_alignment_projection,530979471.0796875,6.4
baseline_3_typewell_projection,315329525.840625,6.8
typewell_tvt_min,176294424.921875,31.2
typewell_gr_std,24220658.04140625,52.4
alignment_best_corr,19078753.5984375,51.2
last_gr_minus_typewell,10793946.81875,60.0
a2_minus_incremental,5502801.73671875,32.0
trajectory_slope_proxy,5254754.31875,14.6
typewell_gr_mean,5242006.53671875,35.2
signed_drilling_azimuth,4972820.85859375,22.4
prefix_robust_slope,4838592.3796875,28.0
x_from_ps,4404868.28046875,24.2
prefix_tvt_range,3670172.7984375,25.2
prefix_slope,3275664.92578125,26.4
q3d_tortuosity_proxy,2725894.20234375,21.6
