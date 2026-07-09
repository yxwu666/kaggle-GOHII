# Wavelet-DTW Alignment Pilot V1

Classification: `stop`

Implemented a low-cost multi-scale GR proxy: raw GR, rolling low-frequency GR, mid/high details, NCC/lag confidence proxies, a deterministic direct candidate, and a fixed-fold Ridge direct target pilot.

## Scores
model,overall_rmse,well_mean_rmse,p90_well_rmse,p95_well_rmse,worst_well_rmse,top10_catastrophic_mean,reference_proxy_rmse,improvement_vs_reference_proxy,residual_corr_with_reference_proxy,reference_top10_mean,candidate_on_reference_top10_mean,reference_top10_improvement,diagnostic_oracle_rmse,improved_well_count,worsened_well_count,blend_weight
wavelet_alignment_direct_v1,75.96029952845774,73.85032842968236,93.50210192895246,98.9021151030862,142.01431459034566,119.36431148746053,13.515787111706278,-62.444512416751465,0.20167695791780343,44.952836472993866,92.16163240367945,-47.20879593068558,12.42625024451962,1.0,772.0,
wavelet_alignment_direct_v1_blend_reference_proxy_w0.02,13.587267765582821,,,,,,13.515787111706278,-0.07148065387654334,,,,,,,,0.02
wavelet_alignment_direct_v1_blend_reference_proxy_w0.05,13.997270117590988,,,,,,13.515787111706278,-0.4814830058847104,,,,,,,,0.05
wavelet_alignment_direct_v1_blend_reference_proxy_w0.10,15.400746881924183,,,,,,13.515787111706278,-1.8849597702179057,,,,,,,,0.1
wavelet_alignment_direct_v1_blend_reference_proxy_w0.20,20.09325670256225,,,,,,13.515787111706278,-6.577469590855973,,,,,,,,0.2
wavelet_alignment_ridge_v1,15.992929703913036,12.990064263576723,23.016111853347844,29.759211019275476,68.04465047022737,55.77142414039359,13.515787111706278,-2.477142592206759,0.8508339481695171,44.952836472993866,50.47081958192354,-5.517983108929677,11.847939694032723,234.0,539.0,
wavelet_alignment_ridge_v1_blend_reference_proxy_w0.02,13.51865071876911,,,,,,13.515787111706278,-0.002863607062831619,,,,,,,,0.02
wavelet_alignment_ridge_v1_blend_reference_proxy_w0.05,13.526862171015333,,,,,,13.515787111706278,-0.01107505930905539,,,,,,,,0.05
wavelet_alignment_ridge_v1_blend_reference_proxy_w0.10,13.550966591403522,,,,,,13.515787111706278,-0.035179479697244886,,,,,,,,0.1
wavelet_alignment_ridge_v1_blend_reference_proxy_w0.20,13.637949830005239,,,,,,13.515787111706278,-0.12216271829896108,,,,,,,,0.2
