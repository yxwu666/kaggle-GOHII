# Target-Free Geosteering Alignment Pilot V1

Classification: `stop`

This low-cost candidate uses inference-safe prefix/typewell/GR alignment features plus the available reference OOF as a weak prior. It does not use hidden suffix target values to choose trajectory parameters.

## Scores
model,overall_rmse,well_mean_rmse,p90_well_rmse,p95_well_rmse,worst_well_rmse,top10_catastrophic_mean,reference_proxy_rmse,improvement_vs_reference_proxy,residual_corr_with_reference_proxy,reference_top10_mean,candidate_on_reference_top10_mean,reference_top10_improvement,diagnostic_oracle_rmse,improved_well_count,worsened_well_count,blend_weight
geosteering_alignment_v1,57.34055117622806,54.18044514548718,76.84621127645816,83.03495422715739,125.514689551075,104.10348452033686,13.515787111706278,-43.82476406452179,0.31983160555184476,44.952836472993866,74.68843718941172,-29.73560071641785,12.077392421257755,7.0,766.0,
geosteering_alignment_v1_blend_reference_proxy_w0.02,13.555385217482062,,,,,,13.515787111706278,-0.039598105775784376,,,,,,,,0.02
geosteering_alignment_v1_blend_reference_proxy_w0.05,13.78504020025331,,,,,,13.515787111706278,-0.2692530885470319,,,,,,,,0.05
geosteering_alignment_v1_blend_reference_proxy_w0.10,14.592733788783036,,,,,,13.515787111706278,-1.0769466770767586,,,,,,,,0.1
geosteering_alignment_v1_blend_reference_proxy_w0.20,17.478504333834266,,,,,,13.515787111706278,-3.9627172221279885,,,,,,,,0.2
