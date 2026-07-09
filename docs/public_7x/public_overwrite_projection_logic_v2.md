# Public Overwrite Projection Logic V2

This extraction focuses on public final-submission overwrite/projection blocks and related selector masks.

- rows mapped: `950`
- reimplement_now rows: `246`
- external artifact required rows: `57`

## Highest-Priority Blocks

| source_name | block_name | line_range | uses_mask | uses_confidence | uses_projection | uses_ridge_plane | uses_ancc_ncc | uses_pf_likelihood | external_artifact_required | reimplement_now | expected_gain | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1170-1182 | False | False | False | True | True | False | False | False | high | ridge_test_preds, |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1264-1276 | True | False | True | True | False | False | False | True | high | # === robust low-order PROJECTION post-processing (patched degree=4, blend=0.75) (CV-validated: raw PF -0.54, deployed components -0.33) === |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1265-1277 | True | False | True | True | False | False | False | True | high | # Runs AFTER the 0.3*ridge+0.7*selector blend writes submission.csv; OVERWRITES it with the projected |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1310-1322 | False | True | True | False | False | False | False | True | high | print('projection applied to', _n_ok, 'wells') |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1314-1326 | False | True | True | False | False | False | False | True | high | print('wrote projected submission.csv', _final.shape) |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1316-1328 | False | True | True | False | False | False | False | True | high | print('PROJECTION SKIPPED (kept blended submission):', _e) |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1317-1329 | False | True | True | False | False | False | False | True | high | fold_scores_df = pd.DataFrame(fold_scores) |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1318-1330 | False | True | True | False | False | False | False | True | high | overall_scores_df = pd.DataFrame({k: [v] for k, v in overall_scores.items()}).transpose().sort_values(by=0, ascending=True) |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1344-1356 | False | True | True | True | False | False | True | False | high | barplot.text(score, i, round(score, 3), va="center") |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1352-1364 | False | False | True | False | False | False | True | False | high | _sp45_df.to_csv((_BlendPath('/kaggle/working') if _BlendPath('/kaggle/working').exists() else _BlendPath('.')) / 'sp45_projection_submission.csv', index=False) |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 1353-1365 | False | False | True | False | False | False | True | False | high | print('saved sp45_projection_submission.csv', _sp45_df.shape, flush=True) |
| aevionlabs__public-score-rogii-lb-7-159.py | _demo_well | 1400-1410 | True | False | False | False | False | False | False | True | high | for w in sorted(p.stem.replace("__horizontal_well", "") |
| aevionlabs__public-score-rogii-lb-7-159.py | fig_drift_tail | 1452-1476 | True | False | False | False | False | False | False | True | high | wids = sorted(p.stem.replace("__horizontal_well", "") for p in (CFG.DATA/"train").glob("*__horizontal_well.csv")) |
| aevionlabs__public-score-rogii-lb-7-159.py | build_well | 1898-1997 | True | True | False | False | True | False | False | True | high | wid = Path(hw_path).stem.replace("__horizontal_well", "") |
| aevionlabs__public-score-rogii-lb-7-159.py | _likpf_rows | 2003-2010 | True | False | False | False | False | False | False | True | high | d["likpf_" + k.replace("pf_scale_", "scale_").replace("pf_mean", "mean")] = v.astype(np.float32) |
| aevionlabs__public-score-rogii-lb-7-159.py | build_features | 2018-2024 | True | False | False | False | False | False | False | True | high | delayed(build_well)(str(p), str(p.parent/f"{p.stem.replace('__horizontal_well','')}__typewell.csv"), is_train) |
| aevionlabs__public-score-rogii-lb-7-159.py | main | 2139-2186 | True | False | False | False | False | False | True | False | high | train_wids = sorted(p.stem.replace("__horizontal_well", "") for p in (CFG.DATA/"train").glob("*__horizontal_well.csv")) |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 2208-2220 | False | False | True | False | False | False | True | False | high | 'sp45': _WORK / 'sp45_projection_submission.csv', |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 2283-2295 | True | False | False | False | False | False | True | False | high | print('wrote final submission.csv from', _final_name, _final.shape, flush=True) |
| aevionlabs__public-score-rogii-lb-7-159.py | _gold_poly_candidates | 2595-2614 | True | False | False | False | False | False | False | True | high | def _gold_poly_candidates(hw_masked): |
| aevionlabs__public-score-rogii-lb-7-159.py | _gold_surface_candidates | 2617-2692 | True | False | False | False | True | False | False | True | high | def _gold_surface_candidates(hw_masked, wid, data_dir): |
| aevionlabs__public-score-rogii-lb-7-159.py | _gold_pf_candidates | 2695-2729 | True | False | False | False | False | True | False | True | high | def _gold_pf_candidates(hw_masked, tw, variants, n_seeds, n_particles): |
| aevionlabs__public-score-rogii-lb-7-159.py | _gold_candidate_pool | 2732-2743 | True | False | False | False | False | False | False | True | high | def _gold_candidate_pool(wid, hw_masked, tw, data_dir, variants, include_pf=True, n_seeds=24, n_particles=350): |
| aevionlabs__public-score-rogii-lb-7-159.py | _gold_reapply_guarded_contact_override | 2920-2967 | True | False | False | False | False | False | False | True | high | train_wells = set(p.stem.replace('__horizontal_well', '') for p in (data_dir / 'train').glob('*__horizontal_well.csv')) |
| aevionlabs__public-score-rogii-lb-7-159.py | xr_run | 3136-3176 | True | False | False | False | False | False | False | True | high | wid = f.stem.replace('__horizontal_well', '') |
| aevionlabs__public-score-rogii-lb-7-159.py | selector_well_code | 314-323 | True | False | False | False | False | False | False | True | high | def selector_well_code(hw): |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 718-730 | True | False | False | True | True | False | False | True | high | train_wids=[p.stem.replace('__horizontal_well','') for p in hw_paths] |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 719-731 | True | False | False | True | True | False | False | True | high | FI=FormationPlaneKNN(train_wids,CFG.dataset_path / "train") |
| aevionlabs__public-score-rogii-lb-7-159.py | top_level | 720-732 | True | False | False | True | True | False | False | True | high | DI=DenseANCCImputer(train_wids,CFG.dataset_path / "train") |
| aevionlabs__public-score-rogii-lb-7-159.py | build_well | 732-907 | True | True | False | False | True | False | False | True | high | wid=Path(hw_path).stem.replace('__horizontal_well','') |

Interpretation: blocks that depend on public model bundles, `/kaggle/input`, koolbox, or precomputed submissions should be exact-reproduced before reimplementation. Clear local reimplementation is limited to simple projection/mask logic where dependencies are visible in-source.
