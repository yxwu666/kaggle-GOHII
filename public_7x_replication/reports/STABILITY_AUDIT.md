# Stage 4 Stochastic Stability Audit

**Status: PASS**

- Independent full processes: 3
- Pairwise comparisons: 3
- Final rows per run: 14,151
- Golden final SHA-256: `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec`
- Every Kaggle-LF final file is byte-identical to the golden public output.

```mermaid
flowchart LR
    A["Stochastic Fleongg"] --> B["0.55 SP45 + 0.45 Fleongg"]
    B --> C["Guarded physical override"]
    C --> D["Gold-prefix"]
    D --> E["XR same-ID recovery"]
    C -. "pairwise difference = 0" .-> E
```

## Maximum Pairwise Differences

| stage | pairs | max_pair_rmse | max_pair_mean_abs | max_abs | max_changed_rows |
|---|---|---|---|---|---|
| 00_sp45_projection | 3 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 01_fleongg_pretrained | 3 | 0.817867 | 0.414632 | 3.809538 | 14151 |
| 02_sp45_fleongg_w0.55 | 3 | 0.368040 | 0.186584 | 1.714292 | 14151 |
| 03_guarded_physical | 3 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 04_gold_prefix | 3 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 05_xr_recovery | 3 | 0.000000 | 0.000000 | 0.000000 | 0 |
| 06_kaggle_lf_exact | 3 | 0.000000 | 0.000000 | 0.000000 | 0 |

## Final Hashes

| run | kaggle_lf_sha256 | byte_equal_to_golden | rows |
|---|---|---|---|
| run_01 | 2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec | True | 14151 |
| run_02 | 2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec | True | 14151 |
| run_03 | 2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec | True | 14151 |

The model-facing intermediate is stochastic. The guarded physical layer is the first deterministic reset; Gold-prefix preserves it, and XR recovery produces the exact public final file.
