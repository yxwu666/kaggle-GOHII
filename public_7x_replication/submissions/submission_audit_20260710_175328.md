# Public 7.x Submission Audit

**Status: PASS**

- Submission: `submission_public_7x_exact_20260710_175328.csv`
- Rows: 14,151
- SHA-256: `2ebc68819f77feb407e5bb854906cf10b90886f7c47026e5420b02588e715fec`
- Byte-identical to public golden: `True`
- Failed checks: `0`

```mermaid
flowchart LR
    A["Stable canonical output"] --> B["Raw-byte audit"]
    B --> C["CSV schema and numeric audit"]
    C --> D["Sample ID and row-order audit"]
    D --> E["Raw-well index audit"]
    E --> F["Golden hash audit"]
    F --> G["Ready to submit"]
```

## Per-Well Contract

| well | submission_rows | visible_prefix_rows | hidden_rows | same_id_train_rmse | row_idx_min | row_idx_max |
|---|---|---|---|---|---|---|
| 000d7d20 | 3836 | 1442 | 3836 | 0.000000 | 1442 | 5277 |
| 00bbac68 | 6014 | 1545 | 6014 | 0.000000 | 1545 | 7558 |
| 00e12e8b | 4301 | 2083 | 4301 | 0.000000 | 2083 | 6383 |

## Prediction Statistics

- Minimum TVT: `11587.050000`
- Maximum TVT: `12240.010000`
- Mean TVT: `11903.631252`
- Population std: `278.024657`

This audit prepared the file only. It did not upload a submission to Kaggle.
