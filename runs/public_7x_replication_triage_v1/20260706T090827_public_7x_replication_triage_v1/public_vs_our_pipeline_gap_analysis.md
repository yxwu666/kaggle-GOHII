# Public vs Our Pipeline Gap Analysis

## 1. Core Components Public 7.x Adds

The downloaded public notebooks concentrate around full notebook-level pipelines, external artifacts, and alignment/ruler engines. Static scans show much heavier use of submission/model blending, typewell/GR inputs, GBDT artifacts, and in several cases explicit beam/PF/ruler/formation language than our local 13.50 framework.

## 2. Ruler / Alignment vs Model / Ensemble

The public gap is primarily a ruler/alignment/artifact-replication problem, then an ensemble problem. The best-LB notebooks appear to package exact public pipelines or blends; simply scaling our direct ensemble is not enough.

## 3. Why Our Pipeline Stops Around 13.5

Our current framework has strong local references and small direct/blend gains, but lacks the public 7.x bedrock: exact latent TVT trajectory search, robust geological rulers, public pretrained artifacts, and validated submission-level blend components.

## 4. Most Likely 5+ RMSE Component

Exact replication of `ROGII Aevion LB 7.159 CPU/GPU Submit` or `rogii [lb: 7.201]` is the most likely path to a 5+ RMSE reduction because their public LB already demonstrates that scale of gap. Among interpretable components, beam/PF plus ruler/alignment is the highest-leverage family.

## 5. Partner Handoff

Immediate partner replication: ROGII Aevion LB 7.159 CPU/GPU Submit, rogii [lb: 7.201], sp45-fleongg blend
Local reimplementation/read-first candidates: Fork the ruler, not the model, ROGII DWT-based 9.251, Target-Free Alignment for TVT, Triple-Signal Beam Search + Dual PF + LightGBM, Super Solution TOP3, AeroRidge Engine, h-blend v2

## 6. Stop List

- Direct Ensemble V3/V4
- residual LightGBM
- TCN / arbitrary-cut sequence NN
- naive analog retrieval
- simplified target-free / wavelet proxy

## Source Acquisition Note

All ten target notebooks were downloaded through the public Kaggle `api/v1/kernels/pull/{owner}/{slug}` endpoint. Smoke execution was not full-run execution because the selected top public notebooks reference Kaggle input mounts and external artifacts that must be mapped before exact local execution.
