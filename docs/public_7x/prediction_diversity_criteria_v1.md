# Prediction Diversity Criteria V1

A public model can enter the formal ensemble candidate pool only if at least one condition holds:

1. OOF RMSE is lower than the current best by at least `0.10`.
2. Residual correlation with the current best is below `0.85`.
3. Top10 catastrophic mean improves by at least `1.0` without overall worsening.
4. `family_id` differs from the current available OOF family.
5. A test-only public model has public LB `<= 8.0` and a sane prediction distribution.

Highly correlated same-family models may only be used for shadow blends. They do not enter formal stacking or weight tuning.

A test-only model cannot be used for CV weight learning. It can only be registered as a final submission blend candidate.

A non-family model with valid OOF predictions has the highest reproduction priority because it can prove both score and residual diversity under fixed CV.
