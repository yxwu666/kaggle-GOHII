# Aevion Koolbox Resolution V1

- Import locations: `import koolbox` and `from koolbox import Trainer`.
- Called classes/functions: `Trainer` at public source model wrapper blocks.
- Usage: core model/artifact loading and training wrapper, not only display.
- Local availability: `False`
- Safe to stub: `yes` for compile/import smoke only; `no` for exact inference or OOF.
- Minimal stub plan if needed: define a `Trainer` class that raises immediately on `fit`, `predict`, or artifact access so dry-run can prove import boundaries without producing predictions.
- Exact blocker: original Aevion expects Kaggle `koolbox-offline` or compatible package plus public model artifacts.
