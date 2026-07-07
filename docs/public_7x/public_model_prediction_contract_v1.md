# Public Model Prediction Contract V1

All reproduced public models must write predictions through a common schema so OOF/test loaders can align rows strictly.

Required fields: `row_id`, `well_id`, `fold`, `target_tvt`, `prediction`, `model_name`, `source_name`, `prediction_type`, `cv_name`, `run_id`.

- `row_id` must be stable and identical across OOF models before CV ensembling.
- `oof` and `test` predictions are stored separately.
- A model with only `test` predictions is marked `test_only` and is excluded from CV weight learning.
- OOF predictions must include `target_tvt` and `fold`; test predictions may leave them empty.
