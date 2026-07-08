# rogii7201 Dependency Resolution V1

The key dependency is `koolbox`: the source imports `Trainer` at top level and uses it to load/train LightGBM, CatBoost, and Ridge components. It is artifact-bound to `/kaggle/input/koolbox-offline` or another Kaggle-mounted koolbox folder, so a local stub would only prove syntax and would not reproduce execution.

| import_name | available_locally | pip_installable | local_stub_possible | artifact_bound_dependency | blocks_execution | notes |
| --- | --- | --- | --- | --- | --- | --- |
| catboost | True | True | False | False | False | available locally |
| glob | True | False | False | False | False | available locally |
| hashlib | True | False | False | False | False | available locally |
| joblib | True | True | False | False | False | available locally |
| json | True | False | False | False | False | available locally |
| koolbox | False | False | False | True | True | Imported at top level and Trainer is used for model fitting/loading; not utility-only and not safe to stub for exact execution. |
| lightgbm | True | True | False | False | False | available locally |
| matplotlib | True | True | False | False | False | available locally |
| multiprocessing | True | False | False | False | False | available locally |
| numba | False | True | False | False | True | numba missing locally |
| numpy | True | True | False | False | False | available locally |
| os | True | False | False | False | False | available locally |
| pandas | True | True | False | False | False | available locally |
| pathlib | True | False | False | False | False | available locally |
| scipy | True | True | False | False | False | available locally |
| seaborn | False | True | False | False | True | seaborn missing locally |
| sklearn | True | True | False | False | False | available locally |
| subprocess | True | False | False | False | False | available locally |
| sys | True | False | False | False | False | available locally |
| time | True | False | False | False | False | available locally |
| warnings | True | False | False | False | False | available locally |
