# Data Pipeline

This project starts from the raw competition files:

- `raw_data/train/*__horizontal_well.csv`
- `raw_data/train/*__typewell.csv`
- `raw_data/test/*__horizontal_well.csv`
- `raw_data/test/*__typewell.csv`
- `raw_data/sample_submission.csv`

The pipeline converts every well into row-level model tables. A row means one measured point in a horizontal well.

## Run

From the project root:

```powershell
python .\scripts\run_data_pipeline.py
```

## Outputs

The script writes files to `processed_data/`:

- `train_prediction_rows.pkl`: train rows after the prediction start point. These are the best supervised rows for validation.
- `test_prediction_rows.pkl`: test rows that need predictions.
- `submission_template.csv`: same ids as `sample_submission.csv`, plus `well_id`, `row_idx`, and placeholder `tvt`.
- `well_manifest.csv`: one row per well, with prediction row counts and PS location.

Pickle is the default because the row-level tables are large. Load it with:

```python
import pandas as pd

train = pd.read_pickle("processed_data/train_prediction_rows.pkl")
test = pd.read_pickle("processed_data/test_prediction_rows.pkl")
```

To write CSV tables instead:

```powershell
python .\scripts\run_data_pipeline.py --output-format csv
```

To also write all rows before and after PS:

```powershell
python .\scripts\run_data_pipeline.py --write-full-features
```

## Important Columns

- `id`: submission id, built as `well_id_rowIndex`.
- `is_prediction_row`: `1` means `TVT_input` is missing and this row needs prediction.
- `target_tvt`: real TVT in train, empty in test.
- `md_from_ps`, `x_from_ps`, `y_from_ps`, `z_from_ps`: position relative to the prediction start point.
- `GR_filled`, `gr_mean_*`, `gr_std_*`: cleaned Gamma Ray features.
- `last_known_tvt`: last available TVT before or at the prediction start context.
- `typewell_*`: summary features from the assigned vertical typewell.
- `gr_minus_typewell_known`: difference between horizontal GR and typewell GR at the last known TVT.

## Next Step

Train a baseline model on `train_prediction_rows.pkl`, validate by holding out entire wells, predict `test_prediction_rows.pkl`, then write predictions into `submission_template.csv`.
