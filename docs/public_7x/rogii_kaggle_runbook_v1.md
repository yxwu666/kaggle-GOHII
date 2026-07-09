# rogii Kaggle Runbook V1

Public notebook: `baidalinadilzhan/rogii-lb-7-201`

Mode used for Option B: existing completed public Kaggle output mirror and verification. No fresh forked run was started.

Required Kaggle inputs from metadata:
- Competition: `rogii-wellbore-geology-prediction`
- Datasets: `phongnguyn23021656/koolbox-offline`, `fleongg/rogii-claude-models-pub`, `ravaghi/wellbore-geology-prediction-artifacts`

Requested run settings:
- Accelerator: `GPU/T4`
- Internet: `ON`

Public notebook metadata:
- `enable_gpu=true`
- `machine_shape=NvidiaTeslaT4`
- `enable_internet=false`

The public metadata internet setting differs from the requested ON policy. Existing output mirroring does not mutate the notebook. A fresh rerun with Internet ON requires explicit confirmation.

Downloaded minimal outputs:
- `submission.csv`
- `rogii-lb-7-201.log`
- `gold_prefix_calibration_report.csv`
- `gold_prefix_cut_report.csv`
- `gold_prefix_submission_audit.json`
- `sp45_fleongg_blend_report.csv`
- `submission_gold_prefix_*.csv`
- `submission_sp45_fleongg_w*.csv`
- `submission_public_self_verified.csv`
- `submission_version2_refactor_copy.csv`
- `version2_submission_audit.json`

Verification:
- `submission.csv` matches local `sample_submission.csv` shape and id order.
- 14,151 rows.
- 14,151 unique ids.
- Zero missing predictions.
- Test-only output, not OOF.

Do not download by default:
- `data/train.csv` from artifact dataset, around 7.39 GB.
- model/cache bundles unless explicitly confirmed.
- raw competition data.
- secrets or credentials.

Fresh run workflow, if requested:
1. Confirm permission to create/update a Kaggle fork/kernel.
2. Decide whether to preserve public metadata Internet OFF or override to requested Internet ON.
3. Preserve core model/projection/overwrite/submission logic.
4. Apply only minimal output-collection patches if needed.
5. Push/run kernel with GPU/T4 after confirmation.
6. Download minimal outputs and verify contract.

Failure handling:
- If Kaggle asks for manual fork, dataset attachment, accelerator switch, internet change, quota, or large artifact download, stop and ask.
- If run fails, preserve available logs/manifest and do not guess or patch model logic blindly.
