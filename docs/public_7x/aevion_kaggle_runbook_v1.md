# Aevion Kaggle Runbook V1

Public notebook: `aevionlabs/public-score-rogii-lb-7-159`

Required Kaggle inputs from metadata:
- Competition: `rogii-wellbore-geology-prediction`
- Datasets: `phongnguyn23021656/koolbox-offline`, `fleongg/rogii-claude-models-pub`, `ravaghi/wellbore-geology-prediction-artifacts`

Requested run settings:
- Accelerator: `GPU/T4`
- Internet: `ON`

Public notebook metadata currently has `enable_gpu=true` and `enable_internet=false`. Changing internet to ON may change dependency behavior; this is recorded and should be deliberate.

CLI inspection commands used:
```powershell
& '.\.venv\Scripts\python.exe' -m kaggle kernels pull aevionlabs/public-score-rogii-lb-7-159 -m -p runs\public_7x_nextstep\_inspect_aevion_kernel
& '.\.venv\Scripts\python.exe' -m kaggle datasets files phongnguyn23021656/koolbox-offline
& '.\.venv\Scripts\python.exe' -m kaggle datasets files fleongg/rogii-claude-models-pub
& '.\.venv\Scripts\python.exe' -m kaggle datasets files ravaghi/wellbore-geology-prediction-artifacts
```

Minimum download targets:
- `submission.csv`
- output log if available
- file listing / manifest
- dependency/version log if produced
- projection/overwrite outputs if produced

Do not download by default:
- `data/train.csv` from artifact dataset (7.39 GB)
- model/cache bundles larger than needed without explicit confirmation
- raw competition data
- secrets or credentials

Fresh run workflow:
1. Confirm permission to create/update a Kaggle fork/kernel under the configured Kaggle account.
2. Pull public notebook and metadata.
3. Preserve core model/projection/overwrite/submission logic.
4. Apply only minimal output-collection patches if needed.
5. Push/run kernel with GPU/T4 and Internet ON only after confirmation.
6. Download minimal outputs and verify contract.

Failure handling:
- If Kaggle asks for manual fork, dataset attachment, accelerator switch, internet change, quota, or large artifact download, stop and ask.
- If run fails, preserve available logs/manifest and do not guess or patch model logic blindly.
