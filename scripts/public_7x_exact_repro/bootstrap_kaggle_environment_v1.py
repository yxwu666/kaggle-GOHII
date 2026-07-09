from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "public_7x_nextstep"
POLICY_PATH = PROJECT_ROOT / "configs" / "kaggle_runtime_policy_v1.yaml"
COMPETITION_SLUG = "rogii-wellbore-geology-prediction"
MIRROR_DIR = PROJECT_ROOT / "runs" / "kaggle_artifact_mirror"

TARGET_NOTEBOOKS = [
    ("Aevion LB 7.159", "aevionlabs/public-score-rogii-lb-7-159"),
    ("rogii LB 7.201", "baidalinadilzhan/rogii-lb-7-201"),
    ("Super Solution TOP3", "romantamrazov/rogii-super-solution-lb-top-3"),
    ("sp45-fleongg blend", "pixiux/rogii-dual-pipeline-blend"),
    ("AeroRidge", "svanikkolli/aeroridge-engine-v3"),
    ("DWT-based 9.251", "nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based"),
]
KAGGLE_CMD: list[str] | None = None


@dataclass
class Check:
    check_name: str
    passed: bool
    status: str
    required: bool
    detail: str
    missing_what: str = ""
    why_required: str = ""
    provide_what: str = ""
    provide_path: str = ""
    rerun_command: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap Kaggle reproduction environment checks V1.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mirror-dir", type=Path, default=MIRROR_DIR)
    parser.add_argument("--competition", default=COMPETITION_SLUG)
    parser.add_argument("--accelerator", default="GPU/T4", choices=["GPU/T4", "P100", "none", "CPU"])
    parser.add_argument("--internet", default="ON", choices=["ON", "OFF"])
    return parser.parse_args()


def relaunch_command() -> str:
    return "& '.\\.venv\\Scripts\\python.exe' scripts\\public_7x_exact_repro\\bootstrap_kaggle_environment_v1.py"


def run_cmd(args: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        proc = subprocess.run(args, cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=timeout)
        text = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return proc.returncode, redact(text.strip())
    except FileNotFoundError:
        return 127, "command not found"
    except subprocess.TimeoutExpired:
        return 124, "command timed out"


def kaggle_cmd() -> list[str] | None:
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    code, _ = run_cmd([sys.executable, "-m", "kaggle", "--version"], timeout=10)
    if code == 0:
        return [sys.executable, "-m", "kaggle"]
    return None


def kg_args(*args: str) -> list[str]:
    if KAGGLE_CMD is None:
        return ["kaggle", *args]
    return [*KAGGLE_CMD, *args]


def redact(text: str) -> str:
    if not text:
        return text
    markers = ["KAGGLE_KEY", "key", "token", "secret", "password", "cookie"]
    out = []
    for line in text.splitlines():
        low = line.lower()
        if any(m.lower() in low for m in markers) and ("error" not in low and "not found" not in low):
            out.append("[redacted sensitive-looking output]")
        else:
            out.append(line[:500])
    return "\n".join(out)


def candidate_kaggle_json_paths() -> list[Path]:
    paths = []
    cfg = os.environ.get("KAGGLE_CONFIG_DIR")
    if cfg:
        paths.append(Path(cfg) / "kaggle.json")
    paths.append(Path.home() / ".kaggle" / "kaggle.json")
    paths.append(PROJECT_ROOT / "kaggle.json")
    return list(dict.fromkeys(paths))


def git_ls_files(pattern: str) -> list[str]:
    code, out = run_cmd(["git", "ls-files", pattern], timeout=10)
    if code != 0 or not out:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def git_check_ignore(path: Path) -> bool:
    code, _ = run_cmd(["git", "check-ignore", str(path)], timeout=10)
    return code == 0


def write_policy(path: Path, accelerator: str, internet: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "preferred_public_repro_mode: kaggle_run",
                "fallback_public_repro_mode: local_audit_only",
                "continue_kaggle_runs_if_successful: true",
                "first_run_target: aevion_lb_7159",
                f"confirmed_accelerator: {accelerator}",
                f"confirmed_internet: {internet}",
                "never_fake_missing_artifacts: true",
                "never_commit_secrets: true",
                "require_user_confirmation_for:",
                "  - missing_kaggle_api_key",
                "  - competition_rule_acceptance",
                "  - private_or_missing_dataset_access",
                "  - uploading_local_data_to_kaggle",
                "  - enabling_gpu_or_internet",
                "  - downloading_large_model_bundles",
                "  - long_runtime_notebook_run",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def check_kaggle_json() -> Check:
    existing = [p for p in candidate_kaggle_json_paths() if p.exists()]
    if existing:
        safe_paths = [str(p) for p in existing]
        return Check(
            "kaggle_json_exists",
            True,
            "pass",
            True,
            "kaggle.json exists at a local config path; contents were not read or logged: " + "; ".join(safe_paths),
        )
    return Check(
        "kaggle_json_exists",
        False,
        "missing",
        True,
        "No local kaggle.json found.",
        "Kaggle API credential file is missing.",
        "Kaggle API auth requires a local credential file or env vars.",
        "Provide a Kaggle API token file downloaded from Kaggle account settings. Do not paste the key into chat.",
        str(Path.home() / ".kaggle" / "kaggle.json") + " or set KAGGLE_CONFIG_DIR to a folder containing kaggle.json",
        relaunch_command(),
    )


def check_secret_tracking() -> Check:
    tracked = git_ls_files("*kaggle.json") + git_ls_files(".kaggle/*") + git_ls_files("**/kaggle.json")
    tracked = sorted(set(tracked))
    ignore_ok = git_check_ignore(PROJECT_ROOT / "kaggle.json") and git_check_ignore(PROJECT_ROOT / ".kaggle" / "kaggle.json")
    if not tracked and ignore_ok:
        return Check("secrets_not_tracked", True, "pass", True, "No kaggle.json tracked by git; ignore patterns cover repo-local secret paths.")
    return Check(
        "secrets_not_tracked",
        False,
        "missing",
        True,
        f"Tracked secret-like files: {tracked}; ignore coverage ok={ignore_ok}",
        "Secret file git safety is not fully verified.",
        "Secrets must never be committed or logged.",
        "Remove any tracked kaggle.json from git history/index and keep credentials outside tracked files.",
        ".gitignore plus user-level ~/.kaggle/kaggle.json",
        relaunch_command(),
    )


def check_cli() -> Check:
    global KAGGLE_CMD
    KAGGLE_CMD = kaggle_cmd()
    if KAGGLE_CMD:
        return Check("kaggle_cli_installed", True, "pass", True, "Kaggle CLI available via: " + " ".join(KAGGLE_CMD))
    return Check(
        "kaggle_cli_installed",
        False,
        "missing",
        True,
        "kaggle CLI is not available on PATH.",
        "Kaggle CLI is missing.",
        "All API auth/access/notebook/dataset checks require the Kaggle CLI.",
        "Install/configure the Kaggle CLI in this environment, for example in the active venv.",
        "Current Python environment or system PATH",
        relaunch_command(),
    )


def check_api_auth(cli_ok: bool, json_ok: bool) -> Check:
    if not cli_ok or not json_ok:
        return Check(
            "kaggle_api_auth",
            False,
            "blocked",
            True,
            "Skipped because Kaggle CLI or kaggle.json is missing.",
            "Kaggle API auth cannot be verified.",
            "Auth must pass before competition/notebook/dataset access checks.",
            "Provide local kaggle.json and ensure kaggle CLI is installed.",
            str(Path.home() / ".kaggle" / "kaggle.json"),
            relaunch_command(),
        )
    code, out = run_cmd(kg_args("config", "view"), timeout=30)
    if code == 0:
        return Check("kaggle_api_auth", True, "pass", True, "kaggle config view succeeded; sensitive output redacted/skipped.")
    return Check(
        "kaggle_api_auth",
        False,
        "missing",
        True,
        "Kaggle auth check failed: " + out,
        "Kaggle API auth failed.",
        "Kaggle API must authenticate before any public reproduction run.",
        "Fix local kaggle.json permissions/account credentials or KAGGLE_CONFIG_DIR.",
        str(Path.home() / ".kaggle" / "kaggle.json"),
        relaunch_command(),
    )


def check_competitions_list(auth_ok: bool) -> Check:
    if not auth_ok:
        return Check("kaggle_account_list_competitions", False, "blocked", True, "Skipped because Kaggle API auth failed.", "Kaggle account access is unverified.", "Need account/API access to list competitions.", "Fix Kaggle auth.", str(Path.home() / ".kaggle" / "kaggle.json"), relaunch_command())
    code, out = run_cmd(kg_args("competitions", "list", "-s", "rogii"), timeout=60)
    if code == 0:
        return Check("kaggle_account_list_competitions", True, "pass", True, "Able to list competitions with Kaggle account.")
    return Check("kaggle_account_list_competitions", False, "missing", True, "Competition list failed: " + out, "Kaggle account cannot list competitions.", "Need account/API access before reproduction.", "Check Kaggle account/API setup.", "Kaggle account", relaunch_command())


def check_competition_data(auth_ok: bool, competition: str) -> Check:
    if not auth_ok:
        return Check("competition_data_access", False, "blocked", True, "Skipped because Kaggle API auth failed.", "Competition data access is unverified.", "Need accepted competition rules/data access.", "Join competition and accept rules if needed.", f"https://www.kaggle.com/competitions/{competition}/rules", relaunch_command())
    code, out = run_cmd(kg_args("competitions", "files", "-c", competition), timeout=60)
    if code == 0:
        return Check("competition_data_access", True, "pass", True, f"Can access competition files for {competition}.")
    return Check(
        "competition_data_access",
        False,
        "missing",
        True,
        "Competition files check failed: " + out,
        "ROGII / GOH II competition data is not accessible.",
        "Kaggle notebook runs need competition data mounted and rules accepted.",
        "Join the competition and accept rules in the Kaggle UI, then rerun bootstrap.",
        f"https://www.kaggle.com/competitions/{competition}/rules",
        relaunch_command(),
    )


def check_notebook_access(auth_ok: bool, label: str, ref: str) -> Check:
    if not auth_ok:
        return Check(f"notebook_access:{label}", False, "blocked", True, "Skipped because Kaggle API auth failed.", f"{label} notebook access is unverified.", "Target public notebooks must be inspectable/forkable before run queue.", "Fix Kaggle auth first.", f"https://www.kaggle.com/code/{ref}", relaunch_command())
    code, out = run_cmd(kg_args("kernels", "pull", ref, "-m", "-p", str(DEFAULT_OUTPUT_DIR / "_kaggle_kernel_metadata_tmp")), timeout=60)
    if code == 0:
        return Check(f"notebook_access:{label}", True, "pass", True, f"Notebook metadata can be pulled for {ref}.")
    return Check(
        f"notebook_access:{label}",
        False,
        "missing",
        True,
        "Notebook metadata pull failed: " + out,
        f"{label} public notebook metadata is not accessible.",
        "Need access to target public notebook before queueing Kaggle reproduction.",
        "Confirm the notebook exists, is public to your Kaggle account, or provide the exact Kaggle notebook URL/slug.",
        f"https://www.kaggle.com/code/{ref}",
        relaunch_command(),
    )


def check_dataset_ops(auth_ok: bool) -> list[Check]:
    if not auth_ok:
        return [
            Check("dataset_list_access", False, "blocked", False, "Skipped because Kaggle API auth failed.", "Dataset API access is unverified.", "Need dataset API for artifact mirroring/upload if required.", "Fix Kaggle auth first.", "Kaggle account", relaunch_command()),
            Check("dataset_create_manage_access", False, "blocked", False, "Skipped because Kaggle API auth failed.", "Dataset create/manage access is unverified.", "May need a Kaggle dataset for small scripts/configs or run outputs.", "Fix Kaggle auth first.", "Kaggle account", relaunch_command()),
        ]
    code, out = run_cmd(kg_args("datasets", "list", "-s", "rogii"), timeout=60)
    list_check = Check("dataset_list_access", code == 0, "pass" if code == 0 else "missing", False, "Able to list datasets." if code == 0 else "Dataset list failed: " + out, "" if code == 0 else "Dataset API list access failed.", "" if code == 0 else "Need dataset API access for input artifact discovery/mirroring.", "" if code == 0 else "Check Kaggle account/API permissions.", "Kaggle account", relaunch_command())
    # Creation is not attempted because it would mutate remote state.
    create_check = Check(
        "dataset_create_manage_access",
        False,
        "requires_user_confirmation",
        False,
        "Not attempted: creating/managing Kaggle datasets mutates remote state.",
        "User confirmation for dataset creation/management is required if later needed.",
        "Uploads or dataset creation must be explicit and cannot be inferred.",
        "Confirm whether to create a Kaggle dataset for small scripts/configs or run outputs, and provide desired owner/slug.",
        "Kaggle UI/API dataset owner/slug",
        relaunch_command(),
    )
    return [list_check, create_check]


def static_policy_checks(mirror_dir: Path, accelerator: str, internet: str) -> list[Check]:
    mirror_dir.mkdir(parents=True, exist_ok=True)
    return [
        Check("gpu_accelerator_requirement", True, "pass", True, f"Confirmed accelerator for first Aevion run: {accelerator}.", "", "", "", "Kaggle notebook Settings > Accelerator", relaunch_command()),
        Check("internet_requirement", True, "pass", True, f"Confirmed notebook internet for first Aevion run: {internet}.", "", "", "", "Kaggle notebook Settings > Internet", relaunch_command()),
        Check("upload_local_artifacts_requirement", False, "requires_user_confirmation", False, "Not attempted: uploading local raw data/config/source to Kaggle requires explicit confirmation.", "Upload policy is unconfirmed.", "Uploads may expose local files and must be explicit.", "Confirm whether small scripts/configs should be uploaded to a Kaggle dataset, and provide owner/slug if yes.", "Kaggle dataset owner/slug", relaunch_command()),
        Check("download_run_outputs_requirement", False, "requires_user_confirmation", False, "Run output download is planned but not attempted during bootstrap.", "Output download policy is unconfirmed.", "Need confirmation before downloading large model bundles or run outputs.", "Confirm which outputs should be mirrored after successful runs.", str(mirror_dir), relaunch_command()),
        Check("output_mirror_directory", True, "pass", True, f"Mirror directory exists: {mirror_dir}", "", "", "", str(mirror_dir), relaunch_command()),
    ]


def write_csv(path: Path, rows: Iterable[Check]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(Check.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def markdown_table(rows: list[Check]) -> str:
    cols = ["check_name", "status", "passed", "required", "detail"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        vals = [str(getattr(row, c)).replace("|", "\\|").replace("\n", "<br>") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(path: Path, rows: list[Check], success: bool) -> None:
    text = [
        "# Kaggle Environment Bootstrap V1",
        "",
        f"Success: `{str(success).lower()}`",
        "",
        "This bootstrap only checks Kaggle reproduction readiness. It does not run models, create fake artifacts, upload local files, or write secrets.",
        "",
        markdown_table(rows),
    ]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def write_missing(path: Path, rows: list[Check]) -> None:
    missing = [r for r in rows if r.required and not r.passed]
    text = [
        "# Kaggle Setup Missing Requirements V1",
        "",
        "Bootstrap failed. I stopped before Task A-H and before any model/notebook run.",
        "",
    ]
    for i, row in enumerate(missing, start=1):
        text.extend(
            [
                f"## {i}. {row.check_name}",
                "",
                f"1. 缺少什么: {row.missing_what or row.detail}",
                f"2. 为什么必须要: {row.why_required or 'Required for Kaggle reproduction bootstrap.'}",
                f"3. 我需要提供什么: {row.provide_what or 'Resolve this requirement locally, without pasting secrets into chat.'}",
                f"4. 应放在哪个路径: `{row.provide_path or 'Kaggle account / local environment'}`",
                f"5. 提供后重新运行哪条命令: `{row.rerun_command or relaunch_command()}`",
                "",
            ]
        )
    path.write_text("\n".join(text), encoding="utf-8")


def cleanup_tmp() -> None:
    tmp = DEFAULT_OUTPUT_DIR / "_kaggle_kernel_metadata_tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_policy(POLICY_PATH, args.accelerator, args.internet)

    rows: list[Check] = []
    cli = check_cli()
    rows.append(cli)
    kj = check_kaggle_json()
    rows.append(kj)
    rows.append(check_secret_tracking())
    auth = check_api_auth(cli.passed, kj.passed)
    rows.append(auth)
    rows.append(check_competitions_list(auth.passed))
    rows.append(check_competition_data(auth.passed, args.competition))
    for label, ref in TARGET_NOTEBOOKS:
        rows.append(check_notebook_access(auth.passed, label, ref))
    rows.extend(check_dataset_ops(auth.passed))
    rows.extend(static_policy_checks(args.mirror_dir, args.accelerator, args.internet))

    success = (
        all(r.passed for r in rows if r.required)
        and auth.passed
        and any(r.check_name.startswith("notebook_access:") and r.passed for r in rows)
    )
    write_csv(args.output_dir / "kaggle_environment_bootstrap_v1.csv", rows)
    write_report(args.output_dir / "kaggle_environment_bootstrap_v1.md", rows, success)
    missing_path = args.output_dir / "kaggle_setup_missing_requirements_v1.md"
    if not success:
        write_missing(missing_path, rows)
    elif missing_path.exists():
        missing_path.unlink()
    cleanup_tmp()
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
