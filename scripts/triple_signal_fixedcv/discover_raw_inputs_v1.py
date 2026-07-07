from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "public_7x_nextstep" / "raw_input_discovery.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover raw horizontal/typewell CSV inputs for public 7.x adaptation.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def infer_split(path: Path) -> str:
    parts = {part.lower() for part in path.parts}
    if "train" in parts:
        return "train"
    if "test" in parts:
        return "test"
    return "unknown"


def infer_well_id(name: str) -> str:
    for suffix in ["__horizontal_well.csv", "__typewell.csv"]:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    match = re.match(r"(.+?)(?:[_-]?horizontal|[_-]?typewell)", name, flags=re.IGNORECASE)
    return match.group(1).rstrip("_-") if match else ""


def matches_expected(name: str) -> bool:
    return name.endswith("__horizontal_well.csv") or name.endswith("__typewell.csv")


def interesting(path: Path) -> bool:
    lower_name = path.name.lower()
    lower_full = str(path).lower()
    return (
        lower_name.endswith("horizontal_well.csv")
        or lower_name.endswith("typewell.csv")
        or "horizontal" in lower_name
        or "typewell" in lower_name
        or "horizontal" in lower_full
        or "typewell" in lower_full
    )


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for path in args.root.rglob("*"):
        if not path.is_file():
            continue
        if not interesting(path):
            continue
        rows.append(
            {
                "found_path": str(path.resolve()),
                "file_name": path.name,
                "inferred_split": infer_split(path),
                "inferred_well_id": infer_well_id(path.name),
                "file_size": path.stat().st_size,
                "matches_expected_pattern": matches_expected(path.name),
            }
        )
    columns = ["found_path", "file_name", "inferred_split", "inferred_well_id", "file_size", "matches_expected_pattern"]
    out = pd.DataFrame(rows, columns=columns).sort_values(["matches_expected_pattern", "found_path"], ascending=[False, True])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
