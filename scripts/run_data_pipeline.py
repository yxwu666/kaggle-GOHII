from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from goh_pipeline import PipelineConfig, build_processed_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build processed tables for the GOH II task.")
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root that contains raw_data.",
    )
    parser.add_argument(
        "--processed-dir",
        default="processed_data",
        help="Output directory name under root.",
    )
    parser.add_argument(
        "--output-format",
        choices=["pickle", "csv"],
        default="pickle",
        help="Format for feature tables. Pickle is much faster and smaller than CSV.",
    )
    parser.add_argument(
        "--write-full-features",
        action="store_true",
        help="Also write all rows, not only rows after the prediction start point.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        root=args.root,
        processed_dir=args.processed_dir,
        output_format=args.output_format,
        write_full_features=args.write_full_features,
    )
    outputs = build_processed_data(config)
    print("Data pipeline finished.")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
