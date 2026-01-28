#!/usr/bin/env python3
"""
Utility script to harvest plant-level metadata from the legacy plant regression
outputs and store them in a dedicated data folder for future merges.

The legacy CSVs inside `results/plant_regression/` already contain the
facility/unit descriptors we need, but recomputing the regressions from raw
data does not easily surface those columns. This helper consolidates the
metadata exactly once so that new regression runs can merge it back in.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
PLANT_REGRESSION_DIR = REPO_ROOT / "results" / "plant_regression"
OUTPUT_DIR = REPO_ROOT / "data" / "plant_regression_metadata"
OUTPUT_FILE = OUTPUT_DIR / "plant_metadata.csv"
META_COLUMNS = [
    "Plant ID",
    "Facility ID",
    "Unit ID",
    "Gross Load (MW)",
    "Primary Fuel Type",
    "Unit Type",
    "Fuel Category",
]


def collect_metadata(files: List[Path]) -> pd.DataFrame:
    """Collect and concatenate metadata slices from the supplied CSV files."""
    frames = []

    for csv_file in files:
        ba = csv_file.stem.split("_")[0]
        df = pd.read_csv(csv_file)

        missing = [col for col in META_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"{csv_file} is missing required columns: {missing}")

        subset = df[["Plant ID", *META_COLUMNS[1:]]].copy()
        subset.insert(0, "BA", ba)
        frames.append(subset)

    if not frames:
        raise RuntimeError("No plant regression files were found to extract metadata from.")

    combined = pd.concat(frames, ignore_index=True)

    # Drop duplicates so each BA/Plant ID pair is unique.
    combined = combined.drop_duplicates(subset=["BA", "Plant ID"])

    return combined


def main():
    parser = argparse.ArgumentParser(description="Extract plant metadata snapshots.")
    parser.add_argument(
        "--pattern",
        default="*_generation_regression.csv",
        help="Glob pattern (relative to results/plant_regression) to scan for metadata.",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_FILE),
        help="Path for the consolidated metadata CSV.",
    )
    args = parser.parse_args()

    csv_files = sorted(PLANT_REGRESSION_DIR.glob(args.pattern))
    if not csv_files:
        raise SystemExit(
            f"No files matching pattern '{args.pattern}' were found in {PLANT_REGRESSION_DIR}"
        )

    metadata_df = collect_metadata(csv_files)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_df.to_csv(output_path, index=False)

    print(f"Metadata written to {output_path}")


if __name__ == "__main__":
    main()

