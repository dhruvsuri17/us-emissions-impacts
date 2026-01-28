#!/usr/bin/env python3
"""
Temporary plant-level regression runner.

This script mirrors the daily regression logic from `regression_analysis.py`
but executes it at the individual plant level so we can regenerate the
`*_generation_regression.csv` and `*_emissions_regression.csv` assets.

For now the script defaults to CAISO only, but it supports
multiple BAs through the --bas flag to make future extensions easier.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results" / "plant_regression"
DEFAULT_METADATA = DATA_DIR / "plant_regression_metadata" / "plant_metadata.csv"

BA_MAPPING = {
    "CAISO": "CISO",
    "ERCOT": "ERCO",
    "ISONE": "ISNE",
    "MISO": "MISO",
    "NYISO": "NYIS",
    "PJM": "PJM",
    "SWPP": "SWPP",
}

INDEPENDENT_VARS = [
    "solar_generation_mw",
    "wind_generation_mw",
    "residual_demand_mw",
    "wind_ramp",
    "solar_ramp",
]

OUTPUT_SPECS = {
    "generation": {
        "dependent_var": "gross_load_mw",
        "filename_suffix": "generation_regression",
        "description": "Generation (gross load)",
    },
    "emissions": {
        "dependent_var": "co2_mass_shorttons",
        "filename_suffix": "emissions_regression",
        "description": "CO2 emissions",
    },
}

META_COLUMNS = [
    "Facility ID",
    "Unit ID",
    "Gross Load (MW)",
    "Primary Fuel Type",
    "Unit Type",
    "Fuel Category",
]


def significance_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file {metadata_path} not found. "
            "Run scripts/extract_plant_metadata.py first."
        )
    metadata = pd.read_csv(metadata_path)
    if "BA" not in metadata.columns or "Plant ID" not in metadata.columns:
        raise ValueError("Metadata file must contain 'BA' and 'Plant ID' columns.")

    metadata["Plant ID"] = metadata["Plant ID"].astype(str)
    metadata["BA"] = metadata["BA"].astype(str)
    metadata = metadata.set_index(["BA", "Plant ID"])
    return metadata


def process_ba_data(ba: str) -> Optional[pd.DataFrame]:
    """Process daily BA data using the same logic as regression_analysis.py."""
    cems_path = DATA_DIR / "CEMS_processed" / f"{ba}.csv"
    gen_path = DATA_DIR / "processed" / f"{BA_MAPPING[ba]}.csv"

    if not cems_path.exists() or not gen_path.exists():
        print(f"Missing data for {ba}. CEMS: {cems_path.exists()}, Gen: {gen_path.exists()}")
        return None

    df = pd.read_csv(cems_path)
    df_gen = pd.read_csv(gen_path)

    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    df = df.groupby(["Date", "Facility ID"]).sum().reset_index()

    gen_columns = [
        "Local time",
        "NG: SUN",
        "NG: WND",
        "D",
        "NG: COL",
        "NG: NG",
        "NG: OIL",
        "NG: WAT",
        "TI",
        "solar_ext_mw",
        "wind_ext_mw",
        "demand_ext_mw",
    ]
    df_gen = df_gen[gen_columns]
    df_gen = df_gen.rename(
        columns={
            "Local time": "datetime",
            "D": "demand_mw",
            "NG: SUN": "solar_generation_mw",
            "NG: WND": "wind_generation_mw",
            "NG: COL": "coal_generation_mw",
            "NG: NG": "natural_gas_generation_mw",
            "NG: OIL": "oil_generation_mw",
            "TI": "imports_mw",
            "NG: WAT": "hydro_generation_mw",
        }
    )

    df_gen["Date"] = pd.to_datetime(df_gen["datetime"]).dt.date
    df_gen_daily = df_gen.groupby("Date").sum().reset_index().drop(columns=["datetime"])
    df_gen_daily = df_gen_daily[
        (df_gen_daily["Date"] >= pd.to_datetime("2019-01-01").date())
        & (df_gen_daily["Date"] <= pd.to_datetime("2023-12-31").date())
    ]

    df_merged = pd.merge(df, df_gen_daily, left_on="Date", right_on="Date", how="left")
    df_merged = df_merged.rename(
        columns={
            "Date": "datetime",
            "Facility ID": "id",
            "Operating Time": "optime",
            "Gross Load (MW)": "gross_load_mw",
            "CO2 Mass (short tons)": "co2_mass_shorttons",
        }
    )

    df_merged["imports_abs_mw"] = df_merged["imports_mw"].abs()
    df_merged["netimports_mw"] = np.where(df_merged["imports_mw"] < 0, df_merged["imports_mw"] * -1, 0)
    df_merged["netexports_mw"] = np.where(df_merged["imports_mw"] > 0, df_merged["imports_mw"], 0)
    df_merged.dropna(inplace=True)

    thermal = (
        df_merged[["datetime", "gross_load_mw"]]
        .groupby("datetime")
        .sum()
        .reset_index()
        .rename(columns={"gross_load_mw": "thermal_generation_mw"})
    )
    df_merged = pd.merge(df_merged, thermal, on="datetime", how="left")

    df_merged["datetime"] = pd.to_datetime(df_merged["datetime"])
    df_merged["month"] = df_merged["datetime"].dt.month
    df_merged["year"] = df_merged["datetime"].dt.year

    df_merged["co2_emissions_intensity"] = df_merged["co2_mass_shorttons"] / df_merged["gross_load_mw"]
    df_merged["co2_emissions_intensity"] = (
        df_merged["co2_emissions_intensity"].fillna(0).replace([np.inf, -np.inf], 0)
    )

    df_merged["so2_mass_kg"] = df_merged["SO2 Mass (lbs)"] * 0.453592
    df_merged["nox_mass_kg"] = df_merged["NOx Mass (lbs)"] * 0.453592
    df_merged["so2_emissions_intensity"] = df_merged["so2_mass_kg"] / df_merged["gross_load_mw"]
    df_merged["nox_emissions_intensity"] = df_merged["nox_mass_kg"] / df_merged["gross_load_mw"]
    for col in ["so2_emissions_intensity", "nox_emissions_intensity"]:
        df_merged[col] = df_merged[col].fillna(0).replace([np.inf, -np.inf], 0)

    # Daily ramp calculations
    def _daily_ramp(series_name: str) -> pd.Series:
        subset = df_gen[["datetime", series_name]].dropna().reset_index(drop=True)
        subset["datetime"] = pd.to_datetime(subset["datetime"])
        subset.set_index("datetime", inplace=True)
        ramp = subset.diff().abs()
        ramp["hour"] = ramp.index.hour
        ramp.loc[ramp["hour"] == 1, series_name] = None
        return ramp.groupby(ramp.index.date)[series_name].sum()

    wind_ramp = _daily_ramp("wind_generation_mw")
    solar_ramp = _daily_ramp("solar_generation_mw")
    wind_ramp.index = pd.to_datetime(wind_ramp.index)
    solar_ramp.index = pd.to_datetime(solar_ramp.index)

    df_merged = df_merged.merge(
        wind_ramp.rename("wind_ramp"), left_on="datetime", right_index=True, how="left"
    )
    df_merged = df_merged.merge(
        solar_ramp.rename("solar_ramp"), left_on="datetime", right_index=True, how="left"
    )

    df_merged["solar_share"] = df_merged["solar_generation_mw"] / df_merged["demand_mw"]
    df_merged["wind_share"] = df_merged["wind_generation_mw"] / df_merged["demand_mw"]
    df_merged["residual_demand_mw"] = (
        df_merged["demand_mw"] - df_merged["hydro_generation_mw"] + df_merged["imports_mw"]
    )

    df_merged = df_merged.replace([np.inf, -np.inf], np.nan).dropna(subset=INDEPENDENT_VARS)

    return df_merged


def fit_single_model(df: pd.DataFrame, dependent_var: str, ba: str) -> Optional[smf.ols]:
    working = df.copy()

    working = working[working[dependent_var] > 0]
    if working.empty:
        return None

    # Log-transform dependent and independent variables to remain consistent
    # with the BA-level analysis.
    working[dependent_var] = np.log(working[dependent_var])

    if ba == "NYISO":
        working[INDEPENDENT_VARS] = np.log(working[INDEPENDENT_VARS] + 1)
    else:
        working[INDEPENDENT_VARS] = np.log(working[INDEPENDENT_VARS])

    working = working.replace([np.inf, -np.inf], np.nan).dropna()
    if working.empty:
        return None

    formula = f"{dependent_var} ~ {' + '.join(INDEPENDENT_VARS)} + C(month) + C(year)"
    try:
        model = smf.ols(formula, data=working).fit()
        return model
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"    Failed to fit model for dependent '{dependent_var}': {exc}")
        return None


def format_coefficients(model) -> Tuple[Dict[str, str], Dict[str, float]]:
    formatted = {}
    numeric = {}
    for var in INDEPENDENT_VARS:
        if var not in model.params.index:
            formatted[var] = "-"
            numeric[f"{var}_coef"] = np.nan
            continue
        coef = model.params[var]
        se = model.bse[var]
        p_value = model.pvalues[var]
        stars = significance_stars(p_value)
        formatted[var] = f"{coef:.4f} ({se:.4f}){stars}"
        numeric[f"{var}_coef"] = coef
    return formatted, numeric


def build_output_rows(
    plant_df: pd.DataFrame,
    metadata_lookup: pd.DataFrame,
    ba: str,
    model,
) -> Dict[str, object]:
    plant_id = str(int(plant_df["id"].iloc[0]))
    formatted, numeric = format_coefficients(model)

    meta_values = {col: "" for col in META_COLUMNS}
    if (ba, plant_id) in metadata_lookup.index:
        meta_row = metadata_lookup.loc[(ba, plant_id)]
        if isinstance(meta_row, pd.DataFrame):
            meta_row = meta_row.iloc[0]
        for col in META_COLUMNS:
            meta_values[col] = meta_row.get(col, "")

    row = {
        "Plant ID": plant_id,
        **formatted,
        "R-squared": model.rsquared,
        "Num of Obs": int(model.nobs),
        **meta_values,
    }
    row.update(numeric)
    return row


def run_plant_regressions_for_ba(
    ba: str,
    df_merged: pd.DataFrame,
    metadata_lookup: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    results = {key: [] for key in OUTPUT_SPECS.keys()}
    unique_plants = sorted(df_merged["id"].unique())

    print(f"Running plant-level regressions for {ba}: {len(unique_plants)} plants")

    for plant_id in unique_plants:
        plant_df = df_merged[df_merged["id"] == plant_id]

        for output_key, spec in OUTPUT_SPECS.items():
            model = fit_single_model(plant_df, spec["dependent_var"], ba)
            if model is None:
                continue
            row = build_output_rows(plant_df, metadata_lookup, ba, model)
            results[output_key].append(row)

    final_results = {}
    for output_key, rows in results.items():
        if not rows:
            continue
        df = pd.DataFrame(rows)
        ordered_cols = [
            "Plant ID",
            *INDEPENDENT_VARS,
            "R-squared",
            "Num of Obs",
            *META_COLUMNS,
            *(f"{var}_coef" for var in ["solar_generation_mw", "wind_generation_mw"]),
        ]
        # Keep only columns that exist; metadata might be missing.
        ordered_cols = [col for col in ordered_cols if col in df.columns]
        df = df[ordered_cols]
        final_results[output_key] = df

    return final_results


def save_results(ba: str, frames: Dict[str, pd.DataFrame], suffix: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for key, df in frames.items():
        filename = f"{ba}_{OUTPUT_SPECS[key]['filename_suffix']}{suffix}.csv"
        output_path = RESULTS_DIR / filename
        df.to_csv(output_path, index=False)
        print(f"  Saved {OUTPUT_SPECS[key]['description']} results to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run plant-level regressions per BA.")
    parser.add_argument(
        "--bas",
        nargs="+",
        default=["CAISO"],
        help="Balancing authorities to process (default: CAISO).",
    )
    parser.add_argument(
        "--metadata-file",
        default=str(DEFAULT_METADATA),
        help="Path to the metadata CSV produced by extract_plant_metadata.py",
    )
    parser.add_argument(
        "--output-suffix",
        default="_temp",
        help="Suffix appended to the output filenames (default: _temp).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    metadata_lookup = load_metadata(Path(args.metadata_file))

    for ba in args.bas:
        if ba not in BA_MAPPING:
            print(f"Skipping unknown BA '{ba}'")
            continue

        df_merged = process_ba_data(ba)
        if df_merged is None or df_merged.empty:
            print(f"No merged data available for {ba}")
            continue

        frames = run_plant_regressions_for_ba(ba, df_merged, metadata_lookup)
        if not frames:
            print(f"No regression outputs generated for {ba}")
            continue

        save_results(ba, frames, args.output_suffix)


if __name__ == "__main__":
    main()

