#!/usr/bin/env python3
"""
Generate daily and hourly correlation heatmaps for BA-level variables.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BA_MAPPING = {
    "CAISO": "CISO",
    "ERCOT": "ERCO",
    "ISONE": "ISNE",
    "MISO": "MISO",
    "NYISO": "NYIS",
    "PJM": "PJM",
    "SWPP": "SWPP",
}

LABEL_MAP = {
    "gross_load_mw": "Gross Load",
    "co2_mass_shorttons": "CO2 Mass",
    "so2_mass_kg": "SO2 Mass",
    "nox_mass_kg": "NOx Mass",
    "co2_emissions_intensity": "CO2 Intensity",
    "so2_emissions_intensity": "SO2 Intensity",
    "nox_emissions_intensity": "NOx Intensity",
    "solar_generation_mw": "Solar Generation",
    "wind_generation_mw": "Wind Generation",
    "residual_demand_mw": "Residual Demand",
    "solar_ramp": "Solar Ramp",
    "wind_ramp": "Wind Ramp",
}

CORR_COLS = list(LABEL_MAP.keys())


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_inputs(ba: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = _repo_root()
    cems_path = root / "data" / "CEMS_processed" / f"{ba}.csv"
    gen_path = root / "data" / "processed" / f"{BA_MAPPING[ba]}.csv"

    cems = pd.read_csv(cems_path)
    gen = pd.read_csv(gen_path)
    return cems, gen


def build_hourly_ba_dataframe(cems: pd.DataFrame, gen: pd.DataFrame) -> pd.DataFrame:
    cems = cems.copy()
    gen = gen.copy()

    cems["datetime"] = pd.to_datetime(cems["Date"])
    cems = cems.groupby("datetime", as_index=False).sum(numeric_only=True)

    keep_cols = [
        "Local time",
        "NG: SUN",
        "NG: WND",
        "D",
        "NG: WAT",
        "TI",
    ]
    gen = gen[keep_cols].copy()
    gen = gen.rename(
        columns={
            "Local time": "datetime",
            "NG: SUN": "solar_generation_mw",
            "NG: WND": "wind_generation_mw",
            "D": "demand_mw",
            "NG: WAT": "hydro_generation_mw",
            "TI": "imports_mw",
        }
    )
    gen["datetime"] = pd.to_datetime(gen["datetime"])

    merged = cems.merge(gen, on="datetime", how="left")
    merged = merged[
        (merged["datetime"] >= "2019-01-01") & (merged["datetime"] <= "2023-12-31 23:59:59")
    ].copy()

    merged = merged.rename(
        columns={
            "Gross Load (MW)": "gross_load_mw",
            "CO2 Mass (short tons)": "co2_mass_shorttons",
        }
    )
    merged["so2_mass_kg"] = merged["SO2 Mass (lbs)"] * 0.453592
    merged["nox_mass_kg"] = merged["NOx Mass (lbs)"] * 0.453592

    merged["co2_emissions_intensity"] = merged["co2_mass_shorttons"] / merged["gross_load_mw"]
    merged["so2_emissions_intensity"] = merged["so2_mass_kg"] / merged["gross_load_mw"]
    merged["nox_emissions_intensity"] = merged["nox_mass_kg"] / merged["gross_load_mw"]
    for col in ["co2_emissions_intensity", "so2_emissions_intensity", "nox_emissions_intensity"]:
        merged[col] = merged[col].replace([np.inf, -np.inf], np.nan)

    merged["residual_demand_mw"] = (
        merged["demand_mw"] - merged["hydro_generation_mw"] + merged["imports_mw"]
    )

    merged = merged.sort_values("datetime")
    merged["solar_ramp"] = merged["solar_generation_mw"].diff().abs()
    merged["wind_ramp"] = merged["wind_generation_mw"].diff().abs()

    return merged


def build_daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    df["date"] = df["datetime"].dt.floor("D")
    df["hour"] = df["datetime"].dt.hour

    # Match daily ramp logic used in panel prep: exclude first hour in each day.
    df.loc[df["hour"] == 0, "solar_ramp"] = np.nan
    df.loc[df["hour"] == 0, "wind_ramp"] = np.nan

    agg_cols = [
        "gross_load_mw",
        "co2_mass_shorttons",
        "so2_mass_kg",
        "nox_mass_kg",
        "solar_generation_mw",
        "wind_generation_mw",
        "residual_demand_mw",
        "solar_ramp",
        "wind_ramp",
    ]
    daily = df.groupby("date", as_index=False)[agg_cols].sum(min_count=1)

    daily["co2_emissions_intensity"] = daily["co2_mass_shorttons"] / daily["gross_load_mw"]
    daily["so2_emissions_intensity"] = daily["so2_mass_kg"] / daily["gross_load_mw"]
    daily["nox_emissions_intensity"] = daily["nox_mass_kg"] / daily["gross_load_mw"]
    for col in ["co2_emissions_intensity", "so2_emissions_intensity", "nox_emissions_intensity"]:
        daily[col] = daily[col].replace([np.inf, -np.inf], np.nan)

    return daily


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    corr = df[CORR_COLS].corr()
    return corr.rename(index=LABEL_MAP, columns=LABEL_MAP)


def save_heatmap(corr: pd.DataFrame, title: str, output_path: Path) -> None:
    plt.figure(figsize=(12, 9))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8},
    )
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_combined(daily_corr: pd.DataFrame, hourly_corr: pd.DataFrame, ba: str, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    sns.heatmap(
        daily_corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        linewidths=0.3,
        cbar=False,
        ax=axes[0],
    )
    axes[0].set_title(f"{ba} Daily Correlations")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(
        hourly_corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        linewidths=0.3,
        cbar=True,
        ax=axes[1],
    )
    axes[1].set_title(f"{ba} Hourly Correlations")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].tick_params(axis="y", rotation=0)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(ba: str = "CAISO") -> None:
    cems, gen = load_inputs(ba)
    hourly = build_hourly_ba_dataframe(cems, gen)
    daily = build_daily_from_hourly(hourly)

    hourly_corr = correlation_matrix(hourly)
    daily_corr = correlation_matrix(daily)

    out_dir = _repo_root() / "results" / "statistical_analysis"
    daily_path = out_dir / f"{ba}_daily_correlation.png"
    hourly_path = out_dir / f"{ba}_hourly_correlation.png"
    combined_path = out_dir / "correlation_heatmaps.png"

    save_heatmap(daily_corr, f"{ba} Daily Correlation Matrix", daily_path)
    save_heatmap(hourly_corr, f"{ba} Hourly Correlation Matrix", hourly_path)
    save_combined(daily_corr, hourly_corr, ba, combined_path)

    print(f"Saved: {daily_path}")
    print(f"Saved: {hourly_path}")
    print(f"Saved: {combined_path}")


if __name__ == "__main__":
    main("CAISO")
