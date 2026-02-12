#!/usr/bin/env python3
"""
Generate SI hourly plant-profile outputs for all BAs:
- Hourly pattern figure by year (2019-2023)
- Hourly summary stats CSV (mean/std by hour)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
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

START_YEAR = 2019
END_YEAR = 2023
YEARS = list(range(START_YEAR, END_YEAR + 1))
YEAR_COLORS = {
    2019: "#1a1a1a",  # black
    2020: "#1b9e77",  # green
    2021: "#66c2a4",  # light green
    2022: "#2b8cbe",  # blue
    2023: "#08519c",  # dark blue
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def output_dir() -> Path:
    return repo_root() / "results" / "plant_profiles_SI"


def load_ba_hourly_aggregated(ba: str) -> pd.DataFrame:
    """Aggregate plant-level CEMS to BA-hourly totals, then compute EI = sum(emissions)/sum(load)."""
    cems_path = repo_root() / "data" / "CEMS_processed" / f"{ba}.csv"
    df = pd.read_csv(cems_path)

    df["datetime"] = pd.to_datetime(df["Date"])
    df = df[(df["datetime"].dt.year >= START_YEAR) & (df["datetime"].dt.year <= END_YEAR)].copy()

    hourly = (
        df.groupby("datetime", as_index=False)[
            ["Gross Load (MW)", "CO2 Mass (short tons)", "SO2 Mass (lbs)", "NOx Mass (lbs)"]
        ]
        .sum()
        .rename(
            columns={
                "Gross Load (MW)": "gross_load_mw",
                "CO2 Mass (short tons)": "co2_mass_shorttons",
                "SO2 Mass (lbs)": "so2_mass_lbs",
                "NOx Mass (lbs)": "nox_mass_lbs",
            }
        )
    )

    # Convert to tons for unit consistency with y-axis labels.
    hourly["so2_mass_tons"] = hourly["so2_mass_lbs"] / 2000.0
    hourly["nox_mass_tons"] = hourly["nox_mass_lbs"] / 2000.0

    # Recalculate EI from aggregated totals as requested.
    load_nonzero = hourly["gross_load_mw"].replace(0, pd.NA)
    hourly["co2_ei_tons_per_mw"] = hourly["co2_mass_shorttons"] / load_nonzero
    hourly["so2_ei_tons_per_mw"] = hourly["so2_mass_tons"] / load_nonzero
    hourly["nox_ei_tons_per_mw"] = hourly["nox_mass_tons"] / load_nonzero

    hourly["year"] = hourly["datetime"].dt.year
    hourly["hour"] = hourly["datetime"].dt.hour
    return hourly


def hourly_stats_table(hourly: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "gross_load_mw",
        "co2_ei_tons_per_mw",
        "so2_ei_tons_per_mw",
        "nox_ei_tons_per_mw",
    ]
    stats_df = hourly.groupby("hour")[metrics].agg(["mean", "std"]).round(4)

    # Match prior style with friendly column names.
    stats_df.columns = pd.MultiIndex.from_tuples(
        [
            (
                "Gross Load (MW)"
                if col[0] == "gross_load_mw"
                else "co2_ei_tons_per_mw"
                if col[0] == "co2_ei_tons_per_mw"
                else "so2_ei_tons_per_mw"
                if col[0] == "so2_ei_tons_per_mw"
                else "nox_ei_tons_per_mw",
                col[1],
            )
            for col in stats_df.columns
        ]
    )
    return stats_df


def plot_hourly_patterns(ba: str, hourly: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("white")
    axes = axes.flatten()

    metric_specs = [
        ("gross_load_mw", "Hourly Generation", "Gross Load (MW)"),
        ("co2_ei_tons_per_mw", "Hourly CO$_2$ Emissions Intensity", "CO$_2$ Emissions Intensity (tons/MW)"),
        ("so2_ei_tons_per_mw", "Hourly SO$_2$ Emissions Intensity", "SO$_2$ Emissions Intensity (tons/MW)"),
        ("nox_ei_tons_per_mw", "Hourly NO$_x$ Emissions Intensity", "NO$_x$ Emissions Intensity (tons/MW)"),
    ]

    for ax, (metric, title, ylabel) in zip(axes, metric_specs):
        profile = (
            hourly.groupby(["year", "hour"], as_index=False)[metric]
            .mean()
            .sort_values(["year", "hour"])
        )

        for year in YEARS:
            year_df = profile[profile["year"] == year]
            if year_df.empty:
                continue
            ax.plot(
                year_df["hour"],
                year_df[metric],
                marker="o",
                markersize=2.5,
                linewidth=1.5,
                label=str(year),
                color=YEAR_COLORS[year],
            )

        ax.set_title(title)
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 23)
        ax.set_xticks(range(0, 24, 2))
        ax.set_facecolor("white")
        ax.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(title="Year", fontsize=9)

    fig.suptitle(f"{ba} Aggregated Hourly Plant Profiles", fontsize=14, y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_for_ba(ba: str) -> None:
    hourly = load_ba_hourly_aggregated(ba)
    stats = hourly_stats_table(hourly)

    out = output_dir()
    fig_path = out / f"comment_1_1_hourly_patterns_{ba}.png"
    csv_path = out / f"comment_1_1_hourly_stats_{ba}.csv"

    plot_hourly_patterns(ba, hourly, fig_path)
    stats.to_csv(csv_path)
    print(f"Saved: {fig_path}")
    print(f"Saved: {csv_path}")


def main() -> None:
    output_dir().mkdir(parents=True, exist_ok=True)
    for ba in BA_MAPPING:
        generate_for_ba(ba)


if __name__ == "__main__":
    main()
