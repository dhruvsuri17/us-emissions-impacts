#!/usr/bin/env python3
"""
Generate SI statistical analysis artifacts for all balancing authorities:
- Daily and hourly correlation heatmaps
- Statistical test summary table
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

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
STAT_TEST_VARS = [
    "gross_load_mw",
    "solar_generation_mw",
    "wind_generation_mw",
    "residual_demand_mw",
]
START_DATE = pd.Timestamp("2019-01-01")
END_DATE = pd.Timestamp("2023-12-31 23:59:59")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def output_dir() -> Path:
    return repo_root() / "results" / "statistical_analysis_SI"


def load_inputs(ba: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = repo_root()
    cems_path = root / "data" / "CEMS_processed" / f"{ba}.csv"
    gen_path = root / "data" / "processed" / f"{BA_MAPPING[ba]}.csv"
    return pd.read_csv(cems_path), pd.read_csv(gen_path)


def build_hourly_panel_dataframe(cems: pd.DataFrame, gen: pd.DataFrame) -> pd.DataFrame:
    cems = cems.copy()
    gen = gen.copy()

    cems["datetime"] = pd.to_datetime(cems["Date"])
    cems = cems.groupby(["datetime", "Facility ID"], as_index=False).sum(numeric_only=True)

    gen_cols = ["Local time", "NG: SUN", "NG: WND", "D", "NG: WAT", "TI"]
    gen = gen[gen_cols].copy()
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
    merged = merged[(merged["datetime"] >= START_DATE) & (merged["datetime"] <= END_DATE)].copy()

    merged = merged.rename(
        columns={"Gross Load (MW)": "gross_load_mw", "CO2 Mass (short tons)": "co2_mass_shorttons"}
    )
    merged["so2_mass_kg"] = merged["SO2 Mass (lbs)"] * 0.453592
    merged["nox_mass_kg"] = merged["NOx Mass (lbs)"] * 0.453592

    merged["co2_emissions_intensity"] = merged["co2_mass_shorttons"] / merged["gross_load_mw"]
    merged["so2_emissions_intensity"] = merged["so2_mass_kg"] / merged["gross_load_mw"]
    merged["nox_emissions_intensity"] = merged["nox_mass_kg"] / merged["gross_load_mw"]
    for col in ["co2_emissions_intensity", "so2_emissions_intensity", "nox_emissions_intensity"]:
        merged[col] = merged[col].replace([np.inf, -np.inf], np.nan)

    merged["residual_demand_mw"] = merged["demand_mw"] - merged["hydro_generation_mw"] + merged["imports_mw"]

    merged = merged.sort_values("datetime")
    merged["solar_ramp"] = merged["solar_generation_mw"].diff().abs()
    merged["wind_ramp"] = merged["wind_generation_mw"].diff().abs()
    merged.loc[merged["datetime"].dt.hour == 0, "solar_ramp"] = np.nan
    merged.loc[merged["datetime"].dt.hour == 0, "wind_ramp"] = np.nan
    return merged


def build_hourly_ba_dataframe(cems: pd.DataFrame, gen: pd.DataFrame) -> pd.DataFrame:
    """Build BA-level hourly series with plant metrics aggregated once per timestamp."""
    cems = cems.copy()
    gen = gen.copy()

    cems["datetime"] = pd.to_datetime(cems["Date"])
    cems_ba = cems.groupby("datetime", as_index=False).sum(numeric_only=True)

    gen_cols = ["Local time", "NG: SUN", "NG: WND", "D", "NG: WAT", "TI"]
    gen_ba = gen[gen_cols].copy().rename(
        columns={
            "Local time": "datetime",
            "NG: SUN": "solar_generation_mw",
            "NG: WND": "wind_generation_mw",
            "D": "demand_mw",
            "NG: WAT": "hydro_generation_mw",
            "TI": "imports_mw",
        }
    )
    gen_ba["datetime"] = pd.to_datetime(gen_ba["datetime"])

    merged = cems_ba.merge(gen_ba, on="datetime", how="left")
    merged = merged[(merged["datetime"] >= START_DATE) & (merged["datetime"] <= END_DATE)].copy()
    merged = merged.rename(
        columns={"Gross Load (MW)": "gross_load_mw", "CO2 Mass (short tons)": "co2_mass_shorttons"}
    )
    merged["so2_mass_kg"] = merged["SO2 Mass (lbs)"] * 0.453592
    merged["nox_mass_kg"] = merged["NOx Mass (lbs)"] * 0.453592
    merged["co2_emissions_intensity"] = merged["co2_mass_shorttons"] / merged["gross_load_mw"]
    merged["so2_emissions_intensity"] = merged["so2_mass_kg"] / merged["gross_load_mw"]
    merged["nox_emissions_intensity"] = merged["nox_mass_kg"] / merged["gross_load_mw"]
    for col in ["co2_emissions_intensity", "so2_emissions_intensity", "nox_emissions_intensity"]:
        merged[col] = merged[col].replace([np.inf, -np.inf], np.nan)
    merged["residual_demand_mw"] = merged["demand_mw"] - merged["hydro_generation_mw"] + merged["imports_mw"]
    merged = merged.sort_values("datetime")
    merged["solar_ramp"] = merged["solar_generation_mw"].diff().abs()
    merged["wind_ramp"] = merged["wind_generation_mw"].diff().abs()
    merged.loc[merged["datetime"].dt.hour == 0, "solar_ramp"] = np.nan
    merged.loc[merged["datetime"].dt.hour == 0, "wind_ramp"] = np.nan
    return merged


def build_daily_panel_dataframe(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    df["date"] = df["datetime"].dt.floor("D")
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
    daily = df.groupby(["date", "Facility ID"], as_index=False)[agg_cols].sum(min_count=1)
    daily["co2_emissions_intensity"] = daily["co2_mass_shorttons"] / daily["gross_load_mw"]
    daily["so2_emissions_intensity"] = daily["so2_mass_kg"] / daily["gross_load_mw"]
    daily["nox_emissions_intensity"] = daily["nox_mass_kg"] / daily["gross_load_mw"]
    for col in ["co2_emissions_intensity", "so2_emissions_intensity", "nox_emissions_intensity"]:
        daily[col] = daily[col].replace([np.inf, -np.inf], np.nan)
    return daily


def build_daily_ba_dataframe(hourly_ba: pd.DataFrame) -> pd.DataFrame:
    """Aggregate BA-level hourly series to BA-level daily totals for statistical tests."""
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
    df = hourly_ba.copy()
    df["date"] = df["datetime"].dt.floor("D")
    ba_daily = df.groupby("date", as_index=False)[agg_cols].sum(min_count=1)
    ba_daily["co2_emissions_intensity"] = ba_daily["co2_mass_shorttons"] / ba_daily["gross_load_mw"]
    ba_daily["so2_emissions_intensity"] = ba_daily["so2_mass_kg"] / ba_daily["gross_load_mw"]
    ba_daily["nox_emissions_intensity"] = ba_daily["nox_mass_kg"] / ba_daily["gross_load_mw"]
    for col in ["co2_emissions_intensity", "so2_emissions_intensity", "nox_emissions_intensity"]:
        ba_daily[col] = ba_daily[col].replace([np.inf, -np.inf], np.nan)
    return ba_daily


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    corr = df[CORR_COLS].corr()
    return corr.rename(index=LABEL_MAP, columns=LABEL_MAP)


def save_heatmap(corr: pd.DataFrame, title: str, out_path: Path) -> None:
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _safe_shapiro(series: pd.Series, sample_size: int = 5000) -> tuple[float, float]:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return np.nan, np.nan
    if len(clean) > sample_size:
        clean = clean.sample(sample_size, random_state=42)
    w, p = stats.shapiro(clean.values)
    return float(w), float(p)


def _durbin_watson_stat(series: pd.Series) -> float:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return np.nan
    return float(durbin_watson(clean.values))


def _breusch_pagan_stat(series: pd.Series) -> tuple[float, float]:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if len(clean) < 10:
        return np.nan, np.nan
    x = sm.add_constant(np.arange(len(clean)))
    model = sm.OLS(clean.values, x).fit()
    lm_stat, lm_pvalue, _, _ = het_breuschpagan(model.resid, model.model.exog)
    return float(lm_stat), float(lm_pvalue)


def compute_statistical_tests(ba: str, daily: pd.DataFrame) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for var in STAT_TEST_VARS:
        s = daily[var].replace([np.inf, -np.inf], np.nan).dropna()
        n = int(len(s))
        mean = float(s.mean()) if n else np.nan
        std = float(s.std()) if n else np.nan
        shap_w, shap_p = _safe_shapiro(s)
        dw = _durbin_watson_stat(s)
        bp_stat, bp_p = _breusch_pagan_stat(s)
        rows.append(
            {
                "BA": ba,
                "Variable": var,
                "N": n,
                "Mean": mean,
                "Std": std,
                "Shapiro_W": shap_w,
                "Shapiro_p": shap_p,
                "Durbin_Watson": dw,
                "Breusch_Pagan_stat": bp_stat,
                "Breusch_Pagan_p": bp_p,
            }
        )
    return rows


def generate_for_ba(ba: str) -> List[Dict[str, float]]:
    cems, gen = load_inputs(ba)
    hourly = build_hourly_panel_dataframe(cems, gen)
    daily = build_daily_panel_dataframe(hourly)
    hourly_ba = build_hourly_ba_dataframe(cems, gen)
    daily_ba = build_daily_ba_dataframe(hourly_ba)

    hourly_corr = correlation_matrix(hourly)
    daily_corr = correlation_matrix(daily)

    out = output_dir()
    save_heatmap(daily_corr, f"{ba} Daily Correlation Matrix", out / f"{ba}_daily_correlation.png")
    save_heatmap(hourly_corr, f"{ba} Hourly Correlation Matrix", out / f"{ba}_hourly_correlation.png")

    return compute_statistical_tests(ba, daily_ba)


def main() -> None:
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, float]] = []
    for ba in BA_MAPPING:
        print(f"Generating SI statistical analysis for {ba}...")
        all_rows.extend(generate_for_ba(ba))

    results_df = pd.DataFrame(all_rows)
    results_csv = out / "statistical_test_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"Saved: {results_csv}")


if __name__ == "__main__":
    main()
