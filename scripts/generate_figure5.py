#!/usr/bin/env python3
"""
Generate Figure 5a (generation) and Figure 5b (emissions): plant-level solar and wind
regression coefficients by fuel category for each balancing authority.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
PLANT_REGRESSION_DIR = REPO_ROOT / "results" / "plant_regression"
OUTPUT_DIR = REPO_ROOT / "results"

FUEL_CATEGORIES = ["Coal", "Gas - Combined cycle", "Gas - Combustion turbine"]
ORDERED_BAS = ["CAISO", "ERCOT", "MISO", "NYISO", "SWPP", "PJM", "ISONE"]

SOLAR_COLOR = "#ee9a01"
WIND_COLOR = "#0273b2"


def find_csv(ba: str, kind: str) -> Optional[Path]:
    """Return path to plant regression CSV for a BA; prefers _temp suffix, then base."""
    base = f"{ba}_{kind}_regression"
    for suffix in ("_temp", ""):
        path = PLANT_REGRESSION_DIR / f"{base}{suffix}.csv"
        if path.exists():
            return path
    return None


def load_ba_coefficients(csv_path: Path) -> pd.DataFrame:
    """Aggregate solar/wind coefficients and standard errors by fuel category."""
    df = pd.read_csv(csv_path)
    df = df[df["Fuel Category"].isin(FUEL_CATEGORIES)]

    se_solar = df["solar_generation_mw"].str.extract(r"\((.*?)\)", expand=False)
    se_wind = df["wind_generation_mw"].str.extract(r"\((.*?)\)", expand=False)
    df["solar_se"] = pd.to_numeric(se_solar, errors="coerce")
    df["wind_se"] = pd.to_numeric(se_wind, errors="coerce")

    agg = (
        df.groupby("Fuel Category")
        .agg(
            solar_coef=("solar_generation_mw_coef", "mean"),
            wind_coef=("wind_generation_mw_coef", "mean"),
            solar_error=("solar_se", "mean"),
            wind_error=("wind_se", "mean"),
        )
        .reindex(FUEL_CATEGORIES)
        .reset_index()
    )
    return agg


def _style_panel(ax: plt.Axes, ba: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)


def _empty_panel(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_facecolor("#f7f7f7")
    ax.text(0.5, 0.5, "NA", ha="center", va="center", fontsize=10, color="#999999")


def plot_generation() -> Path:
    """Build Figure 5a: generation coefficients only. Returns path to saved PNG."""
    fig, axs = plt.subplots(1, len(ORDERED_BAS), figsize=(13, 3.5), sharey=False)
    x_pos = np.arange(len(FUEL_CATEGORIES))
    solar_x = x_pos - 0.1
    wind_x = x_pos + 0.0

    for idx, ba in enumerate(ORDERED_BAS):
        ax = axs[idx]
        ax.set_title(ba)
        csv_path = find_csv(ba, "generation")

        if csv_path is not None:
            data = load_ba_coefficients(csv_path)
            ax.errorbar(
                solar_x, data["solar_coef"], yerr=data["solar_error"],
                fmt="o", color=SOLAR_COLOR, label="Solar Coef", capsize=5,
            )
            ax.errorbar(
                wind_x, data["wind_coef"], yerr=data["wind_error"],
                fmt="o", color=WIND_COLOR, label="Wind Coef", capsize=5,
            )
            ax.set_xticks(range(len(FUEL_CATEGORIES)))
            ax.set_xticklabels(["Coal", "NGCC", "NGCT"], rotation=0)
            if ba in ("PJM", "ISONE"):
                ax.set_ylim(-1, 1.75)
            else:
                ax.set_ylim(-1, 1)
            if ba == "CAISO":
                ax.set_yticks([-1, -0.5, 0, 0.5, 1])
                ax.tick_params(axis="y", which="both", labelleft=True)
            elif ba in ("PJM", "ISONE"):
                ax.set_yticks([-1, -0.5, 0, 0.5, 1, 1.5])
                ax.tick_params(axis="y", which="both", labelleft=False)
            else:
                ax.set_yticks([-1, -0.5, 0, 0.5, 1])
                ax.tick_params(axis="y", which="both", labelleft=False)
        else:
            _empty_panel(ax)

        _style_panel(ax, ba)

    fig.text(-0.01, 0.5, "Coefficient", va="center", rotation="vertical", fontsize=12)
    fig.text(-0.01, 0.98, "a", fontsize=14, fontweight="bold", ha="left", va="top")
    fig.subplots_adjust(wspace=1)
    fig.tight_layout()

    out = OUTPUT_DIR / "figure5a_generation.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_emissions() -> Path:
    """Build Figure 5b: emissions coefficients only. ISONE uses right-hand y-axis. Returns path to saved PNG."""
    fig, axs = plt.subplots(1, len(ORDERED_BAS), figsize=(13, 3.5), sharey=False)
    x_pos = np.arange(len(FUEL_CATEGORIES))
    solar_x = x_pos - 0.1
    wind_x = x_pos + 0.0

    for idx, ba in enumerate(ORDERED_BAS):
        ax = axs[idx]
        ax.set_title(ba)
        csv_path = find_csv(ba, "emissions")

        if csv_path is not None:
            data = load_ba_coefficients(csv_path)
            ax.errorbar(
                solar_x, data["solar_coef"], yerr=data["solar_error"],
                fmt="o", color=SOLAR_COLOR, label="Solar Coef", capsize=5,
            )
            ax.errorbar(
                wind_x, data["wind_coef"], yerr=data["wind_error"],
                fmt="o", color=WIND_COLOR, label="Wind Coef", capsize=5,
            )
            ax.set_xticks(range(len(FUEL_CATEGORIES)))
            ax.set_xticklabels(["Coal", "NGCC", "NGCT"], rotation=0)
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)

            if ba == "ISONE":
                ax.set_ylim(-0.55, 0.9)
                ax.tick_params(axis="y", which="both", labelleft=False)
                ax2 = ax.twinx()
                ax2.set_ylim(-0.55, 0.9)
                ax2.set_yticks([-0.5, 0, 0.5, 0.9])
                ax2.tick_params(axis="y", which="both", labelleft=False, labelright=True)
                ax2.spines["top"].set_visible(False)
            else:
                ax.set_ylim(-0.55, 0.21)
                if ba == "CAISO":
                    ax.set_yticks([-0.5, -0.25, 0, 0.2])
                    ax.tick_params(axis="y", which="both", labelleft=True)
                else:
                    ax.set_yticks([-0.5, -0.25, 0, 0.2])
                    ax.tick_params(axis="y", which="both", labelleft=False)
        else:
            _empty_panel(ax)

        _style_panel(ax, ba)

    fig.text(-0.01, 0.5, "Coefficient", va="center", rotation="vertical", fontsize=12)
    fig.text(-0.01, 0.98, "b", fontsize=14, fontweight="bold", ha="left", va="top")
    fig.subplots_adjust(wspace=1)
    fig.tight_layout()

    out = OUTPUT_DIR / "figure5b_emissions.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    out_a = plot_generation()
    out_b = plot_emissions()
    print(f"Figure 5a saved to {out_a}")
    print(f"Figure 5b saved to {out_b}")


if __name__ == "__main__":
    main()
