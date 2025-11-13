# Regression Analysis Workflow

This repository contains the code used to quantify the emissions impacts of renewable generation across U.S. balancing authorities (BAs). The analysis spans daily panel regressions, figure generation, and high-memory hourly regressions.

## Data Access

All required processed inputs (CEMS and ISO generation data) are bundled in the Zenodo deposit: [US emissions impacts - hourly regression data](https://zenodo.org/records/17306299). Download the archive and extract the `data/` folder at the repository root before running any scripts.

## Prerequisites

Install Python dependencies:
```bash
pip install -r requirements.txt
```

The code expects the following directory structure after unpacking the Zenodo archive:
- `data/CEMS_processed/` — hourly stack emissions by BA
- `data/processed/` — ISO hourly generation mix

Results are written to:
- `results/` — regression tables and summaries
- `figures/` — publication-quality figure outputs

## Standard Analysis Run Order

1. **Daily regression backbone**  
   ```bash
   cd scripts
   python regression_analysis.py
   ```  
   Generates BA-level regression outputs consumed by the figure scripts.

2. **Figures for the main text**  
   Run each script in sequence while staying inside `scripts/`:
   ```bash
   python generate_figure1.py
   python generate_figure2.py
   python generate_figure3.py
   python generate_figure4.py
   python generate_figure5a.py
   python generate_figure5b.py
   ```  
   Each script saves its artifact to `../figures/`.

3. **Hourly regression for SI tables (high memory)**  
   The hourly workflow uses multi-year CEMS microdata and typically exceeds laptop memory. Execute `python hourly_regression_analysis.py` on a VM or HPC node with at least 64 GB RAM. The script mirrors the daily regression outputs but at hourly granularity and stores the summaries in `results/`.

4. **Validate outputs**  
   - Confirm regression CSVs and LaTeX tables in `results/` (e.g., `main_regression.tex`, `emissions_regression.tex`, `intensity_regression.tex`, `displacement_effectiveness.tex`, and `*_hourly_regression_results.csv`).  
   - Confirm figures 1–5b in `figures/`.

## Methodological Notes

- Balanced panel regression with fixed effects for facility ID, month, and year.
- Dependent variables include generation, CO₂/SO₂/NOₓ mass, and emissions intensity.  
- Core regressors: solar generation, wind generation, residual demand, wind ramp, and solar ramp, with all logs taken after shifting by one where needed.

Refer to the scripts in `scripts/` for implementation details and any optional flags or sampling logic.

## Author

Dhruv Suri