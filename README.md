# Forecast-Aware Multiobjective Capacity Allocation for AI Data Centers

Code to reproduce every table and figure of the paper *Forecast-Aware Multiobjective Capacity Allocation for AI Data Centers* (Moreira, Carvalho, Martins, Rodrigues Moreira, de Oliveira Silva).

- **Code:** https://github.com/romoreira/EnergyDC_Profile
- **Data DOI:** [10.5281/zenodo.25339252](https://doi.org/10.5281/zenodo.25339252) (raw public data snapshot and final results)

## Reproduce

```bash
git clone https://github.com/romoreira/EnergyDC_Profile.git && cd EnergyDC_Profile
conda env create -f environment.yml && conda activate energy-dc-profile
mkdir -p data/raw && unzip raw_data.zip -d data/raw      # raw_data.zip from [10.5281/zenodo.25339252](https://doi.org/10.5281/zenodo.25339252)
WORKERS=4 bash reproduce.sh
```

Outputs go to `results/`. No GPU is needed. Paths are set in `config.yaml`. To check the numbers without running anything, download `results.zip` from [10.5281/zenodo.25339252](https://doi.org/10.5281/zenodo.25339252).

## Pipeline

| Step | Folder | What it does |
|---|---|---|
| 1 | `energy_dc_profile_pipeline/` | Reads the public sources and builds the 2007–2020 state panel |
| 2–3 | `phase3/` | Monthly electricity series, forecast comparison on the 12-month holdout, model selection and margin |
| 4 | `phase5/` (`--prepare-only`) | Corrected state profile (GWP-AR5 emissions, operating renewable capacity) |
| 5 | `phase8/` (library in `phase6/`) | SNV road proxy, eight conditions, convex references and 720 NSGA-II runs with feasibility repair |
| 6 | `phase7/` | Rolling-origin backtest of the margin against realized consumption |
| 7 | `make_extra_figures.py` | Data timeline, readiness components, carbon versus concentration |

## Where each paper item comes from

| Paper item | File under `results/` |
|---|---|
| Data availability timeline | `paper_figures/fig_data_availability_timeline.pdf` |
| Readiness components and values | `paper_figures/fig07_readiness_components.pdf`, `paper_figures/readiness_reference.csv` |
| Forecast selection and margin | `phase5/processed/forecast_selection.json` |
| Active bounds | `phase8/figures/fig07_margin_active_bounds.pdf` |
| Margin backtest | `phase7/figures/fig_margin_backtest.pdf`, `phase7/summary.txt` |
| Six-objective candidate sets | `phase8/tables/comparison_metrics.csv`, `phase8/summary.txt` (E) |
| Objective-count ablation | `phase8/tables/comparison_metrics.csv`, `phase8/tables/seed_metrics.csv`, `phase8/summary.txt` (G) |
| Index and set quality by seed | `phase8/figures/fig01_convex_index_gap.pdf`, `phase8/figures/fig03_seed_set_quality.pdf` |
| Mean state shares | `phase8/tables/state_allocations.csv` |
| Redistribution under changed assumptions | `phase8/tables/convex_paired_effects.csv`, `phase8/figures/fig05_beta_carbon_sensitivity.pdf`, `phase8/figures/fig06_profile_update_shift.pdf` |
| Carbon versus concentration | `paper_figures/fig10_pareto_carbon_concentration.pdf` |

## Data

Public Brazilian sources (EPE, IBGE, ANATEL, SEEG, ANEEL-SIGA, DNIT-SNV). Some are revised after publication, so the paper uses the dated snapshot archived at [10.5281/zenodo.25339252](https://doi.org/10.5281/zenodo.25339252), with SHA-256 checksums. Each source keeps its own license.

## License and citation

Code under the MIT License. Please cite the paper and this software (`CITATION.cff`).
