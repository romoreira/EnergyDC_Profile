# State-Level Planning of AI Data-Center Infrastructure

Reproducible Brazilian case study for planning AI data-center capacity under
energy, fixed-broadband, economic, demographic, logistics, renewable-energy,
and carbon constraints.

The project is deliberately modular. It does not place ingestion, forecasting,
NSGA-II, statistics, explainability, and plotting in one opaque script.

## Research question

Which Brazilian states are most prepared to host AI and data-center
infrastructure when energy, fixed-broadband connectivity, economy, demography,
logistics, renewable capacity, and emissions are considered together?

The output is not an unconditional ranking. NSGA-II returns feasible
Pareto-efficient allocations under explicit capacity scenarios and constraints.

## Pipeline phases

1. Ingest and audit ANATEL, IBGE, EPE, SEEG, DNIT, ANEEL, and the MDIC/ABDI PDF.
2. Build a historical state-year panel for 2007–2020.
3. Build a latest-available planning profile with source-year provenance.
4. Run rolling-origin temporal baselines and Attention-LSTM.
5. Solve the allocation problem with NSGA-II.
6. Compare against transparent baselines.
7. Run explainability, statistical tests, sensitivity analysis, figures, and
   tables.

## Run

Place the repository anywhere. The raw data remain untouched.

~~~bash
conda env create -f environment.yml
conda activate energy-dc-profile

python run_pipeline.py --config config.yaml
~~~

For a shorter diagnostic run:

~~~bash
python run_pipeline.py --config config.yaml --skip temporal --skip figures
~~~

The default configuration expects the raw files at:

    /mnt/d/SUSTAINABILITY_TRACE_BRAZIL/

Edit config.yaml if the raw-data location changes.

## Main outputs

    /mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS/
    ├── processed/
    │   ├── state_year_panel.csv
    │   ├── state_current_profile.csv
    │   ├── data_dictionary.csv
    │   ├── source_provenance.csv
    │   ├── missingness_report.csv
    │   └── merge_quality_report.csv
    ├── models/
    ├── nsga2/
    │   ├── nsga2_solutions.csv
    │   ├── baseline_allocations.csv
    │   └── sensitivity_results.csv
    ├── statistics/
    ├── tables/
    ├── figures/
    └── insight_manifest.md

## Methodological safeguards

- The ANATEL density file is treated as fixed-broadband access density per 100
  households, not mobile coverage.
- ANATEL long and wide files are never summed together.
- SEEG uses one metric consistently: Emission and CO2e (t) GWP-AR5.
- The IBGE Especiais/tab01.xls file supplies current-price GDP; production
  accounts are not confused with GDP.
- 2024–2026 DNIT and ANEEL snapshots are not fabricated into historical years.
- No random row split is used for temporal validation.
- All input files and parameters are recorded in run_metadata.json.
- The data-center PDF is used quantitatively only when page, state, value, and
  unit are explicit.

The code is a research implementation. Inspect every generated table and
figure before using the results in a manuscript.

The figure phase now follows the structure of the reference Attention-LSTM +
NSGA-II study: method overview, Attention-LSTM schematic, NSGA-II process,
training/validation curves, forecast-versus-actual validation, actual-versus-
predicted scatter, Pareto trade-offs, baseline-versus-NSGA-II comparison,
explainability, allocation heatmaps, sensitivity, and state ranking.

## What is one run?

`run_pipeline.py` is only the orchestrator. The scientific method is divided
into independent phases so that each artifact can be inspected or rerun:

```text
ingest_sources.py -> build_panel.py -> temporal_models.py -> nsga2_planning.py
                  -> explainability.py -> statistics.py -> tables.py -> figures.py
```

Each phase can be run alone with `python src/<phase>.py --config config.yaml`.
The raw files are not copied into this repository; the configuration points to
the local data root and the generated `source_manifest.json` records hashes.

