# Forecast-Aware Multiobjective Planning of AI Data Center Infrastructure

## A Brazilian case study

This repository contains the reproducible implementation and generated artifacts for a state-level planning framework for artificial intelligence (AI) and data-center infrastructure in Brazil.

The framework combines energy availability, electricity consumption, fixed-broadband connectivity, gross domestic product (GDP), population, renewable-generation capacity, carbon emissions, and road-based logistics. It compares temporal forecasting models, constructs robust energy scenarios, searches for feasible allocations with the Nondominated Sorting Genetic Algorithm II (NSGA-II), and evaluates the resulting Pareto trade-offs against transparent baselines.

The central research question is:

> Which Brazilian states are most prepared to host AI and data-center infrastructure when energy, connectivity, economy, demography, logistics, renewable capacity, carbon, and spatial concentration are considered together?

The output is a decision-support framework rather than an unconditional state ranking. A state is prioritized when it repeatedly receives feasible capacity across scenarios and random seeds under the explicit model constraints.

---

## ✨ What this repository provides

- 🗂️ Reproducible ingestion of heterogeneous CSV, XLS, XLSX, and PDF sources.
- 🧩 Harmonization of public data into state-year and current-profile panels.
- 📈 Rolling temporal validation with seasonal persistence and Attention-LSTM models.
- 🛡️ Forecast-aware energy bands and feasibility constraints.
- ⚖️ Four- to eight-objective planning formulations.
- 🧬 NSGA-II allocation search with repair, constraints, and multiple seeds.
- 🧪 Comparisons with equal, economic, connectivity, renewable, demographic, logistics, energy-scale, and carbon baselines.
- 📊 Hypervolume, coverage, fixed-index, statistical, sensitivity, and seed-stability analysis.
- 🔍 Surrogate explainability for allocation trade-offs.
- 🗺️ Brazil maps, state rankings, scenario heatmaps, and Pareto plots.
- 📄 CSV, Parquet, LaTeX, JSON, and vector PDF outputs.

---

## 🧭 Method at a glance

The complete framework follows the nine steps shown in the project framework figure:

1. **Data sources** — collect Brazilian public data.
2. **Extraction and harmonization** — parse files and normalize state identifiers.
3. **Data quality and state profile** — audit provenance, missingness, and feature construction.
4. **Temporal validation** — compare forecasting models with rolling holdouts.
5. **Forecast-aware robust scenarios** — convert the selected forecast into conservative energy bounds.
6. **Multiobjective formulation** — define economic, connectivity, renewable, demographic, logistics, energy-scale, carbon, and concentration objectives.
7. **NSGA-II optimization** — search feasible allocations under capacity, energy, state-share, and regional-redundancy constraints.
8. **Validation and explainability** — compare Pareto quality, baselines, objective variants, and random seeds.
9. **Planning outputs** — produce maps, heatmaps, rankings, Pareto plots, tables, and allocation explanations.

The country-portable layer preserves this logic while replacing the sources, administrative unit, temporal series, and local constraints.

---

## 📁 Repository layout

```text
EnergyDC_Profile/
├── README.md
├── energy_dc_profile_pipeline/
│   ├── config.yaml
│   ├── environment.yml
│   ├── run_pipeline.py
│   └── src/
│       ├── common.py
│       ├── ingest_sources.py
│       ├── build_panel.py
│       ├── temporal_models.py
│       ├── nsga2_planning.py
│       ├── explainability.py
│       ├── statistics.py
│       ├── tables.py
│       └── figures.py
├── phase2/
│   └── validate_nsga2.py
├── phase3/
│   ├── config.yml
│   ├── phase3_forecast_aware.py
│   ├── phase3_improved_comparison.py
│   └── phase3_diagnostics.py
├── phase4/
│   ├── config.yml
│   └── phase4_objective_ablation.py
├── maps/
│   ├── map_figures.py
│   └── README_MAPS.md
├── figures/
├── tables/
├── methodology_compact.tex
└── results_and_discussion.tex
```

The `energy_dc_profile_pipeline` directory contains the baseline end-to-end pipeline. `phase2`, `phase3`, `phase4`, and `maps` contain the validation, forecast-aware, ablation, and cartographic extensions used for the final analysis.

---

## 🧾 Data sources

Raw data are intentionally kept outside the Git repository. The default configuration expects them at:

```text
/mnt/d/SUSTAINABILITY_TRACE_BRAZIL/
```

The expected source layout is:

```text
SUSTAINABILITY_TRACE_BRAZIL/
├── ANATEL/
│   └── acessos_banda_larga_fixa/
│       ├── Acessos_Banda_Larga_Fixa_*.csv
│       ├── Acessos_Banda_Larga_Fixa_*_Colunas.csv
│       └── Densidade_Banda_Larga_Fixa.csv
├── DATACENTERS/
│   └── Estudo_Completo_DataCenters_jun2023.pdf
├── DEMOGRAFIA/
│   └── serie_2001_2020_TCU.xls
├── DNIT/
│   ├── contagem_trafego_vmda2022_snv_202301b.xlsx
│   ├── levantamentos_pavimentada_2026_09.csv
│   └── snv_202407a.xlsx
├── EMISSOES/
│   └── Dados-nacionais-14.0.xlsx
├── EPE/
│   ├── Consumo-Mensal-Dicionario-de-Dados.pdf
│   └── Dados_abertos_Consumo_Mensal.xlsx
├── GERACAO_RENOVAVEL/
│   ├── dm-siga-sistema-de-informacoes-de-geracao-da-aneel.pdf
│   ├── siga-empreendimentos-geracao.csv
│   └── siga-empreendimentos-geracao-diario.csv
└── PIB-ESTADUAL/
    ├── Conta_da_Producao_2002_2023_xls/
    └── Especiais_2002_2023_xls/
        ├── tab01.xls
        ├── tab02.xls
        ├── tab03.xls
        ├── tab04.xls
        ├── tab05.xls
        ├── tab06.xls
        └── tab07.xls
```

### Source roles

| Source | Main variables | Role in the framework |
|---|---|---|
| IBGE | GDP, population | Economic and demographic state profile |
| EPE | Monthly electricity consumption | Energy scale and temporal forecasting |
| ANATEL | Fixed-broadband access and density | Connectivity utility |
| SEEG | State-level greenhouse-gas emissions | Carbon objective and carbon intensity |
| ANEEL SIGA | Renewable-generation capacity | Renewable-energy utility |
| DNIT | Pavement, traffic, and road-network information | Logistics proxy |
| Data-center study PDF | Contextual evidence | Qualitative and provenance support |

The ingestion code records discovered files and short SHA-256 hashes in `source_manifest.json`. Raw data are not silently copied, modified, or redistributed by this repository.

---

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd EnergyDC_Profile
```

### 2. Create the Conda environment

```bash
conda env create -f energy_dc_profile_pipeline/environment.yml
conda activate energy-dc-profile
```

If the environment already exists, use:

```bash
conda env update -n energy-dc-profile \
  -f energy_dc_profile_pipeline/environment.yml --prune
conda activate energy-dc-profile
```

The environment includes Python 3.11, pandas, NumPy, SciPy, scikit-learn, statsmodels, Matplotlib, GeoPandas, spreadsheet readers, PDF parsers, PyTorch, `pymoo`, SHAP, and SALib.

> ⚠️ Do not install a package named `common`. The project imports its own module from `energy_dc_profile_pipeline/src/common.py`.

### 3. Configure the data and output roots

Edit `energy_dc_profile_pipeline/config.yaml`:

```yaml
data_root: /mnt/d/SUSTAINABILITY_TRACE_BRAZIL
output_root: /mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS
```

The output directory can be changed to any writable local path.

---

## ▶️ Reproduce the baseline pipeline

Run the complete baseline pipeline from the project root:

```bash
cd energy_dc_profile_pipeline
python run_pipeline.py --config config.yaml
```

The orchestrator executes:

```text
ingest → panel → temporal → optimization → explainability → statistics → tables → figures
```

Run one phase at a time when inspecting intermediate artifacts:

```bash
python run_pipeline.py --config config.yaml --only ingest
python run_pipeline.py --config config.yaml --only panel
python run_pipeline.py --config config.yaml --only temporal
python run_pipeline.py --config config.yaml --only optimization
python run_pipeline.py --config config.yaml --only explainability
python run_pipeline.py --config config.yaml --only statistics
python run_pipeline.py --config config.yaml --only tables
python run_pipeline.py --config config.yaml --only figures
```

Skip selected phases when their outputs already exist:

```bash
python run_pipeline.py --config config.yaml \
  --skip temporal --skip figures
```

The pipeline writes a manifest and does not alter the raw input directory.

---

## 🔬 Extended experiments

### Phase 2 — NSGA-II validation

This phase validates the optimizer against constrained baselines and computes common Pareto-front metrics.

```bash
cd phase2
python3 validate_nsga2.py \
  --config ../energy_dc_profile_pipeline/config.yaml
```

Main outputs:

```text
SUSTAINABILITY_TRACE_BRAZIL_RESULTS/nsga2_validation/
├── validated_nsga2_solutions.csv
├── constrained_baselines.csv
├── combined_pareto_front.csv
├── pareto_metrics.csv
├── method_comparison.csv
├── nsga2_seed_stability.csv
├── nsga2_baseline_tests.csv
├── index_components.csv
├── index_weight_sensitivity.csv
└── fig17--fig21_*.pdf
```

### Phase 3 — Forecast-aware robust planning

Phase 3 uses the monthly electricity panel, selects the forecasting model using rolling holdouts, constructs forecast bounds, and performs a 20-seed robust NSGA-II experiment.

```bash
cd phase3
python3 phase3_forecast_aware.py \
  --config config.yml \
  --seeds 20
```

Run diagnostics after the forecast-aware experiment:

```bash
python3 phase3_diagnostics.py --config config.yml
```

Compare the original and improved optimizer:

```bash
python3 phase3_improved_comparison.py \
  --config config.yml \
  --seeds 20
```

Phase 3 writes to:

```text
SUSTAINABILITY_TRACE_BRAZIL_RESULTS/phase3/
SUSTAINABILITY_TRACE_BRAZIL_RESULTS/phase3_improved/
```

The forecast-aware run compares seasonal persistence and Attention-LSTM. In the reported experiment, seasonal persistence was selected by rolling-holdout RMSE; the Attention-LSTM remains a documented benchmark.

### Phase 4 — Objective-count ablation

Phase 4 evaluates the four-, five-, six-, seven-, and eight-objective formulations in a common normalized reference space.

```bash
cd phase4
python3 phase4_objective_ablation.py \
  --config config.yml \
  --seeds 20
```

The ablation preserves previous results and writes to:

```text
SUSTAINABILITY_TRACE_BRAZIL_RESULTS/phase4/
```

The principal comparison uses common hypervolume, baseline coverage, fixed planning index, and seed stability. The scalar index is not used to alter the optimizer weights after observing the results.

### 🗺️ Maps and spatial outputs

Generate the Brazil allocation maps from the project map directory:

```bash
cd maps
python3 map_figures.py \
  --config ../energy_dc_profile_pipeline/config.yaml
```

If automatic geometry retrieval is unavailable, provide a local IBGE state-boundary GeoJSON:

```bash
python3 map_figures.py \
  --config ../energy_dc_profile_pipeline/config.yaml \
  --geojson /path/to/brazilian_states.geojson
```

Map PDFs are written under the configured output root. The map script uses state codes and does not change the numerical allocation tables.

---

## 📦 Generated output tree

The default output root is:

```text
/mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS/
```

```text
SUSTAINABILITY_TRACE_BRAZIL_RESULTS/
├── source_manifest.json
├── insight_manifest.md
├── logs/
│   ├── ingestion.json
│   └── panel.json
├── processed/
│   ├── state_year_panel.csv
│   ├── state_current_profile.csv
│   ├── data_dictionary.csv
│   ├── source_provenance.csv
│   ├── missingness_report.csv
│   ├── merge_quality_report.csv
│   ├── epe_annual.csv
│   ├── anatel_annual.csv
│   ├── seeg_annual.csv
│   ├── aneel_current.csv
│   └── dnit_current.csv
├── models/
│   ├── temporal_metrics.csv
│   ├── temporal_predictions.csv
│   ├── temporal_errors_by_uf.csv
│   └── lstm_training_history.csv
├── nsga2/
│   ├── nsga2_solutions.csv
│   ├── pareto_front.csv
│   ├── baseline_allocations.csv
│   ├── state_priority.csv
│   └── sensitivity_results.csv
├── nsga2_validation/
├── phase3/
├── phase3_improved/
├── phase4/
├── statistics/
├── tables/
└── figures/
```

### Core artifacts

| Artifact | Interpretation |
|---|---|
| `processed/state_year_panel.csv` | Harmonized historical state-year panel |
| `processed/state_current_profile.csv` | Latest-available state profile used by planning |
| `processed/source_provenance.csv` | Source file and year provenance |
| `processed/missingness_report.csv` | Missing-value audit |
| `models/temporal_metrics.csv` | Rolling-holdout model metrics |
| `models/temporal_predictions.csv` | Actual and predicted temporal values |
| `nsga2/nsga2_solutions.csv` | Feasible NSGA-II candidate allocations |
| `nsga2/baseline_allocations.csv` | Constrained baseline allocations |
| `nsga2/state_priority.csv` | Mean allocated capacity by state |
| `nsga2_validation/pareto_metrics.csv` | Hypervolume and coverage diagnostics |
| `phase3_improved/comparison_metadata.json` | Original versus improved optimizer configuration |
| `phase4/diagnostics/ablation_metrics.csv` | Objective-count ablation results |
| `tables/*.tex` | Manuscript-ready tables |
| `figures/*.pdf` | Vector figures for the manuscript |
| `source_manifest.json` | Input-file inventory and hashes |

---

## 📊 Main empirical findings reproduced by the artifacts

The generated outputs support the following empirical statements:

1. **Forecast selection is data-dependent.** The temporal validation compares seasonal persistence with Attention-LSTM under rolling holdouts. For the reported monthly data, seasonal persistence achieved the lowest average holdout error.
2. **Forecast awareness changes the feasible planning space.** Capacity bounds depend on the lower forecast energy band, utilization, PUE, and the permitted energy-headroom fraction.
3. **The improved optimizer expands Pareto coverage.** The warm-started robust formulation reaches the constrained baseline front across the 250, 500, and 1000 MW scenarios in the reported comparison, while the original phase-3 formulation does not.
4. **The objective count matters.** Four objectives provide weaker baseline coverage than the expanded formulations. The six-objective core provides a compact formulation with high common-space Pareto quality while retaining the main infrastructure dimensions.
5. **The scalar index and the Pareto front answer different questions.** The fixed index summarizes one preference profile; the Pareto set exposes alternative allocations and trade-offs.
6. **State readiness is multidimensional.** Economic scale, connectivity, renewable capacity, carbon intensity, and logistics do not produce the same state ranking.
7. **Seed stability is measured explicitly.** The final experiments use 20 independent seeds per capacity scenario and report the dispersion of the best fixed index.

These statements are descriptive and empirical. They do not imply that a selected allocation causes economic growth, reduces emissions, or guarantees future data-center performance.

---

## 🧮 Optimization formulation

For each capacity scenario $P\in\{250,500,1000\}$ MW, the optimizer assigns $x_u$ MW to each Brazilian state $u$. The implementation enforces:

- total capacity conservation;
- forecast-aware energy headroom;
- a maximum state share;
- regional minimum allocation;
- utilization and PUE assumptions;
- multiobjective utilities for economic value, connectivity, renewable capacity, demographic scale, logistics, energy scale, carbon, and concentration.

The full mathematical description is available in:

```text
methodology_compact.tex
```

The manuscript discussion is available in:

```text
results_and_discussion.tex
```

---

## 🧪 Reproducibility safeguards

- ✅ Raw files remain untouched.
- ✅ Input files are inventoried and hashed.
- ✅ Source years are preserved in the processed tables.
- ✅ ANATEL wide and long files are not double-counted.
- ✅ SEEG emissions use one documented CO2-equivalent convention per run.
- ✅ Current snapshots are not fabricated into historical observations.
- ✅ Temporal validation uses rolling holdouts rather than random row splits.
- ✅ NSGA-II and baseline methods use the same feasibility constraints.
- ✅ Objective-count comparisons use a common normalized reference space.
- ✅ The final optimizer experiments use 20 seeds.
- ✅ Results are written as inspectable tables and vector PDFs.

Before using any result in a manuscript, inspect `source_provenance.csv`, `missingness_report.csv`, the temporal metrics, and the optimization metadata.

---

## 🐛 Troubleshooting

### `CondaValueError: prefix already exists`

The environment already exists. Update it instead of creating it again:

```bash
conda env update -n energy-dc-profile \
  -f energy_dc_profile_pipeline/environment.yml --prune
conda activate energy-dc-profile
```

### `ModuleNotFoundError: No module named 'common'`

Run scripts from their project directory and use the project configuration. Do not install the unrelated PyPI package named `common`.

```bash
cd energy_dc_profile_pipeline
python run_pipeline.py --config config.yaml
```

### `ImportError: cannot import name 'mean' from 'statistics'`

The local file `src/statistics.py` can shadow Python's standard-library module when GeoPandas is imported from an unsuitable working directory. Run the map script from `maps/`, or use the dedicated map environment described in `maps/README_MAPS.md`.

### Missing GeoJSON or HTTP 404 during map generation

Download a Brazilian state-boundary GeoJSON from the IBGE mesh service and pass it explicitly:

```bash
python3 map_figures.py \
  --config ../energy_dc_profile_pipeline/config.yaml \
  --geojson /path/to/brazilian_states.geojson
```

### Missing monthly sequences in Phase 3

Check that the EPE monthly workbook is present at:

```text
<data_root>/EPE/Dados_abertos_Consumo_Mensal.xlsx
```

The forecast-aware phase requires continuous monthly observations after parsing and state normalization.

### Existing outputs from an earlier run

Use a new `output_root` in the configuration when comparing runs. This keeps baseline, improved, and ablation artifacts separate.

---

## 📚 Manuscript support

The repository includes manuscript-facing artifacts that can be copied into a LaTeX project:

```text
methodology_compact.tex       # compact methodology with equations and algorithms
results_and_discussion.tex    # results and discussion draft
tables/*.tex                  # generated LaTeX tables
figures/*.pdf                 # vector figures
```

The methodology refers to the nine numbered stages in the framework figure and uses the same terminology as the code and generated artifacts.

---

## 🔐 Data and licensing note

This repository contains code, configurations, processed artifacts, and documentation. Raw public datasets are not redistributed here. Users must obtain the original files from their respective providers and comply with each provider's terms, attribution requirements, and update schedule.

Generated results should be treated as versioned research artifacts tied to the source-file hashes and configuration used to produce them.

---

## 📬 Citation

If you use this repository, cite the associated manuscript:

```bibtex
@article{forecast_aware_ai_datacenter_brazil,
  title   = {Forecast-Aware Multiobjective Planning for AI Data Center Infrastructure Placement: A Brazilian Case Study},
  author  = {Project authors},
  journal = {Manuscript under review},
  year    = {2026}
}
```

Replace the placeholder citation with the final published bibliographic record when available.

---

## 📄 License

Add the repository license selected by the authors before publication. The license for this code repository does not override the licenses or terms of the original data providers.
