# Brazil state maps

The script `src/map_figures.py` creates two black-and-white PDF figures from
the existing pipeline outputs:

```bash
conda activate energy-dc-profile
conda install -c conda-forge geopandas
cd ~/VSCodeProject/EnergyDC_Profile/energy_dc_profile_pipeline
python src/map_figures.py --config config.yaml
```

The script can also be copied to the project root and run as
`python3 map_figures.py`; it searches automatically for the pipeline's
`src/common.py` and `config.yaml`. Do **not** install a PyPI package called
`common`; that is unrelated to this project module.

Outputs are written to the configured results directory:

- `fig15_brazil_nsga2_allocation_maps.pdf`: three maps for 250, 500 and 1,000 MW. Darker states receive a larger mean share across feasible NSGA-II solutions; labels identify the five largest shares in each scenario.
- `fig16_brazil_readiness_map.pdf`: the descriptive readiness score, which is not the same as the optimized allocation.
- `map_state_summary.csv`: values used in the maps.

The script first searches for a local geometry, then tries `geobr`, the IBGE
state-malha API, and a GeoJSON mirror generated from IBGE data. The successful
geometry is cached under `processed/brazil_states_ibge.geojson`.
If automatic download is unavailable, download a state GeoJSON and run:

```bash
python src/map_figures.py --config config.yaml --geojson /path/to/brazil_states.geojson
```

The allocation map is the easier figure to interpret: it answers “where does
the optimizer place the new MW under each capacity scenario?” It does not claim
that an allocation causes economic growth or emissions reductions.
