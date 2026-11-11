# Output manifest

This file is generated after the pipeline finishes. Interpret results as descriptive and decision-support evidence; do not read scores as causal effects.

## Main artifacts

- `processed/state_year_panel.csv`: 2007--2020 state-year panel.
- `processed/state_current_profile.csv`: latest-available planning profile; snapshot years remain explicit.
- `models/temporal_metrics.csv`: rolling-origin forecast metrics.
- `nsga2/nsga2_solutions.csv`: Pareto-efficient allocations.
- `nsga2/baseline_allocations.csv`: transparent allocation baselines.
- `statistics/explainability_importance.csv`: surrogate permutation importance.
- `statistics/statistical_tests.csv`: non-parametric tests and bootstrap intervals.
- `tables/`: three CSV and LaTeX tables.
- `figures/`: one vector PDF per figure.

## Interpretation rule

A state is prioritized only when it repeatedly receives capacity across scenarios/seeds and remains feasible under the explicit energy-pressure constraint. The framework does not claim that an allocation causes economic growth or emissions reduction.
