from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.common import load_config, output_root, write_manifest


PHASES = [
    ("ingest", "src/ingest_sources.py"),
    ("panel", "src/build_panel.py"),
    ("temporal", "src/temporal_models.py"),
    ("optimization", "src/nsga2_planning.py"),
    ("explainability", "src/explainability.py"),
    ("statistics", "src/statistics.py"),
    ("tables", "src/tables.py"),
    ("figures", "src/figures.py"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Brazilian state-level AI data-center pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skip", action="append", default=[], choices=[name for name, _ in PHASES])
    parser.add_argument("--only", choices=[name for name, _ in PHASES])
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_config(config_path)
    root = output_root(config)
    write_manifest(config)

    selected = [args.only] if args.only else [name for name, _ in PHASES if name not in args.skip]
    for name, script in PHASES:
        if name not in selected:
            continue
        print(f"\n=== phase: {name} ===", flush=True)
        command = [sys.executable, str(project_root / script), "--config", str(config_path)]
        result = subprocess.run(command, cwd=project_root)
        if result.returncode:
            raise SystemExit(f"Phase {name!r} failed with exit code {result.returncode}")

    manifest = root / "insight_manifest.md"
    manifest.write_text(
        "# Output manifest\n\n"
        "This file is generated after the pipeline finishes. Interpret results as descriptive and decision-support evidence; do not read scores as causal effects.\n\n"
        "## Main artifacts\n\n"
        "- `processed/state_year_panel.csv`: 2007--2020 state-year panel.\n"
        "- `processed/state_current_profile.csv`: latest-available planning profile; snapshot years remain explicit.\n"
        "- `models/temporal_metrics.csv`: rolling-origin forecast metrics.\n"
        "- `nsga2/nsga2_solutions.csv`: Pareto-efficient allocations.\n"
        "- `nsga2/baseline_allocations.csv`: transparent allocation baselines.\n"
        "- `statistics/explainability_importance.csv`: surrogate permutation importance.\n"
        "- `statistics/statistical_tests.csv`: non-parametric tests and bootstrap intervals.\n"
        "- `tables/`: three CSV and LaTeX tables.\n"
        "- `figures/`: one vector PDF per figure.\n\n"
        "## Interpretation rule\n\n"
        "A state is prioritized only when it repeatedly receives capacity across scenarios/seeds and remains feasible under the explicit energy-pressure constraint. The framework does not claim that an allocation causes economic growth or emissions reduction.\n",
        encoding="utf-8",
    )

    print(f"\nCompleted. Results are in: {root}")


if __name__ == "__main__":
    main()
