from __future__ import annotations

"""Collect reproducibility outputs and curated paper artifacts.

Run this file from the local ``EnergyDC_Profile`` repository root. It copies
the generated result tree into ``results_raw`` and creates a curated,
commit-ready ``paper_results`` directory with selected maps, figures, tables,
metadata and a manifest. It never copies the original source datasets.
"""

import argparse
import csv
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_SOURCE = Path("/mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_artifact(
    source: Path,
    destination: Path,
    manifest: list[dict],
    kind: str,
    claim: str,
) -> None:
    record = {
        "kind": kind,
        "claim": claim,
        "source": str(source),
        "destination": str(destination),
        "status": "missing",
        "size_bytes": "",
        "sha256": "",
    }
    if source.exists() and source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        record.update({
            "status": "copied",
            "size_bytes": destination.stat().st_size,
            "sha256": sha256(destination),
        })
    manifest.append(record)


def copy_tree(source_root: Path, destination_root: Path, include_parquet: bool, manifest: list[dict]) -> None:
    for source in sorted(source_root.rglob("*")):
        if not source.is_file():
            continue
        if not include_parquet and source.suffix.lower() == ".parquet":
            continue
        destination = destination_root / source.relative_to(source_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        manifest.append({
            "kind": "raw_result",
            "claim": "complete generated result archive",
            "source": str(source),
            "destination": str(destination),
            "status": "copied",
            "size_bytes": destination.stat().st_size,
            "sha256": sha256(destination),
        })


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "claim", "source", "destination", "status", "size_bytes", "sha256"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_readme(path: Path, source: Path, rows: list[dict]) -> None:
    copied = sum(row["status"] == "copied" for row in rows)
    missing = [row for row in rows if row["status"] == "missing"]
    missing_text = "\n".join(
        f"- `{row['destination']}` ← `{row['source']}` ({row['claim']})"
        for row in missing
    ) or "- None"
    text = f"""# Paper results bundle

Generated: {datetime.now(timezone.utc).isoformat()}

This directory contains the curated artifacts for the Brazilian data-center
and AI infrastructure planning paper. The complete generated output archive is
stored separately in `../results_raw/`.

Source results directory:

`{source}`

## Curated contents

- `figures/`: primary vector PDF figures for the manuscript.
- `tables/`: CSV/LaTeX-ready tables and diagnostic summaries.
- `metadata/`: forecast selection, objective definitions and source manifests.
- `artifact_manifest.csv`: provenance, size and SHA-256 for every copied item.

Copied records: **{copied}**

## Missing artifacts

The collector does not fabricate missing figures. Generate them before
submission if any of the following entries remain missing:

{missing_text}

## Reproducibility order

1. Run the original pipeline and `phase2/validate_nsga2.py`.
2. Run `phase3` and `phase3_improved`.
3. Run `phase4` objective ablation.
4. Run the map generator.
5. Re-run this collector.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument(
        "--exclude-parquet",
        action="store_true",
        help="Do not copy generated parquet files into results_raw",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Only build paper_results; skip the complete results_raw archive",
    )
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    repo = args.repo.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Results source not found: {source}")

    raw_root = repo / "results_raw"
    paper_root = repo / "paper_results"
    manifest: list[dict] = []

    if not args.no_raw:
        raw_root.mkdir(parents=True, exist_ok=True)
        copy_tree(source, raw_root, include_parquet=not args.exclude_parquet, manifest=manifest)

    # Primary figures. These names are stable manuscript-facing names; the
    # original filenames remain available in results_raw.
    figure_specs = [
        ("figures/fig15_brazil_nsga2_allocation_maps.pdf", "figures/fig06_brazil_state_allocations.pdf", "map", "state allocation map"),
        ("figures/fig16_brazil_readiness_map.pdf", "figures/fig07_brazil_readiness.pdf", "map", "descriptive readiness map"),
        ("phase3/figures/fig_phase3_monthly_forecast_validation.pdf", "figures/fig01_forecast_validation.pdf", "figure", "seasonal persistence versus attention LSTM"),
        ("phase3/figures/fig_phase3_pareto_concentration_carbon.pdf", "figures/fig05_pareto_carbon_concentration.pdf", "figure", "carbon and concentration trade-off"),
        ("phase3/figures/fig_phase3_allocation_heatmap.pdf", "figures/fig08_state_allocation_heatmap.pdf", "figure", "state allocation stability"),
        ("phase3_improved/figures/fig_improved_index_comparison.pdf", "figures/fig02_original_vs_improved_index.pdf", "figure", "original versus improved planning index"),
        ("phase3_improved/figures/fig_improved_hypervolume_comparison.pdf", "figures/fig03_algorithm_hypervolume.pdf", "figure", "original versus improved Pareto quality"),
        ("phase3_improved/figures/fig_improved_seed_stability.pdf", "figures/fig09_improved_seed_stability.pdf", "figure", "improved NSGA-II seed stability"),
        ("phase4/figures/fig_phase4_common_hypervolume.pdf", "figures/fig04_objective_ablation_hypervolume.pdf", "figure", "objective-count ablation"),
        ("phase4/figures/fig_phase4_coverage.pdf", "figures/fig04_objective_ablation_coverage.pdf", "figure", "objective-count baseline coverage"),
        ("phase4/figures/fig_phase4_fixed_index.pdf", "figures/fig04_objective_ablation_index.pdf", "figure", "objective-count planning index"),
        ("phase4/figures/fig_phase4_seed_stability.pdf", "figures/fig10_objective_ablation_stability.pdf", "figure", "objective-count seed stability"),
        ("phase4/figures/fig_phase4_hypervolume_heatmap.pdf", "figures/fig04_objective_ablation_heatmap.pdf", "figure", "objective-count hypervolume heatmap"),
    ]
    for relative_source, relative_destination, kind, claim in figure_specs:
        copy_artifact(source / relative_source, paper_root / relative_destination, manifest, kind, claim)

    table_specs = [
        ("phase3/models/monthly_forecast_metrics.csv", "tables/forecast_metrics.csv", "table", "forecast model validation"),
        ("phase3_improved/forecast_selection.json", "metadata/forecast_selection.json", "metadata", "selected forecast model"),
        ("phase3_improved/diagnostics/algorithm_comparison.csv", "tables/algorithm_comparison.csv", "table", "original versus improved optimizer"),
        ("phase3_improved/diagnostics/improved_seed_stability.csv", "tables/improved_seed_stability.csv", "table", "improved optimizer stability"),
        ("phase4/diagnostics/ablation_metrics.csv", "tables/objective_ablation_metrics.csv", "table", "objective-count ablation"),
        ("phase4/diagnostics/ablation_seed_stability.csv", "tables/objective_ablation_seed_stability.csv", "table", "objective-count stability"),
        ("phase4/objective_variants.json", "metadata/objective_variants.json", "metadata", "objective definitions"),
        ("phase4/phase4_metadata.json", "metadata/phase4_metadata.json", "metadata", "phase4 provenance"),
        ("figures/map_state_summary.csv", "tables/map_state_summary.csv", "table", "map values"),
        ("source_manifest.json", "metadata/source_manifest.json", "metadata", "input source manifest"),
    ]
    for relative_source, relative_destination, kind, claim in table_specs:
        copy_artifact(source / relative_source, paper_root / relative_destination, manifest, kind, claim)

    write_manifest(paper_root / "artifact_manifest.csv", manifest)
    write_readme(paper_root / "README.md", source, manifest)
    print(f"[collector] raw archive: {raw_root if not args.no_raw else 'skipped'}")
    print(f"[collector] paper bundle: {paper_root}")
    print(f"[collector] copied={sum(row['status'] == 'copied' for row in manifest)} missing={sum(row['status'] == 'missing' for row in manifest)}")


if __name__ == "__main__":
    main()
