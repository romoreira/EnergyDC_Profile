from __future__ import annotations

"""Build a compact ZIP bundle for independent result analysis.

The bundle contains the curated PDF figures from ``paper_results/figures`` and
complementary tables/metadata from the generated result tree. It intentionally
does not include the original source datasets or the complete raw archive.

Run from the repository root:

    python3 build_analysis_bundle.py --repo .
"""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path


DEFAULT_SOURCE = Path("/mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(source: Path, destination: Path, manifest: list[dict], kind: str, role: str) -> None:
    if not source.exists() or not source.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    manifest.append(
        {
            "kind": kind,
            "role": role,
            "path": str(destination),
            "source": str(source),
            "size_bytes": destination.stat().st_size,
            "sha256": sha256(destination),
        }
    )


def write_readme(path: Path, source: Path, manifest: list[dict]) -> None:
    figures = sum(row["kind"] == "figure" for row in manifest)
    tables = sum(row["kind"] == "table" for row in manifest)
    metadata = sum(row["kind"] == "metadata" for row in manifest)
    text = f"""# EnergyDC Profile analysis bundle

This bundle contains the selected evidence for analysing the Brazilian
data-center and AI infrastructure planning study.

Source result directory:

`{source}`

## Contents

- `figures/`: curated vector PDFs. These are the manuscript-facing plots and
  maps; old exploratory PDFs are not included.
- `tables/`: complementary numerical tables. They retain full metrics,
  uncertainty, diagnostics, and state profiles rather than duplicating the
  plotted values only.
- `metadata/`: objective definitions, forecast selection, phase metadata, and
  source provenance.
- `bundle_manifest.csv`: file provenance and SHA-256 checksums.

Counts: **{figures} figures**, **{tables} tables**, **{metadata} metadata files**.

## Main questions supported by the bundle

1. Which forecast model was selected and why?
2. Does the improved NSGA-II improve Pareto quality relative to the original
   formulation and robust baselines?
3. Which objective formulation is sufficient: four, five, six, seven, or eight
   objectives?
4. Is the optimizer stable across the 20 random seeds?
5. Which states receive capacity and how do carbon and concentration trade off?

The bundle is for analysis. It does not contain the original raw datasets;
those remain in the local data directory and in the complete generated archive.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    repo = args.repo.expanduser().resolve()
    source = args.source.expanduser().resolve()
    output = (args.output.expanduser().resolve() if args.output else repo / "analysis_bundle.zip")
    paper_root = repo / "paper_results"
    figure_root = paper_root / "figures"
    if not figure_root.exists():
        raise FileNotFoundError(
            f"Curated figures not found: {figure_root}. Run make_paper_figures_v2.py first."
        )
    if not source.exists():
        raise FileNotFoundError(f"Generated results not found: {source}")

    manifest: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="energy_dc_analysis_bundle_") as temporary:
        staging = Path(temporary) / "energy_dc_profile_analysis"
        (staging / "figures").mkdir(parents=True)
        (staging / "tables").mkdir(parents=True)
        (staging / "metadata").mkdir(parents=True)

        for figure in sorted(figure_root.glob("*.pdf")):
            copy_file(figure, staging / "figures" / figure.name, manifest, "figure", "curated manuscript figure")

        # These tables add information beyond the exact values shown in a plot:
        # complete metrics, uncertainty, diagnostics, and provenance.
        table_specs = [
            ("processed/state_current_profile.csv", "state_profile_full.csv", "state-level predictors and composite scores"),
            ("processed/missingness_report.csv", "data_missingness.csv", "data completeness"),
            ("processed/source_provenance.csv", "source_provenance.csv", "input provenance"),
            ("phase3/models/monthly_forecast_metrics.csv", "forecast_metrics_full.csv", "all forecast metrics, not only RMSE"),
            ("phase3_improved/diagnostics/algorithm_comparison.csv", "algorithm_comparison_full.csv", "solution counts, Pareto metrics and fixed-index diagnostics"),
            ("phase3_improved/diagnostics/improved_seed_stability.csv", "improved_seed_stability_summary.csv", "20-seed summary with minimum, maximum and coefficient of variation"),
            ("phase4/diagnostics/ablation_metrics.csv", "objective_ablation_full.csv", "native, common and union quality metrics"),
            ("phase4/diagnostics/ablation_seed_stability.csv", "objective_ablation_seed_stability.csv", "stability of every objective formulation"),
            ("figures/map_state_summary.csv", "map_state_values.csv", "state-level values used by the maps"),
        ]
        for relative, name, role in table_specs:
            copy_file(source / relative, staging / "tables" / name, manifest, "table", role)

        metadata_specs = [
            ("phase3_improved/forecast_selection.json", "forecast_selection.json", "selected forecast model"),
            ("phase3_improved/comparison_metadata.json", "phase3_improved_metadata.json", "improved optimizer settings"),
            ("phase4/phase4_metadata.json", "phase4_metadata.json", "objective ablation provenance"),
            ("phase4/objective_variants.json", "objective_variants.json", "objective definitions"),
            ("source_manifest.json", "source_manifest.json", "source files and ingestion provenance"),
        ]
        for relative, name, role in metadata_specs:
            copy_file(source / relative, staging / "metadata" / name, manifest, "metadata", role)

        write_readme(staging / "README.md", source, manifest)
        manifest_path = staging / "bundle_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["kind", "role", "path", "source", "size_bytes", "sha256"],
            )
            writer.writeheader()
            writer.writerows(manifest)

        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            output.unlink()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(staging.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(staging.parent))

    print(f"[bundle] output={output}")
    print(f"[bundle] figures={sum(row['kind'] == 'figure' for row in manifest)}")
    print(f"[bundle] tables={sum(row['kind'] == 'table' for row in manifest)}")
    print(f"[bundle] metadata={sum(row['kind'] == 'metadata' for row in manifest)}")


if __name__ == "__main__":
    main()

