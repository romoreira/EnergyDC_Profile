# Paper results bundle

Generated: 2026-11-11T17:15:34.382829+00:00

This directory contains the curated artifacts for the Brazilian data-center
and AI infrastructure planning paper. The complete generated output archive is
stored separately in `../results_raw/`.

Source results directory:

`/mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS`

## Curated contents

- `figures/`: primary vector PDF figures for the manuscript.
- `tables/`: CSV/LaTeX-ready tables and diagnostic summaries.
- `metadata/`: forecast selection, objective definitions and source manifests.
- `artifact_manifest.csv`: provenance, size and SHA-256 for every copied item.

Copied records: **198**

## Missing artifacts

The collector does not fabricate missing figures. Generate them before
submission if any of the following entries remain missing:

- None

## Reproducibility order

1. Run the original pipeline and `phase2/validate_nsga2.py`.
2. Run `phase3` and `phase3_improved`.
3. Run `phase4` objective ablation.
4. Run the map generator.
5. Re-run this collector.
