from __future__ import annotations

"""Create a comparison-oriented, manuscript-ready figure set.

The script reads generated outputs from ``/mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS``
and writes eleven vector PDFs to ``paper_results/figures`` in the local
repository. It replaces the old exploratory plots that had duplicated legends,
overlapping labels, or little comparative content.

Run from the EnergyDC_Profile repository root:

    python3 make_paper_figures_v2.py --repo . --clean
"""

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


DEFAULT_SOURCE = Path("/mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS")
OBJECTIVE_ORDER = ["8_full", "7_no_logistics", "6_core", "5_core", "4_original"]
OBJECTIVE_LABELS = ["8 full", "7 no logistics", "6 core", "5 core", "4 original"]


def configure(font_size: int = 16) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size + 1,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "legend.fontsize": max(font_size - 3, 9),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "0.86",
            "grid.linewidth": 0.6,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pretty(value: object) -> str:
    text = str(value).replace("_", " ")
    return text.replace("seasonal persistence", "Seasonal persistence").replace(
        "attention lstm", "Attention LSTM"
    )


def first_existing(root: Path, relatives: list[str]) -> Path | None:
    for relative in relatives:
        candidate = root / relative
        if candidate.exists():
            return candidate
    return None


def forecast_validation(source: Path, out: Path) -> bool:
    path = first_existing(
        source,
        [
            "phase3/models/monthly_forecast_metrics.csv",
            "phase3/models/forecast_metrics.csv",
            "models/temporal_metrics.csv",
        ],
    )
    if path is None:
        return False
    metrics = pd.read_csv(path)
    if not {"model", "RMSE"}.issubset(metrics.columns):
        return False
    mean = metrics.groupby("model", as_index=False)["RMSE"].mean().sort_values("RMSE")
    labels = [pretty(value) for value in mean["model"]]
    colors = ["0.25", "0.45", "0.65", "0.82"]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    y = np.arange(len(mean))
    ax.barh(y, mean["RMSE"], color=colors[: len(mean)], edgecolor="black")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean rolling holdout RMSE (MWh)")
    ax.set_title("Monthly forecast model comparison")
    for position, value in zip(y, mean["RMSE"]):
        ax.text(float(value), position, f"  {float(value):.2e}", va="center", ha="left", fontsize=11)
    save(fig, out / "fig01_forecast_validation.pdf")
    return True


def algorithm_comparison(source: Path, out: Path) -> bool:
    comparison_path = source / "phase3_improved" / "diagnostics" / "algorithm_comparison.csv"
    baseline_path = source / "phase3_improved" / "nsga2" / "robust_baselines.csv"
    if not comparison_path.exists():
        return False
    comparison = pd.read_csv(comparison_path)
    baseline = pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()
    required = {"scenario_mw", "method", "best_fixed_index", "hypervolume"}
    if not required.issubset(comparison.columns):
        return False
    scenarios = sorted(comparison["scenario_mw"].unique())
    method_names = ["Original", "Improved", "Baselines"]
    method_keys = ["original_phase3", "improved_warmstarted_robust", "robust_baselines"]
    line_styles = ["-", "--", ":"]
    markers = ["o", "s", "^"]

    def panel(ax: plt.Axes, metric: str, ylabel: str, title: str) -> None:
        for scenario, style, marker in zip(scenarios, line_styles, markers):
            row = comparison[comparison["scenario_mw"].eq(scenario)]
            values: list[float] = []
            for key in method_keys:
                if key == "robust_baselines":
                    if metric == "best_fixed_index" and not baseline.empty and "fixed_index" in baseline.columns:
                        value = baseline[baseline["scenario_mw"].eq(scenario)]["fixed_index"].max()
                    elif metric == "hypervolume" and "hypervolume_baselines" in row.columns:
                        value = row["hypervolume_baselines"].iloc[0]
                    else:
                        value = np.nan
                else:
                    selected = row[row["method"].eq(key)]
                    value = selected[metric].iloc[0] if not selected.empty else np.nan
                values.append(float(value))
            if not np.all(np.isfinite(values)):
                continue
            ax.plot(
                range(3),
                values,
                color="black",
                linestyle=style,
                marker=marker,
                markersize=6,
                linewidth=1.6,
                label=f"{scenario:.0f} MW",
            )
        ax.set_xticks(range(3), method_names)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(-0.15, 2.15)
        ax.grid(axis="y")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    panel(axes[0], "best_fixed_index", "Best planning index", "Fixed-index comparison")
    axes[0].set_ylim(0, 1)
    panel(axes[1], "hypervolume", "Common hypervolume", "Pareto-quality comparison")
    handles = [
        Line2D([0], [0], color="black", linestyle=style, marker=marker, label=f"{scenario:.0f} MW")
        for scenario, style, marker in zip(scenarios, line_styles, markers)
    ]
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Original phase 3, improved NSGA-II and robust baselines", y=1.02)
    fig.tight_layout(rect=[0, 0.11, 1, 0.97])
    save(fig, out / "fig02_algorithm_comparison.pdf")
    return True


def objective_heatmap(
    source: Path,
    out: Path,
    column: str,
    filename: str,
    title: str,
    colorbar_label: str,
    decimals: int,
) -> bool:
    path = source / "phase4" / "diagnostics" / "ablation_metrics.csv"
    if not path.exists():
        return False
    metrics = pd.read_csv(path)
    if not {"variant", "scenario_mw", column}.issubset(metrics.columns):
        return False
    scenarios = sorted(metrics["scenario_mw"].unique())
    table = metrics.pivot(index="variant", columns="scenario_mw", values=column).reindex(OBJECTIVE_ORDER)
    table = table.reindex(columns=scenarios)
    values = table.to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    image = ax.imshow(values, cmap="Greys", aspect="auto")
    ax.set_xticks(np.arange(len(scenarios)), [f"{s:.0f} MW" for s in scenarios])
    ax.set_yticks(np.arange(len(OBJECTIVE_ORDER)), OBJECTIVE_LABELS)
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("Objective formulation")
    ax.set_title(title)
    ax.add_patch(Rectangle((-0.5, 1.5), len(scenarios), 1, fill=False, edgecolor="black", linewidth=2.0))
    midpoint = float(np.nanmean(values))
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if not np.isfinite(value):
                continue
            text_color = "white" if value > midpoint else "black"
            ax.text(col, row, f"{value:.{decimals}f}", ha="center", va="center", color=text_color, fontsize=11)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    colorbar.set_label(colorbar_label)
    fig.text(0.5, 0.01, "Outlined row: compact six-objective formulation.", ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, out / filename)
    return True


def improved_seed_distribution(source: Path, out: Path) -> bool:
    path = source / "phase3_improved" / "nsga2" / "improved_solutions.csv"
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    required = {"scenario_mw", "seed", "fixed_index"}
    if not required.issubset(frame.columns):
        return False
    seed_best = frame.groupby(["scenario_mw", "seed"], as_index=False)["fixed_index"].max()
    scenarios = sorted(seed_best["scenario_mw"].unique())
    rng = np.random.default_rng(20261111)
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    positions = np.arange(len(scenarios))
    for position, scenario in zip(positions, scenarios):
        values = seed_best.loc[seed_best["scenario_mw"].eq(scenario), "fixed_index"].to_numpy(float)
        jitter = rng.uniform(-0.10, 0.10, size=len(values))
        ax.boxplot(
            [values],
            positions=[position],
            widths=0.34,
            patch_artist=False,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.8},
            whiskerprops={"color": "black"},
            capprops={"color": "black"},
            boxprops={"color": "black", "linewidth": 1.2},
        )
        ax.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=27,
            facecolors="white",
            edgecolors="black",
            linewidths=0.8,
            zorder=3,
        )
        mean = float(values.mean())
        half = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values)) if len(values) > 1 else 0.0
        ax.errorbar(position, mean, yerr=half, fmt="D", color="black", markersize=5, capsize=4, zorder=4)
        upper = float(values.max()) + 0.012
        ax.text(position, upper, f"n = {len(values)}", ha="center", va="bottom", fontsize=11)
    lower = float(seed_best["fixed_index"].min())
    upper = float(seed_best["fixed_index"].max())
    margin = max((upper - lower) * 0.25, 0.015)
    ax.set_ylim(max(0, lower - margin), min(1, upper + margin))
    ax.set_xticks(positions, [f"{scenario:.0f} MW" for scenario in scenarios])
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("Best planning index")
    ax.set_title("Improved NSGA-II stability across random seeds")
    handles = [
        Line2D([0], [0], marker="o", color="black", markerfacecolor="white", linestyle="None", label="One seed"),
        Line2D([0], [0], marker="D", color="black", linestyle="None", label="Mean ± 95% CI"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2)
    fig.tight_layout()
    save(fig, out / "fig06_seed_stability.pdf")
    return True


def component_heatmap(source: Path, out: Path) -> bool:
    path = source / "processed" / "state_current_profile.csv"
    if not path.exists():
        return False
    profile = pd.read_csv(path)
    component_labels = {
        "gdp_readiness_score": "Economic",
        "connectivity_score": "Connectivity",
        "energy_scale_score": "Energy scale",
        "demographic_score": "Demographic",
        "logistics_score": "Logistics",
    }
    available = [column for column in component_labels if column in profile.columns]
    if "UF" not in profile.columns or len(available) < 3:
        return False
    sort_column = "readiness_composite_descriptive" if "readiness_composite_descriptive" in profile.columns else available[0]
    profile = profile.sort_values(sort_column, ascending=False)
    values = profile[available].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.8, 9.8))
    image = ax.imshow(values, cmap="Greys", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(available)), [component_labels[column] for column in available], rotation=25, ha="right")
    ax.set_yticks(np.arange(len(profile)), profile["UF"].astype(str))
    ax.set_xlabel("Readiness component")
    ax.set_ylabel("Federative unit")
    ax.set_title("State-level readiness components")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    colorbar.set_label("Normalized score")
    fig.tight_layout()
    save(fig, out / "fig07_readiness_components.pdf")
    return True


def copy_if_exists(source: Path | None, destination: Path, role: str, manifest: list[dict]) -> None:
    if source is not None and source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        manifest.append({"artifact": str(destination), "role": role, "source": str(source), "status": "copied"})
    else:
        manifest.append({"artifact": str(destination), "role": role, "source": "not found", "status": "missing"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--clean", action="store_true", help="Remove previous PDFs from paper_results/figures")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    repo = args.repo.expanduser().resolve()
    out = repo / "paper_results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for old_pdf in out.glob("*.pdf"):
            old_pdf.unlink()
    configure()

    generated_specs = [
        ("fig01_forecast_validation.pdf", "main", lambda: forecast_validation(source, out)),
        ("fig02_algorithm_comparison.pdf", "main", lambda: algorithm_comparison(source, out)),
        (
            "fig03_objective_ablation_hypervolume.pdf",
            "main",
            lambda: objective_heatmap(source, out, "common_hypervolume", "fig03_objective_ablation_hypervolume.pdf", "Objective formulation and Pareto quality", "Common hypervolume", 4),
        ),
        (
            "fig04_objective_ablation_coverage.pdf",
            "main",
            lambda: objective_heatmap(source, out, "common_coverage_variant_over_baselines", "fig04_objective_ablation_coverage.pdf", "Objective formulation and baseline coverage", "Coverage over robust baselines", 2),
        ),
        (
            "fig05_objective_ablation_index.pdf",
            "supplementary",
            lambda: objective_heatmap(source, out, "best_fixed_index", "fig05_objective_ablation_index.pdf", "Objective formulation and fixed planning index", "Best planning index", 3),
        ),
        ("fig06_seed_stability.pdf", "supplementary", lambda: improved_seed_distribution(source, out)),
        ("fig07_readiness_components.pdf", "supplementary", lambda: component_heatmap(source, out)),
    ]
    manifest: list[dict] = []
    for artifact, role, function in generated_specs:
        status = function()
        manifest.append({"artifact": str(out / artifact), "role": role, "source": "generated by make_paper_figures_v2.py", "status": "generated" if status else "missing source data"})

    copies = [
        (first_existing(source, ["figures/fig15_brazil_nsga2_allocation_maps.pdf"]), out / "fig08_brazil_state_allocations.pdf", "main"),
        (first_existing(source, ["figures/fig16_brazil_readiness_map.pdf"]), out / "fig09_brazil_readiness.pdf", "supplementary"),
        (first_existing(source, ["phase3/figures/fig_phase3_pareto_concentration_carbon.pdf", "figures/fig09_pareto_objectives.pdf"]), out / "fig10_pareto_carbon_concentration.pdf", "main"),
        (first_existing(source, ["phase3/figures/fig_phase3_allocation_heatmap.pdf", "figures/fig02_component_heatmap.pdf"]), out / "fig11_state_allocation_heatmap.pdf", "supplementary"),
    ]
    for source_path, destination, role in copies:
        copy_if_exists(source_path, destination, role, manifest)

    manifest_path = repo / "paper_results" / "paper_figure_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["artifact", "role", "source", "status"])
        writer.writeheader()
        writer.writerows(manifest)
    available = sum(row["status"] in {"generated", "copied"} for row in manifest)
    print(f"[paper figures] output={out}")
    print(f"[paper figures] available={available} missing={len(manifest) - available}")
    for row in manifest:
        print(f"[{row['status']}] {Path(row['artifact']).name}")


if __name__ == "__main__":
    main()
