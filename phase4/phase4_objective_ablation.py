from __future__ import annotations

"""Phase 4: objective-count ablation for forecast-aware NSGA-II.

This phase preserves every previous result and writes to ``output_root/phase4``.
It tests whether the eight-objective formulation is too difficult for NSGA-II
and which dimensions change the resulting allocation frontier.

The optimizer is rerun with the same selected forecast, robust lower-band
energy constraint, baseline warm-start, population, generations and seeds.
Each variant is also reevaluated in the common eight-objective space. This
makes the cross-variant comparison meaningful even though native hypervolumes
have different dimensions.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def locate_src() -> Path | None:
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here.parent / "src",
        here.parent / "energy_dc_profile_pipeline" / "src",
        here / "energy_dc_profile_pipeline" / "src",
    ]
    for candidate in candidates:
        if (candidate / "common.py").exists():
            return candidate
    return None


SRC = locate_src()
if SRC is not None:
    sys.path.insert(0, str(SRC))

# The user may keep runnable scripts in sibling folders such as ``phase3`` and
# ``phase4`` rather than in the pipeline's ``src`` directory. Add phase3 as a
# fallback import location without changing any previous output.
_HERE = Path(__file__).resolve().parent
_PHASE3 = _HERE.parent / "phase3"
if _PHASE3.exists():
    sys.path.insert(0, str(_PHASE3))

from common import load_config, normalize_uf, output_root, save_table  # noqa: E402
from phase3_diagnostics import coverage, hypervolume  # noqa: E402
# Importing the phase-3 improved module keeps the original implementation in
# one place and preserves the previous phases unchanged.
from phase3_improved_comparison import (  # noqa: E402
    METHODS,
    baseline_allocations,
    caps_and_regions,
    score_weights,
)
from phase3_forecast_aware import (  # noqa: E402
    REGION_ORDER,
    phase3_index,
    phase3_objectives,
    pareto_mask,
    repair_allocation,
)


OBJECTIVE_NAMES = [
    "economic",
    "connectivity",
    "renewable",
    "demographic",
    "logistics",
    "energy_scale",
    "carbon",
    "concentration_hhi",
]

OBJECTIVE_VARIANTS = {
    "8_full": OBJECTIVE_NAMES,
    "7_no_logistics": [
        "economic", "connectivity", "renewable", "demographic",
        "energy_scale", "carbon", "concentration_hhi",
    ],
    "6_core": [
        "economic", "connectivity", "renewable", "energy_scale",
        "carbon", "concentration_hhi",
    ],
    "5_core": [
        "economic", "connectivity", "renewable", "carbon", "concentration_hhi",
    ],
    "4_original": ["economic", "connectivity", "renewable", "carbon"],
}

DISPLAY_VARIANTS = {
    "8_full": "8 objectives",
    "7_no_logistics": "7 objectives (without logistics)",
    "6_core": "6 objectives",
    "5_core": "5 objectives",
    "4_original": "4 objectives (original)",
}


def resolve_config(requested: str) -> Path:
    path = Path(requested).expanduser()
    if path.exists():
        return path
    names = [path.name]
    if path.name == "config.yaml":
        names.append("config.yml")
    elif path.name == "config.yml":
        names.append("config.yaml")
    here = Path(__file__).resolve().parent
    candidates = []
    for base in [Path.cwd(), here, here.parent, here.parent / "energy_dc_profile_pipeline"]:
        candidates.extend(base / name for name in names)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Configuração não encontrada: {path}. Tentativas: {candidates}")


def load_phase3_improved_profile(root: Path) -> tuple[pd.DataFrame, dict]:
    phase_root = root / "phase3_improved"
    profile_path = phase_root / "processed" / "profile_selected_forecast.csv"
    metadata_path = phase_root / "forecast_selection.json"
    if not profile_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "A phase4 depende da execução da phase3_improved. "
            f"Arquivos esperados: {profile_path} e {metadata_path}"
        )
    profile = pd.read_csv(profile_path)
    profile["UF"] = profile["UF"].map(normalize_uf)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return profile, metadata


def objective_costs(profile: pd.DataFrame, allocation: np.ndarray, total: float) -> np.ndarray:
    """Return the raw eight minimization objectives."""
    return np.asarray(phase3_objectives(profile, allocation, total), dtype=float)


def raw_objectives_to_costs(raw: np.ndarray) -> np.ndarray:
    """Map phase-3 raw objectives to [0, 1] costs for indicators.

    The first seven raw objectives are negative utilities (``-u``), while HHI
    is already a lower-is-better cost. Therefore the normalized cost is
    ``1-u = 1 + (-u)`` for the first seven dimensions.
    """
    values = np.asarray(raw, dtype=float).copy()
    values[:, :7] = 1.0 + values[:, :7]
    return np.clip(values, 0.0, 1.0)


def subset_costs(full_costs: np.ndarray, objectives: list[str]) -> np.ndarray:
    index = [OBJECTIVE_NAMES.index(name) for name in objectives]
    return full_costs[:, index]


def allocation_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("alloc_") and c.endswith("_mw")]


def baseline_frame(
    profile: pd.DataFrame,
    baselines: pd.DataFrame,
) -> pd.DataFrame:
    cols = allocation_columns(baselines)
    rows = []
    for _, row in baselines.iterrows():
        allocation = row[cols].to_numpy(float)
        result = row.to_dict()
        result.update({
            f"full_objective_{name}": float(value)
            for name, value in zip(OBJECTIVE_NAMES, objective_costs(profile, allocation, float(row["scenario_mw"])))
        })
        result["fixed_index"] = phase3_index(profile, allocation, float(row["scenario_mw"]))
        rows.append(result)
    return pd.DataFrame(rows)


def run_variant_one(
    profile: pd.DataFrame,
    baseline_rows: pd.DataFrame,
    total: float,
    seed: int,
    variant_name: str,
    objectives: list[str],
    cfg: dict,
) -> pd.DataFrame:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.sampling import Sampling
    from pymoo.optimize import minimize

    pue = float(cfg["base_pue"])
    utilization = float(cfg["base_utilization"])
    beta = float(cfg["base_beta"])
    caps, upper, regions, min_region_share = caps_and_regions(
        profile,
        total,
        pue,
        utilization,
        beta,
        float(cfg["max_state_share"]),
        float(cfg["min_region_share"]),
    )
    n = len(profile)
    all_weights = list(score_weights(profile).values())
    baseline_cols = allocation_columns(baseline_rows)

    class BaselineSeededSampling(Sampling):
        def _do(self, problem, n_samples, **kwargs):
            rng = np.random.default_rng(seed)
            rows = [row[baseline_cols].to_numpy(float) for _, row in baseline_rows.iterrows()]
            while len(rows) < n_samples:
                rows.append(
                    repair_allocation(
                        rng.random(n),
                        total,
                        caps,
                        regions,
                        min_region_share,
                        float(cfg["max_state_share"]),
                    )
                )
            return np.asarray(rows[:n_samples], dtype=float)

    class Problem(ElementwiseProblem):
        def __init__(self):
            super().__init__(
                n_var=n,
                n_obj=len(objectives),
                n_ieq_constr=1 + len(REGION_ORDER),
                xl=np.zeros(n),
                xu=upper,
            )

        def _evaluate(self, x, out, *args, **kwargs):
            vector = np.asarray(x, dtype=float)
            full = objective_costs(profile, vector, total)
            out["F"] = subset_costs(full.reshape(1, -1), objectives).ravel()
            region_loads = np.asarray([np.sum(vector[regions == region]) for region in REGION_ORDER])
            out["G"] = np.concatenate([
                [abs(float(vector.sum()) - total) / max(total, 1.0) - 1e-5],
                min_region_share * total - region_loads,
            ])

    result = minimize(
        Problem(),
        NSGA2(
            pop_size=int(cfg["population_size"]),
            sampling=BaselineSeededSampling(),
            eliminate_duplicates=True,
        ),
        seed=int(seed),
        termination=("n_gen", int(cfg["generations"])),
        verbose=False,
    )
    if result.X is None:
        raise RuntimeError(f"NSGA-II sem soluções na variante {variant_name}")
    X = np.atleast_2d(np.asarray(result.X, dtype=float))
    rows = []
    alloc_cols = [f"alloc_{uf}_mw" for uf in profile["UF"]]
    for index, allocation in enumerate(X):
        full = objective_costs(profile, allocation, total)
        row = {
            "variant": variant_name,
            "variant_label": DISPLAY_VARIANTS[variant_name],
            "scenario_mw": total,
            "seed": seed,
            "solution_id": index,
            "method": "pymoo_nsga2_warmstarted_robust",
            "forecast_model": cfg["selected_model"],
            "forecast_uncertainty_fraction": cfg["uncertainty_fraction"],
            "fixed_index": phase3_index(profile, allocation, total),
        }
        row.update(dict(zip(alloc_cols, allocation.astype(float))))
        row.update({f"full_objective_{name}": float(value) for name, value in zip(OBJECTIVE_NAMES, full)})
        row.update({f"native_objective_{name}": float(full[OBJECTIVE_NAMES.index(name)]) for name in objectives})
        rows.append(row)
    return pd.DataFrame(rows)


def metrics_for_variant(
    frame: pd.DataFrame,
    baseline: pd.DataFrame,
    variant_name: str,
    objectives: list[str],
) -> dict:
    scenario = float(frame["scenario_mw"].iloc[0])
    full_raw = frame[[f"full_objective_{name}" for name in OBJECTIVE_NAMES]].to_numpy(float)
    base_raw = baseline[[f"full_objective_{name}" for name in OBJECTIVE_NAMES]].to_numpy(float)
    full_frame = raw_objectives_to_costs(full_raw)
    full_base = raw_objectives_to_costs(base_raw)
    full_front = full_frame[pareto_mask(full_frame)]
    base_front = full_base[pareto_mask(full_base)]
    common_hv, common_method = hypervolume(full_front, force_approximation=True)
    base_hv, _ = hypervolume(base_front, force_approximation=True)
    union_costs = np.vstack([full_front, base_front])
    union_front = union_costs[pareto_mask(union_costs)]
    union_hv, union_method = hypervolume(
        union_front,
        force_approximation=True,
        protected=np.vstack([base_front, full_front]),
    )
    native_frame = subset_costs(full_frame, objectives)
    native_base = subset_costs(full_base, objectives)
    native_front = native_frame[pareto_mask(native_frame)]
    native_base_front = native_base[pareto_mask(native_base)]
    native_hv, native_method = hypervolume(native_front, force_approximation=True)
    native_base_hv, _ = hypervolume(native_base_front, force_approximation=True)
    return {
        "variant": variant_name,
        "variant_label": DISPLAY_VARIANTS[variant_name],
        "scenario_mw": scenario,
        "objective_count": len(objectives),
        "objectives": ", ".join(objectives),
        "n_solutions": len(frame),
        "n_common_pareto": len(full_front),
        "n_native_pareto": len(native_front),
        "common_hypervolume": common_hv,
        "common_hypervolume_method": common_method,
        "baseline_common_hypervolume": base_hv,
        "common_union_hypervolume": union_hv,
        "common_union_hypervolume_method": union_method,
        "common_coverage_variant_over_baselines": coverage(full_frame, full_base),
        "common_coverage_baselines_over_variant": coverage(full_base, full_frame),
        "native_hypervolume": native_hv,
        "native_hypervolume_method": native_method,
        "baseline_native_hypervolume": native_base_hv,
        "best_fixed_index": float(frame["fixed_index"].max()),
        "mean_fixed_index": float(frame["fixed_index"].mean()),
    }


def make_figures(metrics: pd.DataFrame, stability: pd.DataFrame, out: Path, font_size: int = 16) -> None:
    configure = {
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
        "grid.color": "0.85",
        "grid.linewidth": 0.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
    plt.rcParams.update(configure)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    order = list(OBJECTIVE_VARIANTS)
    # Short labels keep the x-axis readable in a two-column paper figure.
    labels = ["8 full", "7 no logistics", "6 core", "5 core", "4 original"]
    scenarios = sorted(metrics["scenario_mw"].unique())

    def line_by_scenario(column: str, filename: str, ylabel: str, title: str) -> None:
        fig, ax = plt.subplots(figsize=(10, 6.5))
        styles = [
            {"color": "0.05", "marker": "o", "linestyle": "-"},
            {"color": "0.35", "marker": "s", "linestyle": "--"},
            {"color": "0.60", "marker": "^", "linestyle": ":"},
        ]
        for scenario in scenarios:
            subset = metrics[metrics["scenario_mw"].eq(scenario)].set_index("variant").reindex(order)
            style = styles[len(ax.lines) % len(styles)]
            ax.plot(
                range(len(order)),
                subset[column],
                linewidth=1.6,
                markersize=6,
                label=f"{scenario:.0f} MW",
                **style,
            )
        ax.set_xticks(range(len(order)), labels)
        ax.set_xlabel("Objective formulation")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(
            frameon=False,
            ncol=len(scenarios),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            handlelength=2.8,
        )
        fig.tight_layout(rect=[0, 0.14, 1, 1])
        fig.savefig(figures / filename, bbox_inches="tight")
        plt.close(fig)

    line_by_scenario(
        "common_hypervolume",
        "fig_phase4_common_hypervolume.pdf",
        "Common eight-objective hypervolume",
        "Effect of objective count on Pareto quality",
    )
    line_by_scenario(
        "common_coverage_variant_over_baselines",
        "fig_phase4_coverage.pdf",
        "Coverage over robust baselines",
        "Effect of objective count on baseline coverage",
    )
    line_by_scenario(
        "best_fixed_index",
        "fig_phase4_fixed_index.pdf",
        "Best eight-component planning index",
        "Effect of objective count on the fixed planning index",
    )

    fig, ax = plt.subplots(figsize=(10, 6.5))
    styles = [
        {"color": "0.05", "marker": "o", "linestyle": "-"},
        {"color": "0.35", "marker": "s", "linestyle": "--"},
        {"color": "0.60", "marker": "^", "linestyle": ":"},
    ]
    for scenario in scenarios:
        subset = stability[stability["scenario_mw"].eq(scenario)].set_index("variant").reindex(order)
        style = styles[len(ax.lines) % len(styles)]
        ax.plot(
            range(len(order)),
            subset["coefficient_of_variation"],
            linewidth=1.6,
            markersize=6,
            label=f"{scenario:.0f} MW",
            **style,
        )
    ax.set_xticks(range(len(order)), labels)
    ax.set_xlabel("Objective formulation")
    ax.set_ylabel("Coefficient of variation of best index")
    ax.set_title("Seed stability under objective ablation")
    ax.legend(
        frameon=False,
        ncol=len(scenarios),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        handlelength=2.8,
    )
    fig.tight_layout(rect=[0, 0.14, 1, 1])
    fig.savefig(figures / "fig_phase4_seed_stability.pdf", bbox_inches="tight")
    plt.close(fig)

    heat = metrics.pivot(index="variant", columns="scenario_mw", values="common_hypervolume").reindex(order)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(heat.to_numpy(float), cmap="Greys", aspect="auto")
    ax.set_xticks(np.arange(len(heat.columns)), [f"{x:.0f} MW" for x in heat.columns])
    ax.set_yticks(np.arange(len(heat.index)), labels)
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("Objective formulation")
    ax.set_title("Common hypervolume heatmap")
    fig.colorbar(image, ax=ax, label="Common hypervolume")
    fig.tight_layout()
    fig.savefig(figures / "fig_phase4_hypervolume_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument(
        "--variants",
        default=",".join(OBJECTIVE_VARIANTS),
        help="Comma-separated variants: 8_full,7_no_logistics,6_core,5_core,4_original",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()

    config = load_config(resolve_config(args.config))
    root = output_root(config)
    out = root / "phase4"
    for folder in ["processed", "nsga2", "diagnostics", "figures"]:
        (out / folder).mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        metrics = pd.read_csv(out / "diagnostics" / "ablation_metrics.csv")
        stability = pd.read_csv(out / "diagnostics" / "ablation_seed_stability.csv")
        make_figures(metrics, stability, out, int(config.get("plot", {}).get("font_size", 16)))
        print(f"[phase4] figures written to {out / 'figures'}")
        return

    selected_names = [name.strip() for name in args.variants.split(",") if name.strip()]
    unknown = [name for name in selected_names if name not in OBJECTIVE_VARIANTS]
    if unknown:
        raise ValueError(f"Variantes desconhecidas: {unknown}. Válidas: {list(OBJECTIVE_VARIANTS)}")

    profile, forecast_metadata = load_phase3_improved_profile(root)
    save_table(profile, out / "processed" / "profile_used.csv")
    phase_cfg = dict(config.get("phase3", {}))
    phase_cfg.setdefault("population_size", 160 if not args.smoke else 40)
    phase_cfg.setdefault("generations", 220 if not args.smoke else 20)
    phase_cfg.setdefault("max_state_share", 0.30)
    phase_cfg.setdefault("min_region_share", 0.05)
    phase_cfg.setdefault("base_pue", config["optimization"]["base_pue"])
    phase_cfg.setdefault("base_utilization", config["optimization"]["base_utilization"])
    phase_cfg.setdefault("base_beta", config["optimization"]["base_beta"])
    phase_cfg["selected_model"] = forecast_metadata["selected_model"]
    phase_cfg["uncertainty_fraction"] = forecast_metadata["uncertainty_fraction"]
    scenarios = [float(value) for value in phase_cfg.get("scenarios_mw", config["optimization"]["scenarios_mw"])]
    seeds = list(range(int(args.start_seed), int(args.start_seed) + int(args.seeds)))

    baseline_parts = []
    for scenario in scenarios:
        baseline_parts.append(
            baseline_allocations(
                profile,
                scenario,
                float(phase_cfg["base_pue"]),
                float(phase_cfg["base_utilization"]),
                float(phase_cfg["base_beta"]),
                phase_cfg,
            )
        )
    baselines = pd.concat(baseline_parts, ignore_index=True)
    baselines = baseline_frame(profile, baselines)
    save_table(baselines, out / "nsga2" / "robust_baselines.csv")

    all_parts = []
    metric_rows = []
    for variant_name in selected_names:
        objectives = OBJECTIVE_VARIANTS[variant_name]
        for scenario in scenarios:
            baseline_scenario = baselines[baselines["scenario_mw"].eq(scenario)].copy()
            for seed in seeds:
                print(f"[phase4] variant={variant_name} scenario={scenario:.0f} MW seed={seed}", flush=True)
                part = run_variant_one(profile, baseline_scenario, scenario, seed, variant_name, objectives, phase_cfg)
                all_parts.append(part)
            variant_scenario = pd.concat(
                [part for part in all_parts if not part.empty and part["variant"].iloc[0] == variant_name and float(part["scenario_mw"].iloc[0]) == scenario],
                ignore_index=True,
            )
            metric_rows.append(metrics_for_variant(variant_scenario, baseline_scenario, variant_name, objectives))

    solutions = pd.concat(all_parts, ignore_index=True)
    save_table(solutions, out / "nsga2" / "ablation_solutions.csv")
    metrics = pd.DataFrame(metric_rows)
    save_table(metrics, out / "diagnostics" / "ablation_metrics.csv")

    stability = (
        solutions.groupby(["variant", "scenario_mw", "seed"], as_index=False)["fixed_index"]
        .max()
        .groupby(["variant", "scenario_mw"], as_index=False)
        .agg(
            n_seeds=("seed", "size"),
            mean_best_index=("fixed_index", "mean"),
            median_best_index=("fixed_index", "median"),
            sd_best_index=("fixed_index", "std"),
            min_best_index=("fixed_index", "min"),
            max_best_index=("fixed_index", "max"),
        )
    )
    stability["coefficient_of_variation"] = stability["sd_best_index"] / stability["mean_best_index"].replace(0, np.nan)
    save_table(stability, out / "diagnostics" / "ablation_seed_stability.csv")
    (out / "objective_variants.json").write_text(json.dumps({name: OBJECTIVE_VARIANTS[name] for name in selected_names}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "phase4_metadata.json").write_text(json.dumps({
        "phase": "objective_count_ablation",
        "variants": selected_names,
        "scenarios_mw": scenarios,
        "seeds": seeds,
        "common_evaluation_space": OBJECTIVE_NAMES,
        "native_hypervolume_warning": "Native hypervolumes have different dimensions; use common_hypervolume for cross-variant comparison.",
        "forecast": forecast_metadata,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    make_figures(metrics, stability, out, int(config.get("plot", {}).get("font_size", 16)))
    print("\n=== Phase 4 metrics ===")
    print(metrics.to_string(index=False))
    print(f"\n[phase4] outputs={out}")


if __name__ == "__main__":
    main()
