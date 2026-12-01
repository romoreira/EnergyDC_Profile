from __future__ import annotations

"""Compare the original phase-3 optimizer with a forecast-selected robust variant.

The improved variant makes three explicit changes:

1. selects the temporal model by rolling-holdout RMSE instead of forcing the
   LSTM when seasonal persistence is better;
2. warm-starts NSGA-II with the feasible baseline allocations;
3. enforces the energy headroom under a lower forecast band, derived from the
   observed forecast error.

All outputs are written under ``output_root/phase3_improved``. Existing phase-3
results and ``validate_nsga2.py`` are not modified.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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

from common import UF_CODES, load_config, normalize_uf, output_root, save_table  # noqa: E402
from phase3_forecast_aware import (  # noqa: E402
    REGION_ORDER,
    REGIONS,
    forecast_next_year,
    load_phase3_profile,
    pareto_mask,
    phase3_index,
    phase3_objectives,
    read_monthly_epe,
    repair_allocation,
)
from phase3_diagnostics import coverage, hypervolume  # noqa: E402


METHODS = [
    "equal",
    "economic",
    "connectivity",
    "renewable",
    "demographic",
    "logistics",
    "energy_scale",
    "carbon",
]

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


def load_selected_forecast(root: Path, phase_root: Path, data_root: Path) -> tuple[pd.DataFrame, dict]:
    metrics_path = phase_root / "models" / "monthly_forecast_metrics.csv"
    future_path = phase_root / "models" / "monthly_future_forecasts.csv"
    predictions_path = phase_root / "models" / "monthly_forecast_predictions.csv"
    metrics = pd.read_csv(metrics_path)
    mean_rmse = metrics.groupby("model", as_index=False)["RMSE"].mean().sort_values("RMSE")
    selected_model = str(mean_rmse.iloc[0]["model"])
    future = pd.read_csv(future_path)
    selected_future = future[future["model"].eq(selected_model)].copy()
    if selected_future.empty:
        if selected_model != "seasonal_persistence":
            raise RuntimeError(f"Previsões futuras ausentes para o modelo selecionado: {selected_model}")
        # The original phase-3 run stored future forecasts only for the LSTM.
        # Reconstruct seasonal persistence directly from the monthly EPE data
        # when validation selects it as the better model.
        monthly_path = phase_root / "processed" / "epe_monthly_consumption.csv"
        if monthly_path.exists():
            monthly = pd.read_csv(monthly_path)
            monthly["period"] = pd.PeriodIndex(monthly["period"], freq="M")
        else:
            monthly = read_monthly_epe(data_root)
        selected_future = forecast_next_year(monthly, bundle=None)
    forecast = (
        selected_future.groupby("UF", as_index=False)["forecast_mwh"]
        .sum()
        .rename(columns={"forecast_mwh": "forecast_energy_mwh"})
    )
    predictions = pd.read_csv(predictions_path)
    selected_predictions = predictions[predictions["model"].eq(selected_model)].copy()
    if selected_predictions.empty:
        uncertainty_fraction = 0.10
    else:
        relative_error = (
            (selected_predictions["y_true"] - selected_predictions["y_pred"]).abs()
            / selected_predictions["y_true"].abs().clip(lower=1.0)
        )
        uncertainty_fraction = float(np.clip(relative_error.quantile(0.90), 0.05, 0.30))
    forecast["forecast_low_mwh"] = forecast["forecast_energy_mwh"] * (1.0 - uncertainty_fraction)
    forecast["forecast_high_mwh"] = forecast["forecast_energy_mwh"] * (1.0 + uncertainty_fraction)
    metadata = {
        "selected_model": selected_model,
        "selection_rule": "lowest rolling-holdout mean RMSE",
        "mean_rmse": mean_rmse.to_dict(orient="records"),
        "uncertainty_fraction": uncertainty_fraction,
        "uncertainty_rule": "90th percentile of relative holdout error, clipped to 5%-30%",
    }
    return forecast, metadata


def score_weights(profile: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "equal": np.ones(len(profile)),
        "economic": profile["gdp_score"].to_numpy(float),
        "connectivity": profile["connectivity_score"].to_numpy(float),
        "renewable": profile["renewable_score"].to_numpy(float),
        "demographic": profile["demographic_score"].to_numpy(float),
        "logistics": profile["logistics_score"].to_numpy(float),
        "energy_scale": profile["energy_scale_score"].to_numpy(float),
        "carbon": profile["carbon_utility"].to_numpy(float),
    }


def caps_and_regions(
    profile: pd.DataFrame,
    total: float,
    pue: float,
    utilization: float,
    beta: float,
    max_state_share: float,
    min_region_share: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    annual_factor = 8760.0 * pue * utilization
    caps = beta * profile["forecast_low_mwh"].to_numpy(float) / annual_factor
    upper = np.minimum(caps, max_state_share * total)
    regions = profile["region"].to_numpy(object)
    if upper.sum() < total - 1e-8:
        raise ValueError(f"Cenário {total:.0f} MW inviável sob a banda inferior da previsão")
    region_caps = {region: float(upper[regions == region].sum()) for region in REGION_ORDER}
    if min(region_caps.values()) + 1e-8 < min_region_share * total:
        raise ValueError(f"Mínimo regional inviável para {total:.0f} MW: {region_caps}")
    return caps, upper, regions, min_region_share


def baseline_allocations(
    profile: pd.DataFrame,
    total: float,
    pue: float,
    utilization: float,
    beta: float,
    cfg: dict,
) -> pd.DataFrame:
    _, _, regions, min_region_share = caps_and_regions(
        profile,
        total,
        pue,
        utilization,
        beta,
        float(cfg["max_state_share"]),
        float(cfg["min_region_share"]),
    )
    caps, upper, _, _ = caps_and_regions(
        profile,
        total,
        pue,
        utilization,
        beta,
        float(cfg["max_state_share"]),
        float(cfg["min_region_share"]),
    )
    rows = []
    for method, weights in score_weights(profile).items():
        allocation = repair_allocation(
            weights,
            total,
            caps,
            regions,
            min_region_share,
            float(cfg["max_state_share"]),
        )
        row = {
            "scenario_mw": total,
            "method": method,
            "fixed_index": phase3_index(profile, allocation, total),
            "robust_feasible": bool(np.all(allocation <= upper + 1e-7)),
        }
        row.update({f"alloc_{uf}_mw": float(value) for uf, value in zip(profile["UF"], allocation)})
        row.update({f"objective_{name}": float(value) for name, value in zip(OBJECTIVE_NAMES, phase3_objectives(profile, allocation, total))})
        rows.append(row)
    return pd.DataFrame(rows)


def run_improved_one(
    profile: pd.DataFrame,
    total: float,
    pue: float,
    utilization: float,
    beta: float,
    seed: int,
    cfg: dict,
) -> pd.DataFrame:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.sampling import Sampling
    from pymoo.optimize import minimize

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
    weights = list(score_weights(profile).values())

    class BaselineSeededSampling(Sampling):
        def _do(self, problem, n_samples, **kwargs):
            rng = np.random.default_rng(seed)
            rows = [
                repair_allocation(
                    weight,
                    total,
                    caps,
                    regions,
                    min_region_share,
                    float(cfg["max_state_share"]),
                )
                for weight in weights
            ]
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
                n_obj=8,
                n_ieq_constr=1 + len(REGION_ORDER),
                xl=np.zeros(n),
                xu=upper,
            )

        def _evaluate(self, x, out, *args, **kwargs):
            vector = np.asarray(x, dtype=float)
            out["F"] = phase3_objectives(profile, vector, total)
            regional_loads = np.asarray([np.sum(vector[regions == region]) for region in REGION_ORDER])
            out["G"] = np.concatenate([
                [abs(float(vector.sum()) - total) / max(total, 1.0) - 1e-5],
                min_region_share * total - regional_loads,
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
    if result.X is None or result.F is None:
        raise RuntimeError("NSGA-II melhorado retornou uma população vazia")
    X = np.atleast_2d(np.asarray(result.X, dtype=float))
    F = np.atleast_2d(np.asarray(result.F, dtype=float))
    rows = []
    alloc_cols = [f"alloc_{uf}_mw" for uf in profile["UF"]]
    objective_names = OBJECTIVE_NAMES
    for index, allocation in enumerate(X):
        row = {
            "scenario_mw": total,
            "seed": seed,
            "solution_id": index,
            "method": "pymoo_nsga2_warmstarted_robust",
            "forecast_model": cfg["selected_model"],
            "forecast_uncertainty_fraction": cfg["uncertainty_fraction"],
            "constraint_status": "feasible_under_lower_forecast_band_and_regional_redundancy",
            "fixed_index": phase3_index(profile, allocation, total),
        }
        row.update(dict(zip(alloc_cols, allocation.astype(float))))
        row.update({f"objective_{name}": float(F[index, j]) for j, name in enumerate(objective_names)})
        rows.append(row)
    return pd.DataFrame(rows)


def frame_with_objectives(profile: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    alloc_cols = [c for c in frame.columns if c.startswith("alloc_") and c.endswith("_mw")]
    rows = []
    for _, row in frame.iterrows():
        allocation = row[alloc_cols].to_numpy(float)
        result = row.to_dict()
        result["fixed_index"] = phase3_index(profile, allocation, float(row["scenario_mw"]))
        result.update({f"objective_{name}": float(value) for name, value in zip(OBJECTIVE_NAMES, phase3_objectives(profile, allocation, float(row["scenario_mw"])))})
        rows.append(result)
    return pd.DataFrame(rows)


def robust_feasible(frame: pd.DataFrame, profile: pd.DataFrame, cfg: dict) -> pd.Series:
    flags = []
    alloc_cols = [f"alloc_{uf}_mw" for uf in profile["UF"]]
    for _, row in frame.iterrows():
        total = float(row["scenario_mw"])
        _, upper, regions, min_region_share = caps_and_regions(
            profile,
            total,
            float(cfg["base_pue"]),
            float(cfg["base_utilization"]),
            float(cfg["base_beta"]),
            float(cfg["max_state_share"]),
            float(cfg["min_region_share"]),
        )
        allocation = row[alloc_cols].to_numpy(float)
        region_ok = all(
            allocation[regions == region].sum() >= min_region_share * total - 1e-6
            for region in REGION_ORDER
        )
        flags.append(bool(abs(allocation.sum() - total) <= 1e-3 and np.all(allocation <= upper + 1e-5) and region_ok))
    return pd.Series(flags, index=frame.index)


def quality_comparison(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for scenario in sorted({float(s) for frame in frames.values() for s in frame["scenario_mw"].unique()}):
        group = {name: frame[frame["scenario_mw"].eq(scenario)] for name, frame in frames.items()}
        utilities = {}
        costs = {}
        for name, frame in group.items():
            if frame.empty:
                utilities[name] = np.empty((0, 8))
                costs[name] = np.empty((0, 8))
                continue
            values = np.column_stack([
                -frame[f"objective_{objective}"].to_numpy(float) if objective != "concentration_hhi" else 1.0 - frame[f"objective_{objective}"].to_numpy(float)
                for objective in OBJECTIVE_NAMES
            ])
            utilities[name] = np.clip(values, 0.0, 1.0)
            costs[name] = 1.0 - utilities[name]
        baseline = group.get("robust_baselines", pd.DataFrame())
        for method in ["original_phase3", "improved_warmstarted_robust"]:
            current = group.get(method, pd.DataFrame())
            if current.empty:
                continue
            current_cost = costs[method]
            base_cost = costs.get("robust_baselines", np.empty((0, 8)))
            front = current_cost[pareto_mask(current_cost)]
            base_front = base_cost[pareto_mask(base_cost)] if len(base_cost) else base_cost
            current_hv, current_hv_method = hypervolume(front, force_approximation=True)
            base_hv, _ = hypervolume(base_front, force_approximation=True) if len(base_front) else (np.nan, "empty")
            rows.append({
                "scenario_mw": scenario,
                "method": method,
                "n_solutions": len(current),
                "n_pareto": len(front),
                "hypervolume": current_hv,
                "hypervolume_method": current_hv_method,
                "hypervolume_baselines": base_hv,
                "coverage_over_baselines": coverage(current_cost, base_cost) if len(base_cost) else np.nan,
                "coverage_baselines_over_method": coverage(base_cost, current_cost) if len(base_cost) else np.nan,
                "best_fixed_index": float(current["fixed_index"].max()),
                "mean_fixed_index": float(current["fixed_index"].mean()),
            })
    return pd.DataFrame(rows)


def configure_plot(font_size: int = 16) -> None:
    plt.rcParams.update({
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
    })


def make_improved_figures(new_root: Path, config: dict) -> None:
    diagnostics = new_root / "diagnostics"
    figures = new_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(diagnostics / "algorithm_comparison.csv")
    stability = pd.read_csv(diagnostics / "improved_seed_stability.csv")
    baselines = pd.read_csv(new_root / "nsga2" / "robust_baselines.csv")
    configure_plot(int(config.get("plot", {}).get("font_size", 16)))

    scenario_order = sorted(comparison["scenario_mw"].unique())
    methods = ["original_phase3", "improved_warmstarted_robust"]
    labels = ["Original phase 3", "Improved NSGA-II"]
    colors = ["white", "0.25"]

    # Hypervolume comparison.
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(scenario_order))
    width = 0.25
    for j, (method, label, color) in enumerate(zip(methods, labels, colors)):
        values = [
            float(comparison[(comparison["scenario_mw"].eq(s)) & comparison["method"].eq(method)]["hypervolume"].iloc[0])
            for s in scenario_order
        ]
        ax.bar(x + (j - 0.5) * width, values, width=width, color=color, edgecolor="black", hatch="///" if j == 0 else "")
    baseline_values = [
        float(comparison[comparison["scenario_mw"].eq(s)]["hypervolume_baselines"].iloc[0])
        for s in scenario_order
    ]
    ax.bar(x + 0.5 * width, baseline_values, width=width, color="white", edgecolor="black", hatch="\\\\", label="Robust baselines")
    ax.set_xticks(x, [f"{s:.0f} MW" for s in scenario_order])
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("Hypervolume (higher is better)")
    ax.set_title("Original and improved Pareto quality")
    handles, _ = ax.get_legend_handles_labels()
    handles += [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="///", label="Original phase 3"),
        plt.Rectangle((0, 0), 1, 1, facecolor="0.25", edgecolor="black", label="Improved NSGA-II"),
    ]
    ax.legend(handles=handles[-3:], frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(figures / "fig_improved_hypervolume_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fixed-index comparison.
    fig, ax = plt.subplots(figsize=(10, 6))
    original_values = [float(comparison[(comparison["scenario_mw"].eq(s)) & comparison["method"].eq("original_phase3")]["best_fixed_index"].iloc[0]) for s in scenario_order]
    improved_values = [float(comparison[(comparison["scenario_mw"].eq(s)) & comparison["method"].eq("improved_warmstarted_robust")]["best_fixed_index"].iloc[0]) for s in scenario_order]
    baseline_values = [float(baselines[baselines["scenario_mw"].eq(s)]["fixed_index"].max()) for s in scenario_order]
    ax.bar(x - width, original_values, width=width, color="white", edgecolor="black", hatch="///", label="Original phase 3")
    ax.bar(x, improved_values, width=width, color="0.25", edgecolor="black", label="Improved NSGA-II")
    ax.bar(x + width, baseline_values, width=width, color="white", edgecolor="black", hatch="\\\\", label="Best baseline")
    ax.set_xticks(x, [f"{s:.0f} MW" for s in scenario_order])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("Eight-component planning index")
    ax.set_title("Planning index before and after the improved formulation")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(figures / "fig_improved_index_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    # Stability of the improved run.
    fig, ax = plt.subplots(figsize=(9, 6))
    means = stability["mean_best_index"].to_numpy(float)
    errors = stability["sd_best_index"].fillna(0).to_numpy(float)
    ax.bar(np.arange(len(stability)), means, yerr=errors, capsize=5, color="0.25", edgecolor="black")
    ax.set_xticks(np.arange(len(stability)), [f"{s:.0f} MW" for s in stability["scenario_mw"]])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("Best planning index, mean ± SD")
    ax.set_title("Improved NSGA-II stability across 20 seeds")
    fig.tight_layout()
    fig.savefig(figures / "fig_improved_seed_stability.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Generate comparison PDFs from an existing phase3_improved run",
    )
    args = parser.parse_args()

    config = load_config(resolve_config(args.config))
    root = output_root(config)
    old_phase_root = root / "phase3"
    new_root = root / "phase3_improved"
    for folder in ["processed", "models", "nsga2", "diagnostics"]:
        (new_root / folder).mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        make_improved_figures(new_root, config)
        print(f"[improved] figures written to {new_root / 'figures'}")
        return

    data_root = Path(config["data_root"]).expanduser()
    selected_forecast, forecast_metadata = load_selected_forecast(root, old_phase_root, data_root)
    profile = load_phase3_profile(root, selected_forecast)
    band = selected_forecast[["UF", "forecast_low_mwh", "forecast_high_mwh"]].copy()
    band["UF"] = band["UF"].map(normalize_uf)
    profile = profile.drop(columns=["forecast_low_mwh", "forecast_high_mwh"], errors="ignore")
    profile = profile.merge(band, on="UF", how="left", validate="one_to_one")
    missing_band = profile["forecast_low_mwh"].isna() | profile["forecast_high_mwh"].isna()
    if missing_band.any():
        missing_states = profile.loc[missing_band, "UF"].tolist()
        raise RuntimeError(f"Banda de previsão ausente para estados: {missing_states}")
    save_table(profile, new_root / "processed" / "profile_selected_forecast.csv")
    (new_root / "forecast_selection.json").write_text(json.dumps(forecast_metadata, indent=2, ensure_ascii=False), encoding="utf-8")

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
    pue = float(phase_cfg["base_pue"])
    utilization = float(phase_cfg["base_utilization"])
    beta = float(phase_cfg["base_beta"])

    improved_parts = []
    baseline_parts = []
    for scenario in scenarios:
        baseline_parts.append(baseline_allocations(profile, scenario, pue, utilization, beta, phase_cfg))
        for seed in seeds:
            print(f"[improved] scenario={scenario:.0f} MW seed={seed}", flush=True)
            improved_parts.append(run_improved_one(profile, scenario, pue, utilization, beta, seed, phase_cfg))
    improved = pd.concat(improved_parts, ignore_index=True)
    baselines = pd.concat(baseline_parts, ignore_index=True)
    save_table(improved, new_root / "nsga2" / "improved_solutions.csv")
    save_table(baselines, new_root / "nsga2" / "robust_baselines.csv")

    original_path = old_phase_root / "nsga2" / "nsga2_solutions.csv"
    original = pd.read_csv(original_path)
    original = frame_with_objectives(profile, original)
    original["robust_feasible"] = robust_feasible(original, profile, phase_cfg).to_numpy()
    improved["robust_feasible"] = robust_feasible(improved, profile, phase_cfg).to_numpy()
    baselines["robust_feasible"] = robust_feasible(baselines, profile, phase_cfg).to_numpy()
    original_robust = original[original["robust_feasible"]].copy()
    improved_robust = improved[improved["robust_feasible"]].copy()
    original["method_group"] = "original_phase3"
    improved["method_group"] = "improved_warmstarted_robust"
    baselines["method_group"] = "robust_baselines"
    save_table(original, new_root / "diagnostics" / "original_re_evaluated.csv")
    save_table(improved, new_root / "diagnostics" / "improved_re_evaluated.csv")

    comparison = quality_comparison({
        "original_phase3": original_robust,
        "improved_warmstarted_robust": improved_robust,
        "robust_baselines": baselines,
    })
    save_table(comparison, new_root / "diagnostics" / "algorithm_comparison.csv")

    seed_summary = (
        improved.groupby(["scenario_mw", "seed"], as_index=False)["fixed_index"]
        .max()
        .groupby("scenario_mw", as_index=False)
        .agg(
            n_seeds=("seed", "size"),
            mean_best_index=("fixed_index", "mean"),
            median_best_index=("fixed_index", "median"),
            sd_best_index=("fixed_index", "std"),
            min_best_index=("fixed_index", "min"),
            max_best_index=("fixed_index", "max"),
        )
    )
    seed_summary["coefficient_of_variation"] = seed_summary["sd_best_index"] / seed_summary["mean_best_index"]
    save_table(seed_summary, new_root / "diagnostics" / "improved_seed_stability.csv")
    make_improved_figures(new_root, config)

    metadata = {
        "selected_forecast_model": forecast_metadata,
        "warm_started_with": METHODS,
        "robust_constraint": "energy headroom uses forecast_low_mwh derived from 90th-percentile relative holdout error",
        "scenarios_mw": scenarios,
        "seeds": seeds,
        "population_size": phase_cfg["population_size"],
        "generations": phase_cfg["generations"],
        "old_results_preserved": True,
    }
    (new_root / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("\n=== Algorithm comparison ===")
    print(comparison.to_string(index=False))
    print(f"\nOutputs: {new_root}")


if __name__ == "__main__":
    main()
