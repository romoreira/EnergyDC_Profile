from __future__ import annotations

"""Diagnostics for the completed forecast-aware phase 3 experiment.

This is a post-processing script. It does not retrain the LSTM, rerun NSGA-II,
or modify ``validate_nsga2.py``. It reads the existing phase-3 CSV files and
computes:

* forecast-model comparison;
* fixed-index comparison against constrained baselines;
* eight-objective hypervolume and dominance coverage;
* stability of the best solution across seeds.

Run from the pipeline directory:

    python src/phase3_diagnostics.py --config config.yaml
"""

import argparse
import json
import sys
from pathlib import Path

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

from common import load_config, output_root  # noqa: E402
from phase3_forecast_aware import (  # noqa: E402
    pareto_mask,
    phase3_objectives,
)


OBJECTIVES = [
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
    # Accept both extensions used in the project and tolerate running this
    # diagnostic from the standalone phase3 directory.
    names = [path.name]
    if path.name == "config.yaml":
        names.append("config.yml")
    elif path.name == "config.yml":
        names.append("config.yaml")
    here = Path(__file__).resolve().parent
    candidates = []
    for base in [
        Path.cwd(),
        here,
        here.parent,
        here.parent / "energy_dc_profile_pipeline",
        here.parent.parent / "energy_dc_profile_pipeline",
    ]:
        candidates.extend(base / name for name in names)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Configuração não encontrada: {path}. Tentativas: {candidates}")


def utility_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Convert minimization objectives to utilities where higher is better."""
    values = np.column_stack([
        -pd.to_numeric(frame["objective_economic"], errors="coerce"),
        -pd.to_numeric(frame["objective_connectivity"], errors="coerce"),
        -pd.to_numeric(frame["objective_renewable"], errors="coerce"),
        -pd.to_numeric(frame["objective_demographic"], errors="coerce"),
        -pd.to_numeric(frame["objective_logistics"], errors="coerce"),
        -pd.to_numeric(frame["objective_energy_scale"], errors="coerce"),
        -pd.to_numeric(frame["objective_carbon"], errors="coerce"),
        1.0 - pd.to_numeric(frame["objective_concentration_hhi"], errors="coerce"),
    ])
    return np.nan_to_num(values.astype(float), nan=0.0, posinf=1.0, neginf=0.0)


def baseline_objectives(profile: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    allocation_columns = [
        c for c in baselines.columns if c.startswith("alloc_") and c.endswith("_mw")
    ]
    rows = []
    for _, row in baselines.iterrows():
        allocation = row[allocation_columns].to_numpy(float)
        objectives = phase3_objectives(profile, allocation, float(row["scenario_mw"]))
        result = {
            "scenario_mw": float(row["scenario_mw"]),
            "method": row["method"],
            "fixed_index": float(row["fixed_index"]),
        }
        result.update({f"objective_{name}": float(value) for name, value in zip(OBJECTIVES, objectives)})
        rows.append(result)
    return pd.DataFrame(rows)


def nondominated(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(0, dtype=bool)
    return pareto_mask(values)


def coverage(a_cost: np.ndarray, b_cost: np.ndarray) -> float:
    """Fraction of B points weakly dominated by at least one A point."""
    if len(b_cost) == 0:
        return np.nan
    dominated = []
    for point in b_cost:
        dominated.append(bool(np.any(np.all(a_cost <= point + 1e-12, axis=1))))
    return float(np.mean(dominated))


def hypervolume(
    costs: np.ndarray,
    force_approximation: bool = False,
    protected: np.ndarray | None = None,
) -> tuple[float, str]:
    """Hypervolume in normalized cost space, reference point equal to one.

    Every nondominated point participates. The approximate path uses the same
    30,000 uniform samples for every set in a given dimension. Consequently,
    weak dominance implies monotone estimates as well as monotone exact HV.
    """
    if len(costs) == 0:
        return np.nan, "empty"
    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 2 or not np.isfinite(costs).all():
        raise ValueError("Hypervolume requires a finite two-dimensional matrix")
    if np.any(costs < -1e-10) or np.any(costs > 1 + 1e-10):
        raise ValueError("Costs outside the declared normalized common space")
    costs = np.unique(np.clip(costs, 0.0, 1.0), axis=0)
    costs = costs[nondominated(costs)]
    if protected is not None and len(protected):
        # Historical callers pass members of the union already in costs.
        # Never insert additional alternatives into the evaluated set.
        for point in np.asarray(protected, dtype=float):
            if not np.any(np.all(costs <= point + 1e-12, axis=1)):
                raise ValueError("Protected points would change the evaluated set")
    if len(costs) <= 500 and not force_approximation:
        try:
            from pymoo.indicators.hv import HV

            return float(HV(ref_point=np.ones(costs.shape[1])).do(costs)), "exact"
        except Exception:
            pass

    rng = np.random.default_rng(12345)
    samples = rng.random((30_000, costs.shape[1]))
    dominated = np.zeros(len(samples), dtype=bool)
    for start in range(0, len(samples), 1024):
        block = samples[start:start + 1024]
        flags = np.zeros(len(block), dtype=bool)
        for j in range(0, len(costs), 128):
            flags |= np.any(np.all(
                costs[j:j + 128, None, :] <= block[None, :, :], axis=2
            ), axis=0)
            if flags.all():
                break
        dominated[start:start + len(block)] = flags
    return float(dominated.mean()), "monte_carlo_full_front_shared_30000"


def forecast_report(phase_root: Path) -> tuple[pd.DataFrame, dict]:
    path = phase_root / "models" / "monthly_forecast_metrics.csv"
    metrics = pd.read_csv(path)
    metrics["model_display"] = metrics["model"].map({
        "seasonal_persistence": "Seasonal persistence",
        "attention_lstm": "Attention LSTM",
    }).fillna(metrics["model"])
    if metrics.empty:
        return metrics, {"winner_rmse": None}
    mean = metrics.groupby("model", as_index=False)[["MAE", "RMSE", "sMAPE_percent", "R2"]].mean()
    winner = mean.sort_values("RMSE").iloc[0]["model"]
    return metrics, {"winner_rmse": winner, "mean_metrics": mean.to_dict(orient="records")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(resolve_config(args.config))
    root = output_root(config)
    phase_root = root / "phase3"
    diagnostics_root = phase_root / "diagnostics"
    diagnostics_root.mkdir(parents=True, exist_ok=True)

    solutions = pd.read_csv(phase_root / "nsga2" / "nsga2_solutions.csv")
    baselines = pd.read_csv(phase_root / "nsga2" / "constrained_baselines.csv")
    profile = pd.read_csv(phase_root / "processed" / "phase3_profile.csv")
    metrics, forecast_summary = forecast_report(phase_root)
    baseline_eval = baseline_objectives(profile, baselines)

    # Fixed-index comparison across all seeds and constrained baselines.
    index_rows = []
    for scenario, group in solutions.groupby("scenario_mw"):
        seed_best = group.groupby("seed")["fixed_index"].max()
        for _, row in baseline_eval[baseline_eval["scenario_mw"].eq(scenario)].iterrows():
            index_rows.append({
                "scenario_mw": scenario,
                "baseline": row["method"],
                "baseline_index": float(row["fixed_index"]),
                "nsga_best_mean": float(seed_best.mean()),
                "nsga_best_median": float(seed_best.median()),
                "nsga_minus_baseline": float(seed_best.mean() - row["fixed_index"]),
                "positive_seed_fraction": float((seed_best > row["fixed_index"]).mean()),
                "n_seeds": int(seed_best.size),
            })
    index_frame = pd.DataFrame(index_rows)
    index_frame.to_csv(diagnostics_root / "index_comparison.csv", index=False)

    # Eight-objective Pareto and hypervolume comparison.
    hv_rows = []
    for scenario, group in solutions.groupby("scenario_mw"):
        nsga_util = utility_matrix(group)
        base_group = baseline_eval[baseline_eval["scenario_mw"].eq(scenario)]
        base_util = utility_matrix(base_group)
        combined_util = np.vstack([nsga_util, base_util])
        nsga_cost = 1.0 - np.clip(nsga_util, 0.0, 1.0)
        base_cost = 1.0 - np.clip(base_util, 0.0, 1.0)
        combined_cost = 1.0 - np.clip(combined_util, 0.0, 1.0)
        nsga_front = nsga_cost[nondominated(nsga_cost)]
        base_front = base_cost[nondominated(base_cost)]
        combined_front_mask = nondominated(combined_cost)
        # Use the same deterministic approximation for all three sets so the
        # values are comparable. Keep every baseline point in the combined
        # estimate; otherwise front reduction could make combined HV smaller
        # than baseline HV, which is mathematically impossible.
        nsga_hv, nsga_hv_method = hypervolume(nsga_front, force_approximation=True)
        baseline_hv, baseline_hv_method = hypervolume(base_front, force_approximation=True)
        combined_hv, combined_hv_method = hypervolume(
            combined_cost[combined_front_mask],
            force_approximation=True,
            protected=np.vstack([base_front, nsga_front]),
        )
        hv_rows.append({
            "scenario_mw": scenario,
            "n_nsga_candidates": len(nsga_cost),
            "n_nsga_front": len(nsga_front),
            "n_baseline_points": len(base_cost),
            "n_baseline_front": len(base_front),
            "n_combined_front": int(combined_front_mask.sum()),
            "hypervolume_nsga": nsga_hv,
            "hypervolume_baselines": baseline_hv,
            "hypervolume_combined": combined_hv,
            "hypervolume_nsga_method": nsga_hv_method,
            "hypervolume_baselines_method": baseline_hv_method,
            "hypervolume_combined_method": combined_hv_method,
            "coverage_nsga_over_baselines": coverage(nsga_cost, base_cost),
            "coverage_baselines_over_nsga": coverage(base_cost, nsga_cost),
        })
    hv_frame = pd.DataFrame(hv_rows)
    hv_frame.to_csv(diagnostics_root / "pareto_quality.csv", index=False)

    # Seed stability of the scalar reporting index.
    stability = (
        solutions.groupby(["scenario_mw", "seed"], as_index=False)["fixed_index"]
        .max()
        .rename(columns={"fixed_index": "best_index"})
    )
    stability_summary = stability.groupby("scenario_mw", as_index=False).agg(
        n_seeds=("best_index", "size"),
        mean_best_index=("best_index", "mean"),
        median_best_index=("best_index", "median"),
        sd_best_index=("best_index", "std"),
        min_best_index=("best_index", "min"),
        max_best_index=("best_index", "max"),
    )
    stability_summary["coefficient_of_variation"] = (
        stability_summary["sd_best_index"] / stability_summary["mean_best_index"].replace(0, np.nan)
    )
    stability.to_csv(diagnostics_root / "seed_best_indices.csv", index=False)
    stability_summary.to_csv(diagnostics_root / "seed_stability_summary.csv", index=False)

    report = {
        "forecast": forecast_summary,
        "pareto_quality": hv_frame.to_dict(orient="records"),
        "seed_stability": stability_summary.to_dict(orient="records"),
        "interpretation": {
            "index": "A positive nsga_minus_baseline means NSGA-II has a higher fixed index than that baseline.",
            "hypervolume": "Higher hypervolume is better in the normalized eight-objective space.",
            "coverage": "coverage_nsga_over_baselines is the fraction of baseline points dominated by NSGA-II.",
        },
    }
    (diagnostics_root / "diagnostic_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print("=== Forecast validation ===")
    if forecast_summary.get("winner_rmse"):
        print(f"Best RMSE model: {forecast_summary['winner_rmse']}")
    print("\n=== Fixed-index comparison ===")
    print(index_frame.to_string(index=False))
    print("\n=== Pareto quality ===")
    print(hv_frame.to_string(index=False))
    print("\n=== Seed stability ===")
    print(stability_summary.to_string(index=False))
    print(f"\nOutputs: {diagnostics_root}")


if __name__ == "__main__":
    main()
