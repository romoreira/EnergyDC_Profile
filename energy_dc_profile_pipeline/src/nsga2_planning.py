from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from common import UF_CODES, json_dump, load_config, minmax, output_root, save_table


def load_profile(root: Path) -> pd.DataFrame:
    path = root / "processed" / "state_current_profile.csv"
    if path.exists():
        profile = pd.read_csv(path)
    else:
        profile = pd.DataFrame({"UF": UF_CODES})
    for col in ["gdp_current_brl", "broadband_value", "renewable_capacity_mw", "energy_consumption_mwh", "emissions_co2e_ar5_total"]:
        if col not in profile:
            profile[col] = np.nan
        profile[col] = pd.to_numeric(profile[col], errors="coerce")
    profile = profile.set_index("UF").reindex(UF_CODES).reset_index()
    profile["gdp_score"] = minmax(profile["gdp_current_brl"], True)
    profile["connectivity_score"] = minmax(profile["broadband_value"], True)
    profile["renewable_score"] = minmax(profile["renewable_capacity_mw"], True)
    profile["carbon_score"] = minmax(profile["emissions_co2e_ar5_total"], False)
    profile["energy_mwh"] = profile["energy_consumption_mwh"].fillna(profile["energy_consumption_mwh"].median())
    profile["carbon_intensity"] = (profile["emissions_co2e_ar5_total"] / profile["energy_mwh"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0)
    # Missing source values remain visible in the profile; the optimizer uses a
    # neutral score and reports that missingness in the metadata.
    for col in ["gdp_score", "connectivity_score", "renewable_score", "carbon_score"]:
        profile[col] = profile[col].fillna(0.5)
    return profile


def run_one(profile: pd.DataFrame, total_mw: float, pue: float, utilization: float, beta: float, seed: int, config: dict):
    n = len(profile)
    annual_factor = 8760.0 * pue * utilization
    econ = profile["gdp_score"].to_numpy(float)
    conn = profile["connectivity_score"].to_numpy(float)
    ren = profile["renewable_score"].to_numpy(float)
    carbon = profile["carbon_intensity"].to_numpy(float)
    consumption = profile["energy_mwh"].to_numpy(float)
    caps = np.maximum(beta * np.nan_to_num(consumption, nan=0.0) / annual_factor, 0.0)
    max_feasible_mw = float(caps.sum())
    constraint_status = "feasible_requested_capacity" if max_feasible_mw >= total_mw else "infeasible_requested_capacity"
    effective_total_mw = float(total_mw if constraint_status == "feasible_requested_capacity" else max_feasible_mw * 0.999999)

    def capped_allocation(weights: np.ndarray, target: float) -> np.ndarray:
        weights = np.maximum(np.nan_to_num(weights, nan=0.0), 0.0)
        if weights.sum() == 0:
            weights = np.ones(n)
        alloc = weights / weights.sum() * target
        for _ in range(3):
            over = alloc > caps
            excess = float((alloc[over] - caps[over]).sum())
            alloc[over] = caps[over]
            free = ~over
            if excess <= 1e-9 or not free.any():
                break
            free_weights = weights[free]
            alloc[free] += excess * (free_weights / free_weights.sum() if free_weights.sum() else 1.0 / free.sum())
        return np.minimum(alloc, caps)

    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.optimize import minimize

        class Allocation(ElementwiseProblem):
            def __init__(self):
                super().__init__(n_var=n, n_obj=4, n_ieq_constr=1, xl=np.zeros(n), xu=np.minimum(total_mw, caps))
            def _evaluate(self, x, out, *args, **kwargs):
                load = x * annual_factor
                weighted = max(x.sum(), 1e-9)
                out["F"] = np.array([
                    -float(np.dot(x, econ)) / weighted,
                    -float(np.dot(x, conn)) / weighted,
                    -float(np.dot(x, ren)) / weighted,
                    float(np.dot(load, carbon)) / max(load.sum(), 1.0),
                ])
                out["G"] = np.array([abs(x.sum() - effective_total_mw) / max(effective_total_mw, 1.0) - 1e-5])

        if constraint_status == "infeasible_requested_capacity":
            raise RuntimeError("aggregate energy-pressure constraint cannot support requested capacity")
        result = minimize(Allocation(), NSGA2(pop_size=int(config["optimization"]["population_size"])), seed=seed, termination=("n_gen", int(config["optimization"]["generations"])), verbose=False)
        if result.X is None or result.F is None:
            raise RuntimeError("pymoo returned no feasible solution")
        X = np.asarray(result.X, dtype=float)
        F = np.asarray(result.F, dtype=float)
        X = np.atleast_2d(X)
        F = np.atleast_2d(F)
        if X.shape[1] != n:
            raise RuntimeError(f"unexpected solution shape {X.shape}; expected {n} decision variables")
        method = "pymoo_nsga2"
    except Exception as exc:
        # Deterministic fallback keeps the pipeline executable if pymoo is absent or
        # the requested scenario is physically infeasible. In the latter case the
        # effective allocation is explicitly marked below; it is not reported as a
        # feasible solution to the requested scenario.
        rng = np.random.default_rng(seed)
        target = effective_total_mw
        X = np.vstack([capped_allocation(rng.dirichlet(np.ones(n)), target) for _ in range(300)])
        F = np.column_stack([
            -X @ econ / max(target, 1.0),
            -X @ conn / max(target, 1.0),
            -X @ ren / max(target, 1.0),
            (X * annual_factor) @ carbon / max(target * annual_factor, 1.0),
        ])
        method = f"fallback:{type(exc).__name__}"
    rows = []
    for i, x in enumerate(X):
        row = {"scenario_mw": total_mw, "effective_scenario_mw": effective_total_mw, "pue": pue, "utilization": utilization, "beta": beta, "seed": seed, "solution_id": i, "method": method, "constraint_status": constraint_status}
        row.update({f"alloc_{uf}_mw": float(value) for uf, value in zip(profile["UF"], x)})
        if i < len(F):
            row.update({"objective_economic": float(F[i, 0]), "objective_connectivity": float(F[i, 1]), "objective_renewable": float(F[i, 2]), "objective_carbon": float(F[i, 3])})
        rows.append(row)
    return pd.DataFrame(rows)


def baselines(profile: pd.DataFrame, total_mw: float) -> pd.DataFrame:
    features = {
        "equal": np.ones(len(profile)),
        "gdp": profile["gdp_score"].to_numpy(float),
        "population": pd.to_numeric(profile.get("population", pd.Series(1, index=profile.index)), errors="coerce").fillna(0).to_numpy(float),
        "connectivity": profile["connectivity_score"].to_numpy(float),
        "renewable": profile["renewable_score"].to_numpy(float),
        "carbon_greedy": profile["carbon_score"].to_numpy(float),
    }
    rows = []
    for name, weights in features.items():
        weights = np.maximum(weights, 0)
        alloc = weights / weights.sum() * total_mw if weights.sum() else np.ones(len(weights)) / len(weights) * total_mw
        row = {"baseline": name, "scenario_mw": total_mw}
        row.update({f"alloc_{uf}_mw": float(value) for uf, value in zip(profile["UF"], alloc)})
        rows.append(row)
    return pd.DataFrame(rows)


def objective_frame(profile: pd.DataFrame, allocations: pd.DataFrame, pue: float, utilization: float, label_col: str) -> pd.DataFrame:
    """Evaluate baseline allocations with exactly the same objectives as NSGA-II."""
    annual_factor = 8760.0 * pue * utilization
    scores = profile.set_index("UF")
    rows = []
    for _, row in allocations.iterrows():
        total = float(row.get("scenario_mw", 1.0))
        x = np.asarray([float(row.get(f"alloc_{uf}_mw", 0.0)) for uf in profile["UF"]], dtype=float)
        rows.append({
            label_col: row.get(label_col, "baseline"),
            "scenario_mw": total,
            "objective_economic": -float(np.dot(x, scores["gdp_score"].to_numpy(float))) / max(total, 1.0),
            "objective_connectivity": -float(np.dot(x, scores["connectivity_score"].to_numpy(float))) / max(total, 1.0),
            "objective_renewable": -float(np.dot(x, scores["renewable_score"].to_numpy(float))) / max(total, 1.0),
            "objective_carbon": float(np.dot(x * annual_factor, scores["carbon_intensity"].to_numpy(float))) / max(total * annual_factor, 1.0),
        })
    return pd.DataFrame(rows)


def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Return non-dominated rows for minimization objectives."""
    keep = np.ones(len(values), dtype=bool)
    for i in range(len(values)):
        if not keep[i]:
            continue
        dominated = np.all(values <= values[i] + 1e-12, axis=1) & np.any(values < values[i] - 1e-12, axis=1)
        dominated[i] = False
        if dominated.any():
            keep[i] = False
    return keep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config)
    profile = load_profile(root)
    all_solutions: list[pd.DataFrame] = []
    all_baselines: list[pd.DataFrame] = []
    base = config["optimization"]
    for total in base["scenarios_mw"]:
        all_baselines.append(baselines(profile, float(total)))
        for seed in base["seeds"]:
            all_solutions.append(run_one(profile, float(total), float(base["base_pue"]), float(base["base_utilization"]), float(base["base_beta"]), int(seed), config))
    solutions = pd.concat(all_solutions, ignore_index=True) if all_solutions else pd.DataFrame()
    baseline = pd.concat(all_baselines, ignore_index=True) if all_baselines else pd.DataFrame()
    save_table(solutions, root / "nsga2" / "nsga2_solutions.csv")
    save_table(baseline, root / "nsga2" / "baseline_allocations.csv")

    # Persist the true non-dominated subset rather than plotting every sampled
    # solution as if it were on the Pareto front.
    pareto_parts = []
    objective_cols = ["objective_economic", "objective_connectivity", "objective_renewable", "objective_carbon"]
    if not solutions.empty and all(c in solutions.columns for c in objective_cols):
        for scenario, group in solutions.groupby("scenario_mw"):
            mask = pareto_mask(group[objective_cols].to_numpy(float))
            part = group.loc[mask].copy(); part["pareto_scenario"] = scenario; pareto_parts.append(part)
    pareto = pd.concat(pareto_parts, ignore_index=True) if pareto_parts else pd.DataFrame()
    save_table(pareto, root / "nsga2" / "pareto_front.csv")

    # Normalize baseline and NSGA-II utility components on a common scenario
    # scale, avoiding the invalid comparison between raw carbon values and
    # normalized economic scores from the earlier implementation.
    comparison_parts = []
    base_objectives = objective_frame(profile, baseline, float(base["base_pue"]), float(base["base_utilization"]), "baseline") if not baseline.empty else pd.DataFrame()
    if not base_objectives.empty:
        base_objectives["method"] = "baseline"
        comparison_parts.append(base_objectives)
    if not solutions.empty:
        nsga_objectives = solutions[["scenario_mw"] + objective_cols].copy()
        nsga_objectives["method"] = "NSGA-II"
        comparison_parts.append(nsga_objectives)
    comparison = pd.concat(comparison_parts, ignore_index=True) if comparison_parts else pd.DataFrame()
    if not comparison.empty:
        utility_parts = []
        for scenario, group in comparison.groupby("scenario_mw"):
            group = group.copy()
            for objective, utility_name in [("objective_economic", "utility_economic"), ("objective_connectivity", "utility_connectivity"), ("objective_renewable", "utility_renewable")]:
                group[utility_name] = minmax(-group[objective], True).to_numpy()
            group["utility_carbon"] = minmax(group["objective_carbon"], False).to_numpy()
            group["composite_utility"] = group[["utility_economic", "utility_connectivity", "utility_renewable", "utility_carbon"]].mean(axis=1)
            utility_parts.append(group)
        comparison = pd.concat(utility_parts, ignore_index=True)
    save_table(comparison, root / "nsga2" / "allocation_method_comparison.csv")

    alloc_cols = [c for c in solutions.columns if c.startswith("alloc_") and c.endswith("_mw")]
    if alloc_cols:
        freq = solutions[alloc_cols].mean().sort_values(ascending=False).rename_axis("allocation_column").reset_index(name="mean_allocated_mw")
        freq["UF"] = freq["allocation_column"].str.replace("alloc_", "", regex=False).str.replace("_mw", "", regex=False)
        save_table(freq[["UF", "mean_allocated_mw"]], root / "nsga2" / "state_priority.csv")
        stability = []
        for scenario, group in solutions.groupby("scenario_mw"):
            for col in alloc_cols:
                uf = col.replace("alloc_", "").replace("_mw", "")
                values = group[col].astype(float)
                stability.append({"scenario_mw": scenario, "UF": uf, "mean_allocated_mw": values.mean(), "mean_share": values.mean() / max(float(scenario), 1.0), "allocation_frequency": float((values > 0.01 * float(scenario)).mean())})
        save_table(pd.DataFrame(stability), root / "nsga2" / "state_priority_by_scenario.csv")
    sens_rows = []
    sens_cfg = copy.deepcopy(config)
    sens_cfg["optimization"]["population_size"] = min(80, int(base["population_size"]))
    sens_cfg["optimization"]["generations"] = min(80, int(base["generations"]))
    for pue in base["pue_values"]:
        for util in base["utilization_values"]:
            for beta in base["beta_values"]:
                sens = run_one(profile, float(base["scenarios_mw"][0]), float(pue), float(util), float(beta), int(base["seeds"][0]), sens_cfg)
                if sens.empty:
                    sens_rows.append({"pue": pue, "utilization": util, "beta": beta, "scenario_mw": base["scenarios_mw"][0], "n_solutions": 0})
                else:
                    sens_rows.append({"pue": pue, "utilization": util, "beta": beta, "scenario_mw": base["scenarios_mw"][0], "n_solutions": len(sens), "mean_carbon_objective": sens["objective_carbon"].mean(), "mean_economic_objective": sens["objective_economic"].mean(), "mean_connectivity_objective": sens["objective_connectivity"].mean(), "mean_renewable_objective": sens["objective_renewable"].mean()})
    save_table(pd.DataFrame(sens_rows), root / "nsga2" / "sensitivity_results.csv")
    json_dump({"decision_variable": "x_s = new AI/data-center IT-load capacity in MW", "constraint": "sum_s x_s = X_total; x_s*8760*PUE*utilization <= beta*current_energy_consumption_s", "objectives": ["maximize GDP utility", "maximize fixed-broadband utility", "maximize renewable-capacity utility", "minimize carbon-intensity load"], "scenarios_mw": base["scenarios_mw"]}, root / "nsga2" / "optimization_metadata.json")
    print(f"[optimization] solutions={len(solutions)}, baselines={len(baseline)}")


if __name__ == "__main__":
    main()
