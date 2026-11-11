from __future__ import annotations

"""Fair validation of the NSGA-II allocation against constrained baselines.

This is a post-processing/validation stage. It does not rerun the optimizer.
It reconstructs every baseline with the same per-state energy-headroom
constraint used by NSGA-II, evaluates a fixed allocation index, and reports:

* one comparable best-index solution per method and scenario;
* per-seed stability of the NSGA-II solution;
* combined non-dominated fronts including baselines;
* hypervolume and pairwise dominance coverage;
* PDF figures for the index, Pareto comparison, and seed stability.

Run from the pipeline directory with:

    python src/validate_nsga2.py --config config.yaml

The index is deliberately fixed before comparing methods. It is the equal-
weight mean of economic, fixed-broadband, renewable-capacity, and carbon-
intensity utilities. It is a planning index, not a causal sustainability claim.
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


def _locate_pipeline_src() -> Path | None:
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here / "src",
        here / "energy_dc_profile_pipeline" / "src",
        here.parent / "src",
        here.parent / "energy_dc_profile_pipeline" / "src",
    ]
    for candidate in candidates:
        if (candidate / "common.py").exists():
            return candidate
    return None


_PIPELINE_SRC = _locate_pipeline_src()
if _PIPELINE_SRC is not None:
    sys.path.insert(0, str(_PIPELINE_SRC))
try:
    from common import UF_CODES, load_config, normalize_uf, output_root
except ImportError:
    import re
    import unicodedata
    import yaml

    UF_CODES = [
        "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT",
        "MS", "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO",
        "RR", "SC", "SP", "SE", "TO",
    ]
    _UF_NAMES = {
        "acre": "AC", "alagoas": "AL", "amapa": "AP", "amazonas": "AM",
        "bahia": "BA", "ceara": "CE", "distrito federal": "DF",
        "espirito santo": "ES", "goias": "GO", "maranhao": "MA",
        "mato grosso": "MT", "mato grosso do sul": "MS", "minas gerais": "MG",
        "para": "PA", "paraiba": "PB", "parana": "PR", "pernambuco": "PE",
        "piaui": "PI", "rio de janeiro": "RJ", "rio grande do norte": "RN",
        "rio grande do sul": "RS", "rondonia": "RO", "roraima": "RR",
        "santa catarina": "SC", "sao paulo": "SP", "sergipe": "SE",
        "tocantins": "TO",
    }

    def load_config(path):
        with Path(path).open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def output_root(config):
        root = Path(config["output_root"]).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def normalize_uf(value):
        if value is None or pd.isna(value):
            return None
        text = str(value).strip()
        if text.upper() in UF_CODES:
            return text.upper()
        key = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode("ascii")
        key = re.sub(r"[^a-z0-9]+", " ", key).strip()
        if key in _UF_NAMES:
            return _UF_NAMES[key]
        return None
finally:
    if _PIPELINE_SRC is not None:
        try:
            sys.path.remove(str(_PIPELINE_SRC))
        except ValueError:
            pass


OBJECTIVE_NAMES = ["economic", "connectivity", "renewable", "carbon"]
UTILITY_COLUMNS = ["economic_utility", "connectivity_utility", "renewable_utility", "carbon_utility"]
BASELINE_NAMES = ["equal", "gdp", "population", "connectivity", "renewable", "carbon_greedy"]
DEFAULT_INDEX_WEIGHTS = {
    "economic": 0.25,
    "connectivity": 0.25,
    "renewable": 0.25,
    "carbon": 0.25,
}

READINESS_COMPONENTS = {
    "economic": ("gdp_readiness_score", "Economic readiness"),
    "connectivity": ("connectivity_score", "Connectivity"),
    "energy_scale": ("energy_scale_score", "Energy scale"),
    "renewable": ("renewable_score", "Renewable capacity"),
    "carbon": ("carbon_score", "Carbon intensity"),
    "demographic": ("demographic_score", "Demographic scale"),
    "logistics": ("logistics_score", "Road logistics"),
}

# These are policy scenarios, not post-hoc attempts to make NSGA-II win. The
# equal-weight profile remains the primary index; the other profiles expose
# how the decision changes when a stakeholder explicitly changes priorities.
WEIGHT_PROFILES = {
    "equal": DEFAULT_INDEX_WEIGHTS,
    "economic_priority": {"economic": 0.40, "connectivity": 0.20, "renewable": 0.20, "carbon": 0.20},
    "connectivity_priority": {"economic": 0.20, "connectivity": 0.40, "renewable": 0.20, "carbon": 0.20},
    "renewable_priority": {"economic": 0.20, "connectivity": 0.20, "renewable": 0.40, "carbon": 0.20},
    "carbon_priority": {"economic": 0.20, "connectivity": 0.20, "renewable": 0.20, "carbon": 0.40},
}


def resolve_config_path(requested: str) -> Path:
    path = Path(requested).expanduser()
    if path.exists():
        return path
    if requested != "config.yaml":
        raise FileNotFoundError(f"Arquivo de configuração ausente: {path}")
    here = Path(__file__).resolve().parent
    candidates = [
        Path.cwd() / "config.yaml",
        here / "config.yaml",
        here / "energy_dc_profile_pipeline" / "config.yaml",
        here.parent / "config.yaml",
        here.parent / "energy_dc_profile_pipeline" / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Não encontrei config.yaml. Locais procurados: {candidates}")


def minmax(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    lo, hi = values.min(skipna=True), values.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        result = pd.Series(0.5, index=values.index, dtype=float)
    else:
        result = (values - lo) / (hi - lo)
    if not higher_is_better:
        result = 1.0 - result
    return result.fillna(0.5)


def load_profile(root: Path) -> pd.DataFrame:
    path = root / "processed" / "state_current_profile.csv"
    if not path.exists():
        raise FileNotFoundError(f"Arquivo ausente: {path}")
    profile = pd.read_csv(path)
    profile["UF"] = profile["UF"].map(normalize_uf)
    profile = profile.set_index("UF").reindex(UF_CODES).reset_index()
    numeric = [
        "gdp_current_brl", "broadband_value", "renewable_capacity_mw",
        "energy_consumption_mwh", "emissions_co2e_ar5_total", "population",
    ]
    for col in numeric:
        profile[col] = pd.to_numeric(profile[col], errors="coerce")
    profile["energy_mwh"] = profile["energy_consumption_mwh"].fillna(
        profile["energy_consumption_mwh"].median()
    )
    profile["carbon_intensity"] = (
        profile["emissions_co2e_ar5_total"] / profile["energy_mwh"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    profile["gdp_score"] = minmax(profile["gdp_current_brl"], True)
    profile["connectivity_score"] = minmax(profile["broadband_value"], True)
    profile["renewable_score"] = minmax(profile["renewable_capacity_mw"], True)
    profile["carbon_utility_state"] = minmax(profile["carbon_intensity"], False)
    # Reuse the descriptive readiness components created by build_panel.py when
    # available. If an older profile lacks one, reconstruct it from the source
    # column so the component audit remains explicit.
    readiness_sources = {
        "gdp_readiness_score": ("gdp_current_brl", True),
        "connectivity_score": ("broadband_value", True),
        "energy_scale_score": ("energy_consumption_mwh", True),
        "renewable_score": ("renewable_capacity_mw", True),
        "carbon_score": ("carbon_intensity", False),
        "demographic_score": ("population", True),
        "logistics_score": ("road_paved_km_proxy", True),
    }
    for score, (source, higher) in readiness_sources.items():
        if score in profile:
            profile[score] = pd.to_numeric(profile[score], errors="coerce")
        elif source in profile:
            profile[score] = minmax(profile[source], higher)
        else:
            profile[score] = 0.5
    return profile.fillna({
        "gdp_score": 0.5,
        "connectivity_score": 0.5,
        "renewable_score": 0.5,
        "carbon_utility_state": 0.5,
        **{score: 0.5 for score in readiness_sources},
    })


def allocation_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("alloc_") and c.endswith("_mw")]


def capped_allocation(weights: np.ndarray, target: float, caps: np.ndarray) -> np.ndarray:
    """Allocate target MW while respecting every state cap."""
    weights = np.maximum(np.nan_to_num(weights.astype(float), nan=0.0), 0.0)
    caps = np.maximum(np.nan_to_num(caps.astype(float), nan=0.0), 0.0)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    if target > caps.sum() + 1e-8:
        raise ValueError(f"Target {target} MW exceeds aggregate feasible capacity {caps.sum()} MW")

    allocation = np.zeros_like(caps)
    active = caps > 0
    remaining = float(target)
    for _ in range(len(caps) + 2):
        if remaining <= 1e-10 or not active.any():
            break
        active_weights = weights[active]
        if active_weights.sum() <= 0:
            active_weights = np.ones_like(active_weights)
        proposed = remaining * active_weights / active_weights.sum()
        active_indices = np.flatnonzero(active)
        over = proposed > caps[active]
        if not over.any():
            allocation[active_indices] = proposed
            remaining = 0.0
            break
        over_indices = active_indices[over]
        allocation[over_indices] = caps[over_indices]
        remaining -= float(caps[over_indices].sum())
        active[over_indices] = False

    if remaining > 1e-7:
        raise ValueError(f"Could not allocate remaining {remaining} MW under state caps")
    return allocation


def baseline_weights(profile: pd.DataFrame) -> dict[str, np.ndarray]:
    population = profile["population"].fillna(0.0).to_numpy(float)
    return {
        "equal": np.ones(len(profile)),
        "gdp": profile["gdp_score"].to_numpy(float),
        "population": population,
        "connectivity": profile["connectivity_score"].to_numpy(float),
        "renewable": profile["renewable_score"].to_numpy(float),
        "carbon_greedy": profile["carbon_utility_state"].to_numpy(float),
    }


def greedy_index_allocation(state_scores: np.ndarray, target: float, caps: np.ndarray) -> np.ndarray:
    """Exact solution of the linear equal-weight index under state caps."""
    scores = np.nan_to_num(state_scores.astype(float), nan=0.0)
    caps = np.maximum(np.nan_to_num(caps.astype(float), nan=0.0), 0.0)
    if target > caps.sum() + 1e-8:
        raise ValueError(f"Target {target} MW exceeds aggregate feasible capacity {caps.sum()} MW")
    allocation = np.zeros_like(caps)
    remaining = float(target)
    for index in np.argsort(-scores, kind="stable"):
        amount = min(float(caps[index]), remaining)
        allocation[index] = amount
        remaining -= amount
        if remaining <= 1e-10:
            break
    if remaining > 1e-7:
        raise ValueError(f"Could not allocate remaining {remaining} MW under state caps")
    return allocation


def objective_and_index(
    profile: pd.DataFrame,
    allocation: np.ndarray,
    total: float,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    if total <= 0:
        raise ValueError("Allocation total must be positive")
    weights = dict(DEFAULT_INDEX_WEIGHTS if weights is None else weights)
    if not np.isclose(sum(weights.values()), 1.0):
        raise ValueError(f"Index weights must sum to 1.0, got {sum(weights.values())}")
    share = allocation / total
    utilities = {
        "economic_utility": float(np.dot(share, profile["gdp_score"].to_numpy(float))),
        "connectivity_utility": float(np.dot(share, profile["connectivity_score"].to_numpy(float))),
        "renewable_utility": float(np.dot(share, profile["renewable_score"].to_numpy(float))),
        "carbon_utility": float(np.dot(share, profile["carbon_utility_state"].to_numpy(float))),
    }
    result = dict(utilities)
    result["planning_index"] = float(
        sum(weights[name] * result[f"{name}_utility"] for name in OBJECTIVE_NAMES)
    )
    for name in OBJECTIVE_NAMES:
        result[f"weighted_contribution_{name}"] = float(
            weights[name] * result[f"{name}_utility"]
        )
    readiness_values = {}
    for name, (column, _) in READINESS_COMPONENTS.items():
        values = profile[column].fillna(0.5).to_numpy(float)
        readiness_values[name] = float(np.dot(share, values))
        result[f"readiness_component_{name}"] = readiness_values[name]
    result["readiness_index"] = float(np.mean(list(readiness_values.values())))
    # The original optimizer minimizes these objective values.
    result.update({
        "objective_economic": -result["economic_utility"],
        "objective_connectivity": -result["connectivity_utility"],
        "objective_renewable": -result["renewable_utility"],
        "objective_carbon": float(
            np.dot(share, profile["carbon_intensity"].fillna(profile["carbon_intensity"].median()).to_numpy(float))
        ),
    })
    return result


def build_baselines(profile: pd.DataFrame, scenarios: list[float], pue: float, utilization: float, beta: float) -> pd.DataFrame:
    annual_factor = 8760.0 * pue * utilization
    caps = beta * profile["energy_mwh"].to_numpy(float) / annual_factor
    rows = []
    state_index_score = (
        DEFAULT_INDEX_WEIGHTS["economic"] * profile["gdp_score"].to_numpy(float)
        + DEFAULT_INDEX_WEIGHTS["connectivity"] * profile["connectivity_score"].to_numpy(float)
        + DEFAULT_INDEX_WEIGHTS["renewable"] * profile["renewable_score"].to_numpy(float)
        + DEFAULT_INDEX_WEIGHTS["carbon"] * profile["carbon_utility_state"].to_numpy(float)
    )
    for scenario in scenarios:
        methods = list(baseline_weights(profile).items())
        # Exact scalar benchmark for the equal-weight index. It ranks states by
        # their fixed composite score and fills the state caps greedily. This
        # is not an NSGA-II competitor; it is the upper-bound reference for the
        # particular scalar index being reported.
        methods.append(("index_optimal", state_index_score))
        for method, weights in methods:
            if method == "index_optimal":
                allocation = greedy_index_allocation(weights, float(scenario), caps)
            else:
                allocation = capped_allocation(weights, float(scenario), caps)
            row = {
                "scenario_mw": float(scenario),
                "method": method,
                "source": "baseline",
                "seed": np.nan,
                "solution_id": np.nan,
                "constraint_status": "feasible_same_caps",
            }
            row.update({f"alloc_{uf}_mw": float(value) for uf, value in zip(profile["UF"], allocation)})
            row.update(objective_and_index(profile, allocation, float(scenario)))
            rows.append(row)
    return pd.DataFrame(rows)


def load_nsga(profile: pd.DataFrame, root: Path, pue: float, utilization: float, beta: float) -> tuple[pd.DataFrame, dict[str, int]]:
    path = root / "nsga2" / "nsga2_solutions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Arquivo ausente: {path}")
    raw = pd.read_csv(path)
    alloc_cols = [f"alloc_{uf}_mw" for uf in profile["UF"]]
    missing = [c for c in alloc_cols if c not in raw]
    if missing:
        raise ValueError(f"Colunas de alocação ausentes no NSGA-II: {missing}")

    annual_factor = 8760.0 * pue * utilization
    caps = beta * profile["energy_mwh"].to_numpy(float) / annual_factor
    records = []
    counters = {"rows_seen": int(len(raw)), "rows_feasible": 0, "rows_rejected": 0}
    for _, row in raw.iterrows():
        allocation = row[alloc_cols].to_numpy(float)
        total = float(row["scenario_mw"])
        feasible = (
            abs(float(allocation.sum()) - total) <= max(1e-5, total * 1e-5)
            and bool(np.all(allocation <= caps + 1e-6))
            and bool(np.all(allocation >= -1e-8))
        )
        if not feasible:
            counters["rows_rejected"] += 1
            continue
        out = {
            "scenario_mw": total,
            "method": "NSGA-II",
            "source": "nsga2",
            "seed": row.get("seed", np.nan),
            "solution_id": row.get("solution_id", np.nan),
            "constraint_status": "feasible_same_caps",
        }
        out.update({f"alloc_{uf}_mw": float(value) for uf, value in zip(profile["UF"], allocation)})
        out.update(objective_and_index(profile, allocation, total))
        records.append(out)
        counters["rows_feasible"] += 1
    if not records:
        raise RuntimeError("Nenhuma solução NSGA-II passou pela validação das restrições")
    return pd.DataFrame(records), counters


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b + 1e-12) and np.any(a < b - 1e-12))


def pareto_mask(costs: np.ndarray) -> np.ndarray:
    keep = np.ones(len(costs), dtype=bool)
    for i in range(len(costs)):
        if not keep[i]:
            continue
        if any(dominates(costs[j], costs[i]) for j in range(len(costs)) if j != i):
            keep[i] = False
    return keep


def hypervolume(costs: np.ndarray) -> float:
    if len(costs) == 0:
        return float("nan")
    try:
        from pymoo.indicators.hv import HV

        ref = np.full(costs.shape[1], 1.05)
        return float(HV(ref_point=ref)(costs))
    except Exception:
        return float("nan")


def attach_costs(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for utility in UTILITY_COLUMNS:
        out[f"cost_{utility.replace('_utility', '')}"] = 1.0 - out[utility].astype(float)
    return out


def coverage(source_costs: np.ndarray, target_costs: np.ndarray) -> float:
    if len(target_costs) == 0:
        return float("nan")
    covered = sum(any(dominates(a, b) for a in source_costs) for b in target_costs)
    return float(covered / len(target_costs))


def combined_front(nsga: pd.DataFrame, baselines: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    for frame in [nsga, baselines]:
        q = attach_costs(frame)
        q["candidate_method"] = q["method"]
        parts.append(q)
    all_candidates = pd.concat(parts, ignore_index=True)
    cost_cols = [f"cost_{name}" for name in OBJECTIVE_NAMES]
    fronts = []
    metrics = []
    for scenario, group in all_candidates.groupby("scenario_mw"):
        costs = group[cost_cols].to_numpy(float)
        mask = pareto_mask(costs)
        q = group.copy()
        q["combined_pareto"] = mask
        fronts.append(q[mask])
        nsga_costs = group.loc[group["source"].eq("nsga2"), cost_cols].to_numpy(float)
        base_costs = group.loc[group["source"].eq("baseline"), cost_cols].to_numpy(float)
        combined = costs[mask]
        metrics.append({
            "scenario_mw": float(scenario),
            "n_candidates": int(len(group)),
            "n_combined_pareto": int(mask.sum()),
            "n_nsga_on_combined_pareto": int((group.loc[mask, "source"] == "nsga2").sum()),
            "n_baselines_on_combined_pareto": int((group.loc[mask, "source"] == "baseline").sum()),
            "hypervolume_nsga": hypervolume(nsga_costs),
            "hypervolume_baselines": hypervolume(base_costs),
            "hypervolume_combined": hypervolume(combined),
            "coverage_nsga_over_baselines": coverage(nsga_costs, base_costs),
            "coverage_baselines_over_nsga": coverage(base_costs, nsga_costs),
        })
    return pd.concat(fronts, ignore_index=True), pd.DataFrame(metrics)


def index_component_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """Return one auditable row per method/scenario/component."""
    rows = []
    planning_labels = {
        "economic": "Economic",
        "connectivity": "Connectivity",
        "renewable": "Renewable capacity",
        "carbon": "Carbon intensity",
    }
    for _, row in comparison.iterrows():
        for name in OBJECTIVE_NAMES:
            utility = float(row[f"{name}_utility"])
            weight = DEFAULT_INDEX_WEIGHTS[name]
            rows.append({
                "index_type": "planning_index",
                "scenario_mw": float(row["scenario_mw"]),
                "method": row["method"],
                "component": name,
                "component_label": planning_labels[name],
                "weight": weight,
                "utility": utility,
                "weighted_contribution": weight * utility,
                "index_value": float(row["planning_index"]),
            })

        readiness_weight = 1.0 / len(READINESS_COMPONENTS)
        for name, (_, label) in READINESS_COMPONENTS.items():
            utility = float(row[f"readiness_component_{name}"])
            rows.append({
                "index_type": "readiness_index",
                "scenario_mw": float(row["scenario_mw"]),
                "method": row["method"],
                "component": name,
                "component_label": label,
                "weight": readiness_weight,
                "utility": utility,
                "weighted_contribution": readiness_weight * utility,
                "index_value": float(row["readiness_index"]),
            })
    return pd.DataFrame(rows)


def weighted_index_sensitivity(
    nsga: pd.DataFrame,
    baselines: pd.DataFrame,
    profiles: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Evaluate explicit policy weights without changing the optimizer output."""
    rows = []
    for profile_name, weights in profiles.items():
        for scenario in sorted(nsga["scenario_mw"].unique()):
            n = nsga[nsga["scenario_mw"].eq(scenario)].copy()
            b = baselines[baselines["scenario_mw"].eq(scenario)].copy()
            n["weighted_index"] = sum(weights[name] * n[f"{name}_utility"] for name in OBJECTIVE_NAMES)
            b["weighted_index"] = sum(weights[name] * b[f"{name}_utility"] for name in OBJECTIVE_NAMES)
            per_seed = n.groupby("seed")["weighted_index"].max()
            nsga_best = float(n["weighted_index"].max())
            nsga_seed_mean = float(per_seed.mean())
            best_baseline_row = b.loc[b["weighted_index"].idxmax()]
            gdp_value = float(b.loc[b["method"].eq("gdp"), "weighted_index"].iloc[0])
            rows.append({
                "weight_profile": profile_name,
                "w_economic": weights["economic"],
                "w_connectivity": weights["connectivity"],
                "w_renewable": weights["renewable"],
                "w_carbon": weights["carbon"],
                "scenario_mw": float(scenario),
                "nsga_best_index": nsga_best,
                "nsga_seed_mean_index": nsga_seed_mean,
                "best_baseline_method": best_baseline_row["method"],
                "best_baseline_index": float(best_baseline_row["weighted_index"]),
                "gdp_baseline_index": gdp_value,
                "nsga_minus_best_baseline": nsga_seed_mean - float(best_baseline_row["weighted_index"]),
                "nsga_minus_gdp": nsga_seed_mean - gdp_value,
            })
    return pd.DataFrame(rows)


def select_best_nsga(nsga: pd.DataFrame) -> pd.DataFrame:
    # One NSGA-II point per scenario: highest fixed index. This avoids comparing
    # the mean of hundreds of Pareto points with one baseline point.
    best = (
        nsga.sort_values(["scenario_mw", "planning_index", "carbon_utility"], ascending=[True, False, False])
        .groupby("scenario_mw", as_index=False)
        .head(1)
        .copy()
    )
    best["method"] = "NSGA-II (best fixed index)"
    return best


def seed_stability(nsga: pd.DataFrame, baselines: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    tests = []
    rng = np.random.default_rng(seed)
    for scenario, group in nsga.groupby("scenario_mw"):
        per_seed = group.groupby("seed", dropna=False)["planning_index"].max().dropna().to_numpy(float)
        if len(per_seed):
            boots = np.array([rng.choice(per_seed, size=len(per_seed), replace=True).mean() for _ in range(5000)])
            mean = float(per_seed.mean())
            lo, hi = np.quantile(boots, [0.025, 0.975])
        else:
            mean, lo, hi = np.nan, np.nan, np.nan
        for seed_value, value in group.groupby("seed")["planning_index"].max().items():
            rows.append({
                "scenario_mw": float(scenario),
                "seed": seed_value,
                "nsga_best_index": float(value),
                "nsga_seed_mean": mean,
                "nsga_seed_bootstrap_ci_low": float(lo),
                "nsga_seed_bootstrap_ci_high": float(hi),
            })

        baseline_group = baselines[baselines["scenario_mw"].eq(scenario)]
        for _, base in baseline_group.iterrows():
            differences = per_seed - float(base["planning_index"])
            try:
                from scipy.stats import wilcoxon

                if np.allclose(differences, 0.0):
                    p_value = 1.0
                else:
                    p_value = float(wilcoxon(differences, alternative="two-sided").pvalue)
            except Exception:
                p_value = float("nan")
            tests.append({
                "scenario_mw": float(scenario),
                "baseline": base["method"],
                "baseline_index": float(base["planning_index"]),
                "nsga_seed_mean_index": float(np.mean(per_seed)) if len(per_seed) else np.nan,
                "nsga_seed_median_index": float(np.median(per_seed)) if len(per_seed) else np.nan,
                "nsga_minus_baseline_mean": float(np.mean(differences)) if len(differences) else np.nan,
                "positive_seed_fraction": float(np.mean(differences > 0)) if len(differences) else np.nan,
                "n_seeds": int(len(per_seed)),
                "wilcoxon_p_value": p_value,
            })
    return pd.DataFrame(rows), pd.DataFrame(tests)


def configure_plot(font_size: int) -> None:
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


def plot_index(comparison: pd.DataFrame, out: Path, font_size: int) -> None:
    scenarios = sorted(comparison["scenario_mw"].unique())
    method_order = [
        "equal", "gdp", "population", "connectivity", "renewable", "carbon_greedy",
        "index_optimal", "NSGA-II (best fixed index)",
    ]
    methods = [m for m in method_order if m in set(comparison["method"])]
    display = {
        "equal": "Equal",
        "gdp": "GDP",
        "population": "Population",
        "connectivity": "Connectivity",
        "renewable": "Renewable",
        "carbon_greedy": "Carbon-greedy",
        "index_optimal": "Index-optimal",
        "NSGA-II (best fixed index)": "NSGA-II",
    }
    styles = {
        "equal": ("0.55", "--", "o", 1.3),
        "gdp": ("0.05", "-", "s", 2.2),
        "population": ("0.25", ":", "^", 1.3),
        "connectivity": ("0.40", "-.", "D", 1.3),
        "renewable": ("0.50", (0, (5, 2, 1, 2)), "v", 1.3),
        "carbon_greedy": ("0.65", (0, (3, 1, 1, 1)), "P", 1.3),
        "index_optimal": ("0.0", (0, (1, 1)), "*", 2.0),
        "NSGA-II (best fixed index)": ("0.0", "-", "X", 2.8),
    }
    fig, ax = plt.subplots(figsize=(12.5, 7))
    x = np.arange(len(scenarios))
    for method in methods:
        vals = [
            float(comparison.loc[(comparison["scenario_mw"] == scenario) & (comparison["method"] == method), "planning_index"].iloc[0])
            for scenario in scenarios
        ]
        color, linestyle, marker, linewidth = styles[method]
        ax.plot(
            x,
            vals,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=7 if method.startswith("NSGA") else 5,
            linewidth=linewidth,
            label=display[method],
        )
    ax.set_xticks(x, [f"{s:.0f} MW" for s in scenarios])
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("Fixed planning index")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Fixed planning index across constrained allocation methods")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(out / "fig17_nsga2_index_vs_baselines.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_pareto(front: pd.DataFrame, all_candidates: pd.DataFrame, out: Path, font_size: int) -> None:
    scenarios = sorted(all_candidates["scenario_mw"].unique())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.5 * len(scenarios), 6.5), squeeze=False)
    axes = axes[0]
    baseline_markers = {
        "equal": "o",
        "gdp": "X",
        "population": "^",
        "connectivity": "D",
        "renewable": "s",
        "carbon_greedy": "P",
        "index_optimal": "*",
    }
    baseline_labels = {
        "equal": "Equal",
        "gdp": "GDP",
        "population": "Population",
        "connectivity": "Connectivity",
        "renewable": "Renewable",
        "carbon_greedy": "Carbon-greedy",
        "index_optimal": "Index-optimal",
    }
    for ax, scenario in zip(axes, scenarios):
        group = all_candidates[all_candidates["scenario_mw"].eq(scenario)]
        nsga = group[group["source"].eq("nsga2")]
        base = group[group["source"].eq("baseline")]
        f = front[front["scenario_mw"].eq(scenario)]
        ax.scatter(
            nsga["carbon_utility"],
            nsga["economic_utility"],
            s=11,
            facecolors="none",
            edgecolors="0.60",
            linewidths=0.7,
            label="NSGA-II candidates",
        )
        pareto_plot = f.sort_values("carbon_utility")
        ax.plot(
            pareto_plot["carbon_utility"],
            pareto_plot["economic_utility"],
            color="black",
            linewidth=1.5,
            marker="o",
            markersize=3.5,
            label="Combined Pareto front",
        )
        for _, row in base.iterrows():
            ax.scatter(
                row["carbon_utility"],
                row["economic_utility"],
                s=62,
                marker=baseline_markers[row["method"]],
                facecolors="white",
                edgecolors="black",
                linewidths=1.1,
                label=baseline_labels[row["method"]],
            )
        n_nsga_front = int((f["source"] == "nsga2").sum())
        n_base_front = int((f["source"] == "baseline").sum())
        ax.text(
            0.04,
            0.95,
            f"Combined front: {n_nsga_front} NSGA-II + {n_base_front} baselines",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "0.5", "pad": 3},
        )
        ax.set_title(f"{scenario:.0f} MW")
        ax.set_xlabel("Carbon utility (higher is better)")
        ax.set_ylabel("Economic utility (higher is better)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
    # Deduplicate entries while preserving the order of the first panel.
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(),
        unique.keys(),
        frameon=False,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(out / "fig18_combined_pareto_with_baselines.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_seed_stability(seed_rows: pd.DataFrame, tests: pd.DataFrame, out: Path) -> None:
    scenarios = sorted(seed_rows["scenario_mw"].unique())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.0 * len(scenarios), 5.8), squeeze=False)
    axes = axes[0]
    for ax, scenario in zip(axes, scenarios):
        q = seed_rows[seed_rows["scenario_mw"].eq(scenario)]
        base = tests[(tests["scenario_mw"].eq(scenario)) & (tests["baseline"].eq("gdp"))]
        if base.empty:
            continue
        gdp_index = float(base["baseline_index"].iloc[0])
        q = q.sort_values("seed").copy()
        q["delta_to_gdp"] = q["nsga_best_index"] - gdp_index
        x = np.arange(len(q))
        ax.axhline(0.0, color="black", linewidth=1.2)
        ax.vlines(x, 0.0, q["delta_to_gdp"], color="0.25", linewidth=1.0)
        ax.scatter(x, q["delta_to_gdp"], color="black", s=38, zorder=3)
        mean_delta = float(q["delta_to_gdp"].mean())
        ax.axhline(mean_delta, color="0.45", linestyle="--", linewidth=1.1)
        ax.text(
            0.03,
            0.94,
            f"Mean Δ = {mean_delta:+.3f}\nGDP baseline = {gdp_index:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "0.5", "pad": 3},
        )
        ax.set_xticks(x, [str(int(seed)) for seed in q["seed"]])
        ax.set_xlabel("Random seed")
        ax.set_ylabel("NSGA-II index − GDP index")
        y_min = min(float(q["delta_to_gdp"].min()) - 0.03, -0.05)
        y_max = max(float(q["delta_to_gdp"].max()) + 0.03, 0.05)
        ax.set_ylim(y_min, y_max)
        ax.set_title(f"{scenario:.0f} MW")
    fig.suptitle("NSGA-II stability relative to the GDP baseline", fontsize=17)
    fig.text(
        0.5,
        0.02,
        "Negative values mean that the best NSGA-II solution for that seed has a lower fixed planning index than the GDP allocation.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "fig19_nsga2_seed_stability.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_index_components(components: pd.DataFrame, out: Path, font_size: int) -> None:
    """Show exactly how the fixed index is assembled for each method."""
    scenarios = sorted(components["scenario_mw"].unique())
    methods = [
        "equal", "gdp", "population", "connectivity", "renewable", "carbon_greedy",
        "index_optimal", "NSGA-II (best fixed index)",
    ]
    labels = {
        "equal": "Equal",
        "gdp": "GDP",
        "population": "Population",
        "connectivity": "Connectivity",
        "renewable": "Renewable",
        "carbon_greedy": "Carbon-greedy",
        "index_optimal": "Index-optimal",
        "NSGA-II (best fixed index)": "NSGA-II",
    }
    components_order = ["economic", "connectivity", "renewable", "carbon"]
    component_labels = {
        "economic": "Economic",
        "connectivity": "Connectivity",
        "renewable": "Renewable",
        "carbon": "Carbon",
    }
    hatches = {"economic": "///", "connectivity": "...", "renewable": "xxx", "carbon": "\\\\"}
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6.0 * len(scenarios), 7.0), squeeze=False)
    axes = axes[0]
    for ax, scenario in zip(axes, scenarios):
        q = components[
            components["scenario_mw"].eq(scenario)
            & components["index_type"].eq("planning_index")
        ]
        x = np.arange(len(methods))
        bottom = np.zeros(len(methods))
        for component in components_order:
            vals = []
            for method in methods:
                value = q.loc[(q["method"] == method) & (q["component"] == component), "weighted_contribution"]
                vals.append(float(value.iloc[0]) if not value.empty else 0.0)
            ax.bar(
                x,
                vals,
                bottom=bottom,
                width=0.72,
                color="white",
                edgecolor="black",
                hatch=hatches[component],
                label=component_labels[component],
            )
            bottom += np.asarray(vals)
        ax.set_title(f"{scenario:.0f} MW")
        ax.set_xticks(x, [labels[m] for m in methods], rotation=45, ha="right")
        ax.set_ylabel("Weighted contribution to planning index")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Components and weights of the fixed planning index", fontsize=font_size + 2)
    fig.tight_layout(rect=[0, 0.13, 1, 0.94])
    fig.savefig(out / "fig20_index_components_and_weights.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_weight_sensitivity(weight_results: pd.DataFrame, out: Path, font_size: int) -> None:
    scenarios = sorted(weight_results["scenario_mw"].unique())
    profiles = list(weight_results["weight_profile"].drop_duplicates())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.4 * len(scenarios), 5.8), squeeze=False)
    axes = axes[0]
    for ax, scenario in zip(axes, scenarios):
        q = weight_results[weight_results["scenario_mw"].eq(scenario)].copy()
        x = np.arange(len(profiles))
        values = [float(q.loc[q["weight_profile"].eq(profile), "nsga_minus_gdp"].iloc[0]) for profile in profiles]
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.bar(x, values, color="white", edgecolor="black", hatch="///")
        profile_labels = {
            "equal": "Equal",
            "economic_priority": "Economic",
            "connectivity_priority": "Connectivity",
            "renewable_priority": "Renewable",
            "carbon_priority": "Carbon",
        }
        ax.set_xticks(x, [profile_labels.get(p, p) for p in profiles], rotation=30, ha="right")
        ax.set_ylabel("NSGA-II seed-mean index − GDP index")
        ax.set_title(f"{scenario:.0f} MW")
        ax.grid(axis="y")
    fig.suptitle("Effect of explicit policy weights on the NSGA-II index gap", fontsize=font_size + 1)
    fig.text(0.5, 0.02, "Positive values mean that NSGA-II has a higher index than GDP under that stated weight profile.", ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(out / "fig21_index_weight_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    root = output_root(config)
    out = root / "nsga2_validation"
    out.mkdir(parents=True, exist_ok=True)
    font_size = int(config.get("plot", {}).get("font_size", 16))
    configure_plot(font_size)

    profile = load_profile(root)
    opt = config["optimization"]
    scenarios = [float(v) for v in opt["scenarios_mw"]]
    pue = float(opt["base_pue"])
    utilization = float(opt["base_utilization"])
    beta = float(opt["base_beta"])

    baselines = build_baselines(profile, scenarios, pue, utilization, beta)
    nsga, counters = load_nsga(profile, root, pue, utilization, beta)
    best_nsga = select_best_nsga(nsga)
    comparison = pd.concat([baselines, best_nsga], ignore_index=True)
    front_frame, front_metrics = combined_front(nsga, baselines)
    seed_rows, seed_tests = seed_stability(nsga, baselines, seed=args.seed)
    components = index_component_table(comparison)
    weight_results = weighted_index_sensitivity(nsga, baselines, WEIGHT_PROFILES)

    # Reconstruct all candidates with cost columns for the Pareto figure.
    all_candidates = pd.concat([attach_costs(nsga), attach_costs(baselines)], ignore_index=True)
    comparison.to_csv(out / "method_comparison.csv", index=False, encoding="utf-8-sig")
    baselines.to_csv(out / "constrained_baselines.csv", index=False, encoding="utf-8-sig")
    nsga.to_csv(out / "validated_nsga2_solutions.csv", index=False, encoding="utf-8-sig")
    front_frame.to_csv(out / "combined_pareto_front.csv", index=False, encoding="utf-8-sig")
    front_metrics.to_csv(out / "pareto_metrics.csv", index=False, encoding="utf-8-sig")
    seed_rows.to_csv(out / "nsga2_seed_stability.csv", index=False, encoding="utf-8-sig")
    seed_tests.to_csv(out / "nsga2_baseline_tests.csv", index=False, encoding="utf-8-sig")
    components.to_csv(out / "index_components.csv", index=False, encoding="utf-8-sig")
    weight_results.to_csv(out / "index_weight_sensitivity.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "index_name": "fixed_planning_index",
        "index_definition": "0.25 economic utility + 0.25 fixed-broadband utility + 0.25 renewable-capacity utility + 0.25 carbon-intensity utility",
        "index_weights": DEFAULT_INDEX_WEIGHTS,
        "policy_weight_profiles": WEIGHT_PROFILES,
        "readiness_index_definition": "Equal-weight mean of economic, connectivity, energy scale, renewable capacity, carbon intensity, demographic scale, and road logistics components",
        "readiness_index_weights": {name: 1.0 / len(READINESS_COMPONENTS) for name in READINESS_COMPONENTS},
        "index_optimal_baseline": "Exact greedy optimum of the equal-weight scalar index under the same per-state caps; used as an upper-bound reference, not as an NSGA-II algorithmic competitor.",
        "utility_scaling": "state-level min-max scaling fixed before candidate comparison; carbon intensity is reversed so higher utility is better",
        "decision_variable": "new AI/data-center IT load allocated by state in MW",
        "pue": pue,
        "utilization": utilization,
        "beta": beta,
        "constraint": "allocation_s <= beta * current_energy_consumption_s / (8760 * PUE * utilization), sum_s allocation_s = scenario_mw",
        "validation_counts": counters,
        "interpretation": "The index is a planning score. It is not a causal sustainability effect or an observed outcome.",
    }
    (out / "validation_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_index(comparison, out, font_size)
    plot_pareto(front_frame, all_candidates, out, font_size)
    plot_seed_stability(seed_rows, seed_tests, out)
    plot_index_components(components, out, font_size)
    plot_weight_sensitivity(weight_results, out, font_size)

    print(f"[validation] NSGA-II rows accepted: {counters['rows_feasible']} / {counters['rows_seen']}")
    print(f"[validation] outputs: {out}")
    print(front_metrics.to_string(index=False))
    print(seed_tests.to_string(index=False))


if __name__ == "__main__":
    main()
