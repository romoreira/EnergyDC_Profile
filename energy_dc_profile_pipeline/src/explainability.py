from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from common import load_config, output_root, save_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config)
    profile = pd.read_csv(root / "processed" / "state_current_profile.csv") if (root / "processed" / "state_current_profile.csv").exists() else pd.DataFrame()
    sol_path = root / "nsga2" / "nsga2_solutions.csv"
    solutions = pd.read_csv(sol_path) if sol_path.exists() else pd.DataFrame()
    if profile.empty or solutions.empty:
        save_table(pd.DataFrame(columns=["feature", "importance_mean", "importance_std", "explanation"]), root / "statistics" / "explainability_importance.csv")
        return
    alloc_cols = [c for c in solutions.columns if c.startswith("alloc_") and c.endswith("_mw")]
    profile = profile.set_index("UF").reindex([c.replace("alloc_", "").replace("_mw", "") for c in alloc_cols]).reset_index()
    profile["allocation_mean"] = solutions[alloc_cols].mean().to_numpy()
    features = [c for c in ["gdp_current_brl", "population", "broadband_value", "energy_consumption_mwh", "renewable_capacity_mw", "emissions_co2e_ar5_total", "road_paved_km_proxy"] if c in profile]
    if len(features) < 2:
        return
    X = profile[features].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = profile["allocation_mean"].fillna(0)
    model = RandomForestRegressor(n_estimators=300, random_state=config["seed"], min_samples_leaf=2).fit(X, y)
    result = permutation_importance(model, X, y, n_repeats=40, random_state=config["seed"], scoring="neg_mean_absolute_error")
    importance = pd.DataFrame({"feature": features, "importance_mean": result.importances_mean, "importance_std": result.importances_std})
    importance["explanation"] = "Permutation importance of a surrogate for mean NSGA-II allocation; descriptive, not causal."
    save_table(importance.sort_values("importance_mean", ascending=False), root / "statistics" / "explainability_importance.csv")
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(X)
        shap_df = pd.DataFrame(np.asarray(values), columns=features)
        shap_df.insert(0, "UF", profile["UF"].to_numpy())
        save_table(shap_df, root / "statistics" / "shap_values.csv")
    except Exception as exc:
        (root / "statistics" / "shap_unavailable.txt").write_text(str(exc), encoding="utf-8")
    print(f"[explainability] surrogate features={len(features)}")


if __name__ == "__main__":
    main()
