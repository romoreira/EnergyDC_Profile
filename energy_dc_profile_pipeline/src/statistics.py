from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from common import load_config, output_root, save_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config)
    rows = []
    metrics_path = root / "models" / "temporal_metrics.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        for horizon in sorted(metrics.get("horizon", pd.Series(dtype=int)).dropna().unique()):
            subset = metrics[metrics["horizon"] == horizon]
            pivot = subset.pivot_table(index="test_year", columns="model", values="MAE", aggfunc="mean")
            cols = [c for c in ["persistence", "ridge", "random_forest", "attention_lstm"] if c in pivot.columns]
            if len(cols) >= 3 and len(pivot.dropna(subset=cols)) >= 3:
                complete = pivot.dropna(subset=cols)
                stat, p = friedmanchisquare(*[complete[c].to_numpy() for c in cols])
                rows.append({"test": "Friedman", "target": "MAE", "horizon": horizon, "comparison": ";".join(cols), "statistic": stat, "p_value": p, "effect_note": "Kendall W should be reported with the manuscript."})
            if len(cols) >= 2:
                base = pivot[cols[0]].dropna()
                for model in cols[1:]:
                    pair = pd.concat([base, pivot[model]], axis=1).dropna()
                    if len(pair) >= 3:
                        stat, p = wilcoxon(pair.iloc[:, 0], pair.iloc[:, 1], zero_method="wilcox", alternative="two-sided")
                        rows.append({"test": "Wilcoxon signed-rank", "target": "MAE", "horizon": horizon, "comparison": f"{cols[0]} vs {model}", "statistic": stat, "p_value": p, "effect_note": "Apply Holm correction across pairwise tests."})
    # Allocation stability is summarized with bootstrap intervals by state.
    sol_path = root / "nsga2" / "nsga2_solutions.csv"
    if sol_path.exists():
        sol = pd.read_csv(sol_path)
        for col in [c for c in sol.columns if c.startswith("alloc_") and c.endswith("_mw")]:
            values = sol[col].dropna().to_numpy()
            if len(values):
                rng = np.random.default_rng(config["seed"])
                boot = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(2000)])
                rows.append({"test": "Bootstrap", "target": col, "horizon": "allocation", "comparison": "mean allocation", "statistic": float(values.mean()), "p_value": np.nan, "ci_low": float(np.quantile(boot, .025)), "ci_high": float(np.quantile(boot, .975)), "effect_note": "95% percentile interval; not a causal uncertainty interval."})
    save_table(pd.DataFrame(rows), root / "statistics" / "statistical_tests.csv")
    print(f"[statistics] rows={len(rows)}")


if __name__ == "__main__":
    main()
