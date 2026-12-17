from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import load_config, output_root, save_table


def latex_table(frame: pd.DataFrame, path: Path, caption: str) -> None:
    def esc(value: object) -> str:
        return str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    columns = [esc(c) for c in frame.columns]
    lines = [r"\begin{longtable}{" + "l" * len(columns) + "}", r"\caption{" + caption + r"}\\", r"\toprule", " & ".join(columns) + r"\\", r"\midrule", r"\endfirsthead", r"\toprule", " & ".join(columns) + r"\\", r"\midrule", r"\endhead"]
    for row in frame.itertuples(index=False, name=None):
        lines.append(" & ".join(esc(v) for v in row) + r"\\")
    lines += [r"\bottomrule", r"\end{longtable}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config)
    tables = root / "tables"
    profile_path = root / "processed" / "state_current_profile.csv"
    if profile_path.exists():
        profile = pd.read_csv(profile_path)
        cols = [c for c in ["UF", "readiness_composite_descriptive", "gdp_current_brl", "population", "broadband_value", "energy_consumption_mwh", "renewable_capacity_mw", "emissions_co2e_ar5_total"] if c in profile]
        t1 = profile[cols].sort_values("readiness_composite_descriptive", ascending=False) if "readiness_composite_descriptive" in profile else profile[cols]
    else:
        t1 = pd.DataFrame()
    save_table(t1, tables / "table1_state_profile.csv")
    if not t1.empty:
        latex_table(t1.head(15), tables / "table1_state_profile.tex", "Latest-available state profile and descriptive readiness score")

    metric_path = root / "models" / "temporal_metrics.csv"
    t2 = pd.read_csv(metric_path) if metric_path.exists() else pd.DataFrame()
    if not t2.empty:
        t2 = t2.groupby(["model", "horizon", "window"], as_index=False)[["MAE", "RMSE", "sMAPE_percent", "R2"]].mean().sort_values(["horizon", "RMSE"])
    save_table(t2, tables / "table2_temporal_models.csv")
    if not t2.empty:
        latex_table(t2, tables / "table2_temporal_models.tex", "Rolling-origin temporal forecasting results")

    opt_path = root / "nsga2" / "state_priority_by_scenario.csv"
    t3 = pd.read_csv(opt_path) if opt_path.exists() else pd.DataFrame()
    save_table(t3, tables / "table3_optimization_priority.csv")
    if not t3.empty:
        latex_table(t3.head(81), tables / "table3_optimization_priority.tex", "Scenario-specific state allocation and frequency across NSGA-II solutions")
    print("[tables] three table artifacts written")


if __name__ == "__main__":
    main()
