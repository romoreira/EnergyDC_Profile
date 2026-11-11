from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common import load_config, output_root


def style(config: dict) -> None:
    fs = int(config["plot"]["font_size"])
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": fs, "axes.labelsize": fs,
        "axes.titlesize": fs + 1, "xtick.labelsize": fs, "ytick.labelsize": fs,
        "legend.fontsize": max(fs - 2, 9), "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "0.85",
        "grid.linewidth": 0.6, "figure.dpi": config["plot"]["dpi"],
        "savefig.dpi": config["plot"]["dpi"],
    })


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def placeholder(path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.text(0.5, 0.5, "Input unavailable for this figure", ha="center", va="center")
    ax.set_title(title); ax.set_axis_off(); save(fig, path)


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def draw_box(ax, xy, width, height, text):
    box = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.02", facecolor="white", edgecolor="black", linewidth=1.5)
    ax.add_patch(box)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", wrap=True)


def alloc_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("alloc_") and c.endswith("_mw")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config); out = root / "figures"; style(config)
    profile = load_csv(root / "processed" / "state_current_profile.csv")
    panel = load_csv(root / "processed" / "state_year_panel.csv")
    sol = load_csv(root / "nsga2" / "nsga2_solutions.csv")
    pareto = load_csv(root / "nsga2" / "pareto_front.csv")
    comparison = load_csv(root / "nsga2" / "allocation_method_comparison.csv")
    baseline = load_csv(root / "nsga2" / "baseline_allocations.csv")
    metrics = load_csv(root / "models" / "temporal_metrics.csv")
    predictions = load_csv(root / "models" / "temporal_predictions.csv")
    history = load_csv(root / "models" / "lstm_training_history.csv")
    importance = load_csv(root / "statistics" / "explainability_importance.csv")
    shap_values = load_csv(root / "statistics" / "shap_values.csv")
    alloc_cols = alloc_columns(sol)

    # 1. Method overview.
    fig, ax = plt.subplots(figsize=(12, 5.5)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")
    boxes = [(0.3, "Official\nstate data"), (3.0, "State-year\npanel"), (5.7, "Attention-LSTM\nforecast"), (8.4, "NSGA-II\nallocation"), (10.8, "Pareto\nsolutions")]
    for x, text in boxes: draw_box(ax, (x, 1.7), 2.0 if x < 10 else 1.0, 1.4, text)
    for x in [2.3, 5.0, 7.7, 10.3]: ax.annotate("", xy=(x + .55, 2.4), xytext=(x, 2.4), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "black"})
    ax.text(6, 4.25, "State-level AI data-center readiness framework", ha="center", fontsize=18)
    ax.text(6, .65, "Energy | connectivity | economy | demography | logistics | carbon | renewable capacity", ha="center")
    save(fig, out / "fig01_framework.pdf")

    # 2. Attention-LSTM architecture.
    fig, ax = plt.subplots(figsize=(11, 5.5)); ax.set_xlim(0, 11); ax.set_ylim(0, 5); ax.axis("off")
    for x, text in [(0.5, "Window W\nof state features"), (3.2, "LSTM\nhidden states"), (5.9, "Attention\nweights"), (8.6, "Next-year\nenergy forecast")]: draw_box(ax, (x, 1.65), 2.0, 1.5, text)
    for x in [2.5, 5.2, 7.9]: ax.annotate("", xy=(x + .65, 2.4), xytext=(x, 2.4), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "black"})
    ax.text(5.5, 4.2, "Attention-LSTM used for chronological forecasting", ha="center", fontsize=18)
    ax.text(5.5, .7, "Training-origin standardization; no random temporal split", ha="center")
    save(fig, out / "fig02_attention_lstm_architecture.pdf")

    # 3. NSGA-II process.
    fig, ax = plt.subplots(figsize=(12, 5.5)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")
    boxes = [(0.3, "Current\nprofile"), (2.7, "Decision x_s:\nnew MW"), (5.1, "Objectives:\neconomy, network,\nrenewables, carbon"), (8.0, "Constraints:\nenergy headroom\nand sum x_s"), (10.5, "Pareto\nfront")]
    for x, text in boxes: draw_box(ax, (x, 1.55), 1.7, 1.8, text)
    for x in [2.0, 4.4, 7.3, 9.7]: ax.annotate("", xy=(x + .65, 2.45), xytext=(x, 2.45), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "black"})
    ax.text(6, 4.2, "NSGA-II multiobjective allocation process", ha="center", fontsize=18)
    save(fig, out / "fig03_nsga2_process.pdf")

    # 4. Training/validation loss.
    if not history.empty and {"epoch", "train_loss", "validation_loss"}.issubset(history.columns):
        h = history.groupby("epoch", as_index=False)[["train_loss", "validation_loss"]].mean()
        fig, ax = plt.subplots(figsize=(10, 6)); ax.plot(h["epoch"], h["train_loss"], color="black", lw=1.8, label="Training"); ax.plot(h["epoch"], h["validation_loss"], color="0.35", lw=1.8, ls="--", label="Validation"); ax.set(xlabel="Epoch", ylabel="Normalized SmoothL1 loss", title="Attention-LSTM training and validation"); ax.legend(frameon=False); save(fig, out / "fig04_training_validation_loss.pdf")
    else: placeholder(out / "fig04_training_validation_loss.pdf", "Attention-LSTM training and validation")

    # 5. Convergence curve.
    if not history.empty and {"epoch", "validation_loss"}.issubset(history.columns):
        h = history.groupby("epoch", as_index=False)["validation_loss"].mean()
        fig, ax = plt.subplots(figsize=(10, 6)); ax.plot(h["epoch"], h["validation_loss"], color="black", marker="o", ms=3); ax.set(xlabel="Epoch", ylabel="Validation loss", title="Attention-LSTM convergence"); save(fig, out / "fig05_lstm_convergence.pdf")
    else: placeholder(out / "fig05_lstm_convergence.pdf", "Attention-LSTM convergence")

    # 6. Model comparison.
    if not metrics.empty:
        agg = metrics.groupby("model", as_index=False)[["MAE", "RMSE", "R2"]].mean(); fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))
        for ax, col, title in zip(axes, ["MAE", "RMSE", "R2"], ["MAE", "RMSE", "R-squared"]):
            vals = agg.sort_values(col, ascending=(col != "R2")); ax.bar(vals["model"], vals[col], color="white", edgecolor="black", hatch="///"); ax.set_title(title); ax.tick_params(axis="x", rotation=35)
        fig.suptitle("Rolling-origin temporal model comparison", y=1.02, fontsize=18); save(fig, out / "fig06_model_comparison.pdf")
    else: placeholder(out / "fig06_model_comparison.pdf", "Rolling-origin temporal model comparison")

    # 7. Forecast versus actual.
    pred = predictions[predictions["model"].eq("attention_lstm")].copy() if not predictions.empty and "model" in predictions else pd.DataFrame()
    if not pred.empty:
        chosen = pred["UF"].value_counts().index[0]; q = pred[pred["UF"].eq(chosen)].sort_values("test_year")
        fig, ax = plt.subplots(figsize=(10, 6)); ax.plot(q["test_year"], q["y_true"], color="black", marker="o", label="Actual"); ax.plot(q["test_year"], q["y_pred"], color="0.35", marker="s", ls="--", label="Attention-LSTM"); ax.set(xlabel="Target year", ylabel="Electricity consumption (MWh)", title=f"Forecast versus actual: {chosen}"); ax.legend(frameon=False); save(fig, out / "fig07_forecast_vs_actual.pdf")
    else: placeholder(out / "fig07_forecast_vs_actual.pdf", "Forecast versus actual")

    # 8. Actual versus predicted scatter.
    if not pred.empty:
        fig, ax = plt.subplots(figsize=(8, 7)); ax.scatter(pred["y_true"], pred["y_pred"], facecolors="white", edgecolors="black", s=35); lo = min(pred["y_true"].min(), pred["y_pred"].min()); hi = max(pred["y_true"].max(), pred["y_pred"].max()); ax.plot([lo, hi], [lo, hi], color="black", ls="--"); r2 = 1 - ((pred["y_true"] - pred["y_pred"]) ** 2).sum() / max(((pred["y_true"] - pred["y_true"].mean()) ** 2).sum(), 1e-9); ax.text(.05, .93, f"R$^2$ = {r2:.3f}", transform=ax.transAxes); ax.set(xlabel="Actual electricity consumption (MWh)", ylabel="Predicted electricity consumption (MWh)", title="Actual versus predicted Attention-LSTM values"); save(fig, out / "fig08_actual_vs_predicted.pdf")
    else: placeholder(out / "fig08_actual_vs_predicted.pdf", "Actual versus predicted")

    # 9. Pareto front.
    front = pareto if not pareto.empty else sol
    if not front.empty and {"objective_economic", "objective_carbon", "scenario_mw"}.issubset(front.columns):
        fig, ax = plt.subplots(figsize=(10, 6)); markers = ["o", "s", "^"]
        for marker, (scenario, q) in zip(markers, front.groupby("scenario_mw")):
            q = q.sort_values("objective_carbon"); ax.plot(q["objective_carbon"], -q["objective_economic"], marker=marker, ms=4, lw=1, label=f"{scenario:.0f} MW")
        ax.set(xlabel="Carbon objective (lower is better)", ylabel="Economic utility (higher is better)", title="Non-dominated Pareto front across capacity scenarios"); ax.legend(frameon=False); save(fig, out / "fig09_pareto_front.pdf")
    else: placeholder(out / "fig09_pareto_front.pdf", "Pareto trade-off across capacity scenarios")

    # 10. Baseline versus NSGA-II utility.
    if not comparison.empty and {"scenario_mw", "method", "composite_utility"}.issubset(comparison.columns):
        q = comparison.groupby(["scenario_mw", "method"], as_index=False)["composite_utility"].mean(); piv = q.pivot(index="scenario_mw", columns="method", values="composite_utility").fillna(0); x = np.arange(len(piv)); width = .35; fig, ax = plt.subplots(figsize=(10, 6));
        if "baseline" in piv: ax.bar(x - width / 2, piv["baseline"], width, color="white", edgecolor="black", label="Transparent baselines")
        if "NSGA-II" in piv: ax.bar(x + width / 2, piv["NSGA-II"], width, color="0.35", edgecolor="black", label="NSGA-II")
        ax.set(xticks=x, xticklabels=[f"{v:.0f} MW" for v in piv.index], xlabel="Capacity scenario", ylabel="Normalized composite utility", title="Baseline versus NSGA-II allocation utility"); ax.legend(frameon=False); save(fig, out / "fig10_before_after_nsga2.pdf")
    else: placeholder(out / "fig10_before_after_nsga2.pdf", "Baseline versus NSGA-II")

    # 11. Explainability.
    if not shap_values.empty:
        feature_cols = [c for c in shap_values.columns if c != "UF"]; imp = pd.DataFrame({"feature": feature_cols, "value": [shap_values[c].abs().mean() for c in feature_cols]}).sort_values("value")
    elif not importance.empty:
        imp = importance[["feature", "importance_mean"]].rename(columns={"importance_mean": "value"}).sort_values("value")
    else: imp = pd.DataFrame()
    if not imp.empty:
        fig, ax = plt.subplots(figsize=(10, 6)); ax.barh(imp["feature"], imp["value"], color="white", edgecolor="black", hatch="xx"); ax.set(xlabel="Mean absolute contribution", ylabel="Feature", title="Explainability of allocation decisions"); save(fig, out / "fig11_shap_feature_importance.pdf")
    else: placeholder(out / "fig11_shap_feature_importance.pdf", "Explainability of allocation decisions")

    # 12. State-by-scenario allocation heatmap.
    if not sol.empty and alloc_cols:
        long = []
        for _, row in sol.iterrows():
            for col in alloc_cols:
                uf = col.replace("alloc_", "").replace("_mw", ""); long.append({"UF": uf, "scenario_mw": row["scenario_mw"], "share": row[col] / max(row["scenario_mw"], 1.0)})
        heat = pd.DataFrame(long).groupby(["UF", "scenario_mw"], as_index=False)["share"].mean().pivot(index="UF", columns="scenario_mw", values="share").fillna(0); heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(9, 10)); im = ax.imshow(heat.to_numpy(), aspect="auto", cmap="Greys"); ax.set(xticks=np.arange(len(heat.columns)), xticklabels=[f"{c:.0f} MW" for c in heat.columns], yticks=np.arange(len(heat.index)), yticklabels=heat.index, xlabel="Scenario", ylabel="State (UF)", title="Mean NSGA-II allocation share"); fig.colorbar(im, ax=ax, label="Allocation share"); save(fig, out / "fig12_allocation_heatmap.pdf")
    else: placeholder(out / "fig12_allocation_heatmap.pdf", "Mean NSGA-II allocation share")

    # 13. Sensitivity heatmap.
    sensitivity = load_csv(root / "nsga2" / "sensitivity_results.csv")
    if not sensitivity.empty:
        value = "mean_carbon_objective" if "mean_carbon_objective" in sensitivity else "mean_economic_objective"; heat = sensitivity.pivot_table(index="pue", columns="utilization", values=value, aggfunc="mean"); fig, ax = plt.subplots(figsize=(9, 6)); im = ax.imshow(heat.to_numpy(), cmap="Greys", aspect="auto"); ax.set(xticks=np.arange(len(heat.columns)), xticklabels=heat.columns, yticks=np.arange(len(heat.index)), yticklabels=heat.index, xlabel="Utilization", ylabel="PUE", title="Sensitivity of the optimization objective"); fig.colorbar(im, ax=ax, label=value.replace("_", " ")); save(fig, out / "fig13_sensitivity.pdf")
    else: placeholder(out / "fig13_sensitivity.pdf", "Sensitivity of the optimization objective")

    # 14. Descriptive ranking.
    if "readiness_composite_descriptive" in profile:
        q = profile.dropna(subset=["readiness_composite_descriptive"]).sort_values("readiness_composite_descriptive"); fig, ax = plt.subplots(figsize=(10, 7)); ax.barh(q["UF"], q["readiness_composite_descriptive"], color="0.25", edgecolor="black"); ax.set(xlabel="Descriptive readiness score", ylabel="State (UF)", title="Latest-available state profile"); save(fig, out / "fig14_readiness_ranking.pdf")
    else: placeholder(out / "fig14_readiness_ranking.pdf", "Latest-available state profile")
    print(f"[figures] PDFs={len(list(out.glob('*.pdf')))}")


if __name__ == "__main__":
    main()
