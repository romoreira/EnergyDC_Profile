#!/usr/bin/env python3
"""Rebuild carbon/renewable inputs and one coherent objective-ablation study.

No forecast training is repeated. Original results and source code are untouched.
Use --collect-only to package the inputs for execution in another environment.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))


def write_manifest(root, files):
    entries = []
    for path in files:
        entries.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "input_manifest.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")


def render_outputs(root, geometry=None):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from phase3_forecast_aware import pareto_mask
    from phase4_objective_ablation import OBJECTIVE_NAMES, raw_objectives_to_costs

    output = root / "paper_results"
    figures, tables = output / "figures", output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(root / "phase4/diagnostics/ablation_metrics.csv")
    metrics["mc_samples"] = 30000
    metrics["mc_pointwise_se"] = np.sqrt(metrics.common_hypervolume * (1-metrics.common_hypervolume)/30000)
    full = metrics.common_coverage_variant_over_baselines.eq(1)
    if (metrics.loc[full, "common_hypervolume"] + 1e-12 < metrics.loc[full, "baseline_common_hypervolume"]).any():
        raise AssertionError("Coverage/HV invariant failed: do not use the output")
    # These are pointwise integration errors, not optimizer seed uncertainty.
    metrics.to_csv(tables / "objective_ablation.csv", index=False)
    solutions = pd.read_csv(root / "phase4/nsga2/ablation_solutions.csv")
    core = solutions[solutions.variant.eq("6_core")].copy()
    if core.empty:
        raise ValueError("Missing six-objective solutions")
    allocation_columns = [x for x in core if x.startswith("alloc_") and x.endswith("_mw")]
    all_fronts, state_rows = [], []
    for scenario, group in core.groupby("scenario_mw"):
        # Explicit, shared aggregation for every geographic figure.
        group = group.drop_duplicates(allocation_columns).copy()
        raw = group[["full_objective_"+x for x in OBJECTIVE_NAMES]].to_numpy(float)
        group = group.loc[pareto_mask(raw_objectives_to_costs(raw))].copy()
        all_fronts.append(group)
        for col in allocation_columns:
            mean = float(group[col].mean())
            state_rows.append({"scenario_mw": scenario, "UF": col[6:-3],
                              "mean_allocated_mw": mean, "mean_share": mean/scenario,
                              "n_unique_common_pareto": len(group), "variant": "6_core"})
    front = pd.concat(all_fronts, ignore_index=True)
    front.to_csv(tables / "six_objective_common_front.csv", index=False)
    state = pd.DataFrame(state_rows)
    if not np.allclose(state.groupby("scenario_mw").mean_share.sum(), 1, atol=2e-5):
        raise AssertionError("Allocation shares do not sum to one")
    state.to_csv(tables / "state_allocations.csv", index=False)
    order = ["8_full", "7_no_logistics", "6_core", "5_core", "4_original"]
    labels = ["8 objectives", "7 objectives", "6 objectives", "5 objectives", "4 objectives"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "axes.spines.top":False, "axes.spines.right":False})
    specs = [("common_hypervolume", "fig03_objective_ablation_hypervolume.pdf", 6),
             ("common_coverage_variant_over_baselines", "fig04_objective_ablation_coverage.pdf", 3),
             ("best_fixed_index", "fig05_objective_ablation_index.pdf", 6)]
    for metric, filename, digits in specs:
        heat = metrics.pivot(index="variant", columns="scenario_mw", values=metric).reindex(order)
        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        im = ax.imshow(heat, cmap="Greys", aspect="auto")
        ax.set_xticks(range(3), [f"{s:g} MW" for s in heat.columns])
        ax.set_yticks(range(5), labels)
        for i in range(5):
            for j in range(3):
                value = heat.iloc[i,j]
                ax.text(j,i,f"{value:.{digits}f}",ha="center",va="center",color="white" if im.norm(value)>.6 else "black")
        fig.colorbar(im, ax=ax, label=metric.replace("_", " "))
        fig.tight_layout(); fig.savefig(figures/filename); plt.close(fig)
    heat = state.pivot(index="UF", columns="scenario_mw", values="mean_share").sort_index()
    fig, ax = plt.subplots(figsize=(6, 9))
    im = ax.imshow(heat*100, cmap="Greys", aspect="auto", vmin=0)
    ax.set_yticks(range(len(heat)), heat.index)
    ax.set_xticks(range(3), [f"{s:g} MW" for s in heat.columns])
    ax.set_title("Six-objective mean allocation")
    fig.colorbar(im, ax=ax, label="Mean allocation share (%)")
    fig.tight_layout(); fig.savefig(figures/"fig11_state_allocation_heatmap.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(12,4))
    for ax,(scenario, group) in zip(axes, front.groupby("scenario_mw")):
        ax.scatter(group.full_objective_concentration_hhi,group.full_objective_carbon,s=9,c="black")
        ax.set_title(f"{scenario:g} MW");ax.set_xlabel("Concentration HHI")
    axes[0].set_ylabel("Carbon objective")
    fig.tight_layout();fig.savefig(figures/"fig10_pareto_carbon_concentration.pdf");plt.close(fig)
    best = core.groupby(["scenario_mw","seed"]).fixed_index.max().reset_index()
    best.to_csv(tables/"six_objective_seed_best_index.csv",index=False)
    summary = best.groupby("scenario_mw").fixed_index.agg(["count","mean","std","min","max"])
    summary["cv"] = summary["std"]/summary["mean"]
    summary.to_csv(tables/"six_objective_seed_summary.csv")
    fig, ax = plt.subplots(figsize=(7,4))
    for k,(scenario,group) in enumerate(best.groupby("scenario_mw")):
        ax.scatter(k+np.linspace(-.10,.10,len(group)),group.fixed_index,s=18,facecolors="none",edgecolors="black")
    ax.set_xticks(range(3),[f"{s:g} MW" for s in sorted(best.scenario_mw.unique())]);ax.set_ylabel("Best fixed index per seed")
    fig.tight_layout();fig.savefig(figures/"fig06_seed_stability.pdf");plt.close(fig)
    # A GeoJSON can come from the existing cached IBGE geometries. No downloads.
    if geometry and geometry.exists():
        from matplotlib.patches import Polygon
        from matplotlib.collections import PatchCollection
        geo = json.loads(geometry.read_text(encoding="utf-8"))
        from common import normalize_uf
        ibge = dict(zip(
            ["11","12","13","14","15","16","17","21","22","23","24","25","26","27","28","29","31","32","33","35","41","42","43","50","51","52","53"],
            ["RO","AC","AM","RR","PA","AP","TO","MA","PI","CE","RN","PB","PE","AL","SE","BA","MG","ES","RJ","SP","PR","SC","RS","MS","MT","GO","DF"]))
        fig, axes = plt.subplots(1,3,figsize=(12,6))
        norm = plt.Normalize(0, state.mean_share.max()*100)
        for ax,scenario in zip(axes, sorted(state.scenario_mw.unique())):
            values=state[state.scenario_mw.eq(scenario)].set_index("UF").mean_share
            polys, colors=[],[]
            for feature in geo["features"]:
                props=feature.get("properties",{})
                fields=[props[k] for k in props if k.casefold() in {"uf","sigla","abbrev_state","abbrev","state_abbr","name_state","nome","name","state","nm_uf","nm_estado","codarea","code_state","id"}]
                candidates=[ibge.get(str(v).removesuffix(".0"), normalize_uf(v)) for v in fields]
                uf=next((v for v in candidates if v in values),None)
                if uf not in values:
                    raise ValueError(f"Cannot resolve GeoJSON state: {props}")
                shape=feature["geometry"]
                rings=shape["coordinates"] if shape["type"]=="MultiPolygon" else [shape["coordinates"]]
                for polygon in rings:
                    polys.append(Polygon(polygon[0],closed=True));colors.append(values.loc[uf]*100)
            collection=PatchCollection(polys,cmap="Greys",norm=norm,linewidth=.3,edgecolor="black")
            collection.set_array(np.array(colors));ax.add_collection(collection);ax.autoscale_view();ax.set_aspect("equal");ax.axis("off");ax.set_title(f"{scenario:g} MW")
        fig.colorbar(collection,ax=axes,shrink=.6,label="Mean allocation share (%)")
        fig.savefig(figures/"fig08_brazil_state_allocations.pdf",bbox_inches="tight");plt.close(fig)
    (output/"provenance.json").write_text(json.dumps({
        "primary_variant":"6_core", "allocation_aggregation":"Unique pooled allocations nondominated in the common eight-objective space",
        "hypervolume":"All front points; 30,000 common IID uniform samples, RNG seed 12345",
        "mc_se":"Pointwise numerical integration standard error, not variability across optimizer seeds",
        "carbon_unit":"t CO2e / MWh", "carbon_metric":"GWP-AR5", "renewable_unit":"MW",
        "map_generated":bool(geometry and geometry.exists()),
        "interpretation":"Report hypervolume point estimates; small differences do not establish reliable ranking."
    },indent=2),encoding="utf-8")
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--geojson",type=Path)
    parser.add_argument("--collect-only",action="store_true")
    args=parser.parse_args()
    import yaml
    config=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source=Path(config["output_root"]).expanduser().resolve()
    data=Path(config["data_root"]).expanduser().resolve()
    required=[source/"processed/state_current_profile.csv",
              source/"processed/state_year_panel.csv",
              source/"phase3_improved/processed/profile_selected_forecast.csv",
              source/"phase3_improved/forecast_selection.json",
              data/"EMISSOES/Dados-nacionais-14.0.xlsx"]
    for name in ["anatel_annual.csv","ibge_annual.csv","epe_annual.csv","dnit_current.csv"]:
        required.append(source/"processed"/name)
    aneel=sorted((data/"GERACAO_RENOVAVEL").glob("siga-empreendimentos-geracao-diario*.csv"))
    if not aneel:
        aneel=[data/"GERACAO_RENOVAVEL/siga-empreendimentos-geracao.csv"]
    required.append(aneel[-1])
    missing=[str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit("Missing inputs:\n"+"\n".join(missing))
    if args.collect_only:
        target=args.output or Path.cwd()/"numeric_repair_inputs.zip"
        with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED) as archive:
            for path in required:
                if path.is_relative_to(source):
                    name=Path("results")/path.relative_to(source)
                else:
                    name=Path("data")/path.relative_to(data)
                archive.write(path,name)
            portable=dict(config);portable["data_root"]="data";portable["output_root"]="results"
            archive.writestr("config.yaml",yaml.safe_dump(portable,sort_keys=False))
        print(target.resolve());return
    import importlib.util
    dependencies=[x for x in ["numpy","pandas","matplotlib","openpyxl","sklearn","pymoo"] if importlib.util.find_spec(x) is None]
    if dependencies:
        raise SystemExit("Install missing dependencies: "+", ".join(dependencies))
    destination=(args.output or source.with_name(source.name+"_reconciled")).resolve()
    if destination.exists():
        raise SystemExit(f"Output already exists: {destination}; choose a new --output")
    destination.mkdir(parents=True)
    write_manifest(destination,required)
    shutil.copytree(source/"processed",destination/"processed")
    config["output_root"]=str(destination)
    config["data_root"]=str(data)
    cfg=destination/"config.yaml";cfg.write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    from ingest_sources import ingest_seeg,ingest_aneel
    print("Rebuilding SEEG using only GWP-AR5 and ANEEL operating capacity",flush=True)
    ingest_seeg(data,destination/"processed");ingest_aneel(data,destination/"processed")
    subprocess.run([sys.executable,str(HERE/"src/build_panel.py"),"--config",str(cfg)],check=True)
    import pandas as pd
    from phase3_forecast_aware import load_phase3_profile
    previous=pd.read_csv(required[2])
    forecast=previous[["UF","forecast_energy_mwh","forecast_low_mwh","forecast_high_mwh"]].copy()
    profile=load_phase3_profile(destination,forecast)
    columns=["gdp_current_brl","broadband_value","renewable_capacity_mw","energy_consumption_mwh","emissions_co2e_ar5_total","population","road_paved_km_proxy"]
    if profile[columns].isna().any().any():
        raise ValueError("Missing corrected profile entries; refusing silent fallback")
    selected=destination/"phase3_improved"; (selected/"processed").mkdir(parents=True)
    profile.to_csv(selected/"processed/profile_selected_forecast.csv",index=False)
    shutil.copy2(required[3],selected/"forecast_selection.json")
    print("Reusing validated forecast; rerunning 5 objective sets, 3 scenarios, 20 seeds",flush=True)
    subprocess.run([sys.executable,str(HERE/"src/phase4_objective_ablation.py"),"--config",str(cfg),"--seeds","20"],check=True)
    geometry=args.geojson
    if geometry is None:
        geometry=next((source/p for p in ["processed/brazil_states_ibge.geojson","processed/brazil_states.geojson","geodata/brazil_states.geojson"] if (source/p).exists()),None)
    outputs=render_outputs(destination,geometry)
    target=destination/"reconciled_paper_results.zip"
    with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED) as archive:
        for folder in [outputs,destination/"phase4",destination/"phase3_improved",destination/"processed"]:
            for path in folder.rglob("*"):
                if path.is_file():archive.write(path,path.relative_to(destination))
        archive.write(destination/"input_manifest.json","input_manifest.json")
    print(f"Completed: {target}")


if __name__=="__main__":
    main()
