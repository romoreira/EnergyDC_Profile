"""Publication plots from one corrected study; exactly two heatmaps."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from phase4_objective_ablation import OBJECTIVE_NAMES, raw_objectives_to_costs
from phase3_forecast_aware import pareto_mask

ORDER=["4_original","5_core","6_core","7_no_logistics","8_full"]
LABELS=["4 objectives","5 objectives","6 objectives","7 objectives","8 objectives"]
COLORS=["#23649A","#D1842C","#326D53"]


def index_winners(metrics):
    maximum=metrics.groupby("scenario_mw").best_fixed_index.transform("max")
    winners=metrics.loc[np.abs(metrics.best_fixed_index-maximum)<=1e-12,["scenario_mw","variant","best_fixed_index"]].copy()
    winners["tied_variants"]=winners.groupby("scenario_mw").variant.transform("count")
    return winners.sort_values(["scenario_mw","variant"])


def save(fig,out,name,smoke):
    if smoke:
        fig.text(.5,.008,"PIPELINE TEST: 2 seeds, 8 generations - not final paper results",ha="center",fontsize=8,color="#9C3D21")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    fig.savefig(out/(name+".png"),bbox_inches="tight",dpi=180)
    plt.close(fig)


def ablation_plots(metrics,out,smoke=False):
    scenarios=sorted(metrics.scenario_mw.unique())
    for metric,name,label,error in [
        ("common_hypervolume","fig03_objective_ablation_hypervolume","Common-space hypervolume",True),
        ("best_fixed_index","fig05_objective_ablation_index","Best fixed planning index",False)]:
        fig,axes=plt.subplots(1,len(scenarios),figsize=(11.5,3.8),sharey=True,squeeze=False)
        values=metrics[metric];delta=max(values.max()-values.min(),1e-6)
        lo=values.min()-.12*delta;hi=values.max()+.45*delta
        if error:
            margin=1.96*np.sqrt(values*(1-values)/30000)
            lo=min(lo,float((values-margin).min()));hi=max(hi,float((values+margin).max()))
        for ax,scenario in zip(axes[0],scenarios):
            frame=metrics[metrics.scenario_mw.eq(scenario)].set_index("variant").reindex(ORDER)
            for i,(_,row) in enumerate(frame.iterrows()):
                value=row[metric];color="#23649A" if i==2 else "#555555"
                if error:
                    err=1.96*np.sqrt(value*(1-value)/30000)
                    ax.errorbar(value,i,xerr=err,fmt="D" if i==2 else "o",ms=5.5,color=color,capsize=3,lw=1)
                else:
                    ax.hlines(i,lo,value,color="#D6DEE4",lw=2)
                    ax.plot(value,i,"D" if i==2 else "o",ms=6.5,color=color)
                    ax.annotate(f"{value:.6f}",(value,i),xytext=(7,0),textcoords="offset points",va="center",fontsize=8.5)
            ax.set_title(f"{scenario:g} MW",fontweight="bold",pad=12)
            ax.set_xlim(lo,hi);ax.set_yticks(range(5),LABELS);ax.set_ylim(4.55,-.55)
            ax.xaxis.set_major_locator(MaxNLocator(3));ax.ticklabel_format(axis="x",style="plain",useOffset=False)
            ax.grid(axis="x",color="#E4E8EB",lw=.6);ax.set_axisbelow(True)
            ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
        fig.supxlabel(label,y=.065)
        foot="Blue diamond: six-objective core"
        if error:foot+=". Bars: pointwise 95% Monte Carlo integration intervals; not seed variability."
        fig.text(.5,.015 if not smoke else .035,foot,ha="center",fontsize=8)
        fig.tight_layout(rect=(0,.10,1,1));save(fig,out,name,smoke)
    fig,ax=plt.subplots(figsize=(8.2,4.4))
    y=np.arange(5);height=.22
    for j,scenario in enumerate(scenarios):
        frame=metrics[metrics.scenario_mw.eq(scenario)].set_index("variant").reindex(ORDER)
        v=frame.common_coverage_variant_over_baselines.to_numpy()
        bars=ax.barh(y+(j-1)*height,v,height,color=COLORS[j%3],label=f"{scenario:g} MW")
        ax.bar_label(bars,labels=[f"{x:.3f}" for x in v],padding=3,fontsize=8)
    ax.set_yticks(y,LABELS);ax.invert_yaxis();ax.set_xlim(0,1.13)
    ax.set_xlabel("Baseline coverage (weak dominance)");ax.set_xticks([0,.25,.5,.75,1])
    ax.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.02))
    ax.grid(axis="x",color="#E4E8EB",lw=.6);ax.set_axisbelow(True)
    fig.tight_layout(rect=(0,.04,1,1));save(fig,out,"fig04_objective_ablation_coverage",smoke)


def map_plot(state,geometry,out,smoke):
    if geometry is None or not geometry.exists():
        print("[figures] No cached state geometry: heatmap/table generated; map requires --geojson",flush=True)
        return False
    from matplotlib.patches import Polygon
    from matplotlib.collections import PatchCollection
    from common import normalize_uf
    geo=json.loads(geometry.read_text(encoding="utf-8"))
    ibge=dict(zip("11 12 13 14 15 16 17 21 22 23 24 25 26 27 28 29 31 32 33 35 41 42 43 50 51 52 53".split(),"RO AC AM RR PA AP TO MA PI CE RN PB PE AL SE BA MG ES RJ SP PR SC RS MS MT GO DF".split()))
    fig,axes=plt.subplots(1,3,figsize=(11,5.5))
    norm=plt.Normalize(0,state.mean_share.max()*100)
    for ax,scenario in zip(axes,sorted(state.scenario_mw.unique())):
        values=state[state.scenario_mw.eq(scenario)].set_index("UF").mean_share
        polygons,colors=[],[];seen=set()
        for feature in geo["features"]:
            props=feature.get("properties",{})
            keys={"uf","sigla","abbrev_state","abbrev","state_abbr","name_state","nome","name","state","nm_uf","nm_estado","codarea","code_state","id"}
            candidates=[ibge.get(str(v).removesuffix(".0"),normalize_uf(v)) for k,v in props.items() if k.casefold() in keys]
            uf=next((x for x in candidates if x in values),None)
            if uf is None:raise ValueError(f"Unrecognized state geometry: {props}")
            seen.add(uf);shape=feature["geometry"]
            rings=shape["coordinates"] if shape["type"]=="MultiPolygon" else [shape["coordinates"]]
            for polygon in rings:polygons.append(Polygon(polygon[0],closed=True));colors.append(values.loc[uf]*100)
        if len(seen)!=27:raise ValueError("Map must contain all 27 federative units")
        collection=PatchCollection(polygons,cmap="Blues",norm=norm,linewidth=.3,edgecolor="#555555")
        collection.set_array(np.array(colors));ax.add_collection(collection);ax.autoscale_view();ax.set_aspect("equal");ax.axis("off");ax.set_title(f"{scenario:g} MW")
    fig.colorbar(collection,ax=axes,shrink=.65,label="Mean allocation share (%)")
    save(fig,out,"fig08_brazil_state_allocations",smoke);return True


def generate(root,geometry=None):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    tables=root/"tables";out=root/"figures";out.mkdir(exist_ok=True)
    manifest=json.loads((root/"run_manifest.json").read_text());smoke=manifest["smoke"]
    metrics=pd.read_csv(tables/"objective_ablation.csv")
    metrics["hv_mc_samples"]=30000
    metrics["hv_mc_pointwise_se"]=np.sqrt(metrics.common_hypervolume*(1-metrics.common_hypervolume)/30000)
    metrics.to_csv(tables/"objective_ablation.csv",index=False)
    ablation_plots(metrics,out,smoke)
    solutions=pd.read_csv(tables/"ablation_solutions.csv")
    core=solutions[solutions.variant.eq("6_core")].copy()
    columns=[c for c in core if c.startswith("alloc_") and c.endswith("_mw")]
    rows=[];fronts=[]
    for scenario,group in core.groupby("scenario_mw"):
        group=group.drop_duplicates(columns).copy()
        raw=group[["full_objective_"+x for x in OBJECTIVE_NAMES]].to_numpy(float)
        front=group.loc[pareto_mask(raw_objectives_to_costs(raw))].copy();fronts.append(front)
        for col in columns:rows.append({"scenario_mw":scenario,"UF":col[6:-3],"mean_allocated_mw":front[col].mean(),"mean_share":front[col].mean()/scenario,"n_common_pareto":len(front),"variant":"6_core"})
    state=pd.DataFrame(rows);front=pd.concat(fronts,ignore_index=True)
    if not np.allclose(state.groupby("scenario_mw").mean_share.sum(),1,atol=2e-5):raise AssertionError("Invalid share sum")
    state.to_csv(tables/"state_allocations.csv",index=False);front.to_csv(tables/"six_objective_common_front.csv",index=False)
    map_generated=map_plot(state,geometry,out,smoke)
    heat=state.pivot(index="UF",columns="scenario_mw",values="mean_share").sort_index()
    fig,ax=plt.subplots(figsize=(5.2,8))
    im=ax.imshow(heat*100,cmap="Blues",aspect="auto",vmin=0)
    ax.set_yticks(range(len(heat)),heat.index);ax.set_xticks(range(3),[f"{s:g} MW" for s in heat.columns]);ax.set_title("Six-objective mean allocation")
    fig.colorbar(im,ax=ax,label="Mean share (%)");fig.tight_layout(rect=(0,.035,1,1));save(fig,out,"fig11_state_allocation_heatmap",smoke)
    profile=pd.read_csv(root/"processed/state_current_profile.csv").sort_values("readiness_composite_descriptive",ascending=False)
    score_columns=["gdp_readiness_score","connectivity_score","renewable_score","energy_scale_score","carbon_score","demographic_score","logistics_score"]
    fig,ax=plt.subplots(figsize=(7.4,8))
    im=ax.imshow(profile[score_columns],cmap="Blues",aspect="auto",vmin=0,vmax=1)
    ax.set_yticks(range(len(profile)),profile.UF);ax.set_xticks(range(7),["Economy","Connectivity","Renewables","Energy scale","Carbon utility","Demography","Logistics"],rotation=35,ha="right")
    fig.colorbar(im,ax=ax,label="Normalized utility");fig.tight_layout(rect=(0,.035,1,1));save(fig,out,"fig07_readiness_components",smoke)
    best=core.groupby(["scenario_mw","seed"]).fixed_index.max().reset_index();best.to_csv(tables/"seed_best_index.csv",index=False)
    summary=best.groupby("scenario_mw").fixed_index.agg(["count","mean","std","min","max"])
    summary["cv"]=summary["std"]/summary["mean"];summary.to_csv(tables/"seed_stability.csv")
    fig,ax=plt.subplots(figsize=(6.5,4))
    for j,(scenario,group) in enumerate(best.groupby("scenario_mw")):
        ax.scatter(j+np.linspace(-.10,.10,len(group)),group.fixed_index,facecolors="none",edgecolors=COLORS[j],s=25)
    ax.set_xticks(range(3),[f"{s:g} MW" for s in sorted(best.scenario_mw.unique())]);ax.set_ylabel("Best fixed index per seed");ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    fig.tight_layout(rect=(0,.04,1,1));save(fig,out,"fig06_seed_stability",smoke)
    fig,axes=plt.subplots(1,3,figsize=(11,3.7))
    for j,(ax,(scenario,g)) in enumerate(zip(axes,front.groupby("scenario_mw"))):
        ax.scatter(g.full_objective_concentration_hhi,g.full_objective_carbon,s=13,c=COLORS[j],alpha=.65)
        ax.set_title(f"{scenario:g} MW");ax.set_xlabel("Concentration HHI")
    axes[0].set_ylabel("Carbon objective (negative utility)");fig.tight_layout(rect=(0,.04,1,1));save(fig,out,"fig10_pareto_carbon_concentration",smoke)
    winners=index_winners(metrics)
    winners.to_csv(tables/"fixed_index_winners.csv",index=False)
    metrics.groupby("variant",sort=False)[["common_hypervolume","common_coverage_variant_over_baselines","best_fixed_index"]].mean().to_csv(tables/"three_scenario_means.csv")
    metrics.round(6).to_latex(root/"ablation_table.tex",index=False,columns=["variant","scenario_mw","best_fixed_index","common_hypervolume","common_coverage_variant_over_baselines"],float_format="%.6f")
    (root/"figure_provenance.json").write_text(json.dumps({"figure_code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"primary_variant":"6_core","allocation_aggregation":"Unique pooled allocations nondominated in the common eight-objective space; identical table for map and heatmap","heatmap_count":2,"map_generated":map_generated,"smoke":smoke,"hypervolume_intervals":"Pointwise integration uncertainty from 30,000 shared IID uniform samples; not optimizer seed variation"},indent=2),encoding="utf-8")
    (root/"captions.tex").write_text(r"""% Updated captions; retain your existing figure labels.
% fig03_objective_ablation_hypervolume.pdf
\caption{Common-space hypervolume across objective formulations. Points indicate estimates; horizontal bars show pointwise 95\% Monte Carlo integration intervals. Blue diamonds identify the six-objective core.}
% fig04_objective_ablation_coverage.pdf
\caption{Coverage of constrained baselines across objective formulations and capacity scenarios. Coverage uses weak dominance in the common objective space.}
% fig05_objective_ablation_index.pdf
\caption{Best fixed planning index across objective formulations. Each panel represents one capacity scenario; blue diamonds identify the six-objective core.}
% fig11_state_allocation_heatmap.pdf
\caption{Mean allocation share for the six-objective formulation, computed over unique pooled allocations nondominated in the common objective space.}
""",encoding="utf-8")
    print(f"[figures] Generated: {out}; exactly two heatmaps",flush=True)
