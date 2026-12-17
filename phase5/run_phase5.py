#!/usr/bin/env python3
"""One corrected study: 4-8 objectives, common evaluation and coherent figures."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zipfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"src"))


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("config.yaml"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--seeds",type=int,default=20)
    parser.add_argument("--start-seed",type=int,default=42)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--figures-only",action="store_true")
    parser.add_argument("--geojson",type=Path)
    parser.add_argument("--smoke",action="store_true",help="2 seeds, 40 individuals, 8 generations; NOT publication results")
    args=parser.parse_args()
    import yaml
    import numpy as np
    import pandas as pd
    from prepare_data import prepare
    from phase4_objective_ablation import OBJECTIVE_VARIANTS, run_variant_one, baseline_frame, metrics_for_variant
    from phase3_improved_comparison import baseline_allocations, caps_and_regions
    cfgpath=args.config.resolve();config=yaml.safe_load(cfgpath.read_text(encoding="utf-8"))
    def resolve(value):
        path=Path(value).expanduser()
        return (path if path.is_absolute() else cfgpath.parent/path).resolve()
    source=resolve(config["output_root"]);data=resolve(config["data_root"])
    out=(args.output or source/("phase5_smoke" if args.smoke else "phase5")).resolve()
    if out==source or source.is_relative_to(out):raise ValueError("Output must be a separate directory")
    geometry=args.geojson
    if geometry is None:geometry=next((source/p for p in ["processed/brazil_states_ibge.geojson","processed/brazil_states.geojson","geodata/brazil_states.geojson"] if (source/p).exists()),None)
    if args.figures_only:
        from figures import generate
        generate(out,geometry);package(out);return
    if args.seeds<1:raise ValueError("At least one seed is required")
    raw_aneel=sorted((data/"GERACAO_RENOVAVEL").glob("siga-empreendimentos-geracao-diario*.csv"))
    if not raw_aneel:raw_aneel=[data/"GERACAO_RENOVAVEL/siga-empreendimentos-geracao.csv"]
    inputs=[data/"EMISSOES/Dados-nacionais-14.0.xlsx",raw_aneel[-1],source/"phase3_improved/forecast_selection.json",source/"phase3_improved/processed/profile_selected_forecast.csv",source/"processed/state_current_profile.csv"]
    inputs += [source/"processed"/name for name in ["anatel_annual.csv","ibge_annual.csv","epe_annual.csv","dnit_current.csv"]]
    missing=[str(p) for p in inputs if not p.is_file()]
    if missing:raise FileNotFoundError("Missing required inputs:\n"+"\n".join(missing))
    cfg=dict(config.get("phase3",{}));cfg.update(config.get("phase5",{}))
    if config.get("historical_start",2007)!=2007 or config.get("historical_end",2020)!=2020:
        raise ValueError("This paper-specific rebuild expects the 2007-2020 historical panel")
    for key in ["base_pue","base_utilization","base_beta"]:cfg.setdefault(key,config["optimization"][key])
    for key,value in {"population_size":120,"generations":180,"max_state_share":.30,"min_region_share":.05}.items():cfg.setdefault(key,value)
    scenarios=list(map(float,cfg.get("scenarios_mw",[250,500,1000])))
    if sorted(scenarios)!=[250.,500.,1000.]:
        raise ValueError("This paper-specific evaluation requires scenarios 250, 500, 1000 MW")
    seeds=list(range(args.start_seed,args.start_seed+(2 if args.smoke else args.seeds)))
    if args.smoke:cfg.update(population_size=40,generations=8)
    manifest={"inputs":{str(p):digest(p) for p in inputs},"settings":cfg,"scenarios":scenarios,"seeds":seeds,"smoke":args.smoke,
              "code":{str(p.relative_to(HERE)):digest(p) for p in HERE.rglob("*.py")},
              "packages":{x:importlib.metadata.version(x) for x in ["pymoo","numpy","pandas","matplotlib"]}}
    if out.exists():
        if not args.resume:raise FileExistsError(f"{out} exists. Use --resume or a new --output.")
        previous=json.loads((out/"run_manifest.json").read_text())
        if previous!=manifest:raise ValueError("Resume refused: inputs, parameters, code or package versions changed")
    else:
        out.mkdir(parents=True);(out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (out/"objective_definitions.json").write_text(json.dumps(OBJECTIVE_VARIANTS,indent=2),encoding="utf-8")
    profile_path=out/"processed/profile_used.csv"
    profile=pd.read_csv(profile_path) if profile_path.exists() else prepare(data,source,out)
    if args.prepare_only:print(f"Prepared: {out}");return
    forecast=json.loads((out/"processed/forecast_selection.json").read_text())
    cfg.update(selected_model=forecast["selected_model"],uncertainty_fraction=forecast["uncertainty_fraction"])
    for folder in ["checkpoints","tables","figures"]:(out/folder).mkdir(exist_ok=True)
    for scenario in scenarios:
        _,upper,regions,min_region=caps_and_regions(profile,scenario,cfg["base_pue"],cfg["base_utilization"],cfg["base_beta"],cfg["max_state_share"],cfg["min_region_share"])
        if upper.sum()<scenario-1e-6 or any(upper[regions==region].sum()<min_region*scenario-1e-6 for region in np.unique(regions)):
            raise ValueError(f"Scenario {scenario:g} MW is infeasible under the configured bounds")
    base=pd.concat([baseline_allocations(profile,s,cfg["base_pue"],cfg["base_utilization"],cfg["base_beta"],cfg) for s in scenarios],ignore_index=True)
    base=baseline_frame(profile,base);base.to_csv(out/"tables/robust_baselines.csv",index=False)
    all_solutions=[];metrics=[]
    allocation_cols=[f"alloc_{uf}_mw" for uf in profile.UF]
    total_jobs=len(OBJECTIVE_VARIANTS)*len(scenarios)*len(seeds);job=0
    for variant,objectives in OBJECTIVE_VARIANTS.items():
        for scenario in scenarios:
            baseline=base[base.scenario_mw.eq(scenario)].copy();parts=[]
            _,upper,regions,min_region=caps_and_regions(profile,scenario,cfg["base_pue"],cfg["base_utilization"],cfg["base_beta"],cfg["max_state_share"],cfg["min_region_share"])
            for seed in seeds:
                job+=1;path=out/"checkpoints"/f"{variant}_{scenario:g}_{seed}.csv"
                print(f"[{job}/{total_jobs}] {variant}, {scenario:g} MW, seed {seed}"+(" (cached)" if path.exists() else ""),flush=True)
                part=pd.read_csv(path) if path.exists() else run_variant_one(profile,baseline,scenario,seed,variant,objectives,cfg)
                x=part[allocation_cols].to_numpy(float)
                if not np.isfinite(x).all() or (x < -1e-7).any() or (x>upper+1e-6).any() or (np.abs(x.sum(axis=1)-scenario)>scenario*1.01e-5+1e-6).any():raise AssertionError("Invalid allocation")
                for region in np.unique(regions):
                    if (x[:,regions==region].sum(axis=1)<min_region*scenario-1e-6).any():raise AssertionError("Invalid regional allocation")
                if not path.exists():part.to_csv(path,index=False)
                parts.append(part)
            group=pd.concat(parts,ignore_index=True);all_solutions.append(group)
            row=metrics_for_variant(group,baseline,variant,objectives)
            if row["common_coverage_variant_over_baselines"]==1 and row["common_hypervolume"]+1e-12<row["baseline_common_hypervolume"]:raise AssertionError("HV/coverage inconsistency")
            metrics.append(row)
            pd.DataFrame(metrics).to_csv(out/"tables/objective_ablation.csv",index=False)
    pd.concat(all_solutions,ignore_index=True).to_csv(out/"tables/ablation_solutions.csv",index=False)
    from figures import generate
    generate(out,geometry);package(out)


def package(out):
    with zipfile.ZipFile(out/"phase5_results.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob("*"):
            if p.is_file() and p.suffix in {".csv",".json",".pdf",".png",".tex"} and "checkpoints" not in p.parts:z.write(p,p.relative_to(out))
    print(f"Completed: {out/'phase5_results.zip'}",flush=True)


if __name__=="__main__":main()
