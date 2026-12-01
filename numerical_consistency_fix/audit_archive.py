"""Recover historical diagnostics; these are NOT corrected-carbon results."""
import argparse
from pathlib import Path
import pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument("bundle",type=Path)
args=parser.parse_args()
out=Path(__file__).resolve().parent/"audit"
out.mkdir(exist_ok=True)
a=pd.read_csv(args.bundle/"tables/objective_ablation_full.csv")
# The union call protects the complete variant and baseline fronts. If the
# variant weakly dominates every baseline, the union has the same dominated
# region. Recover that archived full-front estimate instead of the subsample.
a["historical_full_front_mc_hv"]=a.common_hypervolume
covered=a.common_coverage_variant_over_baselines.eq(1)
a.loc[covered,"historical_full_front_mc_hv"]=a.loc[covered,"common_union_hypervolume"]
a["recovery_basis"]="Original estimate; front has at most 500 points"
a.loc[covered,"recovery_basis"]="Archived union evaluated with every protected front point; coverage equals 1"
a["status"]="HISTORICAL_PROFILE_ONLY_REQUIRES_CORRECTED_CARBON_RERUN"
a.to_csv(out/"historical_ablation_reconciled.csv",index=False)
a.loc[a.groupby("scenario_mw").best_fixed_index.idxmax(),["scenario_mw","variant","best_fixed_index"]].to_csv(out/"historical_fixed_index_winners.csv",index=False)
a.groupby("variant")["historical_full_front_mc_hv"].mean().rename("mean_hv").to_csv(out/"historical_hv_means.csv")
c=pd.read_csv(args.bundle/"tables/algorithm_comparison_full.csv")
c["objective_count"]=8
c["status"]="HISTORICAL_COMPARISON_NOT_SIX_VS_FOUR;HV_REQUIRES_FULL_FRONTS"
c.to_csv(out/"historical_optimizer_comparison_identified.csv",index=False)
print(a.groupby("variant")["historical_full_front_mc_hv"].mean().to_string())
