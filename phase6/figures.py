"""Publication figures and tables, with no heatmaps or hidden selection rules."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import UFS,VARIANTS,read_csv,csv_write,json_write

BLUE='#346b8c';ORANGE='#be7731';GREY='#60666c'

def make_figures(out,smoke=False):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True);tables=out/'tables'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'medium','pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':220})
    captions={};variants=list(VARIANTS);scenarios=sorted(read_csv(tables/'fixed_index_optima.csv').scenario_mw.unique())
    def save(fig,name,caption):
        if smoke:fig.text(.5,-.035,'PIPELINE TEST ONLY — NOT PUBLICATION RESULTS',ha='center',color='#b3261e',fontsize=9)
        fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight');fig.savefig(figdir/(name+'.png'),bbox_inches='tight');plt.close(fig)
        captions[name]=caption
    def base_axes(height=3.2,sharey=True):
        fig,axes=plt.subplots(1,len(scenarios),figsize=(11.5,height),sharey=sharey,squeeze=False,layout='constrained')
        return fig,axes.ravel()
    def finish_variant(ax,total):
        ax.set_title(f'{total:g} MW');ax.set_xticks(range(5),['4','5','6','7','8']);ax.set_xlabel('Objectives');ax.grid(axis='y',alpha=.20)
    gap=read_csv(tables/'fixed_index_gaps.csv');gref=gap.loc[gap.condition.eq('reference')]
    fig,axes=base_axes()
    for ax,total in zip(axes,scenarios):
        f=gref.loc[gref.scenario_mw.eq(total)]
        for j,v in enumerate(variants):
            g=f.loc[f.variant.eq(v)];x=j+np.linspace(-.12,.12,len(g))
            ax.scatter(x,g.best_nsga_index,s=17,color=BLUE,alpha=.65,label='NSGA-II: each seed' if j==0 else None)
            ax.scatter(j,g.convex_index.iloc[0],marker='D',color='black',s=35,label='Convex index optimum' if j==0 else None)
        ax.axhline(f.best_baseline_index.iloc[0],ls='--',lw=1,color=GREY,label='Best seeded baseline')
        finish_variant(ax,total)
    axes[0].set_ylabel('Fixed planning index');axes[-1].legend(fontsize=8,loc='center left')
    save(fig,'fig01_convex_index_gap','Best fixed planning index from each archived seed, the best seeded baseline, and the independent convex optimum of that index. The index uses eight components for every formulation; this comparison does not replace evaluation in each formulation\'s native objectives.')
    regret=read_csv(tables/'scalarization_gaps.csv');regret=regret.loc[regret.condition.eq('reference')]
    fig,axes=base_axes()
    for ax,total in zip(axes,scenarios):
        for j,v in enumerate(variants):
            a=regret.loc[regret.scenario_mw.eq(total)&regret.variant.eq(v),'mean_scalar_gap'].to_numpy()
            ax.scatter(j+np.linspace(-.12,.12,len(a)),a,s=18,color=BLUE,alpha=.6)
            ax.plot([j-.16,j+.16],[np.median(a)]*2,color='black',lw=1.5)
        ax.axhline(0,color=GREY,lw=.8);finish_variant(ax,total)
    axes[0].set_ylabel('Mean gap to convex scalarizations')
    save(fig,'fig02_native_scalarization_gap','Each point is one seed\'s mean scalar-cost gap to independent convex solutions over the predeclared preference weights. The horizontal ticks indicate medians across seeds. Every formulation is compared using its own objectives; native scalar costs across different formulations express different preferences.')
    seed=read_csv(tables/'seed_metrics.csv');seed=seed.loc[seed.condition.eq('reference')]
    cols=['hypervolume','coverage_weak','coverage_strict'];labels=['Common-space hypervolume','Weak baseline coverage','Strict baseline coverage']
    fig,axes=plt.subplots(3,len(scenarios),figsize=(11.5,8),sharey='row',layout='constrained')
    for row,(col,label) in enumerate(zip(cols,labels)):
        for ax,total in zip(axes[row],scenarios):
            for j,v in enumerate(variants):
                a=seed.loc[seed.scenario_mw.eq(total)&seed.variant.eq(v),col].to_numpy()
                ax.scatter(j+np.linspace(-.13,.13,len(a)),a,color=BLUE,alpha=.55,s=17)
                ax.plot([j-.18,j+.18],[np.median(a)]*2,color='black',lw=1.5)
            finish_variant(ax,total)
            if row:ax.set_ylim(-.04,1.04)
            else:ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        axes[row,0].set_ylabel(label)
    save(fig,'fig03_seed_set_quality','Set quality for individual archived seeds in the same eight-objective evaluation space. Points are seeds and ticks are medians. Weak coverage accepts equality; strict coverage requires improvement in at least one objective without deterioration beyond the declared tolerance. Hypervolume uses shared Monte Carlo points; sampling error is reported separately in the tables.')
    shifts=read_csv(tables/'convex_state_shifts.csv')
    nsga_shift=read_csv(tables/'allocation_shifts_by_seed.csv') if (tables/'allocation_shifts_by_seed.csv').exists() else pd.DataFrame()
    def shift_figure(condition,name,caption):
        fig,axes=base_axes(8.2);y=np.arange(27)
        for ax,total in zip(axes,scenarios):
            part=shifts.loc[shifts.condition.eq(condition)&shifts.scenario_mw.eq(total)]
            z=part.groupby('UF').delta_share_pp.agg(median='median',q05=lambda v:v.quantile(.05),q95=lambda v:v.quantile(.95)).reindex(UFS)
            ax.hlines(y,z.q05,z.q95,color=BLUE,alpha=.6,lw=1.7)
            ax.scatter(z['median'],y,color=BLUE,s=22,label='Convex: median and 5–95% of weights')
            if not nsga_shift.empty:
                a=nsga_shift.loc[nsga_shift.condition.eq(condition)&nsga_shift.scenario_mw.eq(total)].groupby('UF').delta_share_pp.mean().reindex(UFS)
                if a.notna().any():ax.scatter(a,y+.18,color=ORANGE,s=21,marker='x',label='NSGA-II: mean paired centroid change')
            ax.axvline(0,color=GREY,lw=.8);ax.set_title(f'{total:g} MW');ax.set_yticks(y,UFS);ax.grid(axis='x',alpha=.18)
            ax.set_xlabel('Allocation change (percentage points)')
        axes[0].invert_yaxis();handles,labels_=axes[-1].get_legend_handles_labels()
        fig.legend(handles,labels_,loc='outside upper center',ncol=1,fontsize=9)
        save(fig,name,caption)
    shift_figure('margin_zero','fig04_margin_allocation_shift','State allocation changes when the empirical margin is removed, holding the forecast and other settings fixed. Blue intervals are the 5th–95th percentiles across matched convex preference weights, with medians shown as dots. Orange crosses, when available, show the mean change in per-seed front centroids for paired NSGA-II seeds. Preference ranges are not confidence intervals; the two summaries describe different decision sets.')
    effects=read_csv(tables/'convex_paired_effects.csv');fig,axes=base_axes(3.8)
    for ax,total in zip(axes,scenarios):
        for carbon,color,label in [('total',BLUE,'Total emissions'),('energy',ORANGE,'Energy-sector emissions')]:
            med=[];lo=[];hi=[]
            for beta in [.025,.05,.1]:
                key='reference' if beta==.05 and carbon=='total' else f'beta_{beta:g}_{carbon}'
                a=np.array([0.]) if key=='reference' else effects.loc[effects.condition.eq(key)&effects.scenario_mw.eq(total),'half_l1_share'].to_numpy()*100
                med.append(np.median(a));lo.append(np.quantile(a,.05));hi.append(np.quantile(a,.95))
            ax.plot([2.5,5,10],med,'o-',color=color,label=label);ax.fill_between([2.5,5,10],lo,hi,color=color,alpha=.12)
        ax.set_title(f'{total:g} MW');ax.set_xticks([2.5,5,10]);ax.set_xlabel('Additional-demand budget β (%)');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Half-L1 allocation change (%)');axes[-1].legend(fontsize=8)
    save(fig,'fig05_beta_carbon_sensitivity','Allocation sensitivity to the additional-demand budget and carbon definition under matched convex preference weights. The reference is β=5% with total emissions. Lines show medians and shading shows the 5th–95th percentiles across weights of half the L1 distance between allocation shares. Both carbon definitions are regional emissions-to-consumption proxies. The companion tables report the NSGA-II experiment separately.')
    shift_figure('profile_2023','fig06_profile_update_shift','State allocation changes after updating historical indicators to 2023. The forecast and current infrastructure snapshots remain fixed. Population uses the IBGE 2024 revision, so the comparison includes a population-vintage change. Blue dots and intervals summarize matched convex weights; orange crosses, when available, summarize paired-seed NSGA-II centroid changes. These are macro-level planning comparisons.')
    constraints=read_csv(tables/'convex_state_constraints.csv');q=constraints.loc[constraints.condition.isin(['reference','margin_zero'])]
    selected=set(q.loc[q.active_fraction.gt(.001)|q.energy_is_tighter,'UF']);states=[u for u in UFS if u in selected]
    fig,axes=base_axes(max(3.5,.26*len(states)+1.7));y=np.arange(len(states))
    for ax,total in zip(axes,scenarios):
        a=q.loc[q.condition.eq('reference')&q.scenario_mw.eq(total)].set_index('UF').reindex(states)
        b=q.loc[q.condition.eq('margin_zero')&q.scenario_mw.eq(total)].set_index('UF').reindex(states)
        ax.hlines(y,np.minimum(a.active_fraction,b.active_fraction),np.maximum(a.active_fraction,b.active_fraction),color='#b5b9bc')
        ax.scatter(a.active_fraction,y,color=BLUE,s=23,label='Empirical margin');ax.scatter(b.active_fraction,y,facecolors='none',edgecolors=ORANGE,s=32,label='Zero margin')
        ax.set_title(f'{total:g} MW');ax.set_yticks(y,states);ax.set_xlim(-.04,1.04);ax.set_xlabel('Fraction of weights at the state bound');ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis();fig.legend(*axes[-1].get_legend_handles_labels(),loc='outside upper center',ncol=2,fontsize=9)
    save(fig,'fig07_margin_active_bounds','Frequency with which each state\'s effective upper bound is active across the convex preference weights, with and without the forecast-error margin. States are displayed if an energy bound is tighter than the share cap or any tested weight activates the effective bound. The tables distinguish energy bounds from the 30% state-share cap and record slack in MW; activity tolerance is one millionth of scenario capacity.')
    json_write(captions,out/'figure_captions.json')
    latex=['% Requires graphicx. Copy figures/ next to this file; captions contain no experiment-stage names.']
    for name,caption in captions.items():
        cap=caption.replace('%',r'\%').replace('β',r'$\beta$').replace('–','--').replace('—','---')
        latex.append('\\begin{figure*}[t]\n\\centering\n\\includegraphics[width=0.98\\textwidth]{figures/'+name+'.pdf}\n\\caption{'+cap+'}\n\\label{fig:'+name+'}\n\\end{figure*}\n')
    (out/'figures.tex').write_text('\n'.join(latex),encoding='utf-8')
    comp=read_csv(tables/'comparison_metrics.csv');comp=comp.loc[comp.condition.eq('reference')&comp.evaluation_space.eq('anchor_total')]
    display=comp[['scenario_mw','variant','method','hypervolume','coverage_weak','coverage_strict']].copy()
    csv_write(display,tables/'convex_comparison_display.csv')
    lines=[r'% Requires booktabs. Weak and strict coverage are relative to the eight seeded baselines.',r'\begin{table*}[t]',r'\centering',
        r'\caption{Common-space set quality of the archived search, independent convex preference set, and seeded baselines.}',
        r'\label{tab:convex-set-comparison}',r'\begin{tabular}{rrlrrr}',r'\toprule',r'MW & Objectives & Method & Hypervolume & Weak coverage & Strict coverage \\',r'\midrule']
    names={'nsga_pooled':'NSGA-II (pooled)','convex_preferences':'Convex weights','baselines':'Seeded baselines'}
    for _,r in display.iterrows():
        lines.append(f'{r.scenario_mw:g} & {str(r.variant)[0]} & {names[r.method]} & {r.hypervolume:.6f} & {r.coverage_weak:.3f} & {r.coverage_strict:.3f} '+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}'])
    (out/'convex_comparison_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    status=json.loads((out/'evaluation_status.json').read_text())
    (out/'RESULTS_README.md').write_text('# Resultados para revisão\n\n'+
        ('**TESTE REDUZIDO — NÃO USAR NO PAPER.**\n\n' if smoke else '')+
        f'Execuções arquivadas: {status["archived_run_groups"]}; novas execuções: {status["new_run_groups"]}.\n\n'+
        'Devolva phase6_results.zip completo. evaluation_status.json informa a cobertura do experimento. '
        'As tabelas contêm os valores completos; as figuras selecionam comparações predefinidas. '
        'Não confunda cobertura fraca com melhoria estrita, índice ótimo com qualidade da frente, nem variação entre pesos com incerteza estatística. '
        'Nas comparações entre condições, use anchor_total ou anchor_energy; as avaliações condition_native_eight são comparáveis somente dentro da mesma condição. '
        'O teste de margem mantém a previsão fixa. O perfil de 2023 inclui mudança de versão populacional.\n',encoding='utf-8')
