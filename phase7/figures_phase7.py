"""Figure for the margin backtest: one main figure (two panels) and one supplementary figure."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import read_csv

BLUE = '#346b8c'; ORANGE = '#be7731'; GREY = '#60666c'


def _style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 220})


def _frontier(ax, s, total, annotate=True, title=True):
    none = s[s.rule.eq('none')]
    for rule, color, label in [('uniform', BLUE, 'Uniform margin'), ('state', ORANGE, 'Per-state margin')]:
        sw = s[s.rule.eq(rule) & s.clip_rule.eq('sweep')].sort_values('q')
        if sw.empty:
            continue
        x = sw.redistributed_pct_mean.to_numpy(); y = 100 * sw.violation_rate.to_numpy()
        ax.plot(x, y, '-o', color=color, ms=4, lw=1.3, label=f'{label} (quantile sweep)')
        if annotate:
            for q, xi, yi in zip(sw.q, x, y):
                if q in (0.5, 0.8, 1.0):
                    ax.annotate(f'q={q:g}', (xi, yi), textcoords='offset points', xytext=(4, 3), fontsize=7, color=color)
        p = s[s.rule.eq(rule) & s.clip_rule.eq('paper')]
        if len(p):
            ax.scatter(p.redistributed_pct_mean, 100 * p.violation_rate, marker='*', s=140, color=color,
                       edgecolor='black', linewidth=.6, zorder=5, label=f'{label}, manuscript rule')
    if len(none):
        ax.scatter([0], 100 * none.violation_rate, marker='o', s=45, color='black', zorder=5, label='No margin')
    ax.set_xlabel('Mean capacity moved vs. no margin (% of target)')
    ax.set_ylabel('Plans infeasible under realized demand (%)')
    if title:
        ax.set_title(f'{total:g} MW')
    ax.grid(alpha=.2)


def make_figures(out, smoke=False):
    _style()
    out = Path(out); tables = out / 'tables'; figdir = out / 'figures'; figdir.mkdir(exist_ok=True)
    summary = read_csv(tables / 'backtest_summary.csv'); summary = summary[summary.window.eq(12)]
    origin = read_csv(tables / 'backtest_by_origin.csv'); origin = origin[origin.window.eq(12)]
    scenarios = sorted(summary.scenario_mw.unique()); top = scenarios[-1]

    def save(fig, name):
        if smoke:
            fig.text(.5, -.04, 'PIPELINE TEST ONLY - NOT PUBLICATION RESULTS', ha='center', color='#b3261e', fontsize=9)
        fig.savefig(figdir / f'{name}.pdf', bbox_inches='tight'); fig.savefig(figdir / f'{name}.png', bbox_inches='tight')
        plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.0), layout='constrained', gridspec_kw={'width_ratios': [1, 1.35]})
    _frontier(a, summary[summary.scenario_mw.eq(top)], top, title=False)
    a.set_title(f'(a) Protection versus redistribution, {top:g} MW', loc='left')
    a.legend(fontsize=7.5, loc='upper right', frameon=False)
    o = origin[origin.scenario_mw.eq(top)].copy()
    o['year'] = o.origin.str[:4].astype(int)
    for k, (rule, clip, color, label, marker) in enumerate([('none', 'none', GREY, 'No margin', 'o'),
                                                             ('uniform', 'paper', BLUE, 'Uniform (manuscript rule)', 's'),
                                                             ('state', 'paper', ORANGE, 'Per-state (same rule)', 'D')]):
        g = o[o.rule.eq(rule) & o.clip_rule.eq(clip)].sort_values('year')
        b.plot(g.year + (k - 1) * .22, 100 * g.violation_rate, marker, color=color, ms=5, label=label)
    b.set_xlabel('Planning origin (August of year; checked against the following 12 months)')
    b.set_ylabel('Plans infeasible (%)')
    b.set_title('(b) Infeasibility by planning origin', loc='left')
    years = sorted(o.year.unique()); b.set_xticks(years[::2]); b.grid(alpha=.2); b.legend(fontsize=7.5, frameon=False)
    save(fig, 'fig_margin_backtest')

    fig, axes = plt.subplots(1, len(scenarios), figsize=(11.5, 3.4), layout='constrained', sharey=True, squeeze=False)
    for ax, total in zip(axes.ravel(), scenarios):
        _frontier(ax, summary[summary.scenario_mw.eq(total)], total, annotate=False)
        if ax is not axes.ravel()[0]:
            ax.set_ylabel('')
    axes.ravel()[-1].legend(fontsize=7, frameon=False)
    save(fig, 'fig_margin_backtest_all_scenarios')

    first, last = origin.origin.min()[:4], origin.origin.max()[:4]
    captions = {
        'fig_margin_backtest': (
            f'Rolling-origin backtest of the forecast margin ({first}--{last} origins). At each origin, only earlier data '
            'are used to forecast next-year consumption by seasonal persistence and to estimate the margin from the preceding '
            '12-month holdout; the 120 convex six-objective preferences are then solved and each plan is checked against the '
            'energy limit implied by the consumption actually observed over the next 12 months. (a) Share of plans that '
            'exceed at least one realized state limit against the mean capacity moved relative to the plan without a '
            'margin; curves vary the error quantile, stars mark the manuscript rule (90th percentile, clipped to 5--30\\%). '
            '(b) Share of infeasible plans by origin.'),
        'fig_margin_backtest_all_scenarios': 'Protection--redistribution curves of the margin backtest for each national capacity target.'}
    tex = []
    for name, cap in captions.items():
        tex += ['\\begin{figure}', '\\centering', f'\\includegraphics[width=\\linewidth]{{{name}.pdf}}',
                f'\\caption{{{cap}}}', f'\\label{{fig:{name}}}', '\\end{figure}', '']
    (out / 'figures.tex').write_text('\n'.join(tex), encoding='utf-8')
