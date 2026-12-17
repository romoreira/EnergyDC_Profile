#!/usr/bin/env python3
"""Paper figures not produced by the phase scripts:
fig_data_availability_timeline, fig07_readiness_components and fig10_pareto_carbon_concentration.
Reads <output_root>/phase8 and writes to <output_root>/paper_figures.

    python make_extra_figures.py --config config.yaml
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'phase6'))
from core import unique_front, costs, ALLOC, RAW  # noqa: E402

BLUE, ORANGE, GREY = '#346b8c', '#be7731', '#60666c'
SCORES = ['gdp_score', 'connectivity_score', 'renewable_score', 'energy_scale_score', 'carbon_utility',
          'demographic_score', 'logistics_score']
LABELS = ['Economy', 'Connectivity', 'Renewables', 'Energy scale', 'Carbon utility', 'Demography', 'Logistics']


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(out / f'{name}.png', bbox_inches='tight', dpi=220)
    plt.close(fig)


def timeline(out):
    """Source coverage as stated in the sources table of the paper."""
    d = lambda y, m=1, day=1: y + (m - 1) / 12 + (day - 1) / 365
    x0 = 2000
    bars = [('ANATEL broadband', d(2007, 3), d(2026, 9), False), ('IBGE population', d(2001), d(2020, 12), False),
            ('IBGE GDP', d(2002), d(2023, 12), False), ('EPE electricity (monthly)', d(2004), d(2026, 8, 31), False),
            ('SEEG emissions', d(1970), d(2025, 12), True)]
    points = [('IBGE population', d(2023, 7), '2023 (2024 revision)', (0, 5), 'center', 'bottom'),
              ('ANEEL-SIGA renewables', d(2026, 11, 10), 'Nov 10, 2026', (-5, 0), 'right', 'center'),
              ('SNV paved roads', d(2024, 7), 'Jul 2024 (202407A)', (-5, 0), 'right', 'center')]
    rows = [b[0] for b in bars] + ['ANEEL-SIGA renewables', 'SNV paved roads']
    y = {r: len(rows) - 1 - i for i, r in enumerate(rows)}
    plt.rcParams.update({'font.size': 8, 'axes.spines.left': False})
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.axvspan(2007, 2021, color='#dfe8ee', zorder=0, lw=0)
    ax.text(2014, len(rows) - .35, 'Annual panel 2007-2020', ha='center', va='bottom', fontsize=7, color=BLUE)
    for name, a, b, clipped in bars:
        ax.plot([max(a, x0), b], [y[name]] * 2, color=BLUE, lw=4, solid_capstyle='butt', zorder=2)
        if clipped:
            ax.annotate('from 1970', (x0, y[name]), xytext=(x0 + .3, y[name] + .32), fontsize=6.5, color=GREY)
    for name, x, lab, off, ha, va in points:
        ax.plot(x, y[name], 'o', color=ORANGE, ms=5, zorder=3, markeredgecolor='black', markeredgewidth=.4)
        ax.annotate(lab, (x, y[name]), xytext=off, textcoords='offset points', ha=ha, va=va, fontsize=6.5, color=GREY)
    ax.set_yticks([y[r] for r in rows], rows); ax.tick_params(axis='y', length=0)
    ax.set_xlim(x0, 2027.5); ax.set_ylim(-.6, len(rows) - .1); ax.set_xticks(range(2000, 2027, 5)); ax.grid(axis='x', alpha=.2)
    fig.tight_layout(); save(fig, out, 'fig_data_availability_timeline')
    plt.rcParams.update({'font.size': 10, 'axes.spines.left': True})


def readiness(phase8, out):
    p = pd.read_csv(phase8 / 'processed/profile_reference.csv')
    p['readiness'] = p[SCORES].mean(axis=1)
    p = p.sort_values('readiness', ascending=False)
    fig, ax = plt.subplots(figsize=(7.4, 8))
    im = ax.imshow(p[SCORES], cmap='Blues', aspect='auto', vmin=0, vmax=1)
    ax.set_yticks(range(len(p)), p.UF); ax.set_xticks(range(7), LABELS, rotation=35, ha='right')
    fig.colorbar(im, ax=ax, label='Normalized utility'); fig.tight_layout(); save(fig, out, 'fig07_readiness_components')
    p[['UF', 'readiness'] + SCORES].to_csv(out / 'readiness_reference.csv', index=False)


def carbon_concentration(phase8, out):
    n = pd.read_csv(phase8 / 'tables/nsga_solutions.csv')
    colors = ['#23649A', '#D1842C', '#326D53']
    totals = sorted(n.scenario_mw.unique())
    fig, axes = plt.subplots(1, len(totals), figsize=(11, 3.7))
    for j, (ax, total) in enumerate(zip(axes, totals)):
        g = n[n.condition.eq('reference') & n.variant.eq('6_core') & n.scenario_mw.eq(total)]
        f = g.iloc[unique_front(g[ALLOC].to_numpy(float), costs(g[RAW].to_numpy(float)))]
        ax.scatter(f.full_objective_concentration_hhi, f.full_objective_carbon, s=13, c=colors[j % 3], alpha=.65)
        ax.set_title(f'{total:g} MW'); ax.set_xlabel('Concentration HHI')
    axes[0].set_ylabel('Carbon objective (negative utility)'); fig.tight_layout(); save(fig, out, 'fig10_pareto_carbon_concentration')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=Path('config.yaml'))
    a = ap.parse_args()
    cfg = a.config.resolve()
    root = Path(yaml.safe_load(cfg.read_text(encoding='utf-8'))['output_root']).expanduser()
    root = root if root.is_absolute() else cfg.parent / root
    phase8, out = root / 'phase8', root / 'paper_figures'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    timeline(out); readiness(phase8, out); carbon_concentration(phase8, out)
    print(f'Figures written to {out}')


if __name__ == '__main__':
    main()

