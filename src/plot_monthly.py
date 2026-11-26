"""
Figure: monthly skill of every model (top) and, per month, each agent run's RMSE relative to the mean of the six
runs with the two tool means (bottom; * = tool-level DM test p < 0.05, Holm-corrected within segment).
    python src/plot_monthly.py  -> results/fig_monthly_skill.png / .pdf
Reads results/monthly_metrics.csv and results/monthly_tool_tests.csv (src/run_monthly_analysis.py).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GRAY = '#2a78d6', '#eb6834', '#8a8984'
INK, INK2 = '#0b0b0b', '#52514e'
ALL = pd.period_range('2010-03', '2011-10', freq='M').strftime('%Y-%m').tolist()
STYLE = {'codex_1': (BLUE, 'o', '-'), 'codex_2': (BLUE, 's', '--'), 'codex_3': (BLUE, '^', ':'),
         'claude_1': (ORANGE, 'o', '-'), 'claude_2': (ORANGE, 's', '--'), 'claude_3': (ORANGE, '^', ':'),
         'lightgbm_baseline': (GRAY, 'D', '-'), 'lasso_long': (GRAY, 'x', '--')}

m = pd.read_csv('results/monthly_metrics.csv')
t = pd.read_csv('results/monthly_tool_tests.csv')
sk = m.pivot(index='month', columns='model', values='skill_vs_SP').reindex(ALL)
x = range(len(ALL))

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 6.8), sharex=True, gridspec_kw={'height_ratios': [2.0, 1.3]})
for ax in (a1, a2):
    ax.axvspan(ALL.index('2010-07') - .5, ALL.index('2010-08') + .5, color='#e9e8e4', lw=0)
    ax.axvspan(ALL.index('2011-05') - .5, ALL.index('2011-10') + .5, color='#fbe9e1', lw=0)
    ax.axvline(ALL.index('2010-09'), color=INK2, lw=.8, ls=(0, (2, 2)))
    ax.grid(axis='y', color='#e4e3df', lw=.6); ax.set_axisbelow(True)

for name, (c, mk, ls) in STYLE.items():
    a1.plot(x, sk[name], color=c, marker=mk, ls=ls, lw=1.6 if name != 'lightgbm_baseline' else 2,
            ms=4.5, mec='white', mew=.6, label={'lightgbm_baseline': 'LightGBM reference', 'lasso_long': 'Lasso, 0-300 s lags', 'advection': 'Cloud-advection persistence'}.get(name, name))
a1.set_ylabel('Skill vs smart persistence (RMSE GHI)')
a1.set_ylim(0.1, 0.52)
ymax = a1.get_ylim()[1]
a1.text(ALL.index('2010-07') + .5, ymax - .012, 'training', ha='center', va='top', color=INK2, fontsize=8)
a1.text(ALL.index('2010-09') + .15, ymax - .012, 'main test', ha='left', va='top', color=INK2, fontsize=8)
a1.text(ALL.index('2011-07') + .5, ymax - .012, 'AP3 sensor missing', ha='center', va='top', color=INK2, fontsize=8)
leg1 = a1.legend(ncol=4, frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.06))

d = t.set_index('month').reindex(ALL)
sig = d.dm_p_holm.fillna(d.dm_p) < 0.05
R = m.pivot(index='month', columns='model', values='RMSE_GHI').reindex(ALL)
RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
dev = R[RUNS].sub(R[RUNS].mean(axis=1), axis=0)            # run RMSE minus mean of the six runs
off = {'codex': -0.17, 'claude': 0.17}
for name in RUNS:
    c, mk, _ = STYLE[name]
    a2.scatter([i + off[name.split('_')[0]] for i in x], dev[name], color=c, marker=mk, s=16,
               edgecolor='white', lw=.4, zorder=3)
for tool, c in (('codex', BLUE), ('claude', ORANGE)):
    tm = dev[[r for r in RUNS if r.startswith(tool)]].mean(axis=1)
    for i in x:
        if pd.notna(tm.iloc[i]):
            a2.plot([i + off[tool] - .16, i + off[tool] + .16], [tm.iloc[i]] * 2, color=c, lw=2, zorder=2)
a2.axhline(0, color=INK2, lw=.8)
top = dev.max(axis=1)
for i in x:
    if bool(sig.iloc[i]):
        a2.text(i, top.iloc[i] + 0.8, '*', ha='center', va='bottom', fontsize=11, color=INK)
a2.set_ylim(dev.min().min() - 1.5, dev.max().max() + 3.5)
a2.set_ylabel('Run RMSE minus mean\nof six runs (W/m²)')
from matplotlib.lines import Line2D
def run_h(r):
    c, mk, _ = STYLE[r]
    return Line2D([], [], ls='', marker=mk, color=c, mec='white', mew=.4, ms=6, label=r)
blank = Line2D([], [], ls='', label=' ')
H = [run_h('codex_1'), run_h('claude_1'), run_h('codex_2'), run_h('claude_2'), run_h('codex_3'), run_h('claude_3'),
     Line2D([], [], color=BLUE, lw=2, label='Codex mean'), Line2D([], [], color=ORANGE, lw=2, label='Claude Code mean'),
     Line2D([], [], ls='', marker='$*$', color=INK, ms=7, label='tool DM test,\nHolm p < 0.05'), blank]
leg2 = a2.legend(handles=H, ncol=5, frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.30),
                 handlelength=1.6, columnspacing=1.4, labelspacing=.4)
a2.set_xticks(list(x)); a2.set_xticklabels([s[2:] for s in ALL], rotation=90)
fig.tight_layout()
fig.savefig('results/fig_monthly_skill.png', dpi=200, bbox_inches='tight', bbox_extra_artists=[leg1, leg2])
fig.savefig('results/fig_monthly_skill.pdf', bbox_inches='tight', bbox_extra_artists=[leg1, leg2])
print('saved')
