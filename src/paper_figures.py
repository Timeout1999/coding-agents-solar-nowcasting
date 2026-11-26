"""
Figures for the manuscript (run from the project folder after run_analysis.py, run_monthly_analysis.py,
run_ap3_ablation.py):
    python src/paper_figures.py  -> paper/fig_*.pdf
Figures are referenced by label in the manuscript (fig_workflow.pdf comes from src/fig_workflow.py).
results/agent_timeline.json holds the tool-call times extracted from the six transcripts.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('paper'); OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2, GRID = '#2a78d6', '#eb6834', '#8a8984', '#0b0b0b', '#52514e', '#e4e3df'
RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
COL = {r: BLUE if r.startswith('codex') else ORANGE for r in RUNS}
COL.update({'advection': GRAY, 'lightgbm_baseline': GRAY, 'lightgbm_long': GRAY, 'lasso_long': GRAY, 'smart_persistence': '#b5b4ae'})
LABEL = {'advection': 'Cloud-advection persistence', 'lightgbm_baseline': 'LightGBM reference', 'smart_persistence': 'Smart persistence',
         'lightgbm_long': 'LightGBM, 0-300 s lags', 'lasso_long': 'Lasso, 0-300 s lags'}
REFS = ['advection', 'lightgbm_baseline', 'lightgbm_long', 'lasso_long']
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans'})


def fig_map():
    st = pd.read_csv('agent_task/data/stations.csv').set_index('station')
    lat0, lon0 = st.loc['DH9', ['lat', 'lon']]
    x = (st.lon - lon0) * 111320 * np.cos(np.radians(lat0)); y = (st.lat - lat0) * 110540
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for s in st.index:
        c = ORANGE if s == 'DH9' else (BLUE if s == 'AP3' else GRAY)
        ax.scatter(x[s], y[s], s=46 if s in ('DH9', 'AP3') else 28, color=c, edgecolor='white', lw=.8, zorder=3)
        off = {'DH3': (2, -11), 'DH10': (-8, -12), 'AP1': (2, 5)}.get(s, (4, 4))
        ax.annotate(s, (x[s], y[s]), xytext=off, textcoords='offset points', fontsize=7.5,
                    color=INK if s in ('DH9', 'AP3') else INK2)
    ax.annotate('', xy=(x['DH9'] + 30, y['DH9'] - 5), xytext=(x['AP3'] - 25, y['AP3'] - 5),
                arrowprops=dict(arrowstyle='<->', color=INK2, lw=.8))
    ax.text(420, -45, '544 m', ha='center', fontsize=7.5, color=INK2)
    # cloud-motion arrow: median direction on the test month estimated by the cloud-advection persistence
    # (results/advection_diagnostics.json, src/advection_diagnostics.py), not a hand-set angle
    d_from = json.load(open('results/advection_diagnostics.json'))['median_dir_from_deg']
    to = np.radians(d_from + 180); L = 210; x0, y0 = 1010, 500
    ax.annotate('', xy=(x0 + L * np.sin(to), y0 + L * np.cos(to)), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.4))
    ax.text(1000, 530, f'cloud motion, from {d_from:.0f}\N{DEGREE SIGN} (ENE)', ha='right', fontsize=7.5, color=INK)
    ax.set_xlabel('West  \u2190   distance from DH9 (m)   \u2192  East')
    ax.set_ylabel('South  \u2190   distance from DH9 (m)   \u2192  North')
    ax.annotate('', xy=(-75, -330), xytext=(-75, -470), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.4))
    ax.text(-75, -315, 'N', ha='center', va='bottom', fontsize=9, fontweight='bold', color=INK)
    ax.set_aspect('equal'); ax.set_xlim(-150, 1080); ax.set_ylim(-560, 600)
    fig.tight_layout(); fig.savefig(OUT / 'fig_network.pdf'); plt.close(fig)


def fig_sep():
    ci = pd.read_csv('results/bootstrap_ci.csv'); ci = ci[ci.season == 'sep2010'].set_index('model')
    order = ['smart_persistence'] + REFS + RUNS
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for i, m in enumerate(order):
        r = ci.loc[m]
        ax.plot([r.ci95_low, r.ci95_high], [i, i], color=COL[m], lw=2, solid_capstyle='round')
        ax.scatter(r.RMSE_GHI, i, color=COL[m], s=34, edgecolor='white', lw=.8, zorder=3)
        ax.text(r.ci95_high + 2, i, f'{r.RMSE_GHI:.1f}', va='center', fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LABEL.get(m, m) for m in order])
    ax.invert_yaxis(); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel('RMSE of GHI at t + 60 s, September 2010 (W m$^{-2}$)\nlines: 95% day-block bootstrap CI')
    ax.set_xlim(105, 255)
    fig.tight_layout(); fig.savefig(OUT / 'fig_sep_rmse.pdf'); plt.close(fig)


def fig_ablation():
    a = pd.read_csv('results/ap3_ablation.csv').set_index('model')
    order = [r for r in REFS if r != 'advection'] + RUNS   # advection reference in Table 6 only (scale)
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    xs = np.arange(len(order))
    for i, m in enumerate(order):
        f, n = a.loc[m, 'RMSE_full'], a.loc[m, 'RMSE_noAP3']
        ax.plot([i, i], [f, n], color=COL[m], lw=2, zorder=1)
        ax.scatter(i, f, s=34, facecolor='white', edgecolor=COL[m], lw=1.6, zorder=2)
        ax.scatter(i, n, s=34, color=COL[m], edgecolor='white', lw=.8, zorder=3)
        ax.text(i + .12, n, f'+{a.loc[m, "delta_RMSE"]:.1f}', va='center', fontsize=7.5, color=INK2)
    ax.set_xticks(xs); ax.set_xticklabels([LABEL.get(m, m).replace(' reference', '\nreference').replace(', ', ',\n').replace(' lags', '\nlags') for m in order], fontsize=7.5)
    ax.set_xlim(-.5, len(order) - .3); ax.set_ylabel('RMSE GHI (W m$^{-2}$)')
    ax.grid(axis='y', color=GRID, lw=.6); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, label='all sensors'),
                       Line2D([], [], marker='o', ls='', color=INK2, label='AP3 removed')],
              frameon=False, fontsize=8, loc='upper right', ncol=2)
    fig.tight_layout(); fig.savefig(OUT / 'fig_ap3_ablation.pdf'); plt.close(fig)


def fig_timeline():
    tl = json.loads(Path('results/agent_timeline.json').read_text())
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    for i, r in enumerate(RUNS):
        d = tl[r]
        ax.plot([0, d['duration']], [i, i], color=GRID, lw=5, solid_capstyle='round', zorder=1)
        ax.scatter(d['calls'], [i] * len(d['calls']), marker='|', s=60, color=COL[r], lw=1.1, zorder=2)
        ax.text(d['duration'] + .8, i, f"{d['duration']:.0f} min, {len(d['calls'])} calls", va='center',
                fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(RUNS))); ax.set_yticklabels(RUNS); ax.invert_yaxis()
    ax.set_xlabel('Minutes since the launch instruction (ticks: tool calls)'); ax.set_xlim(0, 62)
    ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / 'fig_timeline.pdf'); plt.close(fig)


def fig_timeseries(runs_root):
    """Measured vs forecast GHI on a cloudy test period chosen by a fixed rule (no model scores used):
    day  = September-2010 day whose daily smart-persistence RMSE is closest to the 75th percentile over days;
    hour = 60-min window inside 10:00-14:00 HST of that day with the largest std of measured GHI(t+60);
    zoom = 10-min window inside that hour containing the largest 60-s change of measured GHI.
    Models: smart persistence, LightGBM reference, and the median run (by September RMSE) of each tool."""
    per = pd.read_csv('results/per_run.csv'); per = per[per.season == 'sep2010'].set_index('model').RMSE_GHI
    med = {t: per[[f'{t}_{i}' for i in (1, 2, 3)]].sort_values().index[1] for t in ('codex', 'claude')}
    src = {'smart_persistence': Path('baselines/smart_persistence'), 'lightgbm_baseline': Path('baselines/lightgbm'),
           med['codex']: Path(runs_root) / med['codex'], med['claude']: Path(runs_root) / med['claude']}
    P = {}
    for m, d in src.items():
        q = pd.read_csv(d / 'eval' / 'predictions.csv', index_col='time_hst', parse_dates=True)
        q = q[q.eval_row.astype(bool)]
        q.index = q.index + pd.Timedelta(seconds=60)                # plot at the target time t + 60 s
        P[m] = q['y_pred_kt'] * q['ghi_cs_t+60']
        obs, cs = q['y_true_kt'] * q['ghi_cs_t+60'], q['ghi_cs_t+60']
    se = (P['smart_persistence'] - obs) ** 2
    daily = np.sqrt(se.groupby(se.index.date).mean())
    day = (daily - daily.quantile(0.75)).abs().idxmin()
    o = obs[obs.index.date == day].between_time('10:00', '14:00')
    sd = o.rolling('60min').std()
    end = sd[sd.index >= sd.index[0] + pd.Timedelta(minutes=60)].idxmax(); start = end - pd.Timedelta(minutes=60)
    ramp = o.diff(6).abs()[start:end]
    zc = ramp.idxmax(); z0, z1 = zc - pd.Timedelta(minutes=5), zc + pd.Timedelta(minutes=5)
    style = {'smart_persistence': ('#b5b4ae', '-', 1.2, 'Smart persistence'),
             'lightgbm_baseline': (GRAY, '-', 1.2, 'LightGBM reference'),
             med['codex']: (BLUE, '-', 1.4, med['codex']), med['claude']: (ORANGE, '-', 1.4, med['claude'])}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 5.6), gridspec_kw={'height_ratios': [1.25, 1]})
    for ax, (t0, t1) in ((a1, (start, end)), (a2, (z0, z1))):
        ax.plot(cs[t0:t1].index, cs[t0:t1], color=INK2, ls=':', lw=1, label='Clear sky')
        ax.plot(obs[t0:t1].index, obs[t0:t1], color=INK, lw=1.8, label='Measured (DH9)')
        for m, (c, ls, lw, lab) in style.items():
            r = np.sqrt(((P[m] - obs)[t0:t1] ** 2).mean())
            ax.plot(P[m][t0:t1].index, P[m][t0:t1], color=c, ls=ls, lw=lw, label=f'{lab} (RMSE {r:.0f})')
        ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_ylabel('GHI (W m$^{-2}$)')
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%H:%M'))
    a1.axvspan(z0, z1, color='#e9e8e4', lw=0, zorder=0)
    a1.set_title(f'(a) {day:%d %B %Y}, {start:%H:%M}-{end:%H:%M} HST (forecasts at their target time t + 60 s)',
                 fontsize=9, loc='left')
    a2.set_title(f'(b) zoom {z0:%H:%M}-{z1:%H:%M} HST (shaded in a)', fontsize=9, loc='left')
    a2.set_xlabel('Time (HST)')
    h, l = a2.get_legend_handles_labels()
    a2.legend(h, l, frameon=False, fontsize=7.5, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    a1.text(1.0, 1.02, 'RMSE in W m$^{-2}$ over the zoom window', transform=a2.transAxes, fontsize=7, ha='right',
            color=INK2, va='bottom') if False else None
    fig.tight_layout(); fig.savefig(OUT / 'fig_timeseries.pdf'); plt.close(fig)
    sel = dict(day=str(day), hour=[str(start), str(end)], zoom=[str(z0), str(z1)], median_runs=med,
               day_SP_RMSE=float(daily[day]), q75_daily_SP_RMSE=float(daily.quantile(0.75)))
    Path('results/fig_timeseries_selection.json').write_text(json.dumps(sel, indent=1))
    print(sel)


def fig_sensor_ablation():
    """Heat map of the RMSE increase when one station is removed from the September 2010 test (results/sensor_ablation.csv).
    Stations ordered from east (upwind) to west (downwind) by their offset from DH9."""
    r = pd.read_csv('results/sensor_ablation.csv')
    st = pd.read_csv('agent_task/data/stations.csv').set_index('station')
    x = (st.lon - st.loc['DH9', 'lon']) * 111320 * np.cos(np.radians(st.loc['DH9', 'lat']))
    order = x.drop('DH9').sort_values(ascending=False).index.tolist()
    rows = REFS + RUNS
    M = r.pivot(index='model', columns='sensor', values='delta_RMSE').loc[rows, order]
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    cmap = LinearSegmentedColormap.from_list('seq', ['#f7f6f3', '#f4c9b4', '#eb6834', '#8a2c0b'])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    im = ax.imshow(M.clip(lower=0).to_numpy(), cmap=cmap, norm=PowerNorm(0.5, vmin=0, vmax=55), aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(j, i, f'{v:.0f}' if abs(v) >= 0.5 else '0', ha='center', va='center', fontsize=6.5,
                    color='white' if v > 20 else INK)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([LABEL.get(m, m) for m in rows], fontsize=7.5)
    ax.axhline(2.5, color='white', lw=2)
    ax.set_xlabel('Removed station (ordered from east/upwind to west/downwind of DH9)')
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('RMSE increase (W m$^{-2}$)', fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'fig_sensor_ablation.pdf'); plt.close(fig)


if __name__ == '__main__':
    import sys
    fig_sensor_ablation()
    fig_map(); fig_sep(); fig_ablation(); fig_timeline()
    fig_timeseries(sys.argv[1] if len(sys.argv) > 1 else 'D:/agent_runs')
    print('figures written to', OUT)
