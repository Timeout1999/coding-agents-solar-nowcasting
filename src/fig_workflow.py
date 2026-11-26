"""
Study workflow (Figure 1 of the manuscript).
    python src/fig_workflow.py  -> paper/fig_workflow.pdf (+ results/fig_workflow.png preview)
Pure drawing: no data are read, so the figure does not depend on any results file.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, GRAY, INK, INK2 = '#2a78d6', '#eb6834', '#8a8984', '#0b0b0b', '#52514e'
PANEL, LINE, LOCK = '#f4f3ef', '#c9c8c2', '#fbe7df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})

W, H = 7.6, 4.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')


def box(x, y, w, h, text, fc='white', ec=LINE, lw=0.8, size=7.6, weight='normal', color=INK, ls='-', ha='center'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=fc, ec=ec, lw=lw, ls=ls))
    tx = x + w / 2 if ha == 'center' else x + 0.09
    ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=size, color=color, weight=weight,
            linespacing=1.32)


def elbow(pts, color=INK2, ls='-', lw=1.0):
    """Orthogonal connector through the given points, arrowhead on the last segment."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle='butt')
    arrow(pts[-2], pts[-1], color=color, ls=ls, lw=lw)


def arrow(p, q, color=INK2, ls='-', lw=1.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, color=color, lw=lw,
                                 ls=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


# ---------- three stage panels ----------
cols = [(0.08, 2.20, '1   Data and task'), (2.58, 2.22, '2   Autonomous model building'),
        (5.10, 2.42, '3   Independent evaluation')]
top, bot = 4.62, 0.62
for x, w, title in cols:
    ax.add_patch(FancyBboxPatch((x, bot), w, top - bot, boxstyle='round,pad=0,rounding_size=0.08',
                                fc=PANEL, ec='none'))
    ax.text(x + 0.10, top - 0.20, title, fontsize=8.6, weight='bold', color=INK, va='center')

# ---------- stage 1: data ----------
x1, w1 = 0.18, 2.00
box(x1, 3.62, w1, 0.62, 'NREL Oahu Solar Measurement Grid\n17 stations, 1-s GHI\nMarch 2010 – October 2011')
box(x1, 2.62, w1, 0.74, '10-s means; clear-sky index $k_t$\n(Ineichen–Perez, $T_L$ = 3.0)\nsolar zenith < 80°\ntarget: $k_t$ at DH9, 60 s ahead')
arrow((x1 + w1 / 2, 3.62), (x1 + w1 / 2, 3.36))
box(x1, 1.98, w1, 0.42, 'Training: Jul–Aug 2010', fc='white', ec=INK2, lw=1.0, weight='bold')
box(x1, 0.80, w1, 0.98, 'Hidden test: Sep 2010 (main)\n\n17 further months:\nMar–Jun 2010,\nOct 2010 – Oct 2011', fc=LOCK,
    ec=ORANGE, lw=1.0, ls=(0, (3, 2)))
arrow((x1 + w1 / 2, 2.62), (x1 + w1 / 2, 2.40))
arrow((x1 + w1 / 2, 1.98), (x1 + w1 / 2, 1.78))

# ---------- stage 2: agents ----------
x2, w2 = 2.68, 2.02
box(x2, 3.52, w2, 0.72, 'Same task file + training data\n+ station coordinates;\nfresh folder for every run,\nno human intervention')
xm = (x1 + w1 + x2) / 2
elbow([(x1 + w1, 2.19), (xm, 2.19), (xm, 3.88), (x2, 3.88)])
ax.text(xm - 0.06, 3.03, 'training data only', fontsize=6.6, color=INK2, ha='center', va='center',
        rotation=90)
bw = 0.96
box(x2, 2.46, bw, 0.76, 'Claude Code\nOpus 5.5\n3 runs', ec=ORANGE, lw=1.4)
box(x2 + w2 - bw, 2.46, bw, 0.76, 'Codex\nGPT-6.2 Astra\n3 runs', ec=BLUE, lw=1.4)
arrow((x2 + bw / 2, 3.52), (x2 + bw / 2, 3.22)); arrow((x2 + w2 - bw / 2, 3.52), (x2 + w2 - bw / 2, 3.22))
ax.text(x2 + w2 / 2, 2.22, 'explore data, engineer features,\ntrain and validate models', ha='center', va='center',
        fontsize=6.5, color=INK2, style='italic', linespacing=1.2)
arrow((x2 + w2 / 2, 2.05), (x2 + w2 / 2, 1.96))
box(x2, 0.98, w2, 0.98, 'Delivered by each run\ntrain.py · predict.py\ntrained model files · report\n\ntranscript: time, tool calls, tokens',
    size=7.4)


# ---------- stage 3: evaluation ----------
x3, w3 = 5.20, 2.22
items = [('Accuracy on the hidden month', 'RMSE, MAE, MBE, skill vs smart persistence;\n4 references; DM test; day-block bootstrap'),
         ('Leakage test and code audit', 'truncated-input check; features, validation,\nmissing-input handling'),
         ('Process and cost', 'duration, tool calls, tokens, API list price'),
         ('Generalisation', '18 months (12 complete, 6 with AP3 missing)'),
         ('Robustness', 'real AP3 outage; AP3 removed;\nleave-one-station-out'),
         ('Reproducibility', 'retraining the delivered code')]
hs = [0.56, 0.56, 0.42, 0.42, 0.56, 0.42]
gap = 0.06
y = 4.24
for (head, body), h in zip(items, hs):
    y -= h
    ax.add_patch(FancyBboxPatch((x3, y), w3, h, boxstyle='round,pad=0,rounding_size=0.06', fc='white', ec=LINE, lw=0.8))
    ax.text(x3 + 0.08, y + h - 0.10, head, fontsize=7.4, weight='bold', color=INK, va='top')
    ax.text(x3 + 0.08, y + h - 0.25, body, fontsize=6.5, color=INK2, va='top', linespacing=1.25)
    y -= gap

# delivered code -> evaluation
xm2 = (x2 + w2 + x3) / 2
elbow([(x2 + w2, 1.47), (xm2, 1.47), (xm2, 2.62), (x3, 2.62)])
ax.text(xm2 - 0.06, 2.05, 'delivered code', fontsize=6.6, color=INK2, ha='center', va='center',
        rotation=90)

# hidden data -> evaluation, routed below the agent panel
yb = 0.40
ax.plot([x1 + w1 / 2, x1 + w1 / 2], [0.80, yb], color=ORANGE, lw=1.0, ls=(0, (3, 2)))
ax.plot([x1 + w1 / 2, x3 + w3 / 2], [yb, yb], color=ORANGE, lw=1.0, ls=(0, (3, 2)))
arrow((x3 + w3 / 2, yb), (x3 + w3 / 2, 0.80), color=ORANGE, ls=(0, (3, 2)))
ax.text((x1 + x3 + w3) / 2, yb - 0.05, 'test data kept by the authors, never shown to the agents',
        ha='center', va='top', fontsize=7.0, color=ORANGE, style='italic')

OUT = Path('paper'); OUT.mkdir(exist_ok=True)
fig.savefig(OUT / 'fig_workflow.pdf')
fig.savefig('results/fig_workflow.png', dpi=200)
print('wrote paper/fig_workflow.pdf')
