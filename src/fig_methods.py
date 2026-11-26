"""
Method components used by each agent run (complements Table 3).
    python src/fig_methods.py  -> paper/fig_methods.pdf (+ results/fig_methods.png)
The component-run assignments were read from the delivered code (see the audit notes in the text);
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE, ORANGE, INK, INK2, LINE, PANEL = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#d6d5d0', '#f4f3ef'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'mathtext.fontset': 'dejavusans'})
RUNS = ['codex_1', 'codex_2', 'codex_3', 'claude_1', 'claude_2', 'claude_3']
COL = {r: BLUE if r.startswith('codex') else ORANGE for r in RUNS}
Y = True  # component used, no parameter shown

# (module, [(component, formula, {run: True | 'text'})])
MODULES = [
    ('1  Cloud-motion identification', [
        ('Lag of maximum correlation (window)', r'$\max_\tau\,\rho_s(\tau)$',
         {'claude_1': '30 min', 'claude_2': '30 min', 'claude_3': '10 min'}),
        ('Lag of minimum squared difference', r'$\min_\tau\,\overline{(k_a-k_b)^2}$', {'codex_2': Y}),
        ('Lag of minimum absolute difference', r'$\min_\tau\,\overline{|k_a-k_b|}$', {'codex_3': Y}),
        ('Slowness-vector fit', r'$\tau_s\approx\mathbf{p}\cdot\mathbf{r}_s$',
         {'codex_3': Y, 'claude_1': Y, 'claude_2': Y}),
        ('Bank of candidate velocities (number $M$)', r'$\{\mathbf{v}_j\}_{j=1}^{M}$',
         {'codex_1': '129', 'codex_3': '432', 'claude_3': '182'}),
    ]),
    ('2  Physics-guided features', [
        ('Upwind values shifted by travel time', r'$k_s(t+h-\tau_s)$',
         {'codex_2': Y, 'codex_3': Y, 'claude_1': Y, 'claude_2': Y, 'claude_3': Y}),
        (r'Cross-wind Gaussian weighting (width $\sigma$)', r'$e^{-d_{\perp}^2/2\sigma^2}$',
         {'codex_3': '150–350 m', 'claude_1': '106 m', 'claude_2': '106 m', 'claude_3': '150, 350 m'}),
        (r'Gaussian kernel at upwind point (width $\sigma$)', r'$e^{-\|\mathbf{r}_s-\mathbf{u}_h\|^2/2\sigma^2}$',
         {'claude_2': '120 m'}),
        ('Spatio-temporal kriging', r'$\mathbf{w}^{\top}\mathbf{k}$', {'codex_1': Y, 'codex_3': Y}),
        ('Regime-specific linear filters (number)', r'$K$-means', {'codex_1': '64'}),
        ('Lagged values and rolling statistics', r'$k_s(t-\ell)$', {r: Y for r in RUNS}),
    ]),
    ('3  Adaptive evaluation and fusion', [
        ('Trailing error of each candidate', r'$\overline{e_j^2}$',
         {'codex_1': Y, 'codex_2': Y, 'codex_3': Y, 'claude_3': Y}),
        ('Soft weighting of lags or candidates', r'$\mathrm{softmax}$',
         {'codex_1': Y, 'codex_2': Y, 'codex_3': Y, 'claude_3': Y}),
    ]),
    ('4  Learner', [
        ('Neural networks (2 per run)', 'PyTorch', {'codex_1': Y, 'codex_2': Y, 'codex_3': Y}),
        ('Auxiliary targets, multi-task (number)', '', {'codex_3': '7'}),
        ('Gradient-boosted trees (3 seeds)', 'LightGBM', {'claude_1': Y, 'claude_2': Y, 'claude_3': Y}),
        ('Loss weight rising with clear-sky GHI', r'$c+\mathrm{GHI}_{\mathrm{cs}}^2$',
         {'codex_1': Y, 'codex_2': Y, 'codex_3': Y, 'claude_1': Y, 'claude_3': Y}),
    ]),
    ('5  Forecast target', [
        ('Clear-sky index', r'$\hat k_9=f(\mathbf{x})$', {'codex_1': Y, 'codex_2': Y, 'codex_3': Y}),
        ('60-s increment', r'$\hat k_9=k_9(t)+f(\mathbf{x})$', {'claude_1': Y, 'claude_2': Y, 'claude_3': Y}),
    ]),
]

OUTCOME = []

# ---------- layout (inches) ----------
ROW, HEAD, GAP = 0.215, 0.27, 0.07
x_name, x_form, x0, dx = 0.08, 2.62, 4.05, 0.53
n_rows = sum(len(c) for _, c in MODULES) + len(OUTCOME)
H = 0.62 + n_rows * ROW + len(MODULES) * (HEAD + GAP) + 0.10
W = x0 + 6 * dx + 0.08
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); ax.invert_yaxis()
xs = {r: x0 + (i + .5) * dx for i, r in enumerate(RUNS)}

# column headers
y = 0.12
ax.text(xs['codex_2'], y, 'Codex', ha='center', va='top', color=BLUE, weight='bold', fontsize=8.6)
ax.text(xs['claude_2'], y, 'Claude Code', ha='center', va='top', color=ORANGE, weight='bold', fontsize=8.6)
for r in RUNS:
    ax.text(xs[r], 0.36, r, ha='center', va='top', fontsize=7.4, color=INK)
ax.plot([x0 + 3 * dx] * 2, [0.12, H - 0.05], color=LINE, lw=0.8)
y = 0.62


def cell(r, v, yy, text_color=None):
    if v is True:
        ax.plot(xs[r], yy, 'o', ms=6.2, color=COL[r], mec='white', mew=.6)
    else:
        ax.add_patch(FancyBboxPatch((xs[r] - 0.21, yy - 0.075), 0.42, 0.15, boxstyle='round,pad=0,rounding_size=0.04',
                                    fc=COL[r] if text_color is None else 'none', ec='none'))
        ax.text(xs[r], yy, v, ha='center', va='center', fontsize=6.7 if len(v) <= 6 else 5.2,
                color='white' if text_color is None else text_color)


for title, comps in MODULES:
    ax.add_patch(FancyBboxPatch((0.04, y), W - 0.08, HEAD, boxstyle='round,pad=0,rounding_size=0.04', fc=PANEL, ec='none'))
    ax.text(x_name, y + HEAD / 2, title, va='center', weight='bold', fontsize=8.2, color=INK)
    y += HEAD + 0.03
    for name, form, used in comps:
        yy = y + ROW / 2
        ax.text(x_name + 0.12, yy, name, va='center', fontsize=7.5, color=INK)
        ax.text(x_form, yy, form, va='center', fontsize=7.5, color=INK2)
        for r in RUNS:
            if r in used:
                cell(r, used[r], yy)
            else:
                ax.plot(xs[r], yy, 'o', ms=2.2, color=LINE)
        y += ROW
    y += GAP

Path('paper').mkdir(exist_ok=True)
fig.savefig('paper/fig_methods.pdf'); fig.savefig('results/fig_methods.png', dpi=200)
print('wrote paper/fig_methods.pdf', round(W, 2), round(H, 2))
