# MODIFIED: new file. Copilot performance vs surrogate noise or delay (paper Figs 2 and 3).
# Usage: python -m SJtools.copilot.plot_grid noise    (or: delay)
import sys, glob
import pandas as pd
import matplotlib.pyplot as plt

# 1. which grid to plot, group names, colours and markers
kind = sys.argv[1] if len(sys.argv) > 1 else 'noise'
prefix, col = {'noise': ('grid', 'noise_scale'), 'delay': ('delay', 'delay_scale')}[kind]
NAMES = {'normal': 'Baseline', 'narrow': 'Narrow DR (0.5-1.5)', 'robust': 'Wide DR (0.5-2.5)'}
COLORS = {'normal': 'purple', 'narrow': 'teal', 'robust': 'crimson'}
MARKERS = {'normal': 'o', 'narrow': 's', 'robust': '^'}

# 2. read the copilot exams and the no-copilot control; advantage = copilot minus no copilot
on = pd.concat([pd.read_csv(f) for f in glob.glob(f'results/{prefix}_*_s*.csv')])
off = pd.read_csv(f'results/{prefix}_off.csv').set_index(col).sort_index()
M = 'out_hit_rate_per_min'
on['adv'] = on[M] - on[col].map(off[M])

# 3. three panels, mean +- SEM across seeds
panels = [(M, 'Hit rate (targets/min)'),
          ('adv', 'Advantage over no copilot (targets/min)'),
          ('out_charge_share_pct', 'Charge on true target (%)')]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for label in ['normal', 'narrow', 'robust']:
    sub = on[on.label == label]; g = sub.groupby(col)
    for ax, (c, title) in zip(axes, panels):
        m, se = g[c].mean(), g[c].sem()
        ax.errorbar(m.index, m, yerr=se, marker=MARKERS[label], ms=4, capsize=3, color=COLORS[label],
                    label=f'{NAMES[label]} (n={sub.train_seed.nunique()})')
axes[0].plot(off.index, off[M], 'k--', marker='s', ms=4, label='No copilot')
axes[1].axhline(0, color='grey', ls=':')
if kind == 'noise':
    axes[1].axvspan(1.15, 1.55, color='grey', alpha=0.12)   # pre-registered H2 test range (x1.2 to x1.5)
axes[2].axhline(100 / 9, color='grey', ls=':')   # chance: charge spread evenly over 9 targets
for ax, (c, title) in zip(axes, panels):
    ax.set_title(title, fontsize=10); ax.set_xlabel(f'Surrogate {kind} scale')
axes[0].legend(fontsize=8)
for i, ax in enumerate(axes):
    ax.text(-0.12, 1.05, 'abc'[i], transform=ax.transAxes, fontsize=12, fontweight='bold')

# 4. save the figure and print the numbers for the results section
plt.tight_layout()
plt.savefig(f'figures/{kind}_grid.png', dpi=300)
cols = [M, 'adv', 'out_charge_share_pct', 'out_success_pct']
print(on.groupby(['label', col])[cols].agg(['mean', 'sem']).round(2).to_string())
print(off[[M, 'out_success_pct']].round(2))