# MODIFIED: new file. Copilot performance vs surrogate noise or delay (paper Figs 2 and 3).
# Usage: python -m SJtools.copilot.plot_grid noise    (or: delay)
import sys, glob
import pandas as pd
from SJtools.copilot.control import advantage, off as control_off  # MODIFIED 25 Dec
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'legend.fontsize': 6})   # sized for print

# 1. which grid to plot, group names, colours and markers
kind = sys.argv[1] if len(sys.argv) > 1 else 'noise'
groups = sys.argv[2:] or ['normal', 'narrow', 'robust']          # which copilots to draw
tag = '' if groups == ['normal', 'narrow', 'robust'] else '_followup'
prefix, col = {'noise': ('grid', 'noise_scale'), 'delay': ('delay', 'delay_scale')}[kind]
NAMES = {'normal': 'Baseline', 'narrow': 'Narrow DR (0.5-1.5)', 'robust': 'Wide DR (0.5-2.5)',
         'hard': 'Hard fixed (x1.3)', 'harddr': 'Hard DR (0.8-1.8)', 'easy': 'Easy fixed (x0.75)'}
COLORS = {'normal': 'purple', 'narrow': 'teal', 'robust': 'crimson',
          'hard': 'darkorange', 'harddr': 'olive', 'easy': 'royalblue'}
MARKERS = {'normal': 'o', 'narrow': 's', 'robust': '^', 'hard': 'D', 'harddr': 'v', 'easy': 'P'}

# 2. read the copilot exams and the no-copilot control; advantage = copilot minus no copilot
on = pd.concat([pd.read_csv(f) for f in glob.glob(f'results/{prefix}_*_s*.csv')])
off = pd.DataFrame({c: control_off(c, over=col).mean() for c in ['out_hit_rate_per_min', 'out_success_pct']})  # mean over 8 test seeds
M = 'out_hit_rate_per_min'
on['adv'] = advantage(on)

# 3. three panels, mean +- SEM across seeds, drawn at full IEEE page width (7.16 inches)
panels = [(M, 'Hit rate (targets/min)'),
          ('adv', 'Advantage (targets/min)'),
          ('out_charge_share_pct', 'Charge on true target (%)')]
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
for label in groups:
    sub = on[on.label == label]; g = sub.groupby(col)
    if sub.empty: continue
    for ax, (c, title) in zip(axes, panels):
        m, se = g[c].mean(), g[c].sem()
        ax.errorbar(m.index, m, yerr=se, marker=MARKERS[label], ms=3, capsize=2, lw=1, color=COLORS[label],
                    label=f'{NAMES[label]} (n={sub.train_seed.nunique()})')
axes[0].plot(off.index, off[M], 'k--', marker='s', ms=3, lw=1, label='No copilot')
axes[1].axhline(0, color='grey', ls=':', lw=0.8)
if kind == 'noise':
    axes[1].axvspan(1.15, 1.55, color='grey', alpha=0.12)   # pre-registered H2 test range (x1.2 to x1.5)
axes[2].axhline(100 / 9, color='grey', ls=':', lw=0.8)      # chance: charge spread evenly over 9 targets
for ax, (c, title) in zip(axes, panels):
    ax.set_title(title); ax.set_xlabel(f'Surrogate {kind} scale')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=len(groups) + 1, frameon=False)
for i, ax in enumerate(axes):
    ax.text(-0.2, 1.06, 'abc'[i], transform=ax.transAxes, fontsize=9, fontweight='bold')

# 4. save as PNG (to view) and PDF (vector, for the paper), and print the numbers
plt.tight_layout(rect=(0, 0.1, 1, 1))   # leave room at the bottom for the legend
plt.savefig(f'figures/{kind}_grid{tag}.png', dpi=300)
plt.savefig(f'figures/{kind}_grid{tag}.pdf')
cols = [M, 'adv', 'out_charge_share_pct', 'out_success_pct']
print(on.groupby(['label', col])[cols].agg(['mean', 'sem']).round(2).to_string())
print(off[[M, 'out_success_pct']].round(2))
