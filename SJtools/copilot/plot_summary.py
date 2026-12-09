# MODIFIED: new file. Summary figure: copilot advantage vs the average noise of its training user.
# Usage: python -m SJtools.copilot.plot_summary
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'legend.fontsize': 6})   # sized for print

# 1. each group: average training noise, DR or fixed, name and colour (same as the other figures)
GROUPS = {'easy':   (0.75, False, 'Easy fixed (x0.75)',  'royalblue'),
          'normal': (1.0,  False, 'Baseline',            'purple'),
          'narrow': (1.0,  True,  'Narrow DR (0.5-1.5)', 'teal'),
          'hard':   (1.3,  False, 'Hard fixed (x1.3)',   'darkorange'),
          'harddr': (1.3,  True,  'Hard DR (0.8-1.8)',   'olive'),
          'robust': (1.5,  True,  'Wide DR (0.5-2.5)',   'crimson')}

# 2. one number per copilot, defined exactly as in stats.py
M = 'out_hit_rate_per_min'
on = pd.concat([pd.read_csv(f) for f in glob.glob('results/grid_*_s*.csv')])
off = pd.read_csv('results/grid_off.csv').set_index('noise_scale')[M]
on['adv'] = on[M] - on['noise_scale'].map(off)
high = on[on.noise_scale.isin([1.2, 1.3, 1.4, 1.5])].groupby(['label', 'train_seed'])['adv'].mean()
x1 = on[on.noise_scale == 1.0].groupby(['label', 'train_seed'])['adv'].first()

# 3. group mean with a bootstrap 95% CI over the 8 seeds (10,000 resamples, fixed seed)
rng = np.random.default_rng(0)
def mean_ci(v):
    boot = rng.choice(v, (10000, len(v))).mean(axis=1)
    return v.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)

# 4. two panels: robustness (high-noise advantage) and cost for Lee's user (advantage at x1)
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.6), sharex=True)
for ax, (s, title) in zip(axes, [(high, 'High noise (x1.2 to x1.5)'), (x1, 'Standard user (x1)')]):
    for g, (noise, dr, name, color) in GROUPS.items():
        if g not in s.index.get_level_values(0): continue
        m, lo, hi = mean_ci(s.loc[g].values)
        x = noise + (0.03 if dr else 0)      # small shift so DR and fixed at the same noise don't overlap
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='s' if dr else 'o', ms=4, capsize=2, lw=1,
                    color=color, mfc='white' if dr else color, label=name)
        print(f'{title:28s} {name:22s} {m:6.2f} [{lo:5.2f}, {hi:5.2f}]')
    ax.axhline(0, color='grey', ls=':', lw=0.8)
    ax.set_title(title); ax.set_xlabel('Mean training noise')
    ax.set_xticks([0.75, 1.0, 1.3, 1.5])
axes[0].set_ylabel('Advantage (targets/min)')
for i, ax in enumerate(axes):
    ax.text(-0.32, 1.12, 'ab'[i], transform=ax.transAxes, fontsize=9, fontweight='bold')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)

# 5. save as PNG and PDF (one IEEE column wide)
plt.tight_layout(rect=(0, 0.16, 1, 1))   # leave room at the bottom for the legend
plt.savefig('figures/summary.png', dpi=300)
plt.savefig('figures/summary.pdf')
plt.savefig('../summary.pdf')           # copy in the main coursework folder, for writing the paper
