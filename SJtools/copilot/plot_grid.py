# MODIFIED: new file. Robustness grid: copilot advantage vs surrogate noise.
import glob
import pandas as pd
import matplotlib.pyplot as plt

# 1. read the copilot exams and the no-copilot control
on = pd.concat([pd.read_csv(f) for f in glob.glob('results/grid_*_s*.csv')])
off = pd.read_csv('results/grid_off.csv').set_index('noise_scale').sort_index()

# 2. advantage over no copilot, and how much of the x1 advantage is kept
M = 'out_hit_rate_per_min'
on['adv'] = on[M] - on['noise_scale'].map(off[M])
base = on[on.noise_scale == 1][['label', 'train_seed', 'adv']].rename(columns={'adv': 'adv1'})
on = on.merge(base, on=['label', 'train_seed'])
on['retained_pct'] = 100 * on['adv'] / on['adv1']

# 3. three panels: hit rate, advantage, retained advantage
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for label, grp in on.groupby('label'):
    g = grp.groupby('noise_scale')
    for ax, col in zip(axes, [M, 'adv', 'retained_pct']):
        m, s = g[col].mean(), g[col].std()
        ax.errorbar(m.index, m, yerr=s, marker='o', capsize=3, label=f'{label} copilot')
axes[0].plot(off.index, off[M], 'k--', marker='s', label='no copilot')
axes[1].axhline(0, color='grey', ls=':')
axes[2].axhline(50, color='grey', ls=':')   # H1 threshold
for ax, t in zip(axes, ['Hit rate (per min)', 'Advantage over no copilot', 'Advantage retained (%)']):
    ax.set_title(t); ax.set_xlabel('Surrogate noise scale')
axes[0].legend()

# 4. save and print the numbers
plt.tight_layout()
plt.savefig('figures/robustness_grid.png', dpi=200)
cols = [M, 'adv', 'retained_pct', 'out_success_pct', 'out_goal_infer_pct']
print(on.groupby(['label', 'noise_scale'])[cols].mean().round(2))
print(off[[M, 'out_success_pct']].round(2))