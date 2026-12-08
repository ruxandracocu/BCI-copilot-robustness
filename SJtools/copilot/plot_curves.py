# MODIFIED: new file. Learning curves from the checkpoint exams (paper Fig 1; compare Lee Ext. Data Fig. 5).
import glob, re
import pandas as pd
import matplotlib.pyplot as plt
import sys

plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'legend.fontsize': 6})   # sized for print
groups = sys.argv[1:] or ['normal', 'narrow', 'robust']          # which copilots to draw
tag = '' if groups == ['normal', 'narrow', 'robust'] else '_followup'
NAMES = {'normal': 'Baseline', 'narrow': 'Narrow DR (0.5-1.5)', 'robust': 'Wide DR (0.5-2.5)',
         'hard': 'Hard fixed (x1.3)', 'harddr': 'Hard DR (0.8-1.8)', 'easy': 'Easy fixed (x0.75)'}
COLORS = {'normal': 'purple', 'narrow': 'teal', 'robust': 'crimson',
          'hard': 'darkorange', 'harddr': 'olive', 'easy': 'royalblue'}

# 1. read every learning-curve exam; the training step comes from the checkpoint file name
df = pd.concat([pd.read_csv(f) for f in glob.glob('results/curve_*.csv')])
def step(path):
    m = re.search(r'ckpt_(\d+)_steps', path)
    return int(m.group(1)) if m else 1200128   # last_model = end of training
df['step'] = df['model_path'].apply(step)

# 2. 2 x 2 panels, mean +- SEM band across seeds (as in Lee's figure), full IEEE page width
panels = [('out_success_pct', 'Success (%)'), ('out_mean_hit_time_s', 'Hit time (s)'),
          ('out_hit_rate_per_min', 'Hit rate (targets/min)'), ('out_charge_share_pct', 'Charge on true target (%)')]
fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.2)); axes = axes.ravel()
for label in groups:
    sub = df[df.label == label]; g = sub.groupby('step')
    if sub.empty: continue
    for ax, (c, title) in zip(axes, panels):
        m, se = g[c].mean(), g[c].sem()
        ax.plot(m.index / 1e6, m, lw=1, color=COLORS[label], label=f'{NAMES[label]} (n={sub.train_seed.nunique()})')
        ax.fill_between(m.index / 1e6, m - se, m + se, color=COLORS[label], alpha=0.2, lw=0)
        ax.set_title(title); ax.set_xlabel('Training steps (millions)')
axes[3].axhline(100 / 9, color='grey', ls=':', lw=0.8)
axes[0].legend()
for i, ax in enumerate(axes):
    ax.text(-0.12, 1.06, 'abcd'[i], transform=ax.transAxes, fontsize=9, fontweight='bold')

# 3. save as PNG and PDF, and print the final-model numbers
plt.tight_layout()
plt.savefig(f'figures/learning_curves{tag}.png', dpi=300)
plt.savefig(f'figures/learning_curves{tag}.pdf')
plt.savefig(f'../learning_curves{tag}.pdf')   # copy in the main coursework folder, for writing the paper
final = df[df.step == 1200128]
print(final.groupby('label')[[c for c, _ in panels]].agg(['mean', 'sem']).round(2).T.to_string())