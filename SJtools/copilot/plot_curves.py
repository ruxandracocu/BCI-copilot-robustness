# MODIFIED: new file. Learning curves from the checkpoint exams.
import glob, re
import pandas as pd
import matplotlib.pyplot as plt

# 1. read every curve CSV into one table
df = pd.concat([pd.read_csv(f) for f in glob.glob('results/curve_*.csv')])

# 2. work out the training step from the file name
def step(path):
    m = re.search(r'ckpt_(\d+)_steps', path)
    return int(m.group(1)) if m else 1200128   # last_model = end of training
df['step'] = df['model_path'].apply(step)

# 3. one panel per metric, mean across seeds with a +-1 SD band
metrics = [('out_success_pct', 'Success (%)'),
           ('out_mean_hit_time_s', 'Hit time (s)'),
           ('out_hit_rate_per_min', 'Hit rate (per min)'),
           ('out_goal_infer_pct', 'Goal inference (%)')]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
for label, grp in df.groupby('label'):
    g = grp.groupby('step')
    for ax, (col, name) in zip(axes, metrics):
        m, s = g[col].mean(), g[col].std()
        ax.plot(m.index, m, label=f'{label} (n={grp.train_seed.nunique()})')
        ax.fill_between(m.index, m - s, m + s, alpha=0.2)
        ax.set_xlabel('Training steps'); ax.set_title(name)
axes[0].legend()

# 4. save the figure and print the final numbers
plt.tight_layout()
plt.savefig('figures/learning_curves.png', dpi=200)
print(df[df.step == 1200128].groupby('label')[[c for c, _ in metrics]].agg(['mean', 'std']).round(2).T)