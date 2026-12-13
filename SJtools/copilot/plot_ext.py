# MODIFIED: new file. Figures for the pre-registered extensions A-C (LABNOTES.md, 12 Dec 18:48).
# Writes new files only: figures/ext_A_holdtime, ext_B_feedforward, ext_C_missing, ext_D_memorywipe (.png and .pdf).
# Usage: python -m SJtools.copilot.plot_ext
import glob, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'legend.fontsize': 6})   # sized for print

M = 'out_hit_rate_per_min'
GROUPS = ['easy', 'normal', 'narrow', 'harddr', 'hard', 'robust']
NAMES = {'normal': 'Baseline', 'narrow': 'Narrow DR', 'robust': 'Wide DR', 'hard': 'Hard fixed',
         'harddr': 'Hard DR', 'easy': 'Easy fixed', 'ff_normal': 'FF Baseline (no LSTM)', 'ff_hard': 'FF Hard (no LSTM)'}
COLORS = {'normal': 'purple', 'narrow': 'teal', 'robust': 'crimson', 'hard': 'darkorange', 'harddr': 'olive',
          'easy': 'royalblue', 'ff_normal': 'grey', 'ff_hard': 'saddlebrown'}

def load(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern)) if not f.endswith('_off.csv')])

def save(fig, name):
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(f'figures/{name}.{ext}', dpi=300)
    print('wrote figures/' + name)

def dots(ax, x, vals, color):
    """group mean bar with one dot per copilot"""
    ax.bar(x, vals.mean(), width=0.35, color=color, alpha=0.35)
    ax.scatter(np.full(len(vals), x) + np.linspace(-0.1, 0.1, len(vals)), vals, s=5, color=color, zorder=3)

grid = load('results/grid_*_s*.csv')
grid_off = pd.read_csv('results/grid_off.csv').set_index('noise_scale')[M]
grid['adv'] = grid[M] - grid.noise_scale.map(grid_off)

# ---------- A: hold time ----------
hold = load('results/hold05_*_s*.csv')
hoff = pd.read_csv('results/hold05_off.csv').set_index('noise_scale')[M]
hold['adv'] = hold[M] - hold.noise_scale.map(hoff)
hi = lambda df: df[df.noise_scale.isin([1.2, 1.5])].groupby(['label', 'train_seed'])['adv'].mean()
h20, h05 = hi(grid), hi(hold)
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw={'width_ratios': [1, 2.2]})
lv = [1.0, 1.2, 1.5]
axes[0].plot(lv, grid_off.loc[lv], 'k--o', ms=3, lw=1, label='hold 2.0 s')
axes[0].plot(lv, hoff.loc[lv], 'k-s', ms=3, lw=1, label='hold 0.5 s')
axes[0].set(title='No copilot', xlabel='Noise scale', ylabel='Hit rate (targets/min)'); axes[0].legend()
for i, g in enumerate(GROUPS):
    dots(axes[1], i - 0.2, h20.loc[g].values, COLORS[g])
    dots(axes[1], i + 0.2, h05.loc[g].values, COLORS[g])
axes[1].axhline(0, color='grey', ls=':', lw=0.8)
axes[1].set_xticks(range(len(GROUPS))); axes[1].set_xticklabels([NAMES[g] for g in GROUPS])
axes[1].set(title='High-noise advantage (x1.2, x1.5): left bar hold 2.0 s, right bar hold 0.5 s',
            ylabel='Advantage (targets/min)')
save(fig, 'ext_A_holdtime')

# ---------- B: feedforward ----------
FB = ['normal', 'hard', 'ff_normal', 'ff_hard']
curve = load('results/curve_*.csv')
curve['step'] = curve.model_path.apply(lambda p: int(m.group(1)) if (m := re.search(r'ckpt_(\d+)_steps', p)) else 1200128)
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
for g in FB:
    sub = grid[grid.label == g].groupby('noise_scale')['adv']
    m, se = sub.mean(), sub.sem()
    ls = '--' if g.startswith('ff') else '-'
    axes[0].errorbar(m.index, m, yerr=se, ls=ls, marker='o', ms=2.5, capsize=2, lw=1, color=COLORS[g], label=NAMES[g])
    hb = grid[(grid.label == g) & grid.noise_scale.between(1.2, 1.5)].groupby('train_seed')['adv'].mean()
    dots(axes[1], FB.index(g), hb.values, COLORS[g])
    c = curve[curve.label == g].groupby('step')['out_success_pct']
    axes[2].plot(c.mean().index / 1e6, c.mean(), ls=ls, lw=1, color=COLORS[g])
    axes[2].fill_between(c.mean().index / 1e6, c.mean() - c.sem(), c.mean() + c.sem(), color=COLORS[g], alpha=0.2, lw=0)
axes[0].axhline(0, color='grey', ls=':', lw=0.8); axes[0].axvspan(1.15, 1.55, color='grey', alpha=0.12)
axes[0].set(title='Advantage vs noise (mean +- SEM, n=8)', xlabel='Noise scale', ylabel='Advantage (targets/min)')
axes[0].legend()
axes[1].set_xticks(range(4)); axes[1].set_xticklabels(['LSTM\nBaseline', 'LSTM\nHard', 'FF\nBaseline', 'FF\nHard'])
axes[1].set(title='High-noise advantage (x1.2-x1.5)', ylabel='Advantage (targets/min)')
axes[2].set(title='Learning curve (noise x1)', xlabel='Training steps (millions)', ylabel='Success (%)')
save(fig, 'ext_B_feedforward')

# ---------- C: missing targets ----------
miss = load('results/missing_*_s*.csv')
moff = pd.read_csv('results/missing_off.csv').set_index(['n_missing', 'noise_scale'])[M]
miss['adv'] = miss[M] - [moff[(k, n)] for k, n in zip(miss.n_missing, miss.noise_scale)]
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=False)
for ax, n in zip(axes, [1.0, 1.5]):
    for g in GROUPS:
        s = miss[(miss.label == g) & (miss.noise_scale == n)].groupby('n_missing')['adv']
        ax.errorbar(s.mean().index, s.mean(), yerr=s.sem(), marker='o', ms=2.5, capsize=2, lw=1, color=COLORS[g], label=NAMES[g])
    ax.axhline(0, color='grey', ls=':', lw=0.8)
    ax.set(title=f'Noise x{n:g}', xlabel='Targets removed (k of 7 distractors)', ylabel='Advantage (targets/min)', xticks=[0, 2, 4])
axes[0].legend()
save(fig, 'ext_C_missing')

# ---------- D: memory wipe (added 13 Dec) ----------
wipe = load('results/wipe_*_s*.csv')
wipe['adv'] = wipe[M] - wipe.noise_scale.map(grid_off)
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw={'width_ratios': [1.3, 2]})
for g in ['normal', 'hard']:
    for df, ls, tag in [(grid, '-', 'intact'), (wipe, ':', 'memory wiped')]:
        s = df[(df.label == g) & df.noise_scale.between(1.0, 1.5)].groupby('noise_scale')['adv']
        axes[0].errorbar(s.mean().index, s.mean(), yerr=s.sem(), ls=ls, marker='o', ms=2.5, capsize=2, lw=1,
                         color=COLORS[g], label=f'{NAMES[g]}, {tag}')
for g in ['ff_normal', 'ff_hard']:
    s = grid[(grid.label == g) & grid.noise_scale.between(1.0, 1.5)].groupby('noise_scale')['adv']
    axes[0].plot(s.mean().index, s.mean(), '--', lw=1, color=COLORS[g], label=NAMES[g])
axes[0].axhline(0, color='grey', ls=':', lw=0.8)
axes[0].set(title='Advantage vs noise (mean +- SEM, n=8)', xlabel='Noise scale', ylabel='Advantage (targets/min)')
axes[0].legend(fontsize=5)
hiw = lambda df: df[df.noise_scale.between(1.2, 1.5)].groupby(['label', 'train_seed'])['adv'].mean()
hi_i, hi_w = hiw(grid), hiw(wipe)
for i, g in enumerate(GROUPS):
    dots(axes[1], i - 0.2, hi_i.loc[g].values, COLORS[g])
    dots(axes[1], i + 0.2, hi_w.loc[g].values, COLORS[g])
axes[1].axhline(0, color='grey', ls=':', lw=0.8)
axes[1].set_xticks(range(len(GROUPS))); axes[1].set_xticklabels([NAMES[g] for g in GROUPS])
axes[1].set(title='High-noise adv. (x1.2-1.5): left intact, right wiped', ylabel='Advantage (targets/min)')
save(fig, 'ext_D_memorywipe')
