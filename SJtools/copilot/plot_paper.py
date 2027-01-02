# MODIFIED: new file. Final figures for the coursework paper (Framing 1, COURSEWORK_PLAN.md).
# Reads only existing results/*.csv; writes new files only: figures/paper_fig1..5 (.pdf vector, .png preview).
# Every number is computed here from the result files, with the same definitions as stats.py / stats_ext.py:
#   advantage = copilot outward hit rate - no-copilot outward hit rate at the same setting and test seed (targets/min);
#   high-noise advantage = mean over noise x1.2-x1.5 (A uses ×1.2 and ×1.5, the levels it was run at).
# Usage (from the repository root): python SJtools/copilot/plot_paper.py
import glob, re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from SJtools.copilot.control import advantage, off as control_off  # MODIFIED 25 Dec: control matched by test seed

# ---------- style: IEEE two-column (column 3.5 in, page 7.16 in), text 9 pt, vector fonts ----------
COL, PAGE = 3.5, 7.16
mpl.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,  # MODIFIED 1 Jan: was 8 and 7
    'legend.fontsize': 8, 'font.family': 'sans-serif', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.2, 'lines.markersize': 3.5,
    'errorbar.capsize': 1.5, 'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})

# One fixed colour and marker per training condition, the same in every figure.
# Colours: first six slots of a categorical palette checked for colour-blind separation (all checks pass);
# several are light on white, so each group also has its own marker (identity never by colour alone).
ORDER = ['normal', 'hard', 'narrow', 'harddr', 'robust', 'easy']      # order in legends
NAMES = {'normal': 'Baseline (×1)', 'hard': 'Hard fixed (×1.3)', 'narrow': 'Narrow DR (0.5-1.5)',
         'harddr': 'Hard DR (0.8-1.8)', 'robust': 'Wide DR (0.5-2.5)', 'easy': 'Easy fixed (×0.75)'}
SHORT = {'normal': 'Baseline', 'hard': 'Hard', 'narrow': 'Narrow DR', 'harddr': 'Hard DR',
         'robust': 'Wide DR', 'easy': 'Easy'}
COLORS = {'normal': '#257de0', 'hard': '#f47230', 'narrow': '#00b894', 'harddr': '#f2a600',
          'robust': '#ee7fac', 'easy': '#008a17'}
MARKERS = {'normal': 'o', 'hard': 'D', 'narrow': 's', 'harddr': 'v', 'robust': '^', 'easy': 'P'}
TRAIN_NOISE = {'easy': 0.75, 'normal': 1.0, 'narrow': 1.0, 'hard': 1.3, 'harddr': 1.3, 'robust': 1.5}
DR = {'narrow', 'harddr', 'robust'}
INK, GRID = '#333333', '#bbbbbb'
M = 'out_hit_rate_per_min'
HIGH = [1.2, 1.3, 1.4, 1.5]


def load(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern)) if not f.endswith('_off.csv')])


def zero(ax):
    ax.axhline(0, color=GRID, lw=0.6, ls=(0, (2, 2)), zorder=0)


def letter(ax, i, dx=-0.16):
    ax.text(dx - 0.08, 1.07, '(' + 'abcdef'[i] + ')', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')


def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(f'figures/{name}.{ext}', dpi=300)
    plt.close(fig)
    print('wrote figures/' + name)


rng = np.random.default_rng(0)
def boot_ci(v, n=10000):
    """mean and bootstrap 95% CI over copilots (10,000 resamples, fixed seed, as in stats.py)"""
    v = np.asarray(v)
    b = rng.choice(v, (n, len(v))).mean(axis=1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def line(ax, s, g, ls='-', mfc=None, label=None, alpha=1.0):
    """mean +- SEM across the 8 copilots of one group; s is a Series indexed by x with one value per copilot"""
    gr = s.groupby(level=0)
    m, se = gr.mean(), gr.sem()
    ax.errorbar(m.index, m, yerr=se, color=COLORS[g], marker=MARKERS[g], ls=ls, mfc=mfc or COLORS[g],
                mec=COLORS[g], label=label, alpha=alpha)


# ---------- shared data ----------
grid = load('results/grid_*_s*.csv')
grid_off = control_off()                 # MODIFIED 25 Dec: 8 test seeds (rows) x noise levels
grid['adv'] = advantage(grid)
per = lambda df, col='noise_scale': df.set_index(col)['adv']

def high_adv(df, levels=HIGH):
    return df[df.noise_scale.isin(levels)].groupby(['label', 'train_seed'])['adv'].mean()

# ====================== Fig 1: learning curves (reproduction) ======================
curve = load('results/curve_*.csv')
curve['step'] = curve.model_path.apply(lambda p: int(m.group(1)) if (m := re.search(r'ckpt_(\d+)_steps', p)) else 1200128)
panels = [('out_success_pct', 'Success (%)'), (M, 'Hit rate (targets/min)'), ('out_charge_share_pct', 'Charge on goal (%)')]
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.3))
for g in ORDER:
    sub = curve[curve.label == g].groupby('step')
    for ax, (c, _) in zip(axes, panels):
        m, se = sub[c].mean(), sub[c].sem()
        ax.plot(m.index / 1e6, m, color=COLORS[g], lw=1, label=NAMES[g])
        ax.fill_between(m.index / 1e6, m - se, m + se, color=COLORS[g], alpha=0.18, lw=0)
for i, (ax, (_, t)) in enumerate(zip(axes, panels)):
    ax.set(xlabel='Training steps (millions)', ylabel=t); letter(ax, i, -0.2)
axes[2].axhline(100 / 9, color=GRID, lw=0.6, ls=(0, (2, 2)))
axes[2].text(1.2, 100 / 9 + 0.6, 'chance (1/9)', ha='right', fontsize=8, color=INK)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=6,
           handlelength=1.5, columnspacing=1.2)
fig.tight_layout()
save(fig, 'paper_fig1_learning')

# ====================== Fig 2: noise and delay grids ======================
delay = load('results/delay_*_s*.csv')
delay['adv'] = advantage(delay)
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.35))
for g in ORDER:
    sub = grid[grid.label == g]
    line(axes[0], sub.set_index('noise_scale')[M], g, label=NAMES[g])
    line(axes[1], per(sub), g)
    line(axes[2], per(delay[delay.label == g], 'delay_scale'), g)
axes[0].errorbar(grid_off.columns, grid_off.mean(), yerr=grid_off.sem(), color=INK, ls='--', marker='x', label='No copilot')
for ax in axes[1:]:
    zero(ax)
axes[1].axvspan(1.15, 1.55, color='#eeeeee', zorder=-1, lw=0)
axes[1].text(1.62, axes[1].get_ylim()[1] - 0.02, 'band: ×1.2-1.5', ha='left', va='top', fontsize=8, color=INK)
axes[0].set(xlabel='User noise scale', ylabel='Hit rate (targets/min)')
axes[1].set(xlabel='User noise scale', ylabel='Advantage (targets/min)')
axes[2].set(xlabel='User delay scale (noise ×1)', ylabel='Advantage (targets/min)')
for i, ax in enumerate(axes):
    letter(ax, i, -0.2)
# MODIFIED: legend in 2 rows (was ncol=7, which made the saved figure 8.0 in wide, wider than the IEEE page)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=4,
           handlelength=1.8, columnspacing=1.0)
fig.tight_layout()
save(fig, 'paper_fig2_grids')

# ====================== Fig 3: summary, advantage vs training noise (one column) ======================
hi = high_adv(grid)
x1 = grid[grid.noise_scale == 1.0].groupby(['label', 'train_seed'])['adv'].first()
fig, axes = plt.subplots(1, 2, figsize=(COL, 2.3), sharex=True)
print('\nFig 3: mean advantage [bootstrap 95% CI], n=8 copilots per group')
for ax, s, t in [(axes[0], hi, 'High noise (×1.2-1.5)'), (axes[1], x1, 'Standard user (×1)')]:
    for g in ORDER:
        m, lo, up = boot_ci(s.loc[g].values)
        x = TRAIN_NOISE[g] + (0.035 if g in DR else 0)        # shift DR so it does not hide the fixed group
        ax.errorbar(x, m, yerr=[[m - lo], [up - m]], fmt=MARKERS[g], color=COLORS[g], ms=4, capsize=2, lw=1,
                    mfc='white' if g in DR else COLORS[g], label=NAMES[g])
        print(f'  {t:22s} {NAMES[g]:22s} {m:6.3f} [{lo:6.3f}, {up:6.3f}]')
    zero(ax); ax.set_title(t); ax.set_xticks([0.75, 1.0, 1.3, 1.5]); ax.set_xticklabels(['.75', '1', '1.3', '1.5']); ax.set_xlabel('Mean training noise')
axes[0].set_ylabel('Advantage (targets/min)')
letter(axes[0], 0, -0.34); letter(axes[1], 1, -0.22)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=2,
           handlelength=1.2, columnspacing=1.0)
fig.tight_layout()
save(fig, 'paper_fig3_summary')

# ====================== Fig 4: what the copilot relies on (B: feedforward, D: memory wiped) ======================
wipe = load('results/wipe_*_s*.csv')
wipe['adv'] = advantage(wipe)
LV = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.35), gridspec_kw={'width_ratios': [1, 1, 1.15]})
for ax, g in zip(axes[:2], ['normal', 'hard']):
    sel = lambda df, lab: per(df[(df.label == lab) & df.noise_scale.isin(LV)])
    line(ax, sel(grid, g), g, label='LSTM, intact')
    line(ax, sel(grid, 'ff_' + g), g, ls='--', mfc='white', label='Feedforward (no memory)')
    line(ax, sel(wipe, g), g, ls=':', mfc='none', label='LSTM, memory wiped', alpha=0.9)
    zero(ax); ax.set(title=NAMES[g], xlabel='User noise scale', ylabel='Advantage (targets/min)')
hw = high_adv(wipe)
cats = [('LSTM', hi), ('FF', hi), ('wiped', hw)]
xt, xl = [], []
for j, g in enumerate(['normal', 'hard']):
    for k, (lab, src) in enumerate(cats):
        key = g if lab != 'FF' else 'ff_' + g
        v = src.loc[key].values
        x = j * 3.6 + k
        m, lo, up = boot_ci(v)
        filled = {'LSTM': COLORS[g], 'FF': 'white', 'wiped': 'none'}[lab]
        axes[2].scatter(x + np.linspace(-0.18, 0.18, len(v)), v, s=6, color=COLORS[g], alpha=0.45, lw=0, zorder=2)
        axes[2].errorbar(x + 0.32, m, yerr=[[m - lo], [up - m]], fmt=MARKERS[g], color=COLORS[g], mfc=filled,
                         ms=4, capsize=2, lw=1, zorder=3)
        xt.append(x); xl.append(lab)
    axes[2].text(j * 3.6 + 1, 0.97, SHORT[g], transform=axes[2].get_xaxis_transform(), ha='center', va='top',
                 fontsize=7.5, color=INK)
zero(axes[2])
axes[2].set_xticks(xt); axes[2].set_xticklabels(xl)
axes[2].set(ylabel='Advantage (targets/min)', title='High noise (mean of ×1.2-1.5)')
axes[2].set_ylim(top=2.95)
from matplotlib.lines import Line2D   # one legend for line styles, drawn in neutral ink
proxy = [Line2D([], [], color=INK, ls='-', marker='o', label='LSTM, intact'),
         Line2D([], [], color=INK, ls='--', marker='o', mfc='white', label='Feedforward, no memory (FF)'),
         Line2D([], [], color=INK, ls=':', marker='o', mfc='none', label='LSTM, memory wiped')]
fig.legend(handles=proxy, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, handlelength=2.4)
for i, ax in enumerate(axes):
    letter(ax, i, -0.2)
fig.tight_layout()
save(fig, 'paper_fig4_memory')

# ====================== Fig 5: robustness checks (A: hold time, C: missing targets) ======================
hold = load('results/hold05_*_s*.csv')
hold['adv'] = advantage(hold, 0.5)
h20, h05 = high_adv(grid, [1.2, 1.5]), high_adv(hold, [1.2, 1.5])
miss = load('results/missing_*_s*.csv')
miss['adv'] = advantage(miss)
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.7), gridspec_kw={'width_ratios': [1.25, 1, 1]})
for i, g in enumerate(ORDER):
    for k, (src, mfc) in enumerate([(h20, COLORS[g]), (h05, 'white')]):
        m, lo, up = boot_ci(src.loc[g].values)
        axes[0].errorbar(i + (k - 0.5) * 0.36, m, yerr=[[m - lo], [up - m]], fmt=MARKERS[g], color=COLORS[g],
                         mfc=mfc, ms=4, capsize=2, lw=1)
axes[0].set_xticks(range(len(ORDER)))
axes[0].set_xticklabels([SHORT[g] for g in ORDER], rotation=30, ha='right', rotation_mode='anchor')
axes[0].set(ylabel='Advantage (targets/min)', xlabel='Mean of noise ×1.2 and ×1.5',
            title='Hold 2.0 s (filled), 0.5 s (open)')
zero(axes[0])
for ax, n in zip(axes[1:], [1.0, 1.5]):
    for g in ORDER:
        line(ax, per(miss[(miss.label == g) & (miss.noise_scale == n)], 'n_missing'), g, label=NAMES[g])
    zero(ax); ax.set(title=f'Missing targets, noise ×{n:g}', xlabel='Distractor targets removed',
                     ylabel='Advantage (targets/min)', xticks=[0, 2, 4])
for i, ax in enumerate(axes):
    letter(ax, i, -0.2)
fig.legend(*axes[1].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=6,
           handlelength=1.8, columnspacing=1.0)
fig.tight_layout()
save(fig, 'paper_fig5_checks')
