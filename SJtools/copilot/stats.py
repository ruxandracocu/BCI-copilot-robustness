# MODIFIED: new file. Statistical tests from the analysis plan (4 Dec) and the follow-up plan (6 Dec).
# Usage: python -m SJtools.copilot.stats
import glob, itertools
import numpy as np
import pandas as pd
from SJtools.copilot.control import advantage  # MODIFIED 25 Dec: control matched by test seed

HIGH = [1.2, 1.3, 1.4, 1.5]          # pre-registered high-noise test range
M = 'out_hit_rate_per_min'
rng = np.random.default_rng(0)       # fixed seed: the bootstrap gives the same numbers every run

# 1. advantage over no copilot, for every copilot at every noise level
on = pd.concat([pd.read_csv(f) for f in glob.glob('results/grid_*_s*.csv')])
on['adv'] = advantage(on)  # MODIFIED 25 Dec (was: one shared control run, results/grid_off.csv)

# 2. one number per copilot: mean advantage over the high-noise range, and the advantage at x1 and x2
per_seed = pd.DataFrame({
    'high': on[on.noise_scale.isin(HIGH)].groupby(['label', 'train_seed'])['adv'].mean(),
    'x1':   on[on.noise_scale == 1.0].groupby(['label', 'train_seed'])['adv'].first(),
    'x2':   on[on.noise_scale == 2.0].groupby(['label', 'train_seed'])['adv'].first()})
print(per_seed.round(3).to_string(), '\n')

# 3. paired comparison A - B on the high-noise advantage, matched by seed
def paired(a, b):
    d = (per_seed.loc[a, 'high'] - per_seed.loc[b, 'high']).dropna().values
    boot = rng.choice(d, (10000, len(d))).mean(axis=1)                        # bootstrap resamples
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))         # every +/- combination
    p = np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)    # exact permutation p-value
    return dict(n=len(d), mean_diff=d.mean(),
                ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                cohens_dz=d.mean() / d.std(ddof=1), p_perm=p)
def unpaired(a, b):
    x = per_seed.loc[a, 'high'].dropna().values
    y = per_seed.loc[b, 'high'].dropna().values
    pool, n = np.concatenate([x, y]), len(x)
    diffs = np.array([pool[list(s)].mean() - np.delete(pool, list(s)).mean()
                      for s in itertools.combinations(range(len(pool)), n)])   # every split into two groups
    p = np.mean(np.abs(diffs) >= abs(x.mean() - y.mean()) - 1e-12)              # exact unpaired p-value
    r2 = np.random.default_rng(1)                                               # own random numbers, so the paired CIs don't change
    boot = r2.choice(x, (10000, len(x))).mean(axis=1) - r2.choice(y, (10000, len(y))).mean(axis=1)
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    return dict(ci_low_unp=np.percentile(boot, 2.5), ci_high_unp=np.percentile(boot, 97.5),
                cohens_d=(x.mean() - y.mean()) / sp, p_unpaired=p)

tests = [('narrow', 'normal', 'H2 (pre-registered)'), ('robust', 'normal', 'secondary'),
         ('hard', 'normal', 'follow-up Q1'), ('harddr', 'hard', 'follow-up Q2'),
         ('easy', 'normal', 'follow-up Q3')]
labels = set(per_seed.index.get_level_values(0))
res = pd.DataFrame([dict(comparison=f'{a} - {b}', role=r, **paired(a, b), **unpaired(a, b))
                    for a, b, r in tests if a in labels and b in labels])

# 4. Holm correction across the follow-up questions (the pre-registered H2 is tested on its own)
def holm(p):
    order, m, run, adj = np.argsort(p), len(p), 0.0, np.empty(len(p))
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj
res['p_holm'] = np.nan
res['p_holm_unp'] = np.nan
fu = res.role.str.startswith('follow-up')
if fu.any():
    res.loc[fu, 'p_holm'] = holm(res.loc[fu, 'p_perm'].values)
    res.loc[fu, 'p_holm_unp'] = holm(res.loc[fu, 'p_unpaired'].values)

# 5. cost at normal noise, and H1 (how much of the x1 advantage the Baseline keeps at x2)
x1 = per_seed['x1'].groupby(level=0).mean()
print('Advantage at x1 as % of Baseline:', (100 * x1 / x1['normal']).round(1).to_dict())
h1 = per_seed.loc['normal', 'x2'] / per_seed.loc['normal', 'x1']
print(f'H1: Baseline keeps {100 * h1.mean():.1f}% (SEM {100 * h1.sem():.1f}) of its x1 advantage at x2 (mean of the 8 per-copilot ratios)')
# MODIFIED 26 Dec: the same share as a ratio of the group means, which one copilot with a small x1 advantage cannot
# dominate; bootstrap over copilots with its own generator, so no other number changes. -> results/h1.csv
b = per_seed.loc['normal', ['x1', 'x2']].values
i3 = np.random.default_rng(3).integers(0, len(b), (10000, len(b)))
rb = 100 * b[i3, 1].mean(axis=1) / b[i3, 0].mean(axis=1)
H1 = dict(mean_of_ratios_pct=100 * h1.mean(), sem_pct=100 * h1.sem(), min_ratio_pct=100 * h1.min(), max_ratio_pct=100 * h1.max(),
          ratio_of_means_pct=100 * b[:, 1].mean() / b[:, 0].mean(), ci_low_pct=np.percentile(rb, 2.5), ci_high_pct=np.percentile(rb, 97.5))
print('H1 as ratio of means: {ratio_of_means_pct:.1f}% (bootstrap 95% CI {ci_low_pct:.1f} to {ci_high_pct:.1f}); per-copilot ratios {min_ratio_pct:.0f}% to {max_ratio_pct:.0f}%\n'.format(**H1))
pd.DataFrame([H1]).round(4).to_csv('results/h1.csv', index=False)
print(res.round(3).to_string(index=False))
res.round(4).to_csv('results/stats.csv', index=False)
