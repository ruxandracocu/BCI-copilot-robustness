# MODIFIED: new file. Statistics for the pre-registered extensions A-C (LABNOTES.md, 12 Dec 18:48).
# Same tests as stats.py: bootstrap 95% CI (10,000 resamples, fixed seeds), exact paired sign-flip and
# exact unpaired (all splits) permutation tests. Holm across the five tests marked [Holm] in the
# pre-registration (A1, A2, B1, B2, C1), separately from H2 and Q1-Q3.
# Usage: python -m SJtools.copilot.stats_ext   ->  results/stats_ext.csv
import glob, itertools, os
import numpy as np
import pandas as pd

M = 'out_hit_rate_per_min'
GROUPS = ['normal', 'narrow', 'robust', 'hard', 'harddr', 'easy']

def load(pattern):
    files = [f for f in sorted(glob.glob(pattern)) if not f.endswith('_off.csv')]
    return pd.concat([pd.read_csv(f) for f in files]) if files else None

# ---------- tests (same formulas as stats.py) ----------
def paired(a, b, seed):
    """a, b: Series indexed by train_seed. Matched by seed."""
    d = (a - b).dropna().values
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, (10000, len(d))).mean(axis=1)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    p = np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)
    return dict(n=len(d), mean_diff=d.mean(), ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                cohens_dz=d.mean() / d.std(ddof=1), p_paired=p)

def unpaired(a, b, seed):
    x, y = a.dropna().values, b.dropna().values
    pool, n = np.concatenate([x, y]), len(x)
    diffs = np.array([pool[list(s)].mean() - np.delete(pool, list(s)).mean()
                      for s in itertools.combinations(range(len(pool)), n)])
    p = np.mean(np.abs(diffs) >= abs(x.mean() - y.mean()) - 1e-12)
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, (10000, len(x))).mean(axis=1) - rng.choice(y, (10000, len(y))).mean(axis=1)
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    return dict(ci_low_unp=np.percentile(boot, 2.5), ci_high_unp=np.percentile(boot, 97.5),
                cohens_d=(x.mean() - y.mean()) / sp, p_unpaired=p)

def holm(p):
    order, m, run, adj = np.argsort(p), len(p), 0.0, np.empty(len(p))
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj

rows = []
def between(test, role, a_name, b_name, a, b, seed):
    r = dict(test=test, role=role, comparison=f'{a_name} - {b_name}', primary='unpaired')
    r.update(paired(a, b, seed)); r.update(unpaired(a, b, seed + 1)); r['p_primary'] = r['p_unpaired']
    rows.append(r)
def within(test, role, comparison, a, b, seed):
    r = dict(test=test, role=role, comparison=comparison, primary='paired')
    r.update(paired(a, b, seed)); r['p_primary'] = r['p_paired']
    rows.append(r)

# ---------- existing results (hold 2.0, k = 0): grid files, as in stats.py ----------
grid = load('results/grid_*_s*.csv')
grid_off = pd.read_csv('results/grid_off.csv').set_index('noise_scale')[M]
grid['adv'] = grid[M] - grid['noise_scale'].map(grid_off)
def per_copilot(df, levels):
    return df[df.noise_scale.isin(levels)].groupby(['label', 'train_seed'])['adv'].mean()

# ---------- Extension A: hold time 0.5 s ----------
hold = load('results/hold05_*_s*.csv')
if hold is not None and os.path.exists('results/hold05_off.csv'):
    off = pd.read_csv('results/hold05_off.csv').set_index('noise_scale')[M]
    hold['adv'] = hold[M] - hold['noise_scale'].map(off)
    h05 = per_copilot(hold, [1.2, 1.5])          # high-noise advantage at hold 0.5 (x1.2, x1.5)
    h20 = per_copilot(grid, [1.2, 1.5])          # same levels at hold 2.0, from the existing grid
    x1_05 = per_copilot(hold, [1.0])
    between('A1', 'Holm', 'hard', 'normal', h05.loc['hard'], h05.loc['normal'], 100)
    within('A2', 'Holm', 'normal: hold 0.5 - hold 2.0', h05.loc['normal'], h20.loc['normal'], 110)
    for i, g in enumerate(GROUPS):
        if g in h05.index.get_level_values(0):
            within('A-desc', 'descriptive', f'{g}: hold 0.5 - hold 2.0 (high-noise adv)', h05.loc[g], h20.loc[g], 120 + i)
    desc_a = pd.DataFrame({'adv_high_hold05': h05.groupby(level=0).mean(), 'adv_high_hold20': h20.groupby(level=0).mean(),
                           'adv_x1_hold05': x1_05.groupby(level=0).mean()})
    print('Extension A, group means (targets/min):\n', desc_a.round(3).to_string(), '\n')
    print('No-copilot hit rate at hold 0.5:', off.round(3).to_dict(), '| at hold 2.0:', grid_off.loc[[1.0, 1.2, 1.5]].round(3).to_dict(), '\n')

# ---------- Extension B: feedforward PPO ----------
HIGH = [1.2, 1.3, 1.4, 1.5]
hi = per_copilot(grid, HIGH)
labels = set(hi.index.get_level_values(0))
if {'ff_normal', 'ff_hard'} <= labels:
    between('B1', 'Holm', 'ff_hard', 'ff_normal', hi.loc['ff_hard'], hi.loc['ff_normal'], 200)
    between('B2', 'Holm', 'ff_normal', 'normal', hi.loc['ff_normal'], hi.loc['normal'], 210)
    # B3: (ff_hard - ff_normal) - (hard - normal), four groups resampled independently
    g4 = [hi.loc[g].values for g in ['ff_hard', 'ff_normal', 'hard', 'normal']]
    rng = np.random.default_rng(220)
    bm = [rng.choice(v, (10000, len(v))).mean(axis=1) for v in g4]
    boot = (bm[0] - bm[1]) - (bm[2] - bm[3])
    did = (g4[0].mean() - g4[1].mean()) - (g4[2].mean() - g4[3].mean())
    rows.append(dict(test='B3', role='CI only', comparison='(ff_hard - ff_normal) - (hard - normal)', primary='bootstrap',
                     n=len(g4[0]), mean_diff=did, ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5)))

# ---------- Extension C: missing targets ----------
miss = load('results/missing_*_s*.csv')
if miss is not None and os.path.exists('results/missing_off.csv'):
    moff = pd.read_csv('results/missing_off.csv')
    print('No-copilot control by k (must not change with k):\n',
          moff.pivot(index='n_missing', columns='noise_scale', values=M).round(4).to_string(), '\n')
    offk = moff.set_index(['n_missing', 'noise_scale'])[M]
    miss['adv'] = miss[M] - [offk[(k, n)] for k, n in zip(miss.n_missing, miss.noise_scale)]
    adv = miss.set_index(['n_missing', 'noise_scale', 'label', 'train_seed'])['adv']
    i = 0
    for n in [1.0, 1.5]:
        for g in GROUPS:
            for k in [2, 4]:
                if (k, n, g) in adv.index.droplevel(3):
                    within('C-desc', 'descriptive', f'{g}, x{n}: k={k} - k=0', adv.loc[(k, n, g)], adv.loc[(0, n, g)], 300 + i); i += 1
    if (2, 1.5, 'hard') in adv.index.droplevel(3):
        between('C1', 'Holm', 'hard', 'normal', adv.loc[(2, 1.5, 'hard')], adv.loc[(2, 1.5, 'normal')], 400)
        between('C-desc', 'descriptive (k=0, x1.5)', 'hard', 'normal', adv.loc[(0, 1.5, 'hard')], adv.loc[(0, 1.5, 'normal')], 410)
    desc_c = adv.groupby(level=[2, 1, 0]).mean().unstack([1, 2])
    print('Extension C, mean advantage by group (rows), noise and k (columns):\n', desc_c.round(3).to_string(), '\n')
    print('Wrong-target hits in missing files:', int(miss.out_n_wrong.sum()), '\n')

# ---------- Holm across the five extension tests ----------
res = pd.DataFrame(rows)
res['p_holm'] = np.nan
fam = res.role == 'Holm'
if fam.any():
    res.loc[fam, 'p_holm'] = holm(res.loc[fam, 'p_primary'].values)
    res.loc[fam, 'holm_family_size_so_far'] = int(fam.sum())   # 5 once A, B and C are all present
print(res.round(4).to_string(index=False))
res.round(4).to_csv('results/stats_ext.csv', index=False)
