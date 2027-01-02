# MODIFIED: new file (1 Jan 2027). Statistics and figure for the exploratory analyses E, F and G (PLAN_E_F_G.md, PLAN_E_PART2.md, PLAN_E_PART3.md).
# E: why a noisier training user hurts (feedforward copilots, new seeds 9-16). F: a hand-written rule as a harder
# baseline. G: Lee et al.'s released copilot in this study's test. Same tests as stats.py and stats_ext.py.
# Reads results/efg/*.csv and the existing results/; writes results/stats_efg.csv, results/summary_efg.csv and
# figures/paper_fig6_baselines. Usage: python -m SJtools.copilot.stats_efg
import glob, itertools
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from SJtools.copilot.control import control, advantage

M, S = 'out_hit_rate_per_min', 'out_success_pct'
HIGH = [1.2, 1.3, 1.4, 1.5]
load = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'results/{p}'))])
c9 = load('efg/control_seed*.csv').set_index(['eval_seed', 'noise_scale'])
c8 = control[control.holdtime == 2.0].set_index(['eval_seed', 'noise_scale', 'delay_scale'])

# ---------- per-seed values ----------
ff = pd.concat([load('efg/grid_ff_*_s*.csv'), load('efg/grid_ev_*_s*.csv'), load('efg/grid_gl_*_s*.csv')])
ff['adv'] = ff[M].values - [c9[M].loc[(s, n)] for s, n in zip(ff.eval_seed, ff.noise_scale)]
def by_eval_seed(d):                       # rule and released copilot: one "copilot", eight test users
    d['adv'] = d[M].values - [c8[M].loc[(s, n, k)] for s, n, k in zip(d.eval_seed, d.noise_scale, d.delay_scale)]
    return d
rule, rdelay, rel = [by_eval_seed(load(f'efg/{p}_s[1-8].csv')) for p in ('grid_rule', 'delay_rule', 'released')]
rule2 = pd.concat([load('efg/grid_rule_s9.csv'), load('efg/grid_rule_s1[0-6].csv')]); rule2['adv'] = rule2[M].values - [c9[M].loc[(s, n)] for s, n in zip(rule2.eval_seed, rule2.noise_scale)]
base = load('grid_normal_s*.csv'); base['adv'] = advantage(base); base['eval_seed'] = base.train_seed
bdelay = load('delay_normal_s*.csv'); bdelay['adv'] = advantage(bdelay)
high = lambda d: d[d.noise_scale.isin(HIGH)].groupby('eval_seed')['adv'].mean()
E = {g: high(ff[ff.label == g]) for g in ('ff_normal', 'ff_hard', 'ff_curr', 'ev_normal', 'ev_hard', 'gl_normal', 'gl_hard')}; E['rule_9_16'] = high(rule2)
assert all(len(v) == 8 for v in E.values()) and len(high(rule)) == 8

# ---------- tests ----------
def unpaired(a, b, seed):
    x, y = a.values, b.values; pool, n = np.concatenate([x, y]), len(x)
    diffs = np.array([pool[list(s)].mean() - np.delete(pool, list(s)).mean() for s in itertools.combinations(range(len(pool)), n)])
    rng = np.random.default_rng(seed); d = x.mean() - y.mean()
    boot = rng.choice(x, (10000, n)).mean(axis=1) - rng.choice(y, (10000, len(y))).mean(axis=1)
    sp = np.sqrt(((n - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (n + len(y) - 2))
    return dict(mean_diff=d, ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5), effect=d / sp,
                p=np.mean(np.abs(diffs) >= abs(d) - 1e-12), test='unpaired')
def paired(a, b, seed):
    d = (a - b).values; rng = np.random.default_rng(seed); boot = rng.choice(d, (10000, len(d))).mean(axis=1)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return dict(mean_diff=d.mean(), ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5), effect=d.mean() / d.std(ddof=1),
                p=np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12), test='paired')
def holm(p):
    order, run, adj = np.argsort(p), 0.0, np.empty(len(p))
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj
rows = [dict(name='E1', comparison='ff_hard - ff_normal', **unpaired(E['ff_hard'], E['ff_normal'], 600)),
        dict(name='E2', comparison='ff_curr - ff_hard', **unpaired(E['ff_curr'], E['ff_hard'], 610)),
        dict(name='E3', comparison='ff_curr - ff_normal', **unpaired(E['ff_curr'], E['ff_normal'], 620)),
        dict(name='E4', comparison='ev_normal - ff_normal', **unpaired(E['ev_normal'], E['ff_normal'], 650)),
        dict(name='E5', comparison='ev_hard - ev_normal', **unpaired(E['ev_hard'], E['ev_normal'], 660)),
        dict(name='E6', comparison='ev_normal - rule', **unpaired(E['ev_normal'], E['rule_9_16'], 670)),
        dict(name='E7', comparison='gl_normal - ev_normal', **unpaired(E['gl_normal'], E['ev_normal'], 700)),
        dict(name='E8', comparison='gl_hard - gl_normal', **unpaired(E['gl_hard'], E['gl_normal'], 710)),
        dict(name='F1', comparison='normal - rule', **paired(high(base), high(rule), 630))]
# Not in the plan: E1 pooled with its earlier twin B1 (seeds 1-8). Permutations and resamples stay within each batch of eight seeds.
def pooled(pairs, seed, N=100000):
    rng = np.random.default_rng(seed); d = np.mean([x.mean() - y.mean() for x, y in pairs]); perm, boot = np.zeros(N), np.zeros(10000)
    for x, y in pairs:
        z = np.concatenate([x, y]); i = np.argsort(rng.random((N, len(z))), axis=1); perm += (z[i[:, :8]].mean(axis=1) - z[i[:, 8:]].mean(axis=1)) / len(pairs)
        boot += (rng.choice(x, (10000, 8)).mean(axis=1) - rng.choice(y, (10000, 8)).mean(axis=1)) / len(pairs)
    sd = np.sqrt(np.mean([v.var(ddof=1) for q in pairs for v in q]))
    return dict(mean_diff=d, ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5), effect=d / sd, p=np.mean(np.abs(perm) >= abs(d) - 1e-12), test='stratified, 100,000 random permutations')
B = {}
for g in ('ff_normal', 'ff_hard'):
    q = load(f'grid_{g}_s*.csv'); q['adv'] = advantage(q); q['eval_seed'] = q.train_seed; B[g] = high(q).values
rows.append(dict(name='E1+B1', comparison='ff_hard - ff_normal, 16 seeds (not planned)', **pooled([(E['ff_hard'].values, E['ff_normal'].values), (B['ff_hard'], B['ff_normal'])], 640)))
# Not in any plan: average noise against variety, compared directly on the main copilots
W = {g: high(load(f'grid_{g}_s*.csv').assign(eval_seed=lambda d: d.train_seed, adv=lambda d: advantage(d))) for g in ('narrow', 'hard', 'harddr')}
rows += [dict(name='V1', comparison='harddr - narrow (not planned)', **unpaired(W['harddr'], W['narrow'], 680)),
         dict(name='V2', comparison='hard - narrow (not planned)', **unpaired(W['hard'], W['narrow'], 690))]
T = pd.DataFrame(rows); T['p_holm'] = np.nan
for i, j in ((0, 3), (3, 6), (6, 8)): T.loc[i:j - 1, 'p_holm'] = holm(T.p.values[i:j])      # E1 to E3; E4 to E6; E7 and E8
T.round(6).to_csv('results/stats_efg.csv', index=False); print(T.round(4).to_string(index=False), '\n')

# ---------- descriptive summary: mean over the eight seeds (min and max for the released copilot's users) ----------
out = []
for lab, d, over in [('normal', base, 'noise_scale'), ('rule', rule, 'noise_scale'), ('released', rel, 'noise_scale'),
                     ('normal', bdelay, 'delay_scale'), ('rule', rdelay, 'delay_scale')] + [(g, ff[ff.label == g], 'noise_scale') for g in E if g != 'rule_9_16'] + [('rule_9_16', rule2, 'noise_scale')]:
    for k, v in d.groupby(over):
        out.append(dict(label=lab, over=over, level=k, n=len(v), hit_rate=v[M].mean(), success=v[S].mean(), success_min=v[S].min(),
                        success_max=v[S].max(), adv=v.adv.mean(), adv_sem=v.adv.sem(), charge_share=v.out_charge_share_pct.mean()))
for lab, h in [('normal', high(base)), ('rule', high(rule)), ('released', high(rel))] + list(E.items()):
    out.append(dict(label=lab, over='high_noise', level=np.nan, n=len(h), adv=h.mean(), adv_sem=h.sem()))
D = pd.DataFrame(out); D.round(4).to_csv('results/summary_efg.csv', index=False); print(D.round(3).to_string(index=False))

# ---------- figure ----------
mpl.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'font.family': 'sans-serif', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'lines.markersize': 4, 'errorbar.capsize': 1.5, 'legend.frameon': False,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
INK, GRID = '#333333', '#bbbbbb'
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.65), gridspec_kw={'width_ratios': [1.1, .9, 1.35]})
def line(a, d, over, col, **kw):
    g = d.groupby(over)[col]; a.errorbar(g.mean().index, g.mean(), yerr=g.sem(), **kw)
off = c8.reset_index(); off = off[off.delay_scale == 1.0]
line(ax[0], rule, 'noise_scale', 'adv', color='#7b3fb5', marker='D', label='Hand-written rule')
line(ax[0], base, 'noise_scale', 'adv', color='#257de0', marker='o', label='Baseline copilot')
line(ax[0], rel, 'noise_scale', 'adv', color='#00836a', marker='s', ls='--', mfc='white', label='Released copilot')
ax[0].axhline(0, color=GRID, lw=.6, zorder=0); ax[0].set(xlabel='User noise scale', ylabel='Advantage (targets/min)'); ax[0].set_ylim(-.3, 10.5); ax[0].legend(handlelength=1.8, loc='upper right', borderaxespad=0)
r1, b1 = [d[d.noise_scale == 1.0].assign(delay_scale=1.0) for d in (rule, base)]
line(ax[1], pd.concat([r1, rdelay]), 'delay_scale', 'adv', color='#7b3fb5', marker='D')
line(ax[1], bdelay, 'delay_scale', 'adv', color='#257de0', marker='o')
ax[1].set(xlabel='User delay scale (noise ×1)', ylabel='Advantage (targets/min)'); ax[1].set_ylim(bottom=0)
rng = np.random.default_rng(0)
for i, (g, col, mk) in zip([0, 1, 2, 3.2, 4.2, 5.4, 6.4], [('ff_normal', '#257de0', 'o'), ('ff_hard', '#f47230', 'D'), ('ff_curr', '#8a6d00', '^'), ('ev_normal', '#257de0', 'o'), ('ev_hard', '#f47230', 'D'), ('gl_normal', '#257de0', 'o'), ('gl_hard', '#f47230', 'D')]):
    v = E[g].values; b = rng.choice(v, (10000, 8)).mean(axis=1); lo, hi = np.percentile(b, [2.5, 97.5])
    ax[2].scatter(i + np.linspace(-.18, .18, 8), v, s=8, color=col, alpha=.45, lw=0)
    ax[2].errorbar(i + .34, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt=mk, color=col, ms=5, capsize=2)
ax[2].axhline(E['rule_9_16'].mean(), color='#7b3fb5', lw=.9, ls='--'); ax[2].text(-.3, E['rule_9_16'].mean() - .12, 'rule', color='#7b3fb5', va='top', fontsize=8)
ax[2].axhline(0, color=GRID, lw=.6, ls=(0, (2, 2)), zorder=0); [ax[2].axvline(q, color=GRID, lw=.6) for q in (2.75, 4.95)]
top = max(max(E['gl_normal']), 5.6) + 2.2; ax[2].set_ylim(-.3, top)
for q, t in ((1, 'neither input'), (3.85, 'evidence'), (6, 'goal')): ax[2].text(q, top - .1, t, ha='center', va='top', fontsize=8)
ax[2].set_xticks([0, 1, 2, 3.2, 4.2, 5.4, 6.4]); ax[2].set_xticklabels(['1', '1.3', '1→\n1.3', '1', '1.3', '1', '1.3'])
ax[2].set(xlabel='Training noise scale', ylabel='High-noise advantage\n(targets/min)')
for i, a in enumerate(ax): a.text(-.2, 1.04, '(' + 'abc'[i] + ')', transform=a.transAxes, fontweight='bold', va='bottom')
fig.tight_layout()
for e in ('pdf', 'png'): fig.savefig(f'figures/paper_fig6_baselines.{e}', dpi=300)
