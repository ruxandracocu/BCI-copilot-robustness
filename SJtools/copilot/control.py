# MODIFIED: new file (25 Dec). No-copilot control, matched by test seed.
# Each copilot was tested with its training seed (1-8) as test seed: loading the model reset the seed that
# evaluate.py had set (fixed 25 Dec, see LABNOTES.md). Its advantage is therefore its hit rate minus the
# no-copilot hit rate measured with the SAME test seed at the same setting.
# Data: results/control_seed<1-8>.csv, written by run_controls.sh. The earlier results/*_off.csv hold only seed 1.
import glob
import pandas as pd

M = 'out_hit_rate_per_min'
KEY = ['eval_seed', 'noise_scale', 'delay_scale', 'holdtime']
control = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results/control_seed*.csv'))])
assert not control.duplicated(KEY).any() and set(control.eval_seed) == set(range(1, 9)), 'control files incomplete'
_rate = control.set_index(KEY)[M]


def advantage(df, holdtime=2.0):
    """copilot hit rate - no-copilot hit rate with the same test seed and setting, one value per row of df"""
    return df[M].values - [_rate.loc[(s, n, d, holdtime)] for s, n, d in zip(df.train_seed, df.noise_scale, df.delay_scale)]


def off(column=M, over='noise_scale', holdtime=2.0):
    """no-copilot value by seed (rows) and noise or delay level (columns)"""
    other = 'delay_scale' if over == 'noise_scale' else 'noise_scale'
    c = control[(control.holdtime == holdtime) & (control[other] == 1.0)]
    return c.pivot(index='eval_seed', columns=over, values=column)
