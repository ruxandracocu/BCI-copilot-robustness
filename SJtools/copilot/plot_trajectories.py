# MODIFIED: new file. Example cursor trajectories (qualitative evidence for the paper).
# Usage: python -m SJtools.copilot.plot_trajectories
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from sb3_contrib import RecurrentPPO
import SJtools.copilot.env as envmod
from SJtools.copilot.env import SJ4DirectionsEnv
from modules.SJutil.TaskCopilotActionType.CTarget import ActionCTarget
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7})

# 1. what to draw: two noise levels (rows) x four conditions (columns), seed 1 of each group
ROWS = [1.0, 1.4]
# one representative copilot per group: the seed with the median-ranked (4th of 8) high-noise
# advantage in the stats.py per-seed table, so the examples are typical rather than picked
COLS = [('No copilot', None, 'black'), ('Baseline', 'normal_s1', 'purple'),
        ('Narrow DR', 'narrow_s5', 'teal'), ('Wide DR', 'robust_s7', 'crimson')]
N_OUT = 16                                       # outward trials per panel
PULL = ActionCTarget.calc_copilot_charge_vel     # Lee's real copilot pull, kept so we can switch it back on

# 2. run one copilot at one noise level and record the cursor path of each outward trial
def trajectories(run, noise, seed=1000):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    envmod.NOISE_SCALE, envmod.DELAY_SCALE = noise, 1.0
    envmod.NOISE_RANGE = envmod.DELAY_RANGE = None
    ActionCTarget.calc_copilot_charge_vel = PULL if run else (lambda self, *a, **k: np.zeros(2))
    model = RecurrentPPO.load(f'SJtools/copilot/runs/{run or "normal_s1"}/last_model.zip', device='cpu')
    env = SJ4DirectionsEnv(isEval=True, softmax_type='normal_target', reward_type='baseLinDist.yaml',
                           CSvalue=0.7, stillCS=0.0, holdtime=2.0, extra_targets_yaml='dir-8.yaml',
                           obs=['targetEnd'], action=['chargeTargets'], action_param=['temperature', '1'],
                           center_out_back=True, velReplaceSoftmax=True, hideMass=True)
    obs = env.reset(); state = None; start = np.ones((1,), dtype=bool)
    out, path = [], []
    while len(out) < N_OUT:
        action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
        n_before = len(env.trialResults)
        obs, _, done, info = env.step(action)
        path.append(np.copy(env.taskGame.cursorPos))
        if len(env.trialResults) > n_before:                 # a trial just ended
            tgt = np.asarray(info['target_pos'])
            if np.linalg.norm(tgt) > 1e-6 and len(path) > 1:  # outward trial: keep its path
                p = np.array(path)
                k = int(np.argmax(np.linalg.norm(p, axis=1) < 0.05))   # start where the cursor is back at the centre
                out.append((p[k:], env.trialResults[-1] > 0))
            path = []
        start = np.array([done])
        if done:
            obs = env.reset(); path = []
    return out, env.taskGame.TaskCopilotAction.ActionType.targetsPos

# 3. draw the grid: targets as grey circles, hits solid with a dot, failures dotted with a cross
fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(7.16, 3.9))
for i, noise in enumerate(ROWS):
    for j, (name, run, color) in enumerate(COLS):
        ax = axes[i, j]
        trials, targets = trajectories(run, noise)
        for p in targets:
            ax.add_patch(plt.Circle(p, 0.1, fill=False, color='grey', lw=0.6))
        for path, hit in trials:
            ax.plot(path[:, 0], path[:, 1], color=color, lw=0.6, alpha=0.85 if hit else 0.35, ls='-' if hit else ':')
            ax.plot(*path[-1], marker='o' if hit else 'x', ms=2.5, color=color)
        ax.set_title(f'{name}, noise x{noise:g}: {sum(h for _, h in trials)}/{len(trials)} hit')
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
ActionCTarget.calc_copilot_charge_vel = PULL

# 4. save (PNG to view, PDF for the paper, copy in the coursework folder)
plt.tight_layout()
plt.savefig('figures/trajectories.png', dpi=300)
plt.savefig('figures/trajectories.pdf')
plt.savefig('../trajectories.pdf')