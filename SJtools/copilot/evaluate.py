"""
MODIFIED (new file, not part of Lee et al.'s code): evaluate a trained copilot.

For one trained copilot, run a fixed number of centre-out-and-back trials against the
surrogate user at a fixed noise / delay scale, with the copilot ON or OFF, and append
one row of metrics to a CSV file.

"Copilot OFF" sets the copilot's charge-field velocity to zero while keeping the decoder
pathway identical (the code's built-in no-copilot mode also changes the decoder, which
would confound the comparison).
"""
import argparse, csv, os, random, time
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO  # MODIFIED: feedforward copilots (Extension B)
from stable_baselines3.common.save_util import load_from_zip_file  # MODIFIED

import SJtools.copilot.env as envmod
from SJtools.copilot.env import SJ4DirectionsEnv
from modules.SJutil.TaskCopilotActionType.CTarget import ActionCTarget

TICK_S = 0.02  # one environment step = one 20 ms simulator tick
TEMPERATURE = 1.0  # MODIFIED: must match -action_param temperature used in training

# ---------- 1. command-line options ----------
p = argparse.ArgumentParser()
p.add_argument('-model_path', default=None, help='trained copilot .zip')
p.add_argument('-label', required=True, help='e.g. normal or robust')
p.add_argument('-train_seed', type=int, required=True, help='seed the copilot was trained with (for the CSV)')
p.add_argument('-copilot', choices=['on', 'off'], default='on')
p.add_argument('-noise_scale', type=float, default=1.0)
p.add_argument('-delay_scale', type=float, default=1.0)
p.add_argument('-n_trials', type=int, default=200)
p.add_argument('-eval_seed', type=int, default=1000)
p.add_argument('-missing_seed', type=int, default=1000, help='MODIFIED: seed for which targets are removed with -n_missing')  # MODIFIED
p.add_argument('-holdtime', type=float, default=2.0, help='MODIFIED: hold (and dwell) time in s; 2.0 = training setting')  # MODIFIED
p.add_argument('-n_missing', type=int, default=None, help='MODIFIED: remove k of the 7 non-prompted radial targets on each outward trial (adds an n_missing column)')  # MODIFIED
p.add_argument('-lstm_reset', action='store_true', help='MODIFIED: reset the LSTM state before every tick (memory-wipe test; adds an lstm_reset column)')  # MODIFIED
p.add_argument('-rule', type=float, nargs=2, default=None, help='MODIFIED: KAPPA LAMBDA, hand-written goal-inference rule instead of a trained copilot (analysis F)')  # MODIFIED
p.add_argument('-out', default='results/eval.csv')
p.add_argument('-goal_input', action='store_true', help='MODIFIED: the copilot was trained with -goal_input (analysis E, part 3)')
args = p.parse_args()

# ---------- 2. seeds and a FIXED surrogate user (no randomisation at test time) ----------
random.seed(args.eval_seed); np.random.seed(args.eval_seed); torch.manual_seed(args.eval_seed)
envmod.NOISE_SCALE, envmod.DELAY_SCALE = args.noise_scale, args.delay_scale
envmod.NOISE_RANGE = envmod.DELAY_RANGE = None

# ---------- 3a. MODIFIED: missing targets (Extension C) ----------
# On each outward trial, k of the 7 radial targets that are not prompted are removed: they get zero
# charge and the remaining charges are rescaled to sum to 1. The removed set comes from its own
# generator seeded with (missing seed, outward-trial number), so the global random stream (user,
# targets) is untouched. The decoder is not changed. Wrong-target hits cannot happen in this task
# (center_out_back sets ignoreWrongTarget), so removed targets can never count as wrong hits.
# With k = 0 (or the option absent) nothing below is installed and the code path is the original.
MISS = dict(key=None, n_out=0, mask=None)   # current trial key, outward-trial counter, charge mask
if args.n_missing:
    _orig_charge_vel = ActionCTarget.calc_copilot_charge_vel
    def _charge_vel_missing(self, copilot_output, cursorPos, cursorVel):
        g = env.taskGame
        tgt = g.targetsPos.get(g.target) if g.target is not None else None
        key = (g.trialCount, g.target)
        if key != MISS['key']:                                   # a new trial has started
            MISS['key'] = key; MISS['mask'] = None
            if isinstance(tgt, np.ndarray) and np.linalg.norm(tgt) > 1e-6:   # outward trial
                MISS['n_out'] += 1
                radial = [i for i, q in enumerate(self.targetsPos)
                          if np.linalg.norm(q) > 1e-6 and np.linalg.norm(q - tgt) > 1e-6]  # the 7 distractors
                r = np.random.default_rng([args.missing_seed, MISS['n_out']])  # MODIFIED: own option, was eval_seed
                mask = np.ones(len(self.targetsPos)); mask[r.choice(radial, args.n_missing, replace=False)] = 0
                MISS['mask'] = mask
        if MISS['mask'] is None: return _orig_charge_vel(self, copilot_output, cursorPos, cursorVel)
        # same steps as ActionCTarget.calc_copilot_charge_vel, plus the mask
        charges = np.clip(copilot_output, 0, 1) if self.useClip else (copilot_output + 1) / 2
        if self.useSoftmax:
            charges = charges / self.temperature
            charges = self.softmax(torch.tensor(charges).float(), dim=0).numpy()
        charges = charges * MISS['mask']; charges = charges / charges.sum()
        d = np.linalg.norm(self.targetsPos - cursorPos, axis=1)
        mag = self.K * charges / (d**self.power + self.eps)
        return (mag @ (self.targetsPos - cursorPos)) * cursorVel
    ActionCTarget.calc_copilot_charge_vel = _charge_vel_missing

# ---------- 3. copilot off = zero copilot pull, everything else identical ----------
if args.copilot == 'off':
    ActionCTarget.calc_copilot_charge_vel = lambda self, *a, **k: np.zeros(2)

# ---------- 4. same environment settings as training ----------
env = SJ4DirectionsEnv(isEval=True, softmax_type='normal_target', reward_type='baseLinDist.yaml',
                       CSvalue=0.7, stillCS=0.0, holdtime=args.holdtime, extra_targets_yaml='dir-8.yaml',
                       obs=['targetEnd'], action=['chargeTargets'], action_param=['temperature', '1'],
                       center_out_back=True, velReplaceSoftmax=True, hideMass=True)  # MODIFIED: holdtime from -holdtime
# MODIFIED: load with the class the copilot was saved with (RecurrentPPO for every LSTM copilot, PPO for Extension B).
# For PPO, predict() ignores the state and returns None, so the trial loop below is unchanged.
if args.rule is not None:  # MODIFIED: analysis F
    class Rule:
        # Running score per target: l <- lambda * l + kappa * cos(angle between decoded velocity and target direction).
        # exp(l) is an unnormalised probability per target. The charges follow it in proportion as far as the action
        # range allows: u = clip(1 + l - max(l), 0, 1), action 2u - 1, so the rule has the same softmax and the same
        # 25.4% cap as the trained copilots. It is told the nine target positions, never the goal.
        kappa, lam = args.rule
        def __init__(self): self.l = np.zeros(9)
        def predict(self, obs, state=None, episode_start=None, deterministic=True):
            if episode_start[0]: self.l = np.zeros(9)
            pos, vel = np.ravel(obs)[:2], np.ravel(obs)[2:4]
            d = np.array(env.taskGame.TaskCopilotAction.ActionType.targetsPos) - pos
            n = np.linalg.norm(d, axis=1) * np.linalg.norm(vel)
            self.l = self.lam * self.l + self.kappa * np.divide(d @ vel, n, out=np.zeros(9), where=n > 1e-9)
            u = np.clip(1 + self.l - self.l.max(), 0, 1)
            return (2 * u - 1).astype(np.float32), None
    model = Rule()
else:
    _policy = load_from_zip_file(args.model_path, device='cpu')[0]['policy_class'].__name__
    model = (RecurrentPPO if 'Lstm' in _policy or 'Recurrent' in _policy else PPO).load(args.model_path, device='cpu')
    if args.goal_input: env = envmod.GoalEnv(env)  # MODIFIED: analysis E, part 3
    elif model.observation_space.shape[0] == env.observation_space.shape[0] + 9: env = envmod.EvidenceEnv(env)  # MODIFIED: analysis E, part 2
# MODIFIED 25 Dec: seed again AFTER loading. load() calls set_random_seed(<training seed>), which overwrote the
# seeds set in step 2, so every result made before this line existed used the copilot's training seed (1-8) as
# its test seed, whatever the eval_seed column says. To repeat those results, pass -eval_seed <training seed>.
random.seed(args.eval_seed); np.random.seed(args.eval_seed); torch.manual_seed(args.eval_seed)

# ---------- 5. run trials ----------
outcomes, durations, outward = [], [], []  # hit/timeout/wrong; seconds; True if target is not the centre
infer = []; tick_ok = 0; tick_n = 0        # goal inference counters
cshare = []; tick_share = 0.0              # MODIFIED: charge share on the true target
obs = env.reset(); lstm_state = None; episode_start = np.ones((1,), dtype=bool); steps = 0
t0 = time.time()
while len(outcomes) < args.n_trials:
    if args.lstm_reset: episode_start = np.ones((1,), dtype=bool)  # MODIFIED: zero the LSTM state every tick
    action, lstm_state = model.predict(obs, state=lstm_state, episode_start=episode_start, deterministic=True)
    n_before = len(env.trialResults)
    obs, reward, done, info = env.step(action)
    steps += 1
    tgt = info['target_pos']
    if not np.isnan(tgt).any():
        tp = env.taskGame.TaskCopilotAction.ActionType.targetsPos
        true_idx = int(np.argmin([np.linalg.norm(q - tgt) for q in tp]))
        tick_n += 1; tick_ok += int(np.argmax(action) == true_idx)
        c = np.exp((np.clip(np.ravel(action), -1, 1) + 1) / 2 / TEMPERATURE)  # Lee's charge formula
        if MISS['mask'] is not None: c = c * MISS['mask']  # MODIFIED: share of the charges actually applied
        tick_share += float(c[true_idx] / c.sum())
    if len(env.trialResults) > n_before:           # a trial with a real target just ended
        r = env.trialResults[-1]
        outcomes.append('hit' if r > 0 else ('wrong' if r == -2 else 'timeout'))
        durations.append(steps * TICK_S)
        outward.append(bool(np.linalg.norm(info['target_pos']) > 1e-6))
        infer.append(tick_ok / tick_n if tick_n else float('nan'))
        cshare.append(tick_share / tick_n if tick_n else float('nan'))
        steps = 0; tick_ok = 0; tick_n = 0; tick_share = 0.0
    episode_start = np.array([done])
    if done:
        obs = env.reset(); steps = 0; tick_ok = 0; tick_n = 0; tick_share = 0.0         # a trial with a real

# ---------- 6. metrics ----------
# Outward trials (centre -> one of 8 targets) are the real test. A back trial after a failed
# outward trial starts on the centre target and is a near-free hit, so outward trials are scored
# separately, and all-trial metrics are kept too.
def metrics(sel):
    o = [x for x, k in zip(outcomes, sel) if k]; d = [x for x, k in zip(durations, sel) if k]
    h = [t for x, t in zip(o, d) if x == 'hit']
    g = [x for x, k in zip(infer, sel) if k]
    s = [x for x, k in zip(cshare, sel) if k]
    return dict(n=len(o), success_pct=100 * len(h) / len(o) if o else float('nan'),
                mean_hit_time_s=float(np.mean(h)) if h else float('nan'),
                hit_rate_per_min=len(h) / (sum(d) / 60) if d else float('nan'),
                n_timeout=o.count('timeout'), n_wrong=o.count('wrong'),
                goal_infer_pct=100 * float(np.nanmean(g)) if g else float('nan'),
                charge_share_pct=100 * float(np.nanmean(s)) if s else float('nan'))
out_m = metrics(outward); all_m = metrics([True] * len(outcomes))
row = dict(label=args.label, train_seed=args.train_seed, copilot=args.copilot,
           noise_scale=args.noise_scale, delay_scale=args.delay_scale, eval_seed=args.eval_seed)
if args.copilot == 'off': row['holdtime'] = args.holdtime  # MODIFIED 25 Dec: control files hold several hold times
if args.n_missing is not None: row['n_missing'] = args.n_missing  # MODIFIED: only when the option is used
if args.lstm_reset: row['lstm_reset'] = True  # MODIFIED: only when the option is used
row.update({f'out_{k}': v for k, v in out_m.items()})
row.update({f'all_{k}': v for k, v in all_m.items()})
row.update(model_path=args.model_path, wall_s=round(time.time() - t0, 1))

os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
new = not os.path.exists(args.out)
with open(args.out, 'a', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(row))
    if new: w.writeheader()
    w.writerow(row)
print(row)
