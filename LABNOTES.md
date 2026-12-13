# Lab notes: BCI copilot robustness (BIOE70077 coursework)

Running record of what I ran, why, and what happened, including what did not work.
Every result in the paper traces back to an entry here, a commit, and a file in `results/`.

## Setup (fixed for all runs)

- **Starting code:** kaolab-research/bci_raspy, commit `43a6355` (= Zenodo v1.0.0, 10.5281/zenodo.15164641). Verified identical to GitHub by per-file checksum (7 Dec). Imported unmodified as my commit `7d31e47`.
- **Hardware:** Apple MacBook Air M1 (8 cores: 4 performance + 4 efficiency), 8 GB RAM, CPU only. Four training runs in parallel.
- **Software:** Python 3.8.20 (uv venv), gym 0.21.0, stable-baselines3 1.6.2, sb3-contrib 1.6.2, torch 2.1.0, numpy 1.24.4, pandas 2.0.3, matplotlib 3.7.3, pygame 2.5.1, pyobjc 10.3.1. Full list: `requirements-lock.txt`.
- **Training settings:** `configs/common.args` (Lee's README command, gamma 0.98901 from the paper, 1.2M steps, checkpoint every 50k) plus one file per condition in `configs/`. Launched with `SJtools/copilot/train.sh <condition> <seeds>`.
- **Evaluation:** `SJtools/copilot/run_exams.sh` (noise grid x0.5 to x3, delay grid x1 to x2.5, 25 checkpoints per copilot), exam seed 1000, 400 trials per grid level, 200 per checkpoint.

## Compute

| Condition | Config | Seeds | Wall time per batch of 4 (h) | Finished |
| --- | --- | --- | --- | --- |
| Baseline | `normal.args` | 1-4 | 4.5 (Low Power Mode until about 20:30) | 4 Dec 00:10 |
| Wide DR | `robust.args` | 1-4 | 3.6 | 4 Dec 03:58 |
| Narrow DR | `narrow.args` | 1-4 | 4.9 (laptop in use during the day) | 4 Dec 19:11 |
| Baseline | `normal.args` | 5-8 | 3.5 | 5 Dec 03:19 |
| Narrow DR | `narrow.args` | 5-8 | 3.4 | 5 Dec 12:36 |
| Wide DR | `robust.args` | 5-8 | 3.7 | 5 Dec 16:28 |
| Hard fixed | `hard.args` | 1-4 | 4.0 (second attempt, see 7 Dec) | 7 Dec 14:09 |
| Hard fixed | `hard.args` | 5-8 | 4.1 | 7 Dec 18:21 |
| Hard DR | `harddr.args` | 1-4 | 3.8 | 7 Dec 22:22 |
| Hard DR | `harddr.args` | 5-8 | 3.6 | 8 Dec 04:06 |
| Easy fixed | `easy.args` | 1-4 | 7.5 (laptop in use during the day) | 8 Dec 21:53 |
| Easy fixed | `easy.args` | 5-8 | 3.1 | 9 Dec 01:50 |
| FF Baseline (ext. B) | `ff_normal.args` | 1-4 | 0.41 (24.5 min) | 13 Dec 11:12 |
| FF Hard (ext. B) | `ff_hard.args` | 1-4 | 0.41 (24.6 min) | 13 Dec 11:37 |
| FF Baseline (ext. B) | `ff_normal.args` | 5-8 | 0.59 (35.6 min) | 13 Dec 12:12 |
| FF Hard (ext. B) | `ff_hard.args` | 5-8 | 0.48 (28.6 min) | 13 Dec 12:41 |

Exams for the first 24 copilots: about 4 to 5 h on 6 Dec (three waves of 8 to 9 parallel jobs, while training ran alongside). Follow-up exams, 8 copilots at a time with nothing else running: Hard fixed about 1.2 h and Hard DR about 1.5 h (8 Dec), Easy about 0.8 h (9 Dec).

## Log

**24 Nov.** Imported Lee et al.'s code unmodified (`7d31e47`). Set up Python 3.8 with uv: the code needs gym 0.21, which needs old pip/setuptools/wheel and `--no-build-isolation`; pyobjc pinned to 10.3.1 (11.x needs Python 3.9+). Ran Lee's training command to confirm it works.

**27 Nov.** Added `-seed` (`1777aed`). **Problem:** with a fixed seed, Lee's random run-folder names repeat and the second run crashes (`FileExistsError`). **Fix:** always name runs with `-fileName`. Checked my edit changes nothing: seed 7 gives identical numbers before and after (mean_reward -0.398, ep_rew_mean -1.62).

**30 Nov.** Added noise and delay dials (`7db0c06`) and per-trial randomisation `-noise_range` / `-delay_range` (`b98d194`). Verified dials at 1 and ranges off reproduce Lee's behaviour exactly; randomised runs are reproducible with the same seed. **Problem:** zsh does not split `$F` into separate arguments, so all runs exited with error 1. **Fix:** `${=F}` (later replaced by config files).

**3 Dec.** Added `evaluate.py` (`5ad4741`): fixed surrogate user, copilot on/off. Copilot off = copilot pull set to zero only, because Lee's built-in no-copilot switch also changes the decoder (would confound the comparison). Added `-gamma` (paper 0.98901; code default was 0.99) and `-checkpoint_freq` (`19bca8b`, `348fc1c`). Added goal-inference accuracy (`78ab0ac`). **Found:** back-to-centre trials are near-free (cursor resets to the centre every trial), so I score outward trials only. Launched Baseline seeds 1-4 at 19:33 (Low Power Mode on until about 20:30: slower, results unaffected).

**4 Dec.** Sanity exam on Baseline s1: 79% outward success. Launched Wide DR (0.5 to 2.5) seeds 1-4 at 00:17. Learning curves: Baseline plateaus by about 400k steps like Lee's Extended Data Fig. 5, at higher success (about 77-80% vs about 65%). Noise grid: the user alone collapses between x1 and x1.5; Wide DR is worse than Baseline everywhere. **Decision:** randomise over a winnable range, 0.5 to 1.5 (Narrow DR); launched seeds 1-4 at 14:15, reported as a follow-up to the wide range. Wrote the analysis plan at 19:15, before any Narrow exam. **Problem:** my hit rate divided by all trial time, but Lee's Methods count only outward trials. **Fix:** `77af4a7`; old results kept in `results/old_hitrate/`. **Found:** Lee's training-time scoring uses a hard-coded 50 ms tick and its Fig. 5 starts at a 10 s trial time, implying 200-tick trials, whereas the released code runs 20 ms ticks (500-tick timeout): the likely reason my success is higher. **Problem:** I started the exam grid without first moving the old results, so new rows were appended to old files. **Fix:** stopped, moved files out, reran cleanly.

**5 Dec.** Added charge share on the true target (`a9397b8`). **Found:** with temperature 1 the softmax caps any one target at 25.4% of the charge (chance 11.1%), which explains why "biggest charge on the true target" is a weak measure. **Problem:** while editing I accidentally deleted the timeout and wrong-target counters; restored before committing. Trained Baseline, Narrow and Wide seeds 5-8 (n = 8 per group).

**6 Dec.** Added `run_exams.sh` (`5edf19b`). **Problem:** first run failed silently (zsh again: `E="python -m ..."` not split; fixed with an array `E=(...)`). Second run: I edited the wrong wave line, so it examined narrow and wide twice and baseline not at all, and two copies ran at once. **Fix:** stopped everything, moved partial files to `results/messy/` and `results/aborted/`, ran once cleanly. All files complete (grid 25 x 11 rows, delay 25 x 6, curves 24 x 26). Final figures, pre-registered H2 test (Narrow minus Baseline -0.18 targets/min, 95% CI [-0.49, 0.20]): not supported. Wrote the follow-up plan at 21:10 (2 x 2: Hard fixed x1.3, Hard DR 0.8 to 1.8) before training any follow-up copilot. Added `configs/` and `train.sh` (`4689a86`); verified the configs reproduce exactly the commands used for every run. Launched Hard fixed seeds 1-4 at 21:07 (an accidental second launch at 21:11 stopped itself with `FileExistsError`; training unaffected, but it overwrote the progress logs).

**7 Dec.** **Problem:** the laptop shut down overnight (battery), stopping Hard fixed s1-s4 at about 950k of 1.2M steps. They cannot be continued (random state lost; every copilot must be trained identically). **Fix:** moved them to `runs/_incomplete/`, retrained from scratch at 10:04, finished 14:09. Prevention: charger checked, "prevent sleep on power adapter" on, caffeinate running. Added `stats.py` (`a619628`) and the trajectory figure (`8195bf0`). **Found:** the first trajectory version used seed 1 of every group, which happened to misrepresent the 8-seed results; now each group shows its median-ranked seed (Baseline s1, Narrow s5, Wide s7). Fixed straight-line artefacts from the cursor reset. Launched Hard fixed seeds 5-8 at 14:14 with `train.sh`.

**7 Dec (later).** Two literature searches (Edison Scientific) to build Related Work; every paper still to be opened and checked before citing. **Found:** Lee et al.'s 2024 preprint Methods state that the closed-loop tasks ran at 20 Hz (50 ms ticks), which supports the tick-length explanation from 4 Dec. **Found (statistics):** a DR copilot draws an extra random number at every reset, so its random stream separates from Baseline's straight away: "seed 3" in two conditions is a shared label, not a true pair (Patterson et al. 2024). **Decision:** keep the pre-registered paired test and add an exact unpaired permutation test (all 12,870 splits of 8 + 8), reporting both. Launched Hard DR seeds 1-4 at about 18:35.

**8 Dec.** Hard DR seeds 5-8 finished 04:06; all 40 copilots of the 2 x 2 trained. Changed `run_exams.sh` to take group names, so it can run one group without repeating the others (and one command reruns everything). Exams for Hard and Hard DR finished 14:03; every file complete. Added the unpaired test to `stats.py`. **Results (follow-up, Holm across Q1-Q2 at this point):** Q1 Hard fixed minus Baseline on high-noise advantage = -0.93 (95% CI [-1.20, -0.64], unpaired p < 0.001, d = -2.9): training on a noisier user hurts, even at the noise level it was trained on. Q2 Hard DR minus Hard fixed = +0.12 (CI [-0.19, 0.43], p = 0.47): variety on top of difficulty does not help. Old results (Narrow, Wide) unchanged by the new code. Plots now take group names; follow-up figures made. **Found:** both Hard copilots plateau by about 0.4 to 0.6M steps at a lower level than Baseline, so their deficit is not a training-budget effect (unlike Wide DR, still rising at 1.2M). **Pre-registration (14:23, before training):** follow-up Q3, Easy fixed x0.75 vs Baseline on high-noise advantage, unpaired test primary, Holm across Q1-Q3. My prediction: Easy better, because a cleaner user gives a clearer learning signal. Added `configs/easy.args`; launched Easy seeds 1-4 at about 14:25. **Problem:** two commits I thought I had made were not made, and an amend went in before the file was saved (`tests = tests = [`). **Fix:** saved, amended, checked (`d7b044c`).

**9 Dec.** Easy seeds 5-8 finished 01:50; all 48 copilots trained. Easy exams finished 07:18; every file complete. **Result Q3: prediction not supported.** Easy minus Baseline = -0.21 (CI [-0.53, 0.11], unpaired p = 0.25, Holm p = 0.50), and 96% of Baseline's advantage at x1. Mean high-noise advantage by training noise: Easy x0.75 1.44, Baseline x1.0 1.65, Narrow (mean x1.0) 1.47, Hard DR (mean x1.3) 0.85, Hard fixed x1.3 0.72, Wide (mean x1.5) 0.70: flat up to x1, then roughly halved by x1.3. **Found:** Easy learns fastest at the start (about 22% success at 50k steps vs about 2% for Baseline) but finishes level with Baseline. Added `plot_summary.py` (advantage vs mean training noise), descriptive only, no extra tests (`3e13f99`). **Decision:** no Narrow vs Easy test: not planned, and the two are nearly identical. **Problem:** the summary script was first saved in `figures/`, then in the repository root, so the old version kept running. **Fix:** moved it to `SJtools/copilot/`. Committed the final results, figures and `requirements-lock.txt` (`c96943b`). **Problem:** the `.gitignore` lines for the old result folders were not saved, then two lines got glued together (the file had no final line break), and one old file is literally named `test.csv]`. **Fix:** rewrote the lines with `printf`, checked with `git status` before committing; old folders stay on the laptop only. Checked Lee et al.'s published paper: Extended Data Fig. 5 shows 8 copilots trained with identical settings (mean +- SEM), the same n as mine, but no robustness tests and no statistics between conditions. Replaced the README with one for this project; Lee et al.'s kept as `README_original.md` (`997e961`).

## Still to do

- GitHub repository (public) and a `submission` tag; clean-copy test following the README.
- Move these notes into the repository as `LABNOTES.md` (last step before tagging).
- Verify every reference; write the paper; AI acknowledgement; supplementary zip.

---

# Extensions A–C (from 12 Dec)

**Where.** This work runs in a separate copy of the repository, `bci_raspy_ext/` (APFS clone of `bci_raspy/` at commit `de099c1`, made 12 Dec 18:46), on branch `extensions`. The original `bci_raspy/` folder and the lab notes one folder up are not touched. These notes are a copy of `../LABNOTES.md` as of 12 Dec, kept here so the pre-registration and every later entry are committed with timestamps.

## Pre-registration, 12 Dec 2026 18:48, before any extension run

**Authorship of the predictions.** I asked Claude Code (an AI coding assistant) to write the three predictions for me. They are its predictions, written after it read the code and the existing results (`results/`, `LABNOTES.md`) but before any extension code was written or run. They are recorded here unchanged, and the outcome will be scored against them as written.

**Code facts the design relies on (checked by reading the code, 12 Dec).**
- The copilot sees 4 numbers per tick: cursor position (2) and the decoder's velocity (2). `-obs targetEnd` in `common.args` turns on nothing (it is not one of the names `TaskCopilot.py` looks for), so the observation contains no hold time, no target positions and no target identity. Training logs confirm "Observation Space: 4".
- `center_out_back` sets `ignoreWrongTarget = True`: a cursor on a non-prompted target is treated as on no target, so wrong-target hits cannot happen in this task. All 735 existing grid and delay rows have `out_n_wrong = 0` and `all_n_wrong = 0`.
- The copilot's 9 charges (8 radial targets + centre) are computed in `ActionCTarget.calc_copilot_charge_vel` (`modules/SJutil/TaskCopilotActionType/CTarget.py`): softmax of the rescaled actions, then a pull towards each target weighted by its charge. The decoder velocity is added separately and does not depend on the charges.
- All copilots were trained with hold time 2.0 s (`common.args`); `evaluate.py` hard-codes 2.0 s.

**Common to all three.** Same evaluation as the paper: final model, deterministic actions, eval seed 1000, 400 trials per level (outward trials only scored), fixed surrogate user, no-copilot control = copilot pull set to zero. Advantage = copilot outward hit rate minus no-copilot outward hit rate (targets/min) at the same setting. One value per copilot, 8 copilots per group. Between-group tests: mean difference, bootstrap 95% CI (10,000 resamples), exact unpaired permutation test (all 12,870 splits; primary, as for Q1–Q3) and paired sign-flip test (secondary), with Cohen's d. Within-copilot comparisons (the same copilot under two test settings) are true pairs, so the exact paired sign-flip test is primary there. Holm correction across the five extension tests marked **[Holm]** below, separately from H2 and Q1–Q3. Everything in `SJtools/copilot/stats_ext.py` → `results/stats_ext.csv`. Two-sided tests, alpha 0.05.

### Extension A. Hold time 0.5 s (testing only)

- **Question.** Does the copilot's benefit, and the Hard-fixed penalty (Q1), depend on the 2 s hold time it was trained and tested with?
- **Prediction (Claude Code).** With a 0.5 s hold, every group's high-noise advantage stays positive, but the Baseline's high-noise advantage is smaller than at 2.0 s, because much of the copilot's benefit at 2 s comes from keeping a noisy cursor inside the target for the whole hold, which matters less when the hold is short. Hard fixed − Baseline stays negative (95% CI below zero).
- **Design.** New option `-holdtime` in `evaluate.py` (default 2.0, so every existing command is unchanged); sets both hold and dwell thresholds, as `holdtime=` does now. All 48 copilots and the no-copilot control at noise ×1, ×1.2, ×1.5 (delay ×1), hold 0.5 s. Output `results/hold05_<run>.csv`, `results/hold05_off.csv`. No retraining: copilots trained at 2.0 s are tested at 0.5 s.
- **Metric.** High-noise advantage at hold 0.5 = mean advantage over ×1.2 and ×1.5. For the hold comparison, the hold 2.0 value is the mean over the same two levels from the existing `grid_*.csv` files.
- **Tests.** A1 **[Holm]**: Hard fixed − Baseline at hold 0.5 (unpaired primary, paired secondary, as stats.py). A2 **[Holm]**: Baseline, hold 0.5 − hold 2.0 (same copilots: paired sign-flip, bootstrap CI). Descriptive: the same hold difference with bootstrap CI for every group, and the advantage at ×1.

### Extension B. Feedforward PPO (no LSTM), 16 copilots

- **Question.** Does the copilot need memory, and does the Hard-fixed penalty depend on it?
- **Prediction (Claude Code).** The feedforward copilot trained at ×1 (ff_normal) has a smaller high-noise advantage than the LSTM Baseline, because with only the current cursor position and decoder velocity it cannot average the user's noisy, slowly changing aim over time to infer the goal. Training on the noisier user still hurts without memory (ff_hard − ff_normal negative), by about as much as with memory, so the difference of differences has a 95% CI that includes zero.
- **Design.** `configs/ff_normal.args` (noise ×1) and `configs/ff_hard.args` (noise ×1.3) with `-model=PPO`; everything else from `common.args` (the model line is overridden). Same policy head as the LSTM (MLP 64-64 for actor and critic, which is SB3's default after the LSTM), same 4 observations, seeds 1–8, 1.2M steps, checkpoint every 50k. Trained with `train.sh`, 4 at a time. Tested with `run_exams.sh` (noise grid, delay grid, learning curves) exactly like the other groups; `evaluate.py` loads PPO or RecurrentPPO according to the saved model. Any code change train.py needs for PPO to get the same seed and gamma as RecurrentPPO is reported before training.
- **Metric.** High-noise advantage (mean over ×1.2–×1.5), as in the paper.
- **Tests.** B1 **[Holm]**: ff_hard − ff_normal. B2 **[Holm]**: ff_normal − normal (does memory matter). B3: (ff_hard − ff_normal) − (hard − normal), group means, bootstrap 95% CI (each of the four groups resampled independently, 10,000 times); not in the Holm family.

### Extension C. Missing targets (testing only)

- **Question.** Does the copilot still help when some of the targets it was trained with are absent, and does the Hard − Baseline difference hold?
- **Prediction (Claude Code).** Removing 2 of the 7 distractor targets slightly increases every group's advantage (k=2 − k=0 ≥ 0), because charge the copilot puts on removed targets is redistributed partly to the true target; the change is small (95% CIs may include zero at ×1). Hard fixed − Baseline stays negative at k=2 (95% CI below zero).
- **Design.** New option `-n_missing k` in `evaluate.py` (default 0). On each outward trial, k of the 7 radial targets that are not prompted are removed. They are chosen uniformly at random without replacement, by a separate generator seeded from (eval seed, outward-trial number), so the choice does not use the global random stream: the user, the targets and everything else are identical to k=0 except for the copilot's pull. Removed targets get zero charge, the remaining charges (other radial targets, the true target and the centre) are rescaled to sum to 1. Back-to-centre trials have nothing removed. Removed targets cannot be wrong-target hits (no wrong hits exist in this task, see above); the decoder is unchanged; the copilot is not told which targets are missing (its observation has no target information). At k=0 the code path returns the original charges unchanged. The no-copilot control runs with the same option and the same removed targets; since it has no copilot pull, it should be identical to k=0 (checked, not assumed). All 48 copilots and the control at k = 0, 2, 4, noise ×1 and ×1.5 (delay ×1, hold 2.0). Output `results/missing_<run>.csv`, `results/missing_off.csv`. Charge share on the true target is computed from the charges actually applied.
- **Metric.** Advantage at ×1.5 (primary, the only high-noise level tested) and at ×1.
- **Tests.** Per group and noise level: advantage k=2 − k=0 (same copilots: mean, bootstrap 95% CI, paired sign-flip p), descriptive, not corrected. C1 **[Holm]**: Hard fixed − Baseline at k=2, ×1.5 (unpaired primary, paired secondary). k=4: descriptive only.

**What would make me stop and check before continuing:** any default-settings check that does not reproduce the existing row exactly; a no-copilot control that changes with k; any wrong-target hit; a feedforward run that fails to learn (success near 0 at 1.2M steps).

## Extension log

**12 Dec 18:48.** Pre-registration committed (`82330db`).

**12 Dec 18:50. Extension A code.** Added `-holdtime` to `evaluate.py` (default 2.0) (`a736b30`). **Check:** re-ran normal_s1 at noise x1 (400 trials, eval seed 1000) into a scratch file: the row matches the existing `results/grid_normal_s1.csv` row exactly in every column except `wall_s` (out_success_pct 76.0, out_hit_rate_per_min 6.28766, 48 timeouts, charge share 14.26328). Note: the hold05 files do not record the hold time in a column; the file name (`hold05_`) is the record.

**12 Dec 18:53. Extension C code.** Added `-n_missing` to `evaluate.py` (`5789961`). It replaces the charge function only when k > 0; with the option absent or 0 nothing is installed. When the option is given, the row gets an extra `n_missing` column. **Checks:** (1) no option and (2) `-n_missing 0`: normal_s1 at x1 matches the existing grid row exactly (apart from the extra column and `wall_s`). (3) A debug copy (scratch folder, not committed) printed the removed targets for 12 trials at k=2: removal only on outward trials, always 2 of the 7 radial targets that are not prompted, never the prompted target or the centre; charges sum to 1 and removed targets get exactly 0 on every tick (2,087 ticks). (4) normal_s1, x1, k=2, 400 trials: 0 wrong hits, charge share on the true target 18.4% (14.3% at k=0) as intended; success 66.5% (76.0% at k=0). This one copilot goes against the predicted direction; noted here, not acted on (a check, not the analysis).

**12 Dec 18:54.** Added `run_ext.sh` (same settings as `run_exams.sh`, new output files only). Launched under `caffeinate -i`: hold05 for all six groups (8 copilots + control at a time), then missing. Logs `logs/exams_hold05.log`, `logs/exams_missing.log`.

**12 Dec 19:00. Extension B check (before any training).** `train.py` picks `MlpPolicy` when `-model=PPO`, with the same 4-number observation (the environment does not depend on the model). Installed library defaults (SB3 1.6.2 / sb3-contrib 1.6.2) are identical for PPO and RecurrentPPO (n_epochs 10, gae_lambda 0.95, clip 0.2, ent_coef 0, vf_coef 0.5, max_grad_norm 0.5, lr 3e-4); n_steps and batch size are passed explicitly. The PPO branch passes `net_arch=[{pi:[64,64], vf:[64,64]}]`, which equals SB3's default head used after the LSTM (RecurrentPPO: separate 256-unit LSTMs for actor and critic, then 64-64). **Problem:** the PPO branch does not pass `seed=args.seed` or `gamma=args.gamma`, so a PPO copilot would train with gamma 0.99 (not 0.98901) and SB3 left unseeded. Fixing this needs a code change to train.py; stopped here to ask before training (as the brief requires). `evaluate.py` also loads only RecurrentPPO; that change waits until the A and C runs finish, because every test re-reads `evaluate.py`.

**12 Dec 21:26. Extensions A and C runs finished.** Wall time: hold05 18:54 to 19:35 (41 min, 6 waves of 8 copilots + control); missing 19:35 to 21:26 (1 h 51 min). Every file complete (49 hold05 files x 3 rows, 49 missing files x 6 rows). Added `stats_ext.py` and ran it on A and C (`results/stats_ext.csv`, printout in `logs/stats_ext_AC.log`). Holm p-values are provisional (3 of the 5 family tests; B not run yet).

**Checks.** (1) All 98 k=0 rows in `missing_*.csv` are identical to the matching existing `grid_*.csv` rows (noise x1 and x1.5, every copilot, all metric columns). (2) The no-copilot control is identical at k = 0, 2, 4 (4.192 and 0.3629 targets/min at x1 and x1.5), as designed. (3) 0 wrong-target hits in all missing files.

**Result A: prediction not supported (and surprising).** At hold 0.5 s the user alone improves far more than with the copilot: no-copilot outward hit rate 10.08 / 6.25 / 3.08 targets/min at x1 / x1.2 / x1.5 (4.19 / 2.02 / 0.36 at hold 2.0). Mean high-noise advantage (x1.2, x1.5) at hold 0.5: Baseline +0.233, Easy -0.216, Narrow -0.321, Hard DR -1.510, Hard -1.763, Wide -1.764 (hold 2.0: 1.611, 1.417, 1.370, 0.804, 0.672, 0.685). At x1 the Baseline is slightly worse than no copilot (-0.096): 88.1% outward success vs 95.0% for the user alone, though its hits are faster (4.73 s vs 5.43 s). A2 Baseline hold 0.5 - hold 2.0 = -1.378 (95% CI [-1.773, -1.034], paired p = 0.0078). A1 Hard - Baseline at hold 0.5 = -1.996 (CI [-2.562, -1.428], unpaired p = 0.0005, d = -2.79). The predicted direction of A2 and A1 holds, but "every group's advantage stays positive" does not: five of six groups are below zero. Stopped here to report before continuing.

**Result C: prediction partly not supported (direction depends on noise).** At x1, removing targets lowers every group's advantage (Baseline k=2 - k=0 = -0.622, CI [-0.879, -0.368]; k=4 = -2.122). At x1.5 it raises every group's advantage (Baseline k=2 - k=0 = +0.719, CI [0.465, 0.966]; k=4 = +0.992). C1 Hard - Baseline at k=2, x1.5 = -0.519 (paired CI [-0.805, -0.334]; unpaired CI [-0.972, -0.055], unpaired p = 0.053, provisional Holm p = 0.053); at k=0, x1.5 the same difference is -0.597 (unpaired p = 0.0003). Stopped here to report before continuing.

**13 Dec. Extension B approved and started.** After discussing A and C (kept as robustness checks of Q1, see the discussion in chat on 13 Dec), Ruxandra approved the train.py fix.
- `7de6c14` train.py: the PPO branch now passes `seed=args.seed, gamma=args.gamma`, as the RecurrentPPO branch does. The RecurrentPPO line is unchanged.
- `b3d7568` `configs/ff_normal.args` (`-model=PPO`) and `configs/ff_hard.args` (`-model=PPO`, `-noise_scale 1.3`). `train.sh ff_hard check` shows common.args then the condition; argparse keeps the last `-model`, so PPO is used (confirmed below).
- `e9e6dd0` evaluate.py: loads RecurrentPPO or PPO according to the policy class saved in the model file (every existing copilot saves `RecurrentActorCriticPolicy`, so it still loads as RecurrentPPO). **Check:** normal_s1 at noise x1 reproduces the existing grid row exactly (all columns except `wall_s`).
- **Smoke tests** (folders `SJtools/copilot/runs/_smoke_ff_a`, `_b`, `_c`; not used for results): two 4,096-step PPO runs with seed 1 give identical weights; the saved model is a plain `ActorCriticPolicy` with `net_arch [{pi:[64,64], vf:[64,64]}]`, gamma 0.98901, seed 1. Those two runs stopped at Lee's end-of-training evaluation with `FileNotFoundError` for `best_model.zip`, only because 4,096 steps is shorter than the first evaluation (every 8,192 steps); a 16,384-step run completed normally (2 min 7 s), with the same files as the LSTM runs (checkpoints, best and last model), and `evaluate.py` tested it as PPO (0% success after 16k steps, as expected this early).
- **10:47 launched** four batches of 4 with `train.sh` (ff_normal 1-4, ff_hard 1-4, ff_normal 5-8, ff_hard 5-8), each batch starting when the last finishes, under `caffeinate -i -s`, on AC power. Batch start and end times go to `logs/train_ff_batches.log`; per-run logs `logs/ff_*_s*.log`.

**13 Dec 11:12. B batch 1 (ff_normal s1-s4) finished: 24.5 min wall time for 4 in parallel** (LSTM batches took 3.1 to 7.5 h; no LSTM forward/backward passes through time, so much cheaper). All four reached 1,196,032 logged steps with 24 checkpoints. Learned, not stuck: Lee's built-in end-of-training score (100 trials, outward and back, `normal_target`) is 96/100 for the last model of every seed (LSTM normal_s1: 97/100). This crude score cannot tell whether memory matters; the pre-registered exams will. Batch 2 (ff_hard s1-s4) started automatically at 11:12.

**13 Dec 12:41. Extension B training finished: all 16 copilots trained.** Batch times from `logs/train_ff_batches.log`: ff_normal 1-4 10:47:55 to 11:12:27; ff_hard 1-4 11:12:27 to 11:37:00; ff_normal 5-8 11:37:00 to 12:12:33; ff_hard 5-8 12:12:33 to 12:41:06 (added to the compute table). All 16 reached 1,196,032 logged steps with 24 checkpoints each. Lee's end-of-training score (`normal_target`, 100 trials, at the training noise): ff_normal 96, 96, 96, 96, 96, 98, 91, 100; ff_hard 76, 81, 75, 71, 73, 77, 67, 75. The LSTM groups on the same score: normal 97, 97, 97, 94, 97, 89, 90, 89; hard 58, 75, 79, 65, 80, 74, 66, 74. The lower ff_hard score matches the LSTM hard runs (it is measured at x1.3), so nothing failed to learn. Next: `run_exams.sh ff_normal ff_hard` (the no-copilot control is only re-run with the `normal` group, so `grid_off.csv` and `delay_off.csv` are not touched).

**13 Dec 15:13. Extension B exams finished.** `run_exams.sh ff_normal ff_hard`, 12:43:45 to 15:13:07 (ff_normal wave 1 h 12 min, ff_hard wave 1 h 18 min, 8 copilots at a time). Every file complete (16 x grid 10 rows, delay 5 rows, curve 25 rows). The no-copilot files were not re-run (only the `normal` wave does that); `git status` shows no tracked file changed. **Checks:** every ff row was tested with its own model (label and seed match the model path); the saved policy is `ActorCriticPolicy` (feedforward); the training command ends `-model=PPO -noise_scale 1.3` for ff_hard; 0 wrong hits.

**Stats (final, `results/stats_ext.csv` replaces the provisional A+C version, which stays in git history; printout `logs/stats_ext_final.log`).** Holm now across all 5 tests.
- B1 ff_hard - ff_normal (high-noise advantage, x1.2-x1.5) = -0.450 (unpaired CI [-0.810, -0.131], p = 0.022, d = -1.22; Holm p = 0.066).
- B2 ff_normal - normal = -0.177 (unpaired CI [-0.504, 0.187], p = 0.363, d = -0.47; Holm p = 0.363).
- B3 (ff_hard - ff_normal) - (hard - normal) = +0.476 (bootstrap CI [0.020, 0.900]).
- Final Holm for the others: A1 p = 0.0023, A2 p = 0.031, C1 p = 0.107.
- Group mean advantage (targets/min) at x1: ff_normal 2.37, normal 2.11, ff_hard 0.93, hard 0.29; at x1.5: 1.26, 1.30, 0.97, 0.70. Learning curves: ff_normal reaches the Baseline's level; ff_hard ends a little above Hard fixed.

**Result B: prediction mostly not supported (surprising).** Without memory the copilot is not measurably worse (B2 CI includes zero; at x1 the feedforward one is if anything better). Training on the noisier user still hurts the feedforward copilot (B1 negative, but not significant after Holm), and by about half as much as with the LSTM: the difference of differences excludes zero, against the prediction that it would include zero. Stopped here to report before anything further.

**Figures.** Added `SJtools/copilot/plot_ext.py` (new file names only): `figures/ext_A_holdtime`, `ext_B_feedforward`, `ext_C_missing` (.png, .pdf). The existing plot scripts were not run on the ff groups because they would overwrite the `*_followup` figures.

## Pre-registration, Extension D (memory-wipe test), 13 Dec 2026, before any code change or run

**Why.** Extension B found no measurable benefit of memory (B2 ff_normal - normal = -0.177, CI [-0.504, 0.187]). Two explanations: (1) the trained LSTM copilots do not use their memory; (2) the task gives memory little to add. After discussing B, Ruxandra asked for this test and for a code reading of explanation 2. Predictions again written by Claude Code, before any run.

**Code facts (read 13 Dec, `SJtools/copilot/env.py` `normalTargetSoftmax`, `modules/SJutil/TaskCopilot.py`).**
- The surrogate's aim is a direction to the target plus an angle error drawn from N(0, (pi/3) x noise), held for 15-30 ticks, then redrawn (relative to the current cursor position), with a 10-15 tick linear blend between old and new aim. On top, a per-tick jitter N(0, 0.03 x noise) on each axis (speed about 0.5). So most of the noise is a slowly changing aim error, not tick-to-tick noise.
- The copilot's velocity input is that velocity, rebuilt exactly from the surrogate's output (`softmax_to_vel`, no smoothing); no history is stacked (`-history` default [1, 0]).
- Outward trials start at the centre, so the cursor position is roughly the running sum of all past user velocities (plus the copilot's own pull). The observation therefore already carries a time average of the aim, which a feedforward copilot can use. This supports explanation 2 but does not test it.

**Design.** New option `-lstm_reset` in `evaluate.py` (off by default; when off, nothing changes). When on, the LSTM's hidden state is reset to zero before every tick (`episode_start = True` on every call to `predict`), so each action depends only on the current observation: the same trained network, with its memory removed. Actions are deterministic and use no random numbers, so the user, targets and trials are the same as in the existing grid (true pairs). All 48 LSTM copilots at noise x1, x1.2, x1.3, x1.4, x1.5 (delay x1, hold 2.0, eval seed 1000, 400 trials). Output `results/wipe_<run>.csv`, with an extra `lstm_reset` column. The no-copilot control is the existing `results/grid_off.csv` (it has no copilot, so the option cannot change it). Comparison values: existing `grid_<run>.csv` at the same levels.

**Metric.** High-noise advantage (mean over x1.2-x1.5), as in B; advantage at x1 descriptive.

**Prediction (Claude Code).** Wiping memory changes the Baseline's high-noise advantage little: D1 (Baseline, wiped - intact) has a 95% CI that includes zero. For Hard fixed, wiping does not hurt: D2 (Hard, wiped - intact) is at least zero (CI includes zero or lies above it), because B suggested memory, if anything, hurts the copilot trained on the noisier user.

**Caveat set in advance.** A zero hidden state may be unlike any state the network met in training, so a drop after wiping could come from that mismatch, not from lost information. A drop therefore does not prove the memory carries useful information; no drop does show the trained copilot does not need it.

**Tests.** D1 **[Holm D]**: Baseline wiped - intact; D2 **[Holm D]**: Hard fixed wiped - intact. Same copilots: exact paired sign-flip test (primary), bootstrap 95% CI. Holm across D1-D2 only (a new family, separate from A-C and Q1-Q3). Descriptive: wiped - intact for every group; wiped Baseline vs ff_normal (unpaired, no p-value reported as a test). Everything in `stats_ext.py` → `results/stats_ext.csv`; figure `figures/ext_D_memorywipe` by `plot_ext.py`.

**Stop if:** with `-lstm_reset` off, the normal_s1 x1 row differs from the existing one; the wiped run uses different trials (checked by the outward trial count and the no-copilot file being untouched); any wrong hit.
