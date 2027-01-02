# Robustness of a BCI copilot to noisier and slower users

Code, configurations and raw results for the BIOE70077 (Reinforcement Learning for Bioengineers, Imperial College London) research paper by Ruxandra Cocu, 2026–27.

This repository is a fork of the code released with Lee et al., "Brain–computer interface control with artificial intelligence copilots", *Nature Machine Intelligence* 7, 1510–1523 (2025), doi:10.1038/s42256-025-01090-y. It starts from `kaolab-research/bci_raspy` commit `43a6355` (Zenodo doi:10.5281/zenodo.15164641). Lee et al.'s original README is kept as `README_original.md`.

Online repository: https://github.com/ruxandracocu/BCI-copilot-robustness. The submitted version is on the `extensions` branch, and the paper names the exact commit. There is no dataset to download: every result comes from the simulator in this repository.

## The question

Lee et al. train a recurrent PPO copilot against one fixed simulated (surrogate) user. This project asks:

1. How does the copilot's benefit change when the user is noisier or slower than the one it was trained on?
2. Does training on a different user, either a fixed noisier or cleaner one or a randomised range of users (domain randomisation), make it more robust?

3. What does the copilot rely on: does it need its memory (LSTM)?

All experiments use simulated users only.

### Hypotheses and tests

The main measure is the **high-noise advantage**: the copilot's outward hit rate minus the no-copilot hit rate (targets per minute), averaged over test noise ×1.2, ×1.3, ×1.4 and ×1.5. Each comparison uses one value per copilot, 8 copilots per group. H1, H2 and Q1–Q3 were written down before any of their results were seen. The Wide DR comparison was written into the 4 Dec plan after the first Wide DR noise grid had been seen, so it is not blind.

| Label | Comparison | Prediction | Written down |
|---|---|---|---|
| H1 | Baseline: share of its ×1 advantage it keeps at ×2 | Loses at least 50% (keeps 50% or less) | 22 Nov 2026, before any code was run. Record quoted in `LABNOTES.md`, 26 Dec entry |
| H2 (primary) | Narrow DR − Baseline | Narrow DR has the larger high-noise advantage | 4 Dec, before any Narrow DR test |
| Secondary | Wide DR − Baseline | No predicted direction | 4 Dec, after first Wide DR results |
| Q1 | Hard fixed − Baseline | No predicted direction | 6 Dec, before training any follow-up copilot |
| Q2 | Hard DR − Hard fixed | No predicted direction | 6 Dec, before training any follow-up copilot |
| Q3 | Easy fixed − Baseline | Easy fixed has the larger high-noise advantage | 8 Dec, before training Easy fixed |
| A1, A2 | Hold time 0.5 s: Hard fixed − Baseline; Baseline at 0.5 s − 2.0 s | See `LABNOTES.md` | 12 Dec, before any A run |
| B1, B2, B3 | Feedforward copilots: FF Hard − FF Baseline; FF Baseline − Baseline; difference of differences | See `LABNOTES.md` | 12 Dec, before any B run |
| C1 | Two targets removed, test noise ×1.5: Hard fixed − Baseline | See `LABNOTES.md` | 12 Dec, before any C run |
| D1, D2 | LSTM memory wiped − intact: Baseline; Hard fixed | See `LABNOTES.md` | 13 Dec, before any D run |
| E1, E2, E3 (exploratory) | New feedforward copilots: ×1.3 throughout − ×1 throughout; ×1 then ×1.3 − ×1.3 throughout; ×1 then ×1.3 − ×1 throughout | See `PLAN_E_F_G.md` | 1 Jan 2027, before any E run |
| E4, E5, E6 (exploratory) | Copilots given the hand-written rule's running evidence: trained at ×1 − the same without it; trained at ×1.3 − trained at ×1; trained at ×1 − the rule | See `PLAN_E_PART2.md` | 1 Jan 2027, after E1 to E3, before any E4 to E6 run |
| E7, E8 (exploratory) | Copilots told the true goal: trained at ×1 − the same with the evidence instead; trained at ×1.3 − trained at ×1 | See `PLAN_E_PART3.md` | 2 Jan 2027, after E4 to E6, before any E7 or E8 run |
| F1 (exploratory) | Baseline − a hand-written goal-inference rule | See `PLAN_E_F_G.md` | 1 Jan 2027, after a check at ×1 |
| G (descriptive) | Lee et al.'s released copilot in this study's test | none | 1 Jan 2027 |

The predictions for A to G are in `LABNOTES.md`, `PLAN_E_F_G.md`, `PLAN_E_PART2.md` and `PLAN_E_PART3.md`, written before the runs. Two contrasts that were not planned (V1, V2 in `results/stats_efg.csv`) compare average noise directly with variety. Analyses E to G ran on a cloud Linux machine.

H2 is tested on its own. Q1–Q3 are corrected together with Holm's method. A1, A2, B1, B2 and C1 form a second Holm family, D1 and D2 a third, E1 to E3 a fourth, E4 to E6 a fifth, and E7 and E8 a sixth. Each test reports the mean difference, a bootstrap 95% CI, effect sizes, and exact paired and unpaired permutation p-values (see "How the tests work"). The results are in `results/stats.csv` (H2, Wide DR, Q1–Q3), `results/h1.csv` (H1) and `results/stats_ext.csv` (A–D), and `results/table_tests.csv` lists every planned test.

## Main findings

**Read this before opening the result files:** the `eval_seed` column says 1000 in every file except `control_seed*.csv`, and that is wrong. Each copilot was really tested with its training seed (the `train_seed` column, 1 to 8). See "How the tests work".

- The copilot's benefit grows as the user gets noisier: 1.5× the user alone at Lee et al.'s noise level, 3.4× at ×1.5. It also helps strongly with slower users, without being trained on them.
- What matters is the average noise of the training user, not its variety. Training on a cleaner user (×0.75) or a range around ×1 costs little; training on a noisier user (×1.3 fixed or randomised, or a wide range averaging ×1.5) roughly halves the high-noise advantage.
- Domain randomisation did not improve robustness over Lee et al.'s fixed user in any of the ranges tested.
- Copilots trained without memory do about as well as the LSTM ones (no measurable difference), but wiping the memory of a trained LSTM copilot costs about 1 target/min at high noise.
- With a 0.5 s hold instead of 2 s, the Baseline's high-noise advantage almost disappears and the other LSTM groups do worse than no copilot. The Hard fixed penalty remains.
- A hand-written goal-inference rule, with no learning, gives a far larger high-noise advantage than the Baseline: 5.51 against 1.64 targets/min (exploratory, analysis F). The copilot learns only part of the help that is possible.
- Lee et al.'s released copilot reaches 64.1% outward success in this study's test (range over eight test users 59.5 to 67.5%), so the test itself is comparable with theirs (analysis G).
- Copilots that are also given the hand-written rule's running evidence about the goal gain 2.35 targets/min at high noise over the same copilots without it (3.60 against 1.25), but stay 2.00 below the rule (exploratory, analysis E, second part). Copilots that are told the goal gain 9.70, so not knowing the goal is the main limit on the help (third part).
- Why a noisier training user hurts is only partly answered. The penalty stays when the goal evidence is handed over (−0.84, 95% CI −1.29 to −0.42), although that evidence is itself noisier with a noisier user. With the true goal as an input the estimated penalty is zero (0.03, 95% CI −0.89 to 0.89), but the interval is wide. Starting with the standard user and switching to the noisier one did no better than the noisier user throughout (exploratory, analysis E).

Full results, statistics and discussion are in the paper.

## The surrogate user and the two dials

Lee et al.'s surrogate user aims at the target with an angular error (SD π/3), and picks a new aim every 16–30 ticks, turning to it over the first 10–14. It adds jitter (SD 0.03 per tick). After the turn, `env.py` adds the jitter to the stored aim itself (`vel += ...` changes `chosenDirection2` in place), so it accumulates as a random walk until the next aim. This is Lee et al.'s code, left unchanged; it also means that a longer delay lets slightly more jitter build up. Two dials scale it; 1.0 reproduces Lee et al. exactly:

- **Noise scale** multiplies the aiming-error SD and the jitter.
- **Delay scale** multiplies the hold and turn times.

## What was changed in this study

Everything not listed here is Lee et al.'s code, unchanged. Changes are marked with a `# MODIFIED` comment.

| File | Change |
|---|---|
| `SJtools/copilot/env.py` | Noise and delay dials for the surrogate user (`NOISE_SCALE`, `DELAY_SCALE`; 1.0 = Lee et al.), and domain randomisation (a new noise scale drawn at every trial reset, training only) |
| `SJtools/copilot/train.py` | Command-line options `-seed`, `-noise_scale`, `-delay_scale`, `-noise_range`, `-delay_range`, `-gamma`, `-checkpoint_freq`, `-noise_switch`, `-evidence`, `-goal_input` and `-skip_eval` (analysis E); all random number generators seeded; plain PPO now gets the same seed and gamma as RecurrentPPO |
| `SJtools/copilot/evaluate.py` | New: tests a trained copilot (LSTM or feedforward) on a fixed user and writes one CSV row per test; options `-holdtime`, `-n_missing`, `-lstm_reset` for analyses A, C and D; `-rule` tests the hand-written rule instead of a model (F) |
| `SJtools/copilot/train.sh` | New: trains one condition for the given seeds, using `configs/` |
| `SJtools/copilot/run_exams.sh` | New: noise grid, delay grid and learning curves for each copilot |
| `SJtools/copilot/run_controls.sh`, `control.py` | New: the no-copilot control for test seeds 1 to 8, and the advantage computed against it |
| `SJtools/copilot/run_ext.sh` | New: test-only analyses A (`hold05`), C (`missing`) and D (`wipe`) |
| `SJtools/copilot/run_efg.sh`, `stats_efg.py` | New: runs and analyses E (order of training noise, rule's evidence as an input), F (hand-written rule) and G (Lee et al.'s released copilot) |
| `SJtools/copilot/reproduce.py` | New: one command that regenerates every statistic, table and figure from `results/` |
| `SJtools/copilot/stats.py`, `stats_ext.py` | New: statistical tests for H1, H2, Q1–Q3 and for A–D |
| `SJtools/copilot/make_tables.py` | New: the paper's results table, as LaTeX and CSV |
| `SJtools/copilot/plot_paper.py`, `plot_schematic.py` | New: the paper's figures |
| `SJtools/copilot/plot_grid.py`, `plot_curves.py`, `plot_summary.py`, `plot_ext.py`, `plot_trajectories.py` | New: extra figures, not in the paper |
| `configs/` | New: one settings file per condition; `common.args` holds the settings shared by all |

## Setup

Tested on a MacBook Air (Apple M1, 8 GB), macOS, CPU only, Python 3.8.20.

**Only want the statistics, tables and figures?** You don't need the full environment: `uv venv --python 3.8 .venv && source .venv/bin/activate && uv pip install numpy==1.24.4 pandas==2.0.3 matplotlib==3.7.3 PyYAML==6.0.1`, then go to "Quick route". Training and testing copilots needs everything below.

The environment was made with [uv](https://docs.astral.sh/uv/) (0.13.9), which also downloads Python 3.8:

```
uv venv --python 3.8 .venv
source .venv/bin/activate
uv pip install pip==23.0.1 setuptools==65.5.0 wheel==0.38.4
pip install --no-build-isolation gym==0.21.0
pip install -r requirements-lock.txt
```

Without uv, with Python 3.8 installed: `python3.8 -m venv .venv`, activate it, then run the three `pip install` lines (first `pip install pip==23.0.1 setuptools==65.5.0 wheel==0.38.4`).

`requirements-lock.txt` lists the exact package versions used (including `stable-baselines3==1.6.2`, `sb3-contrib==1.6.2`, `gym==0.21.0`, `torch==2.1.0`). `gym==0.21` only builds with these older `pip`, `setuptools` and `wheel` versions and without build isolation, so it is installed on its own first. Run every command below from the repository root.

## Conditions

| Name in code | Name in paper | Training user (noise scale) | Seeds |
|---|---|---|---|
| `normal` | Baseline | fixed ×1.0 (Lee et al.) | 1–8 |
| `narrow` | Narrow DR | random each trial, U[0.5, 1.5] | 1–8 |
| `robust` | Wide DR | random each trial, U[0.5, 2.5] | 1–8 |
| `hard` | Hard fixed | fixed ×1.3 | 1–8 |
| `harddr` | Hard DR | random each trial, U[0.8, 1.8] | 1–8 |
| `easy` | Easy fixed | fixed ×0.75 | 1–8 |
| `ff_normal` | FF Baseline | fixed ×1.0, no LSTM | 1–8 |
| `ff_hard` | FF Hard | fixed ×1.3, no LSTM | 1–8 |

Added on 1 January 2027 for analysis E, with seeds 9–16 and results in `results/efg/`: new copies of `ff_normal` and `ff_hard`; `ff_curr` (FF Switch: no LSTM, ×1.0 for the first 600,000 steps, then ×1.3); `ev_normal` and `ev_hard` (FF+Evidence: no LSTM, the rule's nine running scores added to the observation, ×1.0 or ×1.3).

`results/efg/` also holds two sets of scores from a separate study by the same author: `rule_tuning/` (the 25 settings of the rule, seeds 9 to 12, standard user) and `released_reward_setting/` (eight copilots retrained with the discount and reward setting of Lee et al.'s released copilot).

All other settings are identical: `configs/common.args` (RecurrentPPO, or plain PPO for the `ff_` conditions, 1.2 million steps, rollout 2,048, batch 512, γ = 0.98901, checkpoint every 50,000 steps) plus the defaults in `train.py` (for example learning rate 3e-4, constant).

## Reproduce everything

### Quick route: from the included results (about half a minute)

The raw test results for all 120 copilots are in `results/` (analyses E to G: `results/efg/`), so every statistic, table and figure can be regenerated without training:

```
python SJtools/copilot/reproduce.py
```

It runs each script below, then compares the new statistics and tables with the included ones and reports any difference.

| Paper item | Script | Output |
|---|---|---|
| Fig. 1 (schematic) | `plot_schematic.py` | `figures/paper_fig0_schematic` |
| Fig. 2 (learning curves) | `plot_paper.py` | `figures/paper_fig1_learning` |
| Fig. 3 (noise and delay) | `plot_paper.py` | `figures/paper_fig2_grids` |
| Fig. 4 (training noise) | `plot_paper.py` | `figures/paper_fig3_summary` |
| Fig. 5 (memory) | `plot_paper.py` | `figures/paper_fig4_memory` |
| Fig. 6 (hold time, missing targets) | `plot_paper.py` | `figures/paper_fig5_checks` |
| Fig. 7 (simple rule, released copilot, analysis E) | `stats_efg.py` | `figures/paper_fig6_baselines`, `results/stats_efg.csv`, `results/summary_efg.csv` |
| Table IV (every test) | `stats.py`, `stats_ext.py`, `stats_efg.py`, then `make_tables.py` | `paper/tables/tab_tests.tex`, `results/table_tests.csv` |

Tables I to III of the paper are descriptive and contain no results. To run one script on its own, use for example `python -m SJtools.copilot.plot_paper`. The trajectory figure (`plot_trajectories.py`, not in the paper) needs trained models, so it is only in the full route.

### Full route: train and test everything (about 3 days on the laptop above)

The tests append to existing files, so first move the included `results/` folder somewhere else (for example `mv results results_included && mkdir results`).

**1. Train** 64 copilots: 8 conditions × 8 seeds. Each call trains the given seeds in parallel in the background; logs go to `logs/`. Four LSTM copilots at once took 3.1 to 7.5 hours (about 50 hours for all 48), four feedforward ones 25 to 36 minutes.

```
mkdir -p logs
./SJtools/copilot/train.sh normal 1 2 3 4
./SJtools/copilot/train.sh normal 5 6 7 8
```

Repeat for `narrow`, `robust`, `hard`, `harddr`, `easy`, `ff_normal` and `ff_hard`, waiting for each batch to finish. `./SJtools/copilot/train.sh <condition> check` prints the settings a condition uses without training. A run is finished when the last line of its log with `total_timesteps` shows 1,196,032 (the log prints every 8,192 steps; training ends at 1,200,128). Models are saved in `SJtools/copilot/runs/<condition>_s<seed>/`.

**2. Test** every copilot (about 1.25 hours per condition when nothing else is running):

```
nohup ./SJtools/copilot/run_exams.sh normal narrow robust hard harddr easy ff_normal ff_hard > logs/exams.log 2>&1 &
```

For each copilot this writes `results/grid_<run>.csv` (10 noise levels, ×0.5 to ×3), `results/delay_<run>.csv` (5 delay levels, ×1 to ×2.5) and `results/curve_<run>.csv` (all checkpoints, for the learning curves). After the `normal` group it also runs the no-copilot control for test seeds 1 to 8 (`run_controls.sh`), which writes `results/control_seed<N>.csv`: 17 settings per seed, including the 0.5 s hold.

Then run the test-only analyses A, C and D on the 48 LSTM copilots, one after another (they took 41 minutes, 1 h 51 min and 3 h 4 min):

```
./SJtools/copilot/run_ext.sh hold05 normal narrow robust hard harddr easy
./SJtools/copilot/run_ext.sh missing normal narrow robust hard harddr easy
./SJtools/copilot/run_ext.sh wipe normal narrow robust hard harddr easy
```

Analyses E, F and G (the released model is in Lee et al.'s repository; leave the path out to skip G):

```
./SJtools/copilot/run_efg.sh 4 path/to/T8B_LSTM2_truedecay/last_model.zip
```

**3. Statistics and figures:** the quick route command, plus `python -m SJtools.copilot.plot_trajectories`.

## How the tests work

- Each copilot is tested with its final model, deterministic actions, and a fixed surrogate user (no randomisation). The test seed equals the copilot's training seed (1 to 8).
- 400 trials per noise or delay level (200 per checkpoint for the learning curves); trials alternate outward and back, and only outward (centre to target) trials are scored.
- Hit rate = outward hits per minute of outward trial time (Lee et al.'s definition).
- No copilot = the same task with the copilot's pull set to zero.
- Advantage = copilot hit rate minus no-copilot hit rate at the same level and with the same test seed (`results/control_seed<N>.csv`, computed in `SJtools/copilot/control.py`).
- **Correction, 25 Dec 2026.** `evaluate.py` set test seed 1000, but loading a copilot then reset the seed to the copilot's training seed. The `eval_seed` column therefore wrongly says 1000 in every result file except `control_seed*.csv`. The first version of the analysis subtracted one no-copilot run (which had really used seed 1) from every copilot. The control has since been run with all eight seeds and every statistic recomputed. The copilots' own results are unchanged. `evaluate.py` now sets the seed after loading. The old control files (`results/*_off.csv`) and the old statistics (`results/shared_control/`) are kept for the record.
- Charge share = the share of the copilot's charge on the true target, averaged over each trial.

`stats.py` reports, for each comparison, the mean difference in high-noise advantage (mean over noise ×1.2 to ×1.5), a bootstrap 95% CI (10,000 resamples, fixed seed), effect sizes, and exact paired (sign-flip) and unpaired (all 12,870 splits) permutation tests, with Holm correction across the follow-up questions. `stats_ext.py` uses the same formulas for A to D; comparisons of the same copilot under two test settings use the paired test. When each analysis was written down is shown in "Hypotheses and tests" above; the full record is in `LABNOTES.md`.

## Notes

- All random number generators are seeded, but reruns can differ by small floating-point amounts (thread scheduling, other hardware). Conclusions should not change.
- Training and test logs are in `logs/`: one `<condition>_s<seed>.log` per copilot, plus `exams_*.log`. `logs/_incomplete/` holds the four Hard fixed runs stopped at about 950k steps when the laptop shut down (7 Dec). They were retrained from scratch and are not used in the results.
- Trained models (`SJtools/copilot/runs/`) are not in the repository because of their size; the full route regenerates them.
- The author's local `SJtools/copilot/runs/` also contains early test runs from setting up (for example `dials_*`, `gamma_*`, `speed_par_*`); they are not used in the paper and are not in the repository.
- Differences found between Lee et al.'s paper and released code are listed in the paper and in `LABNOTES.md`. Where they differ, this project follows the released code.
- The lab record of every step, problem and decision is in `LABNOTES.md`.

## Supplementary folder

The zip submitted with the paper is this repository without the parts of Lee et al.'s code that the cursor copilot does not use (EEG recordings and decoders, audio, robotic arm). The commands in this README work from its top folder. In the terms of the coursework brief:

| Brief | Here |
|---|---|
| `src/` | `SJtools/`, `modules/` |
| `configs/` | `configs/` |
| `scripts/` | `SJtools/copilot/*.sh`, `reproduce.py`, `plot_*.py`, `stats*.py`, `make_tables.py` |
| `results/raw/` | `results/` (one CSV per copilot and test) and `logs/` |
| `figures/` | `figures/` (`paper_fig*` are the ones in the paper) |
| `requirements.txt` | `requirements-lock.txt` |
| Licence note | `LICENSE` and the last section of this file |

## Known limitations

- **Simulated users only.** Every result comes from Lee et al.'s surrogate user, with no EEG and no human participants. The two dials change only its aiming noise and its timing. Real users also adapt, tire and change over a session, which the surrogate does not model.
- **Partial reproduction of the baseline.** The released code runs 20 ms ticks (500-tick timeout), while the paper ran its tasks at 50 ms ticks. The Baseline copilots reach 75.6% outward success on average, against about 65% in Lee et al.'s Extended Data Fig. 5. The learning-curve shape matches the paper (plateau by about 400k steps), but the absolute numbers do not. This project follows the released code.
- **Delay is only tested, never trained on.** No copilot was trained on a slower user, so the delay results show how far the Baseline's benefit transfers, not whether training on delay would help.
- **One training budget and one set of hyperparameters.** Every condition uses Lee et al.'s settings and 1.2M steps, with no per-condition tuning. Wide DR was still improving at 1.2M steps, so part of its deficit may be a budget effect. The Hard copilots had plateaued by 0.4–0.6M steps.
- **Limited domain randomisation.** Only uniform per-trial randomisation of the noise scale was tested, over three ranges. Other schemes, such as randomising delay or using a curriculum, might behave differently.
- **Memory.** The feedforward and LSTM copilots differ in size as well as memory, and a wiped LSTM state is an input the network rarely met in training. B and D show what these copilots depend on, not whether memory is needed in general.
- **Sample size and pairing.** There are 8 seeds per group. The same seed number in two conditions is a shared label, not a true pair, because the random streams diverge at once. Both paired and unpaired tests are reported for this reason.
- **Test protocol.** Each copilot is tested with one test seed (its training seed) and 400 trials per level. The no-copilot control uses the same eight seeds, so noise in it cancels out of the mean differences between groups but not out of absolute advantages. Only outward trials are scored.
- **Charge share is a weak measure.** At temperature 1 the softmax caps any one target at 25.4% of the charge (chance is 11.1%).
- **Small numerical differences.** Reruns on other hardware can differ by small floating-point amounts.

## AI statement

*To be written by the author before submission.*

## Collaboration

The author did not collaborate with other students on this coursework.

## Licence and attribution

Lee et al.'s code is under the BSD 3-Clause licence (`LICENSE`), which is kept unchanged. The changes made in this study are released under the same licence. If you use this code, please cite Lee et al. (2025) as well as this project.
