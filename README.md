# Robustness of a BCI copilot to noisier and slower users

Code, configurations and raw results for the BIOE70077 (Reinforcement Learning for Bioengineers, Imperial College London) research paper by Ruxandra Cocu, 2026–27.

This repository is a fork of the code released with Lee et al., "Brain–computer interface control with artificial intelligence copilots", *Nature Machine Intelligence* 7, 1510–1523 (2025), doi:10.1038/s42256-025-01090-y. It starts from `kaolab-research/bci_raspy` commit `43a6355` (Zenodo doi:10.5281/zenodo.15164641). Lee et al.'s original README is kept as `README_original.md`.

## The question

Lee et al. train a recurrent PPO copilot against one fixed simulated (surrogate) user. This project asks:

1. How does the copilot's benefit change when the user is noisier or slower than the one it was trained on?
2. Does training on a different user, either a fixed noisier or cleaner one or a randomised range of users (domain randomisation), make it more robust?

All experiments use simulated users only.

### Hypotheses and tests

The main measure is the **high-noise advantage**: the copilot's outward hit rate minus the no-copilot hit rate (targets per minute), averaged over test noise ×1.2, ×1.3, ×1.4 and ×1.5. Each comparison uses one value per copilot, 8 copilots per group. H2 and Q1–Q3 were written down before any of their results were seen. H1 and the Wide DR comparison were written into the 4 Dec plan after the first Baseline and Wide DR noise grids had been seen, so they are not blind.

| Label | Comparison | Prediction | Written down |
|---|---|---|---|
| H1 | Baseline: share of its ×1 advantage it keeps at ×2 | Descriptive, no predicted direction | 4 Dec, after first Baseline results |
| H2 (primary) | Narrow DR − Baseline | Narrow DR has the larger high-noise advantage | 4 Dec, before any Narrow DR test |
| Secondary | Wide DR − Baseline | No predicted direction | 4 Dec, after first Wide DR results |
| Q1 | Hard fixed − Baseline | No predicted direction | 6 Dec, before training any follow-up copilot |
| Q2 | Hard DR − Hard fixed | No predicted direction | 6 Dec, before training any follow-up copilot |
| Q3 | Easy fixed − Baseline | Easy fixed has the larger high-noise advantage | 8 Dec, before training Easy fixed |

H2 is tested on its own. Q1–Q3 are corrected together with Holm's method. Each test reports the mean difference, a bootstrap 95% CI, effect sizes, and exact paired and unpaired permutation p-values (see "How the tests work"). The results are in `results/stats.csv`.

## Main findings

- The copilot's benefit grows as the user gets noisier: 1.5× the user alone at Lee et al.'s noise level, 4.6× at ×1.5. It also helps strongly with slower users, without being trained on them.
- What matters is the average noise of the training user, not its variety. Training on a cleaner user (×0.75) or a range around ×1 costs little; training on a noisier user (×1.3 fixed or randomised, or a wide range averaging ×1.5) roughly halves the high-noise advantage.
- Domain randomisation did not improve robustness over Lee et al.'s fixed user in any of the ranges tested.

Full results, statistics and discussion are in the paper.

## The surrogate user and the two dials

Lee et al.'s surrogate user aims at the target with an angular error (SD π/3), adds jitter (SD 0.03), holds each aim for 15–29 ticks and takes 10–14 ticks to turn. Two dials scale it; 1.0 reproduces Lee et al. exactly:

- **Noise scale** multiplies the aiming-error SD and the jitter.
- **Delay scale** multiplies the hold and turn times.

## What I changed

Everything not listed here is Lee et al.'s code, unchanged. Changes are marked with a `# MODIFIED` comment.

| File | Change |
|---|---|
| `SJtools/copilot/env.py` | Noise and delay dials for the surrogate user (`NOISE_SCALE`, `DELAY_SCALE`; 1.0 = Lee et al.), and domain randomisation (a new noise scale drawn at every trial reset, training only) |
| `SJtools/copilot/train.py` | Command-line options `-seed`, `-noise_scale`, `-delay_scale`, `-noise_range`, `-delay_range`, `-gamma`, `-checkpoint_freq`; all random number generators seeded |
| `SJtools/copilot/evaluate.py` | New: tests a trained copilot on a fixed user and writes one CSV row per test |
| `SJtools/copilot/train.sh` | New: trains one condition for the given seeds, using `configs/` |
| `SJtools/copilot/run_exams.sh` | New: runs every test used in the paper |
| `SJtools/copilot/stats.py` | New: all statistical tests |
| `SJtools/copilot/plot_grid.py`, `plot_curves.py`, `plot_summary.py`, `plot_trajectories.py` | New: the paper's figures |
| `configs/` | New: one settings file per condition; `common.args` holds the settings shared by all |

## Setup

Tested on a MacBook Air (Apple M1, 8 GB), macOS, CPU only, Python 3.8.20.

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

All other settings are identical: `configs/common.args` (RecurrentPPO, 1.2 million steps, rollout 2,048, batch 512, γ = 0.98901, checkpoint every 50,000 steps) plus the defaults in `train.py` (for example learning rate 3e-4, constant).

## Reproduce everything

### Quick route: from the included results (minutes)

The raw test results for all 48 copilots are in `results/`, so the statistics and figures can be regenerated without training:

```
python -m SJtools.copilot.stats
python -m SJtools.copilot.plot_grid noise
python -m SJtools.copilot.plot_grid delay
python -m SJtools.copilot.plot_grid noise normal hard harddr easy
python -m SJtools.copilot.plot_curves
python -m SJtools.copilot.plot_curves normal hard harddr easy
python -m SJtools.copilot.plot_summary
```

Outputs go to `results/stats.csv` and `figures/`. The trajectory figure (`plot_trajectories.py`) needs trained models, so it is only in the full route.

### Full route: train and test everything (about 2 days of CPU time on the laptop above)

The tests append to existing files, so first move the included `results/` folder somewhere else (for example `mv results results_included && mkdir results`).

**1. Train** 48 copilots: 6 conditions × 8 seeds. Each call trains the given seeds in parallel in the background; logs go to `logs/`. Four copilots at once took about 4 hours.

```
mkdir -p logs
./SJtools/copilot/train.sh normal 1 2 3 4
./SJtools/copilot/train.sh normal 5 6 7 8
```

Repeat for `narrow`, `robust`, `hard`, `harddr` and `easy`, waiting for each batch to finish. `./SJtools/copilot/train.sh <condition> check` prints the settings a condition uses without training. A run is finished when the last line of its log with `total_timesteps` shows 1,196,032 (the log prints every 8,192 steps; training ends at 1,200,128). Models are saved in `SJtools/copilot/runs/<condition>_s<seed>/`.

**2. Test** every copilot (about 1.25 hours per condition when nothing else is running):

```
nohup ./SJtools/copilot/run_exams.sh normal narrow robust hard harddr easy > logs/exams.log 2>&1 &
```

For each copilot this writes `results/grid_<run>.csv` (10 noise levels, ×0.5 to ×3), `results/delay_<run>.csv` (5 delay levels, ×1 to ×2.5) and `results/curve_<run>.csv` (all checkpoints, for the learning curves). With `normal` it also writes the no-copilot control, `results/grid_off.csv` and `results/delay_off.csv`.

**3. Statistics and figures:** the commands in the quick route, plus `python -m SJtools.copilot.plot_trajectories`.

## How the tests work

- Each copilot is tested with its final model, deterministic actions, and a fixed surrogate user (no randomisation), using test seed 1000.
- 400 trials per noise or delay level (200 per checkpoint for the learning curves); trials alternate outward and back, and only outward (centre to target) trials are scored.
- Hit rate = outward hits per minute of outward trial time (Lee et al.'s definition).
- No copilot = the same task with the copilot's pull set to zero.
- Advantage = copilot hit rate minus no-copilot hit rate at the same level.
- Charge share = the share of the copilot's charge on the true target, averaged over each trial.

`stats.py` reports, for each comparison, the mean difference in high-noise advantage (mean over noise ×1.2 to ×1.5), a bootstrap 95% CI (10,000 resamples, fixed seed), effect sizes, and exact paired (sign-flip) and unpaired (all 12,870 splits) permutation tests, with Holm correction across the follow-up questions. When each analysis was written down is shown in "Hypotheses and tests" above; the full record is in `LABNOTES.md`.

## Notes

- All random number generators are seeded, but reruns can differ by small floating-point amounts (thread scheduling, other hardware). Conclusions should not change.
- Training and test logs are in `logs/`: one `<condition>_s<seed>.log` per copilot, plus `exams_*.log`. `logs/_incomplete/` holds the four Hard fixed runs stopped at about 950k steps when the laptop shut down (7 Dec). They were retrained from scratch and are not used in the results.
- Trained models (`SJtools/copilot/runs/`) are not in the repository because of their size; the full route regenerates them.
- My local `SJtools/copilot/runs/` also contains early test runs from setting up (for example `dials_*`, `gamma_*`, `speed_par_*`); they are not used in the paper and are not in the repository.
- Differences found between Lee et al.'s paper and released code are listed in the paper and in `LABNOTES.md`. Where they differ, this project follows the released code.
- The lab record of every step, problem and decision is in `LABNOTES.md`.

## Known limitations

- **Simulated users only.** Every result comes from Lee et al.'s surrogate user, with no EEG and no human participants. The two dials change only its aiming noise and its timing. Real users also adapt, tire and change over a session, which the surrogate does not model.
- **Partial reproduction of the baseline.** The released code runs 20 ms ticks (500-tick timeout), while the paper ran its tasks at 50 ms ticks. The Baseline copilot reaches about 77–80% outward success, against about 65% in Lee et al.'s Extended Data Fig. 5. The learning-curve shape matches the paper (plateau by about 400k steps), but the absolute numbers do not. This project follows the released code.
- **Delay is only tested, never trained on.** No copilot was trained on a slower user, so the delay results show how far the Baseline's benefit transfers, not whether training on delay would help.
- **One training budget and one set of hyperparameters.** Every condition uses Lee et al.'s settings and 1.2M steps, with no per-condition tuning. Wide DR was still improving at 1.2M steps, so part of its deficit may be a budget effect. The Hard copilots had plateaued by 0.4–0.6M steps.
- **Limited domain randomisation.** Only uniform per-trial randomisation of the noise scale was tested, over three ranges. Other schemes, such as randomising delay or using a curriculum, might behave differently.
- **Sample size and pairing.** There are 8 seeds per group. The same seed number in two conditions is a shared label, not a true pair, because the random streams diverge at once. Both paired and unpaired tests are reported for this reason.
- **Test protocol.** Each copilot is tested with one test seed (1000) and 400 trials per level. One no-copilot control run per level is shared by every copilot, so noise in that control shifts all advantages equally. It cancels out of between-group comparisons but not out of absolute advantages. Only outward trials are scored.
- **Charge share is a weak measure.** At temperature 1 the softmax caps any one target at 25.4% of the charge (chance is 11.1%).
- **Small numerical differences.** Reruns on other hardware can differ by small floating-point amounts.

## Licence and attribution

Lee et al.'s code is under the BSD 3-Clause licence (`LICENSE`), which is kept unchanged. My changes are released under the same licence. If you use this code, please cite Lee et al. (2025) as well as this project.
