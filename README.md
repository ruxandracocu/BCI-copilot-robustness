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
| H1 | Baseline: share of its ×1 advantage it keeps at ×2 | Loses at least 50% (keeps 50% or less) | 22 Nov 2026, before any code was run. The author predicted the direction; Claude proposed the 50% threshold (chat record, quoted in `LABNOTES.md`, 26 Dec entry) |
| H2 (primary) | Narrow DR − Baseline | Narrow DR has the larger high-noise advantage | 4 Dec, before any Narrow DR test |
| Secondary | Wide DR − Baseline | No predicted direction | 4 Dec, after first Wide DR results |
| Q1 | Hard fixed − Baseline | No predicted direction | 6 Dec, before training any follow-up copilot |
| Q2 | Hard DR − Hard fixed | No predicted direction | 6 Dec, before training any follow-up copilot |
| Q3 | Easy fixed − Baseline | Easy fixed has the larger high-noise advantage | 8 Dec, before training Easy fixed |
| A1, A2 | Hold time 0.5 s: Hard fixed − Baseline; Baseline at 0.5 s − 2.0 s | See `LABNOTES.md` | 12 Dec, before any A run |
| B1, B2, B3 | Feedforward copilots: FF Hard − FF Baseline; FF Baseline − Baseline; difference of differences | See `LABNOTES.md` | 12 Dec, before any B run |
| C1 | Two targets removed, test noise ×1.5: Hard fixed − Baseline | See `LABNOTES.md` | 12 Dec, before any C run |
| D1, D2 | LSTM memory wiped − intact: Baseline; Hard fixed | See `LABNOTES.md` | 13 Dec, before any D run |

The written predictions for A to D were drafted by Claude Code at the author's request (recorded in `LABNOTES.md`).

H2 is tested on its own. Q1–Q3 are corrected together with Holm's method. A1, A2, B1, B2 and C1 form a second Holm family, and D1 and D2 a third. Each test reports the mean difference, a bootstrap 95% CI, effect sizes, and exact paired and unpaired permutation p-values (see "How the tests work"). The results are in `results/stats.csv` (H2, Wide DR, Q1–Q3), `results/h1.csv` (H1) and `results/stats_ext.csv` (A–D), and `results/table_tests.csv` lists every planned test.

## Main findings

**Read this before opening the result files:** the `eval_seed` column says 1000 in every file except `control_seed*.csv`, and that is wrong. Each copilot was really tested with its training seed (the `train_seed` column, 1 to 8). See "How the tests work".

- The copilot's benefit grows as the user gets noisier: 1.5× the user alone at Lee et al.'s noise level, 3.4× at ×1.5. It also helps strongly with slower users, without being trained on them.
- What matters is the average noise of the training user, not its variety. Training on a cleaner user (×0.75) or a range around ×1 costs little; training on a noisier user (×1.3 fixed or randomised, or a wide range averaging ×1.5) roughly halves the high-noise advantage.
- Domain randomisation did not improve robustness over Lee et al.'s fixed user in any of the ranges tested.
- Copilots trained without memory do about as well as the LSTM ones (no measurable difference), but wiping the memory of a trained LSTM copilot costs about 1 target/min at high noise.
- With a 0.5 s hold instead of 2 s, the Baseline's high-noise advantage almost disappears and the other LSTM groups do worse than no copilot. The Hard fixed penalty remains.

Full results, statistics and discussion are in the paper.

## The surrogate user and the two dials

Lee et al.'s surrogate user aims at the target with an angular error (SD π/3), adds jitter (SD 0.03), holds each aim for 15–29 ticks and takes 10–14 ticks to turn. Two dials scale it; 1.0 reproduces Lee et al. exactly:

- **Noise scale** multiplies the aiming-error SD and the jitter.
- **Delay scale** multiplies the hold and turn times.

## What was changed in this study

Everything not listed here is Lee et al.'s code, unchanged. Changes are marked with a `# MODIFIED` comment.

| File | Change |
|---|---|
| `SJtools/copilot/env.py` | Noise and delay dials for the surrogate user (`NOISE_SCALE`, `DELAY_SCALE`; 1.0 = Lee et al.), and domain randomisation (a new noise scale drawn at every trial reset, training only) |
| `SJtools/copilot/train.py` | Command-line options `-seed`, `-noise_scale`, `-delay_scale`, `-noise_range`, `-delay_range`, `-gamma`, `-checkpoint_freq`; all random number generators seeded; plain PPO now gets the same seed and gamma as RecurrentPPO |
| `SJtools/copilot/evaluate.py` | New: tests a trained copilot (LSTM or feedforward) on a fixed user and writes one CSV row per test; options `-holdtime`, `-n_missing`, `-lstm_reset` for analyses A, C and D |
| `SJtools/copilot/train.sh` | New: trains one condition for the given seeds, using `configs/` |
| `SJtools/copilot/run_exams.sh` | New: noise grid, delay grid and learning curves for each copilot |
| `SJtools/copilot/run_controls.sh`, `control.py` | New: the no-copilot control for test seeds 1 to 8, and the advantage computed against it |
| `SJtools/copilot/run_ext.sh` | New: test-only analyses A (`hold05`), C (`missing`) and D (`wipe`) |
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

All other settings are identical: `configs/common.args` (RecurrentPPO, or plain PPO for the `ff_` conditions, 1.2 million steps, rollout 2,048, batch 512, γ = 0.98901, checkpoint every 50,000 steps) plus the defaults in `train.py` (for example learning rate 3e-4, constant).

## Reproduce everything

### Quick route: from the included results (about half a minute)

The raw test results for all 64 copilots are in `results/`, so every statistic, table and figure can be regenerated without training:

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
| Table IV (every planned test) | `stats.py`, `stats_ext.py`, then `make_tables.py` | `paper/tables/tab_tests.tex`, `results/table_tests.csv` |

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
- **Partial reproduction of the baseline.** The released code runs 20 ms ticks (500-tick timeout), while the paper ran its tasks at 50 ms ticks. The Baseline copilot reaches about 77–80% outward success, against about 65% in Lee et al.'s Extended Data Fig. 5. The learning-curve shape matches the paper (plateau by about 400k steps), but the absolute numbers do not. This project follows the released code.
- **Delay is only tested, never trained on.** No copilot was trained on a slower user, so the delay results show how far the Baseline's benefit transfers, not whether training on delay would help.
- **One training budget and one set of hyperparameters.** Every condition uses Lee et al.'s settings and 1.2M steps, with no per-condition tuning. Wide DR was still improving at 1.2M steps, so part of its deficit may be a budget effect. The Hard copilots had plateaued by 0.4–0.6M steps.
- **Limited domain randomisation.** Only uniform per-trial randomisation of the noise scale was tested, over three ranges. Other schemes, such as randomising delay or using a curriculum, might behave differently.
- **Memory.** The feedforward and LSTM copilots differ in size as well as memory, and a wiped LSTM state is an input the network rarely met in training. B and D show what these copilots depend on, not whether memory is needed in general.
- **Sample size and pairing.** There are 8 seeds per group. The same seed number in two conditions is a shared label, not a true pair, because the random streams diverge at once. Both paired and unpaired tests are reported for this reason.
- **Test protocol.** Each copilot is tested with one test seed (its training seed) and 400 trials per level. The no-copilot control uses the same eight seeds, so noise in it cancels out of the mean differences between groups but not out of absolute advantages. Only outward trials are scored.
- **Charge share is a weak measure.** At temperature 1 the softmax caps any one target at 25.4% of the charge (chance is 11.1%).
- **Small numerical differences.** Reruns on other hardware can differ by small floating-point amounts.

## Generative AI acknowledgement

The author used Claude (Anthropic, https://claude.ai), including Claude Code with access to the author's project folder, to explain concepts, write and check code, launch runs and analyses on the author's computer, draft the predictions for analyses A to D, make the figures and tables, draft the paper's text, and write parts of this README. The author used Edison Scientific, and the Consensus and Undermind connectors through Claude, to search the literature and check statements about cited papers. The author chose the topic and research question, predicted the direction of H1, specified analyses A to C in a written brief, asked for analysis D and chose the framing. Claude proposed the 50% threshold of H1, proposed keeping A and C as checks of Q1, and found and corrected the test-seed error. The training conditions and the statistical methods were settled in discussion with Claude. `LABNOTES.md` is written in the first person, but Claude wrote most of its entries from the record of the work: the entries up to 9 Dec from the work sessions with the author, and the entries from 12 Dec as it ran the work. The no-copilot control for test seeds 1 to 8 (`results/control_seed*.csv`) was run by Claude on a cloud Linux machine (x86-64), not on the author's laptop; its seed-1 rows equal the laptop's earlier control exactly. Agents and connectors: Claude Code (Anthropic), run from the Claude desktop app with access to the author's project folder only, launched runs, edited code and managed the author's local repository. The Consensus connector (Consensus, through Anthropic's bio-research plugin), the Undermind connector (Undermind) and the PubMed connector, all obtained from Claude's connector directory, were used for literature search and for checking statements about cited papers. The commit records name the Claude versions (Claude Opus 5.5, Claude Opus 5.6, Claude Fable 5.2). Every reported result comes from the logged runs in this repository.

## Collaboration

The author did not collaborate with other students on this coursework.

## Licence and attribution

Lee et al.'s code is under the BSD 3-Clause licence (`LICENSE`), which is kept unchanged. The changes made in this study are released under the same licence. If you use this code, please cite Lee et al. (2025) as well as this project.
