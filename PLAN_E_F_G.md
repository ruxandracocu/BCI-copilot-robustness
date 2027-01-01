# Plan for analyses E, F and G

Written 01 January 2027, 17:52 UTC, before any run of E and before any test of F or G beyond the checks listed at the end. The main results (H1 to D) were already known, so all three are exploratory additions. Designed by Claude at the author's request to improve the paper; the author had not reviewed the plan when the runs started.

## E. Why does a noisier training user give a worse copilot?

Two explanations in the discussion can be separated. **Discovery:** with a noisy user, the copilot never finds the good policy. **Erosion:** even a copilot that has found it loses it when it keeps learning from a noisy user.

- Feedforward copilots (plain PPO), because they train in minutes and did as well as the recurrent ones (B2). New training seeds 9 to 16, three groups of eight, 1.2 million steps each, all other settings as before:
  - `ff_normal`: noise x1 throughout.
  - `ff_hard`: noise x1.3 throughout.
  - `ff_curr`: x1 for the first 600,000 steps, x1.3 for the rest.
- The evaluation callbacks are switched off in all three groups to save time. They only log and keep a best model that the study never uses.
- Tests: noise x1, x1.2, x1.3, x1.4, x1.5, 400 trials each, test seed = training seed, own-seed no-copilot control. Outcome: high-noise advantage (mean over x1.2 to x1.5).
- Comparisons, unpaired exact permutation tests, two-sided, Holm over the three:
  - E1: `ff_hard` minus `ff_normal` (an independent repeat of B1).
  - E2: `ff_curr` minus `ff_hard`.
  - E3: `ff_curr` minus `ff_normal`.
- Predictions (written by Claude): E1 negative; E2 positive.
- Reading fixed in advance. E2 above zero and E3 near zero: discovery. E2 near zero and E3 below zero: erosion. Both clearly different from zero: some of each. Anything else, or wide intervals: not separated. If E1 does not show the penalty, E2 and E3 cannot explain it and are reported as such.

## F. A harder baseline than no copilot

A hand-written goal-inference rule with no learning: a running score per target, l <- lambda l + kappa cos(angle between the decoded velocity and the target direction), charges in proportion to exp(l) within the same action limits. kappa = 0.03 and lambda = 1 were chosen on the standard user (x1) with seeds 9 to 12 in a separate study by the same author, never on noisier users, so the rule is tuned for the same user the Baseline is trained on. It is told the nine target positions, which never change in this study.

- Test seeds 1 to 8, the full noise and delay grids, 400 trials per level.
- Comparison F1: Baseline minus rule, high-noise advantage, paired by test seed (exact sign-flip test). Prediction (Claude): the rule is better at x1 and at high noise.

## G. Is the evaluation comparable with Lee et al.'s?

The copilot released by Lee et al. (`T8B_LSTM2_truedecay/last_model`) is run in this study's test, seeds 1 to 8, noise x1 to x1.5. One trained copilot, so this is descriptive. In the separate study it reached 64.1% at x1.

## Already run before this plan was written

Checks of the new code on one or two seeds at x1: the no-copilot run reproduces `results/control_seed1.csv` exactly; the rule scored 10.66 (seed 1) and 10.94 (seed 9) targets/min; the released copilot scored 59.5% (last model, seed 1), 52.5% and 54.0% (best model, seeds 1 and 2). An earlier form of the rule that did not use the full action range scored 0.82 and was discarded as a coding error. Runs are made on a cloud Linux machine (x86-64, 4 cores).
