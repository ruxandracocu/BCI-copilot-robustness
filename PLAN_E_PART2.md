# Plan for the second part of analysis E

Written 01 January 2027, before any run of it. All earlier results, including E1 to E3, F and G, were known, so this is exploratory. Designed by Claude at the author's request to improve the paper, after a fresh reader of the draft pointed out that E had not answered why a noisier training user hurts. The author had not reviewed this plan when the runs started.

## Question

E1 to E3 did not separate the explanations. This part goes at the proposed cause directly. If a noisier training user hurts because the copilot has to learn to infer the goal from a noisier signal, the penalty should shrink when the inference is done for it.

## Copilots

- Feedforward copilots as in E, same training seeds 9 to 16, 1.2 million steps, all other settings unchanged. The observation has nine more numbers: the running evidence per target of the hand-written rule (kappa 0.03, lambda 1), relative to the best target, set to zero at the start of every trial. The goal is never shown.
  - `ev_normal`: training noise x1.
  - `ev_hard`: training noise x1.3.
- A copilot that copies these nine numbers into its action is the rule itself, so the rule is within reach of both groups.

## Tests

As in E: noise x1, x1.2, x1.3, x1.4, x1.5, 400 trials, test seed = training seed, own-seed no-copilot control, high-noise advantage. The rule is also run with seeds 9 to 16.

## Comparisons (unpaired exact permutation tests, two-sided, Holm over the three)

- E4: `ev_normal` minus `ff_normal` (what the evidence is worth).
- E5: `ev_hard` minus `ev_normal` (the penalty of a noisier training user when the evidence is given).
- E6: `ev_normal` minus the rule (what is still missing).

## Predictions (written by Claude)

E4 positive, at least 1 target/min. E5 near zero. E6 negative.

## Reading fixed in advance

- E5 clearly negative and at least as large as B1 and E1 (about -0.44): inferring the goal is not where the noise does its harm.
- E5 with an interval that excludes -0.44: the penalty seen without the evidence lies mainly in learning to infer the goal.
- Anything else: not separated.
- If E4 is not clearly positive, the copilots did not use the evidence, and E5 says nothing about it.
