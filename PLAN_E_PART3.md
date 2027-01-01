# Plan for the third part of analysis E

Written 2 January 2027 (1 January, 23:55 UTC), before any run of it. All earlier results, including E1 to E6, were known, so this is exploratory. Designed by Claude at the author's request to improve the paper. The author had not reviewed this plan when the runs started.

## Question

E5 found that the penalty of a noisier training user stays when the copilot is given the hand-written rule's evidence. A fresh reader of the draft pointed out that this evidence is computed from the same noisy velocity, so it is itself worse at x1.3. Only a goal signal without noise tests whether inferring the goal is where the noise does its harm. This part gives the copilots the true goal. Such a copilot is a diagnostic and not a usable helper.

## Copilots

Feedforward copilots as in E, training seeds 9 to 16, 1.2 million steps, all other settings unchanged. The observation has nine more numbers: 1 for the prompted target and -1 for the others. Training noise x1 (`gl_normal`) and x1.3 (`gl_hard`). Copying the nine numbers into the action puts the largest possible charge on the goal.

## Tests and comparisons

As in E4 to E6: noise x1, x1.2 to x1.5, 400 trials, test seed = training seed, own-seed no-copilot control, high-noise advantage; unpaired exact permutation tests, two-sided, Holm over the two.

- E7: `gl_normal` minus `ev_normal` (what the noise in the evidence costs).
- E8: `gl_hard` minus `gl_normal` (the penalty of a noisier training user when the goal is known).

## Predictions (written by Claude)

E7 positive, at least 1 target/min. E8 near zero.

## Reading fixed in advance

- E8 interval lies above -0.44 (the pooled penalty without evidence): with a known goal the penalty is smaller, so the harm comes mainly through the uncertainty about the goal.
- E8 clearly negative and at least 0.44 in size: the noise harms the learning of how to act, even when the goal is certain.
- Anything else: not separated.
