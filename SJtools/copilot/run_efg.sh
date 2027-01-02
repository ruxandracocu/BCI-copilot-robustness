#!/bin/bash
# MODIFIED: new file (1 Jan 2027). Runs analyses E, F and G (PLAN_E_F_G.md, PLAN_E_PART2.md, PLAN_E_PART3.md). Usage: ./SJtools/copilot/run_efg.sh <parallel jobs> <path to Lee et al.'s released last_model.zip>
# The released model is SJtools/copilot/models/keep/charge/T8B_LSTM2_truedecay/last_model.zip in kaolab-research/bci_raspy (commit 43a6355).
# About 18 hours of CPU time for E and 3.5 for F and G, divided by the number of jobs. Writes results/efg/ and logs/efg/; move the included ones away first.
set -e; P=${1:-2}; M=$2; export OMP_NUM_THREADS=1; mkdir -p results/efg logs/efg
EV="python -m SJtools.copilot.evaluate -n_trials 400"; C=$(grep -v '^#' configs/common.args | tr '\n' ' ')
{
for s in 1 2 3 4 5 6 7 8; do                                     # F: the rule on test users 1 to 8
  echo "for n in 0.5 0.75 1 1.1 1.2 1.3 1.4 1.5 2 3; do $EV -rule 0.03 1 -label rule -train_seed 0 -eval_seed $s -noise_scale \$n -out results/efg/grid_rule_s$s.csv; done; for d in 1.25 1.5 2 2.5; do $EV -rule 0.03 1 -label rule -train_seed 0 -eval_seed $s -delay_scale \$d -out results/efg/delay_rule_s$s.csv; done"
done
if [ -n "$M" ]; then for s in 1 2 3 4 5 6 7 8; do                # G: the released copilot
  echo "for n in 1 1.2 1.3 1.4 1.5; do $EV -model_path $M -label released -train_seed 0 -eval_seed $s -noise_scale \$n -out results/efg/released_s$s.csv; done"
done; fi
for s in 9 10 11 12 13 14 15 16; do                              # E: no-copilot control, then train and test seven groups
  echo "for n in 1 1.2 1.3 1.4 1.5; do $EV -copilot off -rule 0.03 1 -label off -train_seed 0 -eval_seed $s -noise_scale \$n -out results/efg/control_seed$s.csv; $EV -rule 0.03 1 -label rule -train_seed 0 -eval_seed $s -noise_scale \$n -out results/efg/grid_rule_s$s.csv; done"
  for g in ff_normal ff_hard ff_curr ev_normal ev_hard gl_normal gl_hard; do G=; [[ $g = gl_* ]] && G=-goal_input; a=$(grep -v '^#' configs/$g.args | tr '\n' ' ')
    echo "python -m SJtools.copilot.train $C $a -skip_eval -seed $s -fileName ${g}_s$s > logs/efg/${g}_s$s.log 2>&1; for n in 1 1.2 1.3 1.4 1.5; do $EV $G -model_path SJtools/copilot/runs/${g}_s$s/last_model.zip -label $g -train_seed $s -eval_seed $s -noise_scale \$n -out results/efg/grid_${g}_s$s.csv; done"
  done
done
} | xargs -d '\n' -P $P -I{} bash -c '{}'
