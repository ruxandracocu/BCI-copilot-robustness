#!/bin/zsh
# MODIFIED: new file. Runs every exam used in the paper:
# noise grid, delay grid and learning curves, for every trained copilot.
cd "$(dirname $0)/../.."
NOISE=(0.5 0.75 1 1.1 1.2 1.3 1.4 1.5 2 3)
DELAY=(1 1.25 1.5 2 2.5)
E=(python -m SJtools.copilot.evaluate)
# MODIFIED 25 Dec: -eval_seed is now the training seed, which is the test seed these exams really used (see
# evaluate.py). The no-copilot control for seeds 1-8 is run_controls.sh, started with the normal group.

exams_for() {            # all exams for one copilot, one after another
  r=$1; L=${r%_s*}; S=${r##*_s}; M=SJtools/copilot/runs/$r
  for n in $NOISE; do $E -model_path $M/last_model.zip -label $L -train_seed $S -eval_seed $S -noise_scale $n -n_trials 400 -out results/grid_$r.csv; done
  for d in $DELAY; do $E -model_path $M/last_model.zip -label $L -train_seed $S -eval_seed $S -delay_scale $d -n_trials 400 -out results/delay_$r.csv; done
  for c in $M/checkpoints/ckpt_*_steps.zip $M/last_model.zip; do $E -model_path $c -label $L -train_seed $S -eval_seed $S -n_trials 200 -out results/curve_$r.csv; done
}
# one wave per group named on the command line, 8 copilots at once
# e.g. ./SJtools/copilot/run_exams.sh normal narrow robust hard harddr
for g in "$@"; do
  for r in ${g}_s{1..8}; do exams_for $r > /dev/null 2>&1 & done
  wait; [[ $g == normal ]] && ./SJtools/copilot/run_controls.sh SJtools/copilot/runs/normal_s1/last_model.zip
  echo "$g done: $(date)"
done
echo "ALL DONE: $(date)"
