#!/bin/zsh
# MODIFIED: new file (25 Dec). No-copilot control for every test seed. Each copilot was tested with its training
# seed (1-8) as test seed (see evaluate.py), so each needs the control run with that same seed.
# Every setting used in the paper: noise grid, delay grid, hold time 0.5 s. The missing-target test needs no control
# of its own: removing targets changes nothing when the copilot has no pull (results/missing_off.csv).
# The model file only has to load; its actions are ignored (a feedforward one is fastest). All seeds run at once. Writes results/control_seed<N>.csv, one row per setting.
# Usage: ./SJtools/copilot/run_controls.sh <model.zip> [seeds, default 1..8]
cd "$(dirname $0)/../.."
M=${1:A}; shift
SEEDS=($@); [[ $# == 0 ]] && SEEDS=(1 2 3 4 5 6 7 8)
export OMP_NUM_THREADS=1
one() {
  S=$1; shift
  python -m SJtools.copilot.evaluate -model_path $M -label off -train_seed 0 -copilot off -eval_seed $S -n_trials 400 -out results/control_seed$S.csv "$@"
}
for S in $SEEDS; do
  ( for n in 0.5 0.75 1 1.1 1.2 1.3 1.4 1.5 2 3; do one $S -noise_scale $n; done
    for d in 1.25 1.5 2 2.5; do one $S -delay_scale $d; done
    for n in 1 1.2 1.5; do one $S -noise_scale $n -holdtime 0.5; done ) > logs/control_seed$S.log 2>&1 &
done
wait; echo "ALL DONE: $(date)"
