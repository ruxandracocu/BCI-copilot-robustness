#!/bin/zsh
# MODIFIED: new file. Test-only extensions (pre-registered 12 Dec), same settings as run_exams.sh
# (final model, 400 trials per level; MODIFIED 25 Dec: test seed = training seed, as in run_exams.sh). Writes only new files:
#   hold05   Extension A: hold time 0.5 s at noise x1, x1.2, x1.5 -> results/hold05_<run>.csv
#   missing  Extension C: k = 0, 2, 4 missing targets at noise x1, x1.5 -> results/missing_<run>.csv
#   wipe     Extension D (MODIFIED 13 Dec): LSTM state reset every tick, noise x1-x1.5 -> results/wipe_<run>.csv
#            (no control run of its own: results/control_seed*.csv)
# Usage: ./SJtools/copilot/run_ext.sh <hold05|missing> <group> [<group> ...]
# e.g.   ./SJtools/copilot/run_ext.sh hold05 normal narrow robust hard harddr easy
cd "$(dirname $0)/../.."
mode=$1; shift
E=(python -m SJtools.copilot.evaluate)
HOLD_NOISE=(1 1.2 1.5)
MISS_NOISE=(1 1.5)
MISS_K=(0 2 4)
WIPE_NOISE=(1 1.2 1.3 1.4 1.5)  # MODIFIED: extension D

one() {                  # all tests of this mode for one copilot (or the control), one after another
  M=$1; L=$2; S=$3; out=$4; shift 4
  if [[ $mode == hold05 ]]; then
    for n in $HOLD_NOISE; do $E -model_path $M -label $L -train_seed $S -eval_seed $S $@ -holdtime 0.5 -noise_scale $n -n_trials 400 -out results/hold05_$out.csv; done
  elif [[ $mode == missing ]]; then
    for k in $MISS_K; do for n in $MISS_NOISE; do $E -model_path $M -label $L -train_seed $S -eval_seed $S $@ -n_missing $k -noise_scale $n -n_trials 400 -out results/missing_$out.csv; done; done
  elif [[ $mode == wipe ]]; then  # MODIFIED: extension D
    for n in $WIPE_NOISE; do $E -model_path $M -label $L -train_seed $S -eval_seed $S $@ -lstm_reset -noise_scale $n -n_trials 400 -out results/wipe_$out.csv; done
  fi
}

[[ $mode == hold05 || $mode == missing || $mode == wipe ]] || { echo "mode must be hold05, missing or wipe"; exit 1; }  # MODIFIED: wipe
for g in "$@"; do
  for r in ${g}_s{1..8}; do one SJtools/copilot/runs/$r/last_model.zip ${r%_s*} ${r##*_s} $r > /dev/null 2>&1 & done
  # MODIFIED 25 Dec: the no-copilot control for every test seed is run_controls.sh
  wait; echo "$mode $g done: $(date)"
done
echo "ALL DONE $mode: $(date)"
