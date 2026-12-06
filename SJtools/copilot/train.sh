#!/bin/zsh
# MODIFIED: new file. Train copilots for one condition, reading its settings from configs/.
# Usage: ./SJtools/copilot/train.sh <condition> <seed> [<seed> ...]
# Example: ./SJtools/copilot/train.sh hard 5 6 7 8
cd "$(dirname $0)/../.."
cond=$1; shift
args=($(grep -v '^#' configs/common.args) $(grep -v '^#' configs/$cond.args))
if [[ $1 == check ]]; then print -l -- $args; exit; fi
for s in "$@"; do
  nohup python -m SJtools.copilot.train $args -seed $s -fileName ${cond}_s$s > logs/${cond}_s$s.log 2>&1 &
done
echo "started $cond, seeds $@: $(date)"