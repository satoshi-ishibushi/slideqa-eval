#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
nodes=${NODES:-1}
gpus=${GPUS_PER_NODE:-4}
workers=${EVAL_TASKS:-1}
job=scripts/slurm.sbatch
infer_id=$(sbatch --parsable --gpus-per-task=1 -N "$nodes" --ntasks-per-node="$gpus" "$job" infer "$@")
echo "infer $infer_id"
eval_id=$(sbatch --parsable --dependency="afterok:${infer_id%%;*}" \
  -N1 --ntasks-per-node="$workers" "$job" evaluate "$@")
echo "evaluate $eval_id"
sbatch --dependency="afterok:${eval_id%%;*}" -N1 --ntasks-per-node=1 "$job" analyze "$@"
