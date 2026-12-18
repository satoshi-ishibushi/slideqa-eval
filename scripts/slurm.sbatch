#!/usr/bin/env bash
#SBATCH --job-name=slideqa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
stage=${1:-infer}
shift || true
case "$stage" in
  infer|evaluate|analyze) ;;
  *) exit 2 ;;
esac
mkdir -p runs
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MODEL_DIR=${MODEL_DIR:-"$PWD/models"}
export CONTAINER=${CONTAINER:-slideqa:1}
srun --kill-on-bad-exit=1 bash scripts/container.sh "$stage" "$@"
