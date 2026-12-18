#!/usr/bin/env bash
set -euo pipefail
stage=$1
shift
args=()
case "$stage" in
  infer)
    # One srun task per GPU. Docker needs a host GPU index or UUID.
    gpu=${CUDA_VISIBLE_DEVICES:?missing GPU binding}
    [[ $gpu != *,* ]] || { echo "Expected one GPU per task" >&2; exit 1; }
    args+=(--gpus "device=$gpu" -v "$MODEL_DIR:/models:ro" --network none)
    ;;
  evaluate)
    if [[ -f .env ]]; then args+=(-v "$PWD/.env:/app/.env:ro"); fi
    ;;
  analyze) args+=(--network none) ;;
  *) exit 2 ;;
esac
exec docker run --rm --user "$(id -u):$(id -g)" --shm-size=2g \
  -e SLURM_PROCID -e SLURM_NTASKS -e SLURM_LOCALID -e OMP_NUM_THREADS \
  -v "$PWD/config:/app/config:ro" -v "$PWD/dataset:/app/dataset:ro" \
  -v "$PWD/runs:/app/runs" "${args[@]}" "$CONTAINER" "scripts/$stage.sh" "$@"
