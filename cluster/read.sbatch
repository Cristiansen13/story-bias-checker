#!/bin/bash
#SBATCH --job-name=bp-read
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# The open-model reader panel (dataset/reader_panel/): every model of a reader list labels every
# story of a prompt file under protocol v2.1, greedily, one JSON object per story. Lines with the
# same GPU index run one after another on that GPU; the GPUs run in parallel. From the folder that
# holds this file, generate_hf.py, the list and the prompts:
#   sbatch --chdir=$HOME/biasprobe --export=ALL,READERS=readers_a.txt,SET=calibration read.sbatch
# Prompts: read_prompts_$SET.jsonl (dataset/reader_panel/scripts/build_prompts.py). Output:
# out/read-$SET-<name>.jsonl, resumable (a rerun skips the stories already answered).
# apptainer runs directly in the batch step: srun fails on the dgxa100 nodes since the Slurm update.
set -uo pipefail
cd "${BP_DIR:-$PWD}"   # submit with --chdir=<this folder>: the login node allows no cd
C=/export/projects/nlp/containers
SIF=${SIF:-$C/torch-2.13.sif}
READERS=${READERS:-readers_a.txt}
SET=${SET:-calibration}
export HF_HOME=/tmp/${USER}_hf_${SLURM_JOB_ID}   # downloaded models stay off the home quota
mkdir -p "$HF_HOME" out logs
trap 'rm -rf "$HF_HOME"' EXIT
IFS=',' read -ra VISIBLE <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
echo "node=$(hostname)  gpus=${CUDA_VISIBLE_DEVICES:-?}  readers=$READERS  set=$SET  container=$SIF"

run_gpu() {  # every reader of one GPU, in list order
  local gpu=$1
  grep -v '^\s*#' "$READERS" | awk -v g="$gpu" 'NF >= 3 && $3 == g' | while read -r name path _ opts; do
    echo "[$(date +%T)] gpu $gpu: $name"
    # shellcheck disable=SC2086  # opts holds several arguments; the JSON in it has no spaces
    apptainer exec --nv --bind $C:$C:ro --env PYTHONNOUSERSITE=1 --env HF_HOME="$HF_HOME" \
      --env CUDA_VISIBLE_DEVICES="${VISIBLE[$gpu]}" "$SIF" \
      python3 generate_hf.py --task judge --model-name "$name" --model-path "$path" \
      --prompts "read_prompts_$SET.jsonl" --out "out/read-$SET-$name.jsonl" $opts \
      > "logs/read-$SET-$name-$SLURM_JOB_ID.log" 2>&1
    echo "[$(date +%T)] gpu $gpu: $name exit $?"
  done
}
for g in $(grep -v '^\s*#' "$READERS" | awk 'NF >= 3 {print $3}' | sort -u); do
  run_gpu "$g" &
done
wait
echo "=== done"
