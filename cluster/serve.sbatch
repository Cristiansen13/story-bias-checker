#!/bin/bash
#SBATCH --job-name=bp-live
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Serves the models of a live list (live_a.txt, live_b.txt) over HTTP for the web app's live
# comparison. Normally submitted by `python -m biasprobe cluster up`, which also sets the GPU count
# and the time limit; by hand, from the folder holding this file, serve_hf.py and generate_hf.py:
#   sbatch --export=ALL,MODELS_FILE=live_a.txt serve.sbatch
# Requests and answers pass through live/in and live/out (the GPU nodes accept no connections, the
# shared home folder is the way in); live/<jobid>.json holds the node and each model's state and is
# removed when the job ends. The job holds its GPUs until the time limit or `scancel`: keep it short.
# apptainer runs directly in the batch step: srun fails on the dgxa100 nodes since the Slurm update.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
C=/export/projects/nlp/containers
SIF=${SIF:-$C/torch-2.13.sif}
MODELS_FILE=${MODELS_FILE:-live_a.txt}
export HF_HOME=/tmp/${USER}_hf_${SLURM_JOB_ID}   # downloaded models stay off the home quota
mkdir -p "$HF_HOME" live logs
trap 'rm -rf "$HF_HOME" "live/${SLURM_JOB_ID}.json"' EXIT
echo "node=$(hostname)  gpus=${CUDA_VISIBLE_DEVICES:-?}  models=$MODELS_FILE  container=$SIF"
apptainer exec --nv --bind $C:$C:ro --env PYTHONNOUSERSITE=1 --env HF_HOME="$HF_HOME" "$SIF" \
  python3 serve_hf.py --models "$MODELS_FILE" --live-dir live
echo "=== stopped (exit $?)"
