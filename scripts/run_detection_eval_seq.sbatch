#!/bin/bash -l
#SBATCH -J detection_eval_seq
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

source /home/lizthorn/miniforge3/etc/profile.d/conda.sh
conda activate switchgpu

echo "=== Evaluating seq512 detector (context_len=512) ==="
python run_detection_eval.py \
    --all_datasets \
    --methods bocpd cusum seq_detector \
    --data_dir generated_data \
    --seq_ckpt runs/detection_seq512/pool_detector_final.pt \
    --val_frac 0.3 \
    --cusum_drift 0.5 \
    --bocpd_lambda 100.0 \
    --out results_detection_seq512.csv \
    --device cuda

echo "=== Evaluating seq64 detector (context_len=64, matches classical methods) ==="
python run_detection_eval.py \
    --all_datasets \
    --methods seq_detector \
    --data_dir generated_data \
    --seq_ckpt runs/detection_seq64/pool_detector_final.pt \
    --val_frac 0.3 \
    --out results_detection_seq64.csv \
    --device cuda

echo "=== Done — results in results_detection_seq512.csv and results_detection_seq64.csv ==="
