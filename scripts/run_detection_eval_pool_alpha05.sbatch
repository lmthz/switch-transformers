#!/bin/bash -l
#SBATCH -J detection_eval_alpha05
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

source /home/lizthorn/miniforge3/etc/profile.d/conda.sh
conda activate switchgpu

echo "=== Environment ==="
python -c "import torch; print('cuda:', torch.cuda.is_available(), '| devices:', torch.cuda.device_count())"

echo "=== Evaluating pool detector (alpha=0.5 soft labels) ==="
python run_detection_eval.py \
    --all_datasets \
    --methods bocpd cusum pool_detector \
    --data_dir generated_data \
    --pool_ckpt runs/detection_pool_alpha05/pool_detector_final.pt \
    --context_len 64 \
    --val_frac 0.3 \
    --cusum_drift 0.5 \
    --bocpd_lambda 100.0 \
    --out results_pool_alpha05.csv \
    --device cuda

echo "=== Done — results in results_pool_alpha05.csv ==="
