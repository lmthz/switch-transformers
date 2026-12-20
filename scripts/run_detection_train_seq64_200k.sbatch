#!/bin/bash -l
#SBATCH -J detection_seq64_200k
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs runs/detection_seq64_200k

source /home/lizthorn/miniforge3/etc/profile.d/conda.sh
conda activate switchgpu

echo "=== Environment ==="
python -c "import torch; print('cuda:', torch.cuda.is_available(), '| devices:', torch.cuda.device_count())"

echo "=== Training seq64 detector (200k steps, wandb logging) ==="
python run_detection_train.py \
    --pool_path switch_pool_v2.npz \
    --variant seq \
    --ckpt_dir runs/detection_seq64_200k \
    --context_len 64 \
    --steps 200000 \
    --batch_size 128 \
    --lr 3e-4 \
    --save_every 5000 \
    --d_model 128 \
    --n_heads 4 \
    --n_layers 4 \
    --alpha 0.3 \
    --pos_weight 60.0 \
    --val_every 2000 \
    --wandb \
    --wandb_project switch-detection \
    --run_name seq64_200k_a03_pw60 \
    --seed 42 \
    --device cuda

echo "=== Done — checkpoint in runs/detection_seq64_200k/pool_detector_final.pt ==="
