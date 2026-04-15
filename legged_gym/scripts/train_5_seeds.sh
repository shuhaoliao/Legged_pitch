#!/usr/bin/env bash
set -e

# 1) 加载 conda 的 shell 函数（让 conda activate 可用）
source ~/anaconda3/etc/profile.d/conda.sh

# 2) 激活你的环境
conda activate linnan

# 3) 进入训练脚本目录
cd ~/CHANG_Linnan/Legged_pitch/legged_gym/scripts

# 4) 串行跑 5 次（seed 0~4），每次结束才跑下一个
for seed in 0 1 2 3 4; do
  echo "========================================"
  echo "[TRAIN] task=go2_torque_est  seed=$seed"
  echo "cwd: $(pwd)"
  echo "python: $(which python3)"
  echo "========================================"

  python3 train_est.py --headless --task go2_torque_est --seed "$seed" \
    2>&1 | tee "train_seed_${seed}.log"

  # 可选：给 Isaac/CUDA 缓一口气（遇到残留问题再开）
  # sleep 5
done

echo "ALL DONE"
