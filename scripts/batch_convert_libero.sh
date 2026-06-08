#!/bin/bash

set -e

cd /ssd/section/cosmos-predict2/Genie-Envisioner

# 转换 libero_10
echo "=========================================="
echo "处理数据集: datasets_libero_10"
echo "=========================================="
export HF_LEROBOT_HOME=/ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_10
python scripts/convert_libero_hdf5_to_lerobot.py \
    --data_dir /ssd/section/cosmos-predict2/datasets_libero_10 \
    --output_dir /ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_10 \
    --repo_name libero/libero_10 \
    --fps 10

# 转换 libero_goal
echo "=========================================="
echo "处理数据集: datasets_libero_goal"
echo "=========================================="
export HF_LEROBOT_HOME=/ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_goal
python scripts/convert_libero_hdf5_to_lerobot.py \
    --data_dir /ssd/section/cosmos-predict2/datasets_libero_goal \
    --output_dir /ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_goal \
    --repo_name libero/libero_goal \
    --fps 10

# 转换 libero_object
echo "=========================================="
echo "处理数据集: datasets_libero_object"
echo "=========================================="
export HF_LEROBOT_HOME=/ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_object
python scripts/convert_libero_hdf5_to_lerobot.py \
    --data_dir /ssd/section/cosmos-predict2/datasets_libero_object \
    --output_dir /ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_object \
    --repo_name libero/libero_object \
    --fps 10

# 转换 libero_spatial
echo "=========================================="
echo "处理数据集: datasets_libero_spatial"
echo "=========================================="
export HF_LEROBOT_HOME=/ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_spatial
python scripts/convert_libero_hdf5_to_lerobot.py \
    --data_dir /ssd/section/cosmos-predict2/datasets_libero_spatial \
    --output_dir /ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_spatial \
    --repo_name libero/libero_spatial \
    --fps 10

echo "=========================================="
echo "所有数据集转换完成！"
echo "=========================================="
