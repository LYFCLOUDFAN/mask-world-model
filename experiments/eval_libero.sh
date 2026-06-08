#!/usr/bin/bash

gpu=1

config_file=configs/ltx_model/libero/action_model_libero.yaml

output_dir=evaluation_results/libero

ckpt_path_goal=/ssd/section/cosmos-predict2/Genie-Envisioner/outputs/libero_action_training/2026_01_18_18_03_47/step_38000/diffusion_pytorch_model.safetensors
# ckpt_path_obj=PATH/TO/TRAINED/LIBERO_OBJECT_CHECKPOINT.safetensor
# ckpt_path_10=PATH/TO/TRAINED/LIBERO_10_CHECKPOINT.safetensor
# ckpt_path_spa=PATH/TO/TRAINED/LIBERO_SPATIAL_CHECKPOINT.safetensor


# EGL_DEVICE_ID=$gpu python  experiments/eval_libero.py \
#     --config_file $config_file \
#     --output_dir  $output_dir \
#     --ckpt_path $ckpt_path_goal \
#     --exec_step 8 \
#     --task_suite_name  libero_spatial \
#     --device $gpu \
#     --num_trails_per_task 50 \
#     --threshold 30
for rtp_ratio in 0.6 0.7 0.8 0.9; do
    echo "Testing RTP ratio: $rtp_ratio"
    EGL_DEVICE_ID=$gpu RTP_RATIO=$rtp_ratio python experiments/eval_libero.py \
        --config_file $config_file \
        --output_dir $output_dir \
        --ckpt_path $ckpt_path_goal \
        --exec_step 8 \
        --task_suite_name libero_spatial \
        --device $gpu \
        --num_trails_per_task 10 \
        --threshold 30
done

# EGL_DEVICE_ID=$gpu python  experiments/eval_libero.py \
#     --config_file $config_file \
#     --output_dir  $output_dir \
#     --ckpt_path $ckpt_path_10 \
#     --exec_step $exec_step \
#     --task_suite_name  libero_10 \
#     --device $gpu \
#     --num_trails_per_task 50 \
#     --threshold 20


# EGL_DEVICE_ID=$gpu python  experiments/eval_libero.py \
#     --config_file $config_file \
#     --output_dir  $output_dir \
#     --ckpt_path $ckpt_path_obj \
#     --exec_step $exec_step \
#     --task_suite_name  libero_object \
#     --device $gpu \
#     --num_trails_per_task 50 \
#     --threshold 30


# EGL_DEVICE_ID=$gpu python  experiments/eval_libero.py \
#     --config_file $config_file \
#     --output_dir  $output_dir \
#     --ckpt_path $ckpt_path_spa \
#     --exec_step $exec_step \
#     --task_suite_name  libero_spatial \
#     --device $gpu \
#     --num_trails_per_task 50 \
#     --threshold 30