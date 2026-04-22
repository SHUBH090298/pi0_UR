#!/bin/bash
# Run training

cd /home/eeschner/projects/openpi
#this uses all 4 gpus but still crashes. jax version is not compatible cuda 13.0... better to use pytorch maybe.. exploring
#visible devices
export CUDA_VISIBLE_DEVICES=1
.venv/bin/python scripts/train_pytorch.py \
  --dataset_paths /home/shubh/aloha_static_tape \
  --output_dir /home/shubh/pi0_runs \
  --batch_size 4 \
  --learning_rate 5e-4 \
  --num_train_steps 30000 \
  --action_horizon 20 \
  --base_model_dir /home/eeschner/models/pi05_base \
  --assets_dir /media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_open_pi \
  --asset_id 20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \
  --save_interval 2000 \
  --exp_name 20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \
  --fsdp_devices 4 \
  --use_jax \
  --resume

if [ $? -ne 0 ]; then
    echo "WARNING: Training failed!"
else
    echo "Completed training successfully"
fi
