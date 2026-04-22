#!/bin/bash
# Run training

cd /home/eeschner/projects/openpi
#GPU id 0
#visible devices
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python scripts/train_custom.py \
  --dataset_paths /media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_sim/260319_syn_dataset_teleop_equal_open_pi/ \
  --output_dir /media/BRAIN_RAID/v4_dual_arm_Tdemo/openpi_training/260319_syn_dataset_teleop_equal_open_pi/ \
  --batch_size 32 \
  --learning_rate 1e-4 \
  --num_train_steps 30000 \
  --action_horizon 20 \
  --base_model_dir /home/eeschner/models/pi05_base \
  --assets_dir /media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_sim \
  --asset_id 260319_syn_dataset_teleop_equal_open_pi \
  --save_interval 2000 \
  --exp_name 260319_syn_dataset_teleop_equal_open_pi \
  --use_jax \
  --resume

if [ $? -ne 0 ]; then
    echo "WARNING: Training failed!"
else
    echo "Completed training successfully"
fi
