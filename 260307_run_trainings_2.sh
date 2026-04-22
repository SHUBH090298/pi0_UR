#!/bin/bash
# Run training

cd /home/eeschner/projects/openpi
#GPU id 1
#visible devices
export CUDA_VISIBLE_DEVICES=1
.venv/bin/python scripts/train_custom.py \
  --dataset_paths /media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_open_pi/20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \
  --output_dir /media/BRAIN_RAID/v4_dual_arm_Tdemo/openpi_training/20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \
  --batch_size 36 \
  --learning_rate 1e-4 \
  --num_train_steps 30000 \
  --action_horizon 10 \
  --base_model_dir /home/eeschner/models/pi05_base \
  --assets_dir /media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_open_pi \
  --asset_id 20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \
  --save_interval 2000 \
  --exp_name 20260128_karton_falten_2_and_20260204_misch_karton_falten_merged
  --resume
if [ $? -ne 0 ]; then
    echo "WARNING: Training failed!"
else
    echo "Completed training successfully"
fi
