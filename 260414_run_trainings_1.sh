#!/bin/bash  
# Run PyTorch training with 4 GPUs  
  
cd /home/eeschner/projects/openpi
  
# Use torchrun for multi-GPU PyTorch training  
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_custom.py \  --dataset_paths /media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_open_pi/20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \   --output_dir /media/BRAIN_RAID/v4_dual_arm_Tdemo/openpi_training/260414_20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \  --batch_size 16 \  --learning_rate 5e-4 \    --num_train_steps 30000 \   --action_horizon 20 \  --base_model_dir /home/eeschner/models/pi05_base \  --assets_dir /media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_open_pi \  --asset_id 20260128_karton_falten_2_and_20260204_misch_karton_falten_merged \  --save_interval 2000 \  --exp_name 20260128_karton_falten_2_and_20260204_misch_karton_falten_merged  
  
if [ $? -ne 0 ]; then  
    echo "WARNING: Training failed!"  
else  
    echo "Completed training successfully"  
fi