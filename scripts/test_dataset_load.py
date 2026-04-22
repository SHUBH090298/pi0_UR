#!/usr/bin/env python3
"""Test loading the dataset to diagnose issues."""

import sys
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

dataset_path = "/media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_open_pi/20260128_karton_falten_2"

print(f"Loading metadata from: {dataset_path}")
metadata = LeRobotDatasetMetadata(dataset_path, revision="v2.0")

actual_episodes = list(metadata.episodes.keys())
print(f"Found {len(actual_episodes)} episodes")

print("\nAttempting to load dataset with first 5 episodes only...")
try:
    dataset = LeRobotDataset(
        dataset_path, 
        episodes=actual_episodes[:5],
        tolerance_s=0.5
    )
    print(f"✓ Successfully loaded dataset")
    print(f"  Episodes: {dataset.num_episodes}")
    print(f"  Frames: {dataset.num_frames}")
except Exception as e:
    print(f"✗ Failed to load dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✓ Dataset loading works!")
