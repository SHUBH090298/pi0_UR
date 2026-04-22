#!/usr/bin/env python3
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This script will help you convert any local LeRobot dataset from codebase version 2.0 to 2.1.
It will:

- Generate per-episodes stats and writes them in `episodes_stats.jsonl`
- Check consistency between these new stats and the old ones.
- Remove the deprecated `stats.json`.
- Update codebase_version in `info.json`.

Usage:

```bash
python scripts/convert_local_dataset_v20_to_v21.py \
    --local-dir=/path/to/your/local/dataset
```

"""

import argparse
import logging
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset
from lerobot.common.datasets.utils import EPISODES_STATS_PATH, STATS_PATH, load_stats, write_info
from lerobot.common.datasets.v21.convert_stats import check_aggregate_stats, convert_stats

V20 = "v2.0"
V21 = "v2.1"


class SuppressWarnings:
    def __enter__(self):
        self.previous_level = logging.getLogger().getEffectiveLevel()
        logging.getLogger().setLevel(logging.ERROR)

    def __exit__(self, exc_type, exc_val, exc_tb):
        logging.getLogger().setLevel(self.previous_level)


def convert_local_dataset(local_dir: str, num_workers: int = 4):
    """Convert a local LeRobot dataset from v2.0 to v2.1.
    
    Args:
        local_dir: Path to the local dataset directory.
        num_workers: Number of workers for parallelizing stats compute.
    """
    local_path = Path(local_dir)
    if not local_path.exists():
        raise ValueError(f"Dataset path does not exist: {local_path}")
    
    print(f"Converting dataset at: {local_path}")
    
    # Load only metadata first to get actual episode indices
    print("Loading dataset metadata...")
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
    
    with SuppressWarnings():
        metadata = LeRobotDatasetMetadata(str(local_path), revision=V20)
    
    # Get actual episode indices from episodes.jsonl (not a range, as some may be missing)
    actual_episodes = list(metadata.episodes.keys())
    print(f"Found {len(actual_episodes)} episodes: {actual_episodes[:10]}{'...' if len(actual_episodes) > 10 else ''}")
    
    # Analyze timestamp quality for each episode
    print("Analyzing timestamp quality for each episode...")
    print(f"Expected interval: {1/metadata.fps:.4f}s (FPS: {metadata.fps})\n")
    
    episode_analysis = []
    for ep_idx in actual_episodes:
        try:
            # Load episode data
            ep_path = local_path / metadata.get_data_file_path(ep_idx)
            import pandas as pd
            df = pd.read_parquet(ep_path)
            timestamps = df['timestamp'].values
            
            # Calculate timestamp differences
            diffs = timestamps[1:] - timestamps[:-1]
            expected_interval = 1 / metadata.fps
            
            # Metrics
            max_backward = min(diffs.min(), 0)
            max_forward = diffs.max()
            max_deviation = max(abs(diffs - expected_interval))
            num_backward = (diffs < 0).sum()
            num_dropped = (diffs > expected_interval * 1.5).sum()
            
            episode_analysis.append({
                'episode': ep_idx,
                'max_backward': max_backward,
                'max_forward': max_forward,
                'max_deviation': max_deviation,
                'num_backward': num_backward,
                'num_dropped': num_dropped,
                'severity': abs(max_backward) + max(0, max_forward - expected_interval * 2)
            })
        except Exception as e:
            print(f"  Episode {ep_idx}: ❌ Failed to analyze - {e}")
            episode_analysis.append({
                'episode': ep_idx,
                'severity': float('inf'),
                'error': str(e)
            })
    
    # Sort by severity
    episode_analysis.sort(key=lambda x: x.get('severity', 0), reverse=True)
    
    # Report worst episodes
    print("=" * 80)
    print("TIMESTAMP QUALITY REPORT")
    print("=" * 80)
    
    severe_episodes = [ep for ep in episode_analysis if ep.get('severity', 0) > 0.2]
    if severe_episodes:
        print(f"\n⚠️  {len(severe_episodes)} episodes with severe timestamp issues (>0.2s deviation):\n")
        for ep in severe_episodes[:10]:  # Show top 10 worst
            if 'error' in ep:
                print(f"  Episode {ep['episode']}: ERROR - {ep['error']}")
            else:
                print(f"  Episode {ep['episode']:3d}: "
                      f"max_backward={ep['max_backward']:7.4f}s, "
                      f"max_forward={ep['max_forward']:7.4f}s, "
                      f"backward_count={ep['num_backward']}, "
                      f"dropped_count={ep['num_dropped']}")
        if len(severe_episodes) > 10:
            print(f"  ... and {len(severe_episodes) - 10} more")
    
    moderate_episodes = [ep for ep in episode_analysis if 0.1 < ep.get('severity', 0) <= 0.2]
    if moderate_episodes:
        print(f"\n⚠  {len(moderate_episodes)} episodes with moderate issues (0.1-0.2s deviation)")
    
    good_episodes = [ep for ep in episode_analysis if ep.get('severity', 0) <= 0.1]
    print(f"\n✓ {len(good_episodes)} episodes with good timestamp quality (<0.1s deviation)")
    
    print("\n" + "=" * 80)
    print("\nOptions:")
    print("1. Convert ALL episodes (use tolerance=0.5s to allow all issues)")
    print("2. Convert only GOOD+MODERATE episodes (use tolerance=0.2s)")
    print("3. Convert only GOOD episodes (use tolerance=0.15s)")
    
    # For now, proceed with a tolerance that handles moderate issues
    print("\nProceeding with ALL episodes using tolerance=0.5s...")
    print("You can manually remove problematic episodes later if needed.\n")
    
    # Load dataset WITHOUT filtering episodes (convert_stats expects this)
    # We just needed the episode list to ensure files exist
    with SuppressWarnings():
        dataset = LeRobotDataset(str(local_path), tolerance_s=0.5)
    
    print(f"Dataset loaded: {dataset.num_episodes} episodes, {dataset.num_frames} frames")
    
    # Remove old episodes stats if they exist
    if (dataset.root / EPISODES_STATS_PATH).is_file():
        print(f"Removing existing {EPISODES_STATS_PATH}...")
        (dataset.root / EPISODES_STATS_PATH).unlink()
    
    # Convert stats
    print(f"Converting stats with {num_workers} workers...")
    convert_stats(dataset, num_workers=num_workers)
    print(f"✓ Generated {EPISODES_STATS_PATH}")
    
    # Check aggregate stats
    print("Checking aggregate stats consistency...")
    ref_stats = load_stats(dataset.root)
    check_aggregate_stats(dataset, ref_stats)
    print("✓ Aggregate stats are consistent")
    
    # Update codebase version
    print(f"Updating codebase version to {CODEBASE_VERSION}...")
    dataset.meta.info["codebase_version"] = CODEBASE_VERSION
    write_info(dataset.meta.info, dataset.root)
    print("✓ Updated info.json")
    
    # Delete old stats.json file
    stats_path = dataset.root / STATS_PATH
    if stats_path.is_file():
        stats_path.unlink()
        print(f"✓ Deleted deprecated {STATS_PATH}")
    
    print(f"\n✓ Successfully converted dataset to {CODEBASE_VERSION}!")
    print(f"Dataset location: {local_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert a local LeRobot dataset from v2.0 to v2.1"
    )
    parser.add_argument(
        "--local-dir",
        type=str,
        required=True,
        help="Local directory path to the LeRobot dataset (e.g., /path/to/dataset)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of workers for parallelizing stats compute. Defaults to 4.",
    )
    
    args = parser.parse_args()
    convert_local_dataset(args.local_dir, args.num_workers)
