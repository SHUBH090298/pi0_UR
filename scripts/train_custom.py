#!/usr/bin/env python3
"""Custom training script that accepts command-line arguments."""

import argparse
import pathlib
import numpy as np
import tqdm

from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
import openpi.shared.normalize as normalize
import openpi.transforms as transforms
from ur5_dual_config import create_ur5_dual_config


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def compute_norm_stats(train_config: _config.TrainConfig) -> None:
    """Compute and save normalization statistics for the dataset."""
    repo_id = train_config.data.repo_id
    
    if isinstance(repo_id, str):
        datasets_str = repo_id
    else:
        datasets_str = f"{len(repo_id)} datasets"
    
    print(f"\n{'='*60}")
    print(f"Computing normalization stats for: {datasets_str}")
    print(f"{'='*60}\n")
    
    # Create data config
    print("Creating data config...")
    print(f"  train_config.assets_dirs = {train_config.assets_dirs}")
    print(f"  train_config.model = {train_config.model}")
    print(f"  About to call train_config.data.create()...")
    
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    
    print(f"  Data config created successfully")
    print(f"  data_config.repo_id = {data_config.repo_id}")
    
    # Create dataloader
    print("Loading dataset...")
    dataset = _data_loader.create_torch_dataset(data_config, train_config.model.action_horizon, train_config.model)
    print(f"Dataset loaded with {len(dataset)} samples")
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
    )
    num_batches = len(dataset) // train_config.batch_size
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        shuffle=False,
        num_batches=num_batches,
    )
    
    # Check if stats already exist
    output_path = train_config.assets_dirs / data_config.repo_id
    stats_file = output_path / "norm_stats.json"
    
    if stats_file.exists():
        print(f"✓ Stats already exist at {stats_file}, skipping computation\n")
        return
    
    # Compute stats
    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}
    
    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))
    
    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}
    
    # Save stats
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)
    print(f"✓ Stats saved\n")


def main():
    parser = argparse.ArgumentParser(description='Train UR5 dual-arm model with custom parameters')
    
    # Dataset and output - supports multiple datasets
    parser.add_argument('--dataset_paths', type=str, nargs='+', required=True,
                        help='Path(s) to LeRobot dataset(s) (space-separated for multiple)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for checkpoints')
    
    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Peak learning rate')
    parser.add_argument('--num_train_steps', type=int, default=30_000,
                        help='Total number of training steps')
    parser.add_argument('--warmup_steps', type=int, default=1_000,
                        help='Number of warmup steps')
    
    # Model configuration
    parser.add_argument('--action_horizon', type=int, default=10,
                        help='Action prediction horizon')
    parser.add_argument('--base_model_dir', type=str,
                        default='/home/eeschner/models/pi05_base',
                        help='Base model directory containing params/ and assets/ subdirectories')
    parser.add_argument('--asset_id', type=str, default='ur5e_dual',
                        help='Asset ID for normalization stats')
    parser.add_argument('--assets_dir', type=str, default=None,
                        help='Directory containing norm_stats.json (uses dataset parent dir if not specified)')
    
    # Task configuration
    parser.add_argument('--prompt', type=str, default='fold the cardboard box',
                        help='Default prompt for the task')
    parser.add_argument('--exp_name', type=str, default='ur5_dual_training',
                        help='Experiment name')
    
    # Other settings
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--log_interval', type=int, default=100,
                        help='Logging interval')
    parser.add_argument('--save_interval', type=int, default=5000,
                        help='Checkpoint saving interval')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from last checkpoint')
    
    # Backend and parallelism
    parser.add_argument('--use_jax', action='store_true',
                        help='Use JAX backend instead of PyTorch (enables FSDP and LoRA)')
    parser.add_argument('--fsdp_devices', type=int, default=1,
                        help='Number of devices for FSDP model parallelism (JAX only)')
    parser.add_argument('--wandb', action='store_true',
                        help='Enable Weights & Biases logging (disabled by default)')
    
    args = parser.parse_args()
    
    # Construct checkpoint and assets paths from base model directory
    base_model_path = pathlib.Path(args.base_model_dir)
    checkpoint_path = str(base_model_path / "params")
    assets_dir = base_model_path / "assets"
    
    print(f"Base model directory: {base_model_path}")
    print(f"Checkpoint path: {checkpoint_path}")
    print(f"Assets directory: {assets_dir}")
    print(f"Assets directory exists: {assets_dir.exists()}")
    
    # Support both single and multiple datasets
    if len(args.dataset_paths) == 1:
        repo_id = args.dataset_paths[0]
        dataset_desc = args.dataset_paths[0]
    else:
        repo_id = args.dataset_paths  # Pass as list for multi-dataset training
        dataset_desc = f"{len(args.dataset_paths)} datasets"
    
    # Create training config using shared factory function
    train_config = create_ur5_dual_config(
        repo_id=repo_id,
        checkpoint_path=checkpoint_path,
        output_dir=args.output_dir,
        action_horizon=args.action_horizon,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_train_steps=args.num_train_steps,
        warmup_steps=args.warmup_steps,
        default_prompt=args.prompt,
        exp_name=args.exp_name,
        asset_id=args.asset_id,
        assets_dir=args.assets_dir,
        seed=args.seed,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        fsdp_devices=args.fsdp_devices,
        wandb_enabled=args.wandb,
        resume=args.resume
    )
    
    # Compute normalization stats using the config (always, since you tweak datasets)
    compute_norm_stats(train_config)
    
    print(f"\n{'='*60}")
    print(f"Starting training with config:")
    print(f"  Dataset(s): {dataset_desc}")
    print(f"  Output: {args.output_dir}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Training steps: {args.num_train_steps}")
    print(f"  Action horizon: {args.action_horizon}")
    print(f"  Backend: {'JAX' if args.use_jax else 'PyTorch'}")
    if args.use_jax:
        print(f"  FSDP devices: {args.fsdp_devices}")
    print(f"{'='*60}\n")
    
    # Import and run training
    if args.use_jax:
        from train import main as jax_train
        jax_train(train_config)
    else:
        from train_pytorch import train_loop
        train_loop(train_config)


if __name__ == '__main__':
    main()
