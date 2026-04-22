"""Shared configuration for UR5 dual-arm training and serving."""

import dataclasses
import pathlib
from typing_extensions import override

from openpi.training import config as _config
from openpi.models import pi0_config
from openpi.training import weight_loaders, optimizer as _optimizer
from openpi.transforms import Group, RepackTransform, DeltaActions, AbsoluteActions, make_bool_mask
import openpi.policies.v4_dual_arm_ur as v4_dual_arm_ur


@dataclasses.dataclass(frozen=True)
class LeRobotUR5DualDataConfig(_config.DataConfigFactory):
    """Data config for UR5 dual-arm robot dataset with CLI overrides."""
    
    use_delta_joint_actions: bool = True
    default_prompt: str | None = None
    
    repack_transforms: _config.tyro.conf.Suppress[Group] = dataclasses.field(
        default_factory=lambda: Group(
            inputs=[
                RepackTransform({
                    "images": {
                        "context_camera": "observation.images.context_camera",
                        "target_camera": "observation.images.target_camera",
                        "left_wrist_camera": "observation.images.left_wrist_camera",
                        "right_wrist_camera": "observation.images.right_wrist_camera",
                    },
                    "state": "observation.state",
                    "actions": "action",
                })
            ]
        )
    )
    
    action_sequence_keys: tuple[str, ...] = ("action",)
    
    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _config._model.BaseModelConfig) -> _config.DataConfig:
        data_transforms = Group(
            inputs=[v4_dual_arm_ur.UR5DualArmInputs()],
            outputs=[v4_dual_arm_ur.UR5DualArmOutputs()],
        )
        
        if self.use_delta_joint_actions:
            delta_action_mask = make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[DeltaActions(delta_action_mask)],
                outputs=[AbsoluteActions(delta_action_mask)],
            )
        
        # Use empty Group for model_transforms to avoid tokenizer download during config creation
        # The actual model_transforms will be created lazily when needed during training
        # CHANGE THIS LINE:
        #model_transforms = _config.ModelTransformFactory(default_prompt=self.default_prompt)
        model_transforms = _config.ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

            
        base_config = self.create_base_config(assets_dirs, model_config)
        
        return dataclasses.replace(
            base_config,
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


def create_ur5_dual_config(
    repo_id: str | list[str],
    checkpoint_path: str,
    output_dir: str,
    action_horizon: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    num_train_steps: int = 30_000,
    warmup_steps: int = 1_000,
    default_prompt: str = "fold the cardboard box",
    exp_name: str = "ur5_dual_training",
    asset_id: str = "ur5e_dual",
    assets_dir: str | None = None,
    seed: int = 42,
    log_interval: int = 100,
    save_interval: int = 5000,
    fsdp_devices: int = 1,
    wandb_enabled: bool = True,
    resume: bool = False
) -> _config.TrainConfig:
    """Create a training config for UR5 dual-arm with customizable parameters."""
    
    data_config = LeRobotUR5DualDataConfig(
        repo_id=repo_id,
        default_prompt=default_prompt,
        base_config=_config.DataConfig(prompt_from_task=True),
        assets=_config.AssetsConfig(
            assets_dir=assets_dir,
            asset_id=asset_id,
        ),
    )
    
    return _config.TrainConfig(
        name='pi05_v4_dual_arm_ur',
        exp_name=exp_name,
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # Must match base model - UR5's 14 dims are padded via transforms
            action_horizon=action_horizon,
            discrete_state_input=False,
        ),
        data=data_config,
        weight_loader=weight_loaders.CheckpointWeightLoader(checkpoint_path),
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=warmup_steps,
            peak_lr=learning_rate,
            decay_steps=num_train_steps,
            decay_lr=learning_rate / 10,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        seed=seed,
        log_interval=log_interval,
        save_interval=save_interval,
        checkpoint_base_dir=output_dir,
        fsdp_devices=fsdp_devices,
        wandb_enabled=wandb_enabled,
        resume=resume
    )


# Minimal config for serving (only includes what's needed for model loading and inference)
UR5_DUAL_SERVE_CONFIG = _config.TrainConfig(
    name='pi05_v4_dual_arm_ur',
    model=pi0_config.Pi0Config(
        pi05=True,
        action_dim=32,  # Base model dim (UR5's 14 dims are padded to 32 during training)
        action_horizon=10,
        discrete_state_input=False,
    ),
    data=LeRobotUR5DualDataConfig(
        repo_id="dummy",  # Not used for serving, but asset_id falls back to this
        default_prompt="fold the cardboard box",
        base_config=_config.DataConfig(prompt_from_task=True),
        assets=_config.AssetsConfig(
            assets_dir=None,
            asset_id=None,  # Uses repo_id as fallback -> looks in assets/dummy/
        ),
    ),
    # Required fields but unused during serving:
    weight_loader=weight_loaders.NoOpWeightLoader(),
    batch_size=1,
    num_train_steps=1,
)
