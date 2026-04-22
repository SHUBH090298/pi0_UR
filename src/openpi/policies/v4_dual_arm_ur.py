import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


def make_ur5_dual_arm_example() -> dict:
    """Creates a random input example for the UR5 dual-arm policy."""
    return {
        "state": np.ones((14,)),  # 6 joints + 1 gripper per arm
        "images": {
            "context_camera": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "target_camera": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "left_wrist_camera": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "right_wrist_camera": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "fold the cardboard box",
    }


@dataclasses.dataclass(frozen=True)
class UR5DualArmInputs(transforms.DataTransformFn):
    """Inputs for the UR5 dual-arm policy.

    Expected inputs:
    - images: dict[name, img] where img is [channel, height, width]. name must be in EXPECTED_CAMERAS.
    - state: [14] (6 joints + 1 gripper per arm)
      - Joints in radians (UR robot standard)
      - Gripper values 0-255 (will be normalized to 0.0-1.0 for the model)
    - actions: [action_horizon, 14]
    """

    # The expected camera names from your dataset
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = (
        "context_camera",
        "target_camera", 
        "left_wrist_camera",
        "right_wrist_camera",
    )

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        # Convert images from [C, H, W] to [H, W, C] format (same as Aloha/Droid)
        def convert_image(img):
            img = np.asarray(img)
            # Convert to uint8 if using float images
            if np.issubdtype(img.dtype, np.floating):
                img = (255 * img).astype(np.uint8)
            # Convert from [channel, height, width] to [height, width, channel]
            if img.shape[0] == 3:
                img = einops.rearrange(img, "c h w -> h w c")
            return img

        # Use context_camera as the base image
        base_image = convert_image(in_images["context_camera"])

        images = {
            "base_0_rgb": base_image,
        }
        image_masks = {
            "base_0_rgb": np.True_,
        }

        # Add the extra images - map your camera names to the expected model keys
        extra_image_names = {
            "left_wrist_0_rgb": "left_wrist_camera",
            "right_wrist_0_rgb": "right_wrist_camera",
        }
        for dest, source in extra_image_names.items():
            if source in in_images:
                images[dest] = convert_image(in_images[source])
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        # Normalize gripper values from [0-255] to [0.0-1.0]
        state = np.asarray(data["state"], dtype=np.float32).copy()
        state[[6, 13]] = state[[6, 13]] / 255.0  # Normalize left and right gripper

        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": state,  # Keep at 14 dims for normalization
        }

        # Actions are only available during training
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32).copy()
            # Normalize gripper actions from [0-255] to [0.0-1.0]
            actions[:, [6, 13]] = actions[:, [6, 13]] / 255.0
            inputs["actions"] = actions  # Keep at 14 dims for normalization

        # Prompt is provided by the data loader when prompt_from_task=True
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class UR5DualArmOutputs(transforms.DataTransformFn):
    """Outputs for the UR5 dual-arm policy."""

    def __call__(self, data: dict) -> dict:
        # Return the first 14 dims (6 joints + 1 gripper per arm)
        actions = np.asarray(data["actions"][:, :14], dtype=np.float32).copy()
        # Convert gripper values from [0.0-1.0] back to [0-255]
        actions[:, [6, 13]] = actions[:, [6, 13]] * 255.0
        return {"actions": actions}

