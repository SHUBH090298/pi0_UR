"""Minimal test to isolate FSDP issue with pi0.5 model."""

import jax
import jax.numpy as jnp
from flax import nnx
import dataclasses

from openpi.models import pi0_fast as pi0_config
from openpi.training import sharding
from openpi.models import model as _model

print(f"JAX version: {jax.__version__}")
print(f"Devices: {jax.devices()}")
print(f"Device count: {jax.device_count()}")

# Create minimal config
config = pi0_config.Pi0FASTConfig(
    pi05=True,
    action_dim=32,
    action_horizon=16,
    discrete_state_input=False,
)

print(f"\nModel config: action_dim={config.action_dim}, action_horizon={config.action_horizon}")

# Create mesh with 2 FSDP devices
mesh = sharding.make_mesh(2)
print(f"\nMesh created: shape={mesh.shape}, axis_names={mesh.axis_names}")

# Initialize model
batch_size = 4
rng = jax.random.key(42)
model_rng, data_rng = jax.random.split(rng)

model = config.create_model(model_rng)
print("\nModel created successfully")

# Create dummy batch with correct shapes
num_images = 4  # context, target, left_wrist, right_wrist
image_height = 224
image_width = 224

# Create observation
observation = _model.Observation(
    images={
        'context_camera': jnp.zeros((batch_size, image_height, image_width, 3), dtype=jnp.uint8),
        'target_camera': jnp.zeros((batch_size, image_height, image_width, 3), dtype=jnp.uint8),
        'left_wrist_camera': jnp.zeros((batch_size, image_height, image_width, 3), dtype=jnp.uint8),
        'right_wrist_camera': jnp.zeros((batch_size, image_height, image_width, 3), dtype=jnp.uint8),
    },
    prompts=["test prompt"] * batch_size,
    state=jnp.zeros((batch_size, config.action_dim), dtype=jnp.float32),
)

# Create actions
actions = _model.Actions(
    values=jnp.zeros((batch_size, config.action_horizon, config.action_dim), dtype=jnp.float32)
)

print(f"\nDummy batch created:")
print(f"  Images: {len(observation.images)} cameras, shape {observation.images['context_camera'].shape}")
print(f"  State: {observation.state.shape}")
print(f"  Actions: {actions.values.shape}")

# Test without sharding first
print("\n" + "="*60)
print("TEST 1: Single device (no sharding)")
print("="*60)

try:
    model.train()
    loss_rng = jax.random.fold_in(data_rng, 0)
    chunked_loss = model.compute_loss(loss_rng, observation, actions, train=True)
    loss = jnp.mean(chunked_loss)
    print(f"✓ Single device forward pass successful, loss: {loss}")
except Exception as e:
    print(f"✗ Single device failed: {e}")

# Test with FSDP sharding
print("\n" + "="*60)
print("TEST 2: FSDP with 2 devices")
print("="*60)

try:
    # Create data sharding
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    
    # Shard the batch
    print("Sharding batch data...")
    batch = (observation, actions)
    sharded_batch = jax.tree.map(lambda x: jax.device_put(x, data_sharding) if isinstance(x, jax.Array) else x, batch)
    print("✓ Batch sharded successfully")
    
    # Get model state and shard it
    print("Sharding model parameters...")
    model_state = nnx.state(model)
    state_sharding = sharding.fsdp_sharding(model_state, mesh, log=False)
    sharded_state = jax.tree.map(
        lambda x, s: jax.device_put(x, s) if isinstance(x, jax.Array) else x,
        model_state,
        state_sharding
    )
    nnx.update(model, sharded_state)
    print("✓ Model parameters sharded successfully")
    
    # Try forward pass with sharded data
    print("Running forward pass with sharded data...")
    model.train()
    loss_rng = jax.random.fold_in(data_rng, 1)
    
    # JIT compile with sharding annotations
    @jax.jit
    def compute_loss_sharded(model_state, rng, obs, acts):
        model_tmp = config.create_model(jax.random.key(0))
        nnx.update(model_tmp, model_state)
        model_tmp.train()
        chunked_loss = model_tmp.compute_loss(rng, obs, acts, train=True)
        return jnp.mean(chunked_loss)
    
    sharded_obs, sharded_acts = sharded_batch
    loss = compute_loss_sharded(sharded_state, loss_rng, sharded_obs, sharded_acts)
    jax.block_until_ready(loss)
    print(f"✓ FSDP forward pass successful, loss: {loss}")
    
except Exception as e:
    print(f"✗ FSDP test failed: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("Test complete")
print("="*60)
