#!/usr/bin/env python
"""
Test script to isolate std::bad_alloc error in data loading.
Run with: python test_dataloader_isolation.py

This tests each component individually to find the source of the crash.
"""

import os
import sys

# Disable JAX GPU preallocation to reduce memory issues
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import traceback


def test_imports():
    """Test 1: Check if basic imports work."""
    print("\n=== Test 1: Basic Imports ===")
    try:
        import numpy as np
        print(f"  numpy: {np.__version__}")
        
        import torch
        print(f"  torch: {torch.__version__}")
        print(f"  torch CUDA: {torch.version.cuda}")
        
        import jax
        print(f"  jax: {jax.__version__}")
        
        import jax.numpy as jnp
        print(f"  jax.numpy: OK")
        
        print("  [PASS] All imports successful")
        return True
    except Exception as e:
        print(f"  [FAIL] Import error: {e}")
        traceback.print_exc()
        return False


def test_basic_torch_dataloader():
    """Test 2: Basic PyTorch DataLoader without openpi."""
    print("\n=== Test 2: Basic PyTorch DataLoader ===")
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        import numpy as np
        
        class SimpleDataset(Dataset):
            def __len__(self):
                return 100
            
            def __getitem__(self, idx):
                return {"x": np.random.randn(10).astype(np.float32)}
        
        ds = SimpleDataset()
        dl = DataLoader(ds, batch_size=4, num_workers=0)
        
        batch = next(iter(dl))
        print(f"  Batch shape: {batch['x'].shape}")
        print("  [PASS] Basic DataLoader works")
        return True
    except Exception as e:
        print(f"  [FAIL] DataLoader error: {e}")
        traceback.print_exc()
        return False


def test_collate_fn():
    """Test 3: Test the openpi collate function."""
    print("\n=== Test 3: OpenPi Collate Function ===")
    try:
        import numpy as np
        import jax
        
        # Replicate the collate function
        def _collate_fn(items):
            """Collate the batch elements into batched numpy arrays."""
            return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)
        
        # Test with numpy arrays
        items = [
            {"x": np.random.randn(10).astype(np.float32), "y": np.array([1])},
            {"x": np.random.randn(10).astype(np.float32), "y": np.array([2])},
        ]
        
        batch = _collate_fn(items)
        print(f"  Batch 'x' shape: {batch['x'].shape}")
        print(f"  Batch 'y' shape: {batch['y'].shape}")
        print("  [PASS] Collate function works with numpy")
        return True
    except Exception as e:
        print(f"  [FAIL] Collate error: {e}")
        traceback.print_exc()
        return False


def test_collate_with_jax_arrays():
    """Test 4: Test collate with JAX arrays."""
    print("\n=== Test 4: Collate with JAX Arrays ===")
    try:
        import numpy as np
        import jax
        import jax.numpy as jnp
        
        def _collate_fn(items):
            return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)
        
        # Test with JAX arrays
        items = [
            {"x": jnp.array(np.random.randn(10).astype(np.float32)), "y": jnp.array([1])},
            {"x": jnp.array(np.random.randn(10).astype(np.float32)), "y": jnp.array([2])},
        ]
        
        batch = _collate_fn(items)
        print(f"  Batch 'x' shape: {batch['x'].shape}")
        print(f"  Batch 'y' type: {type(batch['y'])}")
        print("  [PASS] Collate function works with JAX arrays")
        return True
    except Exception as e:
        print(f"  [FAIL] Collate error with JAX: {e}")
        traceback.print_exc()
        return False


def test_collate_with_torch_tensors():
    """Test 5: Test collate with torch tensors."""
    print("\n=== Test 5: Collate with Torch Tensors ===")
    try:
        import numpy as np
        import torch
        import jax
        
        def _collate_fn(items):
            return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)
        
        # Test with torch tensors (this is likely what the dataset returns)
        items = [
            {"x": torch.randn(10), "y": torch.tensor([1])},
            {"x": torch.randn(10), "y": torch.tensor([2])},
        ]
        
        batch = _collate_fn(items)
        print(f"  Batch 'x' shape: {batch['x'].shape}")
        print(f"  Batch 'y' type: {type(batch['y'])}")
        print("  [PASS] Collate function works with torch tensors")
        return True
    except Exception as e:
        print(f"  [FAIL] Collate error with torch: {e}")
        traceback.print_exc()
        return False


def test_torch_dataloader_with_collate():
    """Test 6: PyTorch DataLoader with openpi collate function."""
    print("\n=== Test 6: PyTorch DataLoader with Collate ===")
    try:
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, Dataset
        import jax
        
        def _collate_fn(items):
            return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)
        
        class SimpleDataset(Dataset):
            def __len__(self):
                return 100
            
            def __getitem__(self, idx):
                # Return numpy arrays (like LeRobot would)
                return {
                    "image": np.random.randn(3, 224, 224).astype(np.float32),
                    "state": np.random.randn(7).astype(np.float32),
                    "actions": np.random.randn(10, 7).astype(np.float32),
                }
        
        ds = SimpleDataset()
        dl = DataLoader(ds, batch_size=4, num_workers=0, collate_fn=_collate_fn)
        
        print("  Creating iterator...")
        data_iter = iter(dl)
        
        print("  Calling next()...")
        batch = next(data_iter)
        
        print(f"  Batch 'image' shape: {batch['image'].shape}")
        print(f"  Batch 'state' shape: {batch['state'].shape}")
        print(f"  Batch 'actions' shape: {batch['actions'].shape}")
        print("  [PASS] DataLoader with collate works")
        return True
    except Exception as e:
        print(f"  [FAIL] DataLoader with collate error: {e}")
        traceback.print_exc()
        return False


def test_lerobot_dataset_load():
    """Test 7: Test loading LeRobot dataset directly."""
    print("\n=== Test 7: LeRobot Dataset Load ===")
    try:
        import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
        
        # Try to get info about available datasets
        print("  LeRobot import successful")
        
        # You may need to adjust this repo_id to match your actual dataset
        # For testing, we'll just check the import works
        print("  [PASS] LeRobot imports work")
        print("  [INFO] To test with actual dataset, set REPO_ID below")
        return True
    except Exception as e:
        print(f"  [FAIL] LeRobot error: {e}")
        traceback.print_exc()
        return False


def test_openpi_dataloader():
    """Test 8: Test the full openpi TorchDataLoader."""
    print("\n=== Test 8: OpenPi TorchDataLoader ===")
    try:
        from openpi.training.data_loader import TorchDataLoader, _collate_fn
        import numpy as np
        from torch.utils.data import Dataset
        
        class SimpleDataset(Dataset):
            def __len__(self):
                return 100
            
            def __getitem__(self, idx):
                return {
                    "image": np.random.randn(3, 224, 224).astype(np.float32),
                    "state": np.random.randn(7).astype(np.float32),
                    "actions": np.random.randn(10, 7).astype(np.float32),
                }
        
        ds = SimpleDataset()
        
        # Test without JAX sharding (PyTorch mode)
        dl = TorchDataLoader(
            dataset=ds,
            local_batch_size=4,
            sharding=None,
            shuffle=False,
            num_batches=5,
            num_workers=0,
            seed=42,
            framework="pytorch",  # Use pytorch framework to avoid JAX sharding
        )
        
        print("  Creating iterator...")
        data_iter = iter(dl)
        
        print("  Calling next()...")
        batch = next(data_iter)
        
        print(f"  Batch 'image' shape: {batch['image'].shape}")
        print(f"  Batch type: {type(batch['image'])}")
        print("  [PASS] OpenPi TorchDataLoader works")
        return True
    except Exception as e:
        print(f"  [FAIL] OpenPi TorchDataLoader error: {e}")
        traceback.print_exc()
        return False


def test_openpi_with_fake_data():
    """Test 9: Test openpi with FakeDataset."""
    print("\n=== Test 9: OpenPi with FakeDataset ===")
    try:
        from openpi.training.data_loader import TorchDataLoader, FakeDataset
        from openpi.models import pi0_config
        
        # Create a model config for the fake dataset
        model_config = pi0_config.Pi0Config()
        
        ds = FakeDataset(model_config, num_samples=100)
        
        print(f"  FakeDataset created with {len(ds)} samples")
        
        # Get a single item first
        print("  Getting single item...")
        item = ds[0]
        print(f"  Item keys: {list(item.keys())[:5]}...")  # Show first 5 keys
        
        # Try dataloader
        dl = TorchDataLoader(
            dataset=ds,
            local_batch_size=2,
            sharding=None,
            shuffle=False,
            num_batches=3,
            num_workers=0,
            seed=42,
            framework="pytorch",
        )
        
        print("  Creating iterator...")
        data_iter = iter(dl)
        
        print("  Calling next()...")
        batch = next(data_iter)
        
        print(f"  Batch keys: {list(batch.keys())[:5]}...")
        print("  [PASS] OpenPi with FakeDataset works")
        return True
    except Exception as e:
        print(f"  [FAIL] OpenPi FakeDataset error: {e}")
        traceback.print_exc()
        return False


def test_your_actual_dataset():
    """Test 10: Test with your actual dataset - granular debugging."""
    print("\n=== Test 10: Your Actual Dataset (granular debug) ===")
    
    DATASET_PATH = "/media/BRAIN_RAID/v4_dual_arm_Tdemo/datasets_open_pi/20260128_karton_falten_2"
    
    try:
        import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
        
        # Step 1: Load metadata only
        print("  Step 1: Loading metadata...")
        dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(DATASET_PATH, revision="v2.0")
        print(f"    FPS: {dataset_meta.fps}")
        print(f"    Features: {list(dataset_meta.features.keys()) if hasattr(dataset_meta, 'features') else 'N/A'}")
        
        # Step 2: Load dataset WITHOUT delta_timestamps (simpler)
        print("  Step 2: Loading dataset WITHOUT delta_timestamps...")
        dataset_simple = lerobot_dataset.LeRobotDataset(
            DATASET_PATH,
            revision="v2.0",
            tolerance_s=0.5,  # Add tolerance for timestamp issues
        )
        print(f"    Dataset length: {len(dataset_simple)}")
        
        # Step 3: Check hf_dataset directly (no video decoding yet)
        print("  Step 3: Checking raw HF dataset...")
        print(f"    HF Dataset columns: {dataset_simple.hf_dataset.column_names}")
        
        # Step 4: Get a row from the raw HF dataset (no video decoding)
        print("  Step 4: Getting raw HF row (no video decode)...")
        raw_row = dataset_simple.hf_dataset[0]
        print(f"    Raw row keys: {list(raw_row.keys())}")
        
        # Step 5: Check which columns have video data
        print("  Step 5: Checking data types...")
        for key in list(raw_row.keys())[:10]:  # First 10 keys
            val = raw_row[key]
            print(f"    {key}: {type(val)}")
        
        # Step 6: NOW try the LeRobot __getitem__ (this triggers video decode)
        print("  Step 6: Testing LeRobot __getitem__ (may trigger video decode)...")
        print("    This is where the crash likely happens...")
        import sys
        sys.stdout.flush()
        
        item = dataset_simple[0]  # THIS LINE LIKELY CRASHES
        
        print(f"    Item keys: {list(item.keys())}")
        print("  [PASS] Dataset access works!")
        return True
        
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("OpenPi DataLoader Isolation Test")
    print("=" * 60)
    print(f"Python: {sys.version}")
    
    results = []
    
    # Run tests in order of complexity
    tests = [
        test_imports,
        test_basic_torch_dataloader,
        test_collate_fn,
        test_collate_with_jax_arrays,
        test_collate_with_torch_tensors,
        test_torch_dataloader_with_collate,
        test_lerobot_dataset_load,
        test_openpi_dataloader,
        test_openpi_with_fake_data,
        test_your_actual_dataset,
    ]
    
    for test in tests:
        try:
            result = test()
            results.append((test.__name__, result))
        except Exception as e:
            print(f"  [CRASH] {test.__name__}: {e}")
            traceback.print_exc()
            results.append((test.__name__, False))
            # Continue to next test
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, result in results:
        if result is None:
            status = "SKIP"
        elif result:
            status = "PASS"
        else:
            status = "FAIL"
        print(f"  {status}: {name}")
    
    failed = [name for name, result in results if result is False]
    if failed:
        print(f"\nFailed tests: {failed}")
        print("\nThe first failing test indicates where the issue is.")
        return 1
    else:
        print("\nAll tests passed (or skipped)!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
