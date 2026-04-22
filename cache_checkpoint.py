#!/usr/bin/env python3
"""Script to download and cache a checkpoint from Google Cloud Storage."""

import logging
import sys
from openpi.shared import download

# Set up logging to see all download messages
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

# Also set the download module logger to INFO
logging.getLogger('openpi.shared.download').setLevel(logging.INFO)

# Download and cache the checkpoint
checkpoint_url = "gs://openpi-assets/checkpoints/pi05_base"
print(f"\n{'='*60}")
print(f"Downloading checkpoint from: {checkpoint_url}")
print(f"Cache directory: {download.get_cache_dir()}")
print(f"{'='*60}\n")

local_path = download.maybe_download(checkpoint_url)

print(f"\n{'='*60}")
print(f"✓ Checkpoint cached successfully!")
print(f"Local path: {local_path}")
print(f"{'='*60}\n")