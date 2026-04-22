#!/usr/bin/env python3
"""
Fix episode_index column in parquet files.

The episode_index should match the episode number in the filename:
- episode_000000.parquet should have episode_index=0
- episode_000001.parquet should have episode_index=1
etc.

Usage:
python scripts/fix_episode_indices.py --dataset-path /path/to/dataset
"""

import argparse
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa


def fix_episode_indices(dataset_path: Path):
    """Fix episode_index values in all parquet files."""
    data_dir = dataset_path / "data"
    
    # Find all chunk directories
    chunk_dirs = sorted(data_dir.glob("chunk-*"))
    
    if not chunk_dirs:
        print(f"No chunk directories found in {data_dir}")
        return
    
    total_fixed = 0
    
    for chunk_dir in chunk_dirs:
        # Find all episode parquet files
        parquet_files = sorted(chunk_dir.glob("episode_*.parquet"))
        
        for parquet_file in parquet_files:
            # Extract episode number from filename
            episode_num = int(parquet_file.stem.split("_")[1])
            
            # Read the parquet file
            table = pq.read_table(parquet_file)
            
            # Check current episode_index values
            current_indices = table.column("episode_index").to_pylist()
            unique_indices = set(current_indices)
            
            if len(unique_indices) == 1 and unique_indices.pop() == episode_num:
                # Already correct
                continue
            
            print(f"Fixing {parquet_file.name}: episode_index {unique_indices} -> {episode_num}")
            
            # Create new episode_index column with correct value
            num_rows = len(table)
            new_episode_index = pa.array([episode_num] * num_rows, type=pa.int64())
            
            # Replace the episode_index column
            column_names = table.schema.names
            ep_idx_column_idx = column_names.index("episode_index")
            
            # Rebuild table with corrected episode_index
            new_columns = []
            for i, col_name in enumerate(column_names):
                if i == ep_idx_column_idx:
                    new_columns.append(pa.field("episode_index", pa.int64()))
                else:
                    new_columns.append(table.schema.field(i))
            
            new_schema = pa.schema(new_columns)
            
            arrays = []
            for i, col_name in enumerate(column_names):
                if i == ep_idx_column_idx:
                    arrays.append(new_episode_index)
                else:
                    arrays.append(table.column(i))
            
            new_table = pa.Table.from_arrays(arrays, schema=new_schema)
            
            # Write back to file
            pq.write_table(new_table, parquet_file)
            total_fixed += 1
    
    print(f"\n✓ Fixed {total_fixed} parquet files")


def main():
    parser = argparse.ArgumentParser(description="Fix episode_index values in parquet files")
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to the dataset directory",
    )
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise ValueError(f"Dataset path does not exist: {dataset_path}")
    
    fix_episode_indices(dataset_path)


if __name__ == "__main__":
    main()
