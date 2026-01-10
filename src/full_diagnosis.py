#!/usr/bin/env python3
"""
full_dataset_diagnosis.py - COMPLETE DIAGNOSTICS OF ALL FILES IN THE DATASET

It will check:
1. All NPZ files and their structure
2. Data sizes
3. Which files are corrupted/not so structured
4. Statistics on cities and videos
"""

import numpy as np
from pathlib import Path
import pickle
import json
from collections import defaultdict

root = Path(r'E:\CARLA_DATASET')

stats = {
    'total_videos': 0,
    'videos_with_correct_npz': 0,
    'videos_with_broken_npz': 0,
    'npz_shapes': defaultdict(int),
    'error_details': defaultdict(int),
}

towns = ['TOWN01_augmented', 'TOWN02_augmented', 'TOWN03_augmented', 'TOWN04_augmented']

for town_name in towns:
    town_dir = root / town_name
    if not town_dir.exists():
        continue
    
    print(f"\n{'='*100}")
    print(f"{town_name}")
    print(f"{'='*100}")
    
    video_dirs = sorted([d for d in town_dir.iterdir() if d.is_dir() and d.name.startswith('video_')])
    
    correct_count = 0
    broken_count = 0
    
    for i, video_dir in enumerate(video_dirs):
        stats['total_videos'] += 1
        
        npz_file = video_dir / 'original_frames.npz'
        
        if not npz_file.exists():
            print(f"  [{i+1:2d}] {video_dir.name:15s} NO original_frames.npz")
            broken_count += 1
            stats['error_details']['missing_npz'] += 1
            continue
        
        try:
            data = np.load(npz_file, allow_pickle=False, mmap_mode='r')
            
            frame1_shape = data['frame1'].shape
            frame2_shape = data['frame2'].shape
            indices_shape = data['indices'].shape
            
            if len(frame1_shape) == 4 and frame1_shape[1:] == (480, 640, 3):
                # ПРАВИЛЬНАЯ СТРУКТУРА: [N, 480, 640, 3]
                print(f"  [{i+1:2d}] {video_dir.name:15s} frame1={frame1_shape} frame2={frame2_shape} indices={indices_shape}")
                correct_count += 1
                stats['videos_with_correct_npz'] += 1
                stats['npz_shapes'][frame1_shape] += 1
            elif len(frame1_shape) == 1:
                print(f"  [{i+1:2d}] {video_dir.name:15s} FLAT ARRAY shape={frame1_shape} (CORRUPTED!)")
                broken_count += 1
                stats['videos_with_broken_npz'] += 1
                stats['error_details']['flat_array'] += 1
            else:
                print(f"  [{i+1:2d}] {video_dir.name:15s}  WRONG SHAPE frame1={frame1_shape}")
                broken_count += 1
                stats['videos_with_broken_npz'] += 1
                stats['error_details']['wrong_shape'] += 1
            
            data.close()
            
        except MemoryError as e:
            print(f"  [{i+1:2d}] {video_dir.name:15s} MEMORY ERROR (file corrupted)")
            broken_count += 1
            stats['videos_with_broken_npz'] += 1
            stats['error_details']['memory_error'] += 1
        except Exception as e:
            print(f"  [{i+1:2d}] {video_dir.name:15s} ERROR: {str(e)[:60]}")
            broken_count += 1
            stats['videos_with_broken_npz'] += 1
            stats['error_details']['other_error'] += 1
    
    print(f"\n  {town_name}:")
    print(f"Correct NPZ: {correct_count}")
    print(f"Broken NPZ:  {broken_count}")
    print(f" Total:         {len(video_dirs)}")

print(f"\n\n{'='*80}")
print(f" FINAL STATISTICS")
print(f"{'='*80}")
print(f"Total video: {stats['total_videos']}")
print(f"With the right NPZ structure: {stats['videos_with_correct_npz']}")
print(f"With a damaged NPZ structure: {stats['videos_with_broken_npz']}")
print(f"\nCauses of errors:")
for reason, count in sorted(stats['error_details'].items(), key=lambda x: x[1], reverse=True):
    print(f"  - {reason}: {count}")

print(f"\nA variety of shapes in the correct files:")
for shape, count in sorted(stats['npz_shapes'].items(), key=lambda x: x[1], reverse=True)[:10]:
    print(f"  - {shape}: {count} files")