#!/usr/bin/env python3
"""
Dataset Analysis Script for HRM

This script provides basic analysis and visualization of HRM datasets.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import argparse

def analyze_dataset(data_path, split="train"):
    """Analyze a dataset and print statistics"""
    
    print(f"Analyzing dataset: {data_path} ({split})")
    print("=" * 60)
    
    # Load metadata
    metadata_path = os.path.join(data_path, split, "dataset.json")
    if not os.path.exists(metadata_path):
        print(f"Metadata not found at {metadata_path}")
        return
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print("Dataset Metadata:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")
    print()
    
    # Load data arrays
    data_files = {
        'inputs': 'all__inputs.npy',
        'labels': 'all__labels.npy', 
        'puzzle_identifiers': 'all__puzzle_identifiers.npy',
        'puzzle_indices': 'all__puzzle_indices.npy',
        'group_indices': 'all__group_indices.npy'
    }
    
    data = {}
    for name, filename in data_files.items():
        filepath = os.path.join(data_path, split, filename)
        if os.path.exists(filepath):
            data[name] = np.load(filepath, mmap_mode='r')
            print(f"{name}: shape {data[name].shape}, dtype {data[name].dtype}")
    
    print()
    
    # Analyze puzzle distribution
    if 'puzzle_identifiers' in data and 'puzzle_indices' in data:
        puzzle_ids = data['puzzle_identifiers']
        puzzle_indices = data['puzzle_indices']
        
        # Count examples per puzzle
        puzzle_counts = Counter(puzzle_ids)
        unique_puzzles = len(puzzle_counts)
        total_examples = len(puzzle_ids)
        
        print(f"Puzzle Statistics:")
        print(f"  Total examples: {total_examples}")
        print(f"  Unique puzzles: {unique_puzzles}")
        print(f"  Avg examples per puzzle: {total_examples / unique_puzzles:.1f}")
        print(f"  Min examples per puzzle: {min(puzzle_counts.values())}")
        print(f"  Max examples per puzzle: {max(puzzle_counts.values())}")
        print()
        
        # Analyze puzzle sizes (if we can infer them)
        if len(puzzle_indices) > 1:
            puzzle_sizes = np.diff(puzzle_indices)
            print(f"Puzzle Size Distribution:")
            print(f"  Mean size: {puzzle_sizes.mean():.1f}")
            print(f"  Std size: {puzzle_sizes.std():.1f}")
            print(f"  Min size: {puzzle_sizes.min()}")
            print(f"  Max size: {puzzle_sizes.max()}")
            print()
    
    # Analyze input/output patterns
    if 'inputs' in data and 'labels' in data:
        inputs = data['inputs']
        labels = data['labels']
        
        print(f"Input/Output Analysis:")
        print(f"  Input shape: {inputs.shape}")
        print(f"  Label shape: {labels.shape}")
        
        # Value distributions
        unique_input_values = np.unique(inputs)
        unique_label_values = np.unique(labels)
        
        print(f"  Unique input values: {len(unique_input_values)} (range: {unique_input_values.min()}-{unique_input_values.max()})")
        print(f"  Unique label values: {len(unique_label_values)} (range: {unique_label_values.min()}-{unique_label_values.max()})")
        
        # Check for ignore labels
        ignore_label = metadata.get('ignore_label_id', -100)
        if ignore_label in labels:
            ignore_count = np.sum(labels == ignore_label)
            print(f"  Ignore labels: {ignore_count} ({ignore_count/labels.size*100:.1f}%)")
        
        print()

def plot_dataset_stats(data_path, split="train", save_plots=False):
    """Create visualizations of dataset statistics"""
    
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available for plotting")
        return
    
    # Load data
    inputs_path = os.path.join(data_path, split, "all__inputs.npy")
    labels_path = os.path.join(data_path, split, "all__labels.npy")
    puzzle_ids_path = os.path.join(data_path, split, "all__puzzle_identifiers.npy")
    
    if not all(os.path.exists(p) for p in [inputs_path, labels_path, puzzle_ids_path]):
        print("Required data files not found for plotting")
        return
    
    inputs = np.load(inputs_path, mmap_mode='r')
    labels = np.load(labels_path, mmap_mode='r')
    puzzle_ids = np.load(puzzle_ids_path, mmap_mode='r')
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Dataset Analysis: {os.path.basename(data_path)} ({split})')
    
    # Plot 1: Value distribution in inputs
    axes[0, 0].hist(inputs.flatten(), bins=50, alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('Input Value Distribution')
    axes[0, 0].set_xlabel('Value')
    axes[0, 0].set_ylabel('Frequency')
    
    # Plot 2: Value distribution in labels  
    axes[0, 1].hist(labels.flatten(), bins=50, alpha=0.7, edgecolor='black', color='orange')
    axes[0, 1].set_title('Label Value Distribution')
    axes[0, 1].set_xlabel('Value')
    axes[0, 1].set_ylabel('Frequency')
    
    # Plot 3: Examples per puzzle
    puzzle_counts = Counter(puzzle_ids)
    axes[1, 0].hist(list(puzzle_counts.values()), bins=20, alpha=0.7, edgecolor='black', color='green')
    axes[1, 0].set_title('Examples per Puzzle')
    axes[1, 0].set_xlabel('Number of Examples')
    axes[1, 0].set_ylabel('Number of Puzzles')
    
    # Plot 4: Sample input visualization (first few examples)
    if inputs.shape[1] == 81:  # Likely 9x9 Sudoku
        sample_input = inputs[0].reshape(9, 9)
        im = axes[1, 1].imshow(sample_input, cmap='tab10', vmin=0, vmax=9)
        axes[1, 1].set_title('Sample Input (9x9 Grid)')
        plt.colorbar(im, ax=axes[1, 1])
    else:
        # For other shapes, just show as 1D
        axes[1, 1].plot(inputs[0])
        axes[1, 1].set_title('Sample Input (1D)')
        axes[1, 1].set_xlabel('Position')
        axes[1, 1].set_ylabel('Value')
    
    plt.tight_layout()
    
    if save_plots:
        plot_path = os.path.join(data_path, f"{split}_analysis.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {plot_path}")
    
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Analyze HRM datasets')
    parser.add_argument('data_path', help='Path to dataset directory')
    parser.add_argument('--split', default='train', choices=['train', 'test'], 
                       help='Dataset split to analyze')
    parser.add_argument('--plot', action='store_true', 
                       help='Generate visualization plots')
    parser.add_argument('--save-plots', action='store_true',
                       help='Save plots to file')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_path):
        print(f"Dataset path not found: {args.data_path}")
        return
    
    # Run analysis
    analyze_dataset(args.data_path, args.split)
    
    if args.plot:
        plot_dataset_stats(args.data_path, args.split, args.save_plots)

if __name__ == "__main__":
    main()