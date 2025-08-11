#!/usr/bin/env python3
"""
Puzzle Visualization Script

Visualize individual puzzles from HRM datasets
"""

import os
import json
import numpy as np
import argparse

def visualize_sudoku(input_grid, label_grid, puzzle_id=None):
    """Visualize a Sudoku puzzle"""
    
    print(f"Sudoku Puzzle {puzzle_id if puzzle_id is not None else ''}")
    print("=" * 40)
    
    # Reshape to 9x9 if needed
    if input_grid.shape == (81,):
        input_grid = input_grid.reshape(9, 9)
    if label_grid.shape == (81,):
        label_grid = label_grid.reshape(9, 9)
    
    print("Input (given clues):")
    print_sudoku_grid(input_grid)
    
    print("\nSolution:")
    print_sudoku_grid(label_grid)
    
    # Show differences
    differences = (input_grid == 0) | (input_grid == 1)  # Empty cells or padding
    filled_positions = np.sum(differences)
    print(f"\nEmpty positions to fill: {filled_positions}")

def print_sudoku_grid(grid):
    """Pretty print a 9x9 Sudoku grid"""
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("------+-------+------")
        
        row = ""
        for j in range(9):
            if j % 3 == 0 and j != 0:
                row += "| "
            
            val = grid[i, j]
            if val == 0 or val == 1:  # Empty cell or padding
                row += ". "
            else:
                row += f"{val} "
        
        print(row)

def visualize_arc_puzzle(input_grid, label_grid, puzzle_id=None):
    """Visualize an ARC puzzle (basic version)"""
    
    print(f"ARC Puzzle {puzzle_id if puzzle_id is not None else ''}")
    print("=" * 40)
    
    print("Input:")
    print(input_grid)
    
    print("\nExpected Output:")
    print(label_grid)

def visualize_puzzle(data_path, split="train", puzzle_idx=0, puzzle_type="auto"):
    """Visualize a specific puzzle from the dataset"""
    
    # Load data
    inputs_path = os.path.join(data_path, split, "all__inputs.npy")
    labels_path = os.path.join(data_path, split, "all__labels.npy")
    puzzle_ids_path = os.path.join(data_path, split, "all__puzzle_identifiers.npy")
    
    if not all(os.path.exists(p) for p in [inputs_path, labels_path]):
        print(f"Required data files not found in {data_path}/{split}")
        return
    
    inputs = np.load(inputs_path, mmap_mode='r')
    labels = np.load(labels_path, mmap_mode='r')
    
    puzzle_ids = None
    if os.path.exists(puzzle_ids_path):
        puzzle_ids = np.load(puzzle_ids_path, mmap_mode='r')
    
    if puzzle_idx >= len(inputs):
        print(f"Puzzle index {puzzle_idx} out of range (max: {len(inputs)-1})")
        return
    
    input_grid = inputs[puzzle_idx]
    label_grid = labels[puzzle_idx]
    puzzle_id = puzzle_ids[puzzle_idx] if puzzle_ids is not None else None
    
    # Auto-detect puzzle type
    if puzzle_type == "auto":
        if input_grid.shape == (81,) or (len(input_grid.shape) == 2 and input_grid.shape == (9, 9)):
            puzzle_type = "sudoku"
        else:
            puzzle_type = "arc"
    
    # Visualize based on type
    if puzzle_type == "sudoku":
        visualize_sudoku(input_grid, label_grid, puzzle_id)
    elif puzzle_type == "arc":
        visualize_arc_puzzle(input_grid, label_grid, puzzle_id)
    else:
        print(f"Unknown puzzle type: {puzzle_type}")

def browse_puzzles(data_path, split="train", num_puzzles=5):
    """Browse through multiple puzzles"""
    
    print(f"Browsing puzzles from {data_path} ({split})")
    print("=" * 60)
    
    for i in range(num_puzzles):
        print(f"\n{'='*20} Puzzle {i} {'='*20}")
        visualize_puzzle(data_path, split, i)
        
        if i < num_puzzles - 1:
            input("\nPress Enter to continue to next puzzle...")

def main():
    parser = argparse.ArgumentParser(description='Visualize HRM puzzles')
    parser.add_argument('data_path', help='Path to dataset directory')
    parser.add_argument('--split', default='train', choices=['train', 'test'],
                       help='Dataset split to use')
    parser.add_argument('--puzzle-idx', type=int, default=0,
                       help='Index of puzzle to visualize')
    parser.add_argument('--puzzle-type', default='auto', 
                       choices=['auto', 'sudoku', 'arc'],
                       help='Type of puzzle')
    parser.add_argument('--browse', type=int, metavar='N',
                       help='Browse through N puzzles interactively')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_path):
        print(f"Dataset path not found: {args.data_path}")
        return
    
    if args.browse:
        browse_puzzles(args.data_path, args.split, args.browse)
    else:
        visualize_puzzle(args.data_path, args.split, args.puzzle_idx, args.puzzle_type)

if __name__ == "__main__":
    main()