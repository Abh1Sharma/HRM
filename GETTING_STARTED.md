# HRM - Getting Started Guide

This guide will help you get started with the Hierarchical Reasoning Model (HRM) for your data science contributions.

## ✅ Setup Complete

Your environment is now set up and ready! Here's what we've accomplished:

- ✅ Cloned the HRM repository
- ✅ Installed all Python dependencies
- ✅ Downloaded the ARC-AGI datasets
- ✅ Created a sample Sudoku dataset (100 examples with 10 augmentations)
- ✅ Verified dataset loading works correctly

## 🎯 Quick Start Options

### 1. Explore the Data Visually

Open `puzzle_visualizer.html` in your browser to explore the datasets:

```bash
# Open the visualizer
open puzzle_visualizer.html
```

Then upload the dataset folder: `data/sudoku-extreme-1k-aug-1000`

### 2. Create Different Datasets

```bash
# Create ARC dataset (original + ConceptARC)
python3 dataset/build_arc_dataset.py

# Create ARC-2 dataset 
python3 dataset/build_arc_dataset.py --dataset-dirs dataset/raw-data/ARC-AGI-2/data --output-dir data/arc-2-aug-1000

# Create larger Sudoku dataset
python3 dataset/build_sudoku_dataset.py --output-dir data/sudoku-large --subsample-size 1000 --num-aug 100

# Create Maze dataset
python3 dataset/build_maze_dataset.py
```

### 3. Explore the Model Architecture

Key files to understand:
- `models/hrm/hrm_act_v1.py` - Main HRM model implementation
- `models/layers.py` - Custom layers and attention mechanisms
- `models/losses.py` - Loss functions including ACT (Adaptive Computation Time)
- `config/arch/hrm_v1.yaml` - Model configuration

### 4. Run Training (CPU - for experimentation)

**Note**: Training on CPU will be very slow, but useful for debugging and small experiments.

```bash
# Small Sudoku experiment (CPU-friendly)
python3 pretrain.py data_path=data/sudoku-extreme-1k-aug-1000 \
    epochs=100 \
    eval_interval=50 \
    global_batch_size=8 \
    lr=1e-4 \
    puzzle_emb_lr=1e-4

# For GPU training (when available), use the commands from README.md
```

## 🔬 Data Science Contribution Ideas

### Dataset Analysis
1. **Puzzle Complexity Analysis**: Analyze the difficulty distribution across different puzzle types
2. **Data Augmentation Impact**: Study how different augmentation strategies affect model performance
3. **Cross-domain Transfer**: Investigate how models trained on one puzzle type perform on others

### Model Architecture Experiments
1. **Attention Pattern Analysis**: Visualize and analyze the hierarchical attention patterns
2. **Ablation Studies**: Test different components of the HRM architecture
3. **Scaling Laws**: Study how performance scales with model size and data

### New Puzzle Types
1. **Custom Puzzle Generation**: Create new reasoning tasks
2. **Real-world Applications**: Adapt HRM to practical reasoning problems
3. **Multi-modal Extensions**: Extend to handle different input modalities

## 📁 Key Files and Directories

```
HRM/
├── dataset/                    # Dataset building scripts
│   ├── build_arc_dataset.py   # ARC dataset builder
│   ├── build_sudoku_dataset.py # Sudoku dataset builder
│   └── build_maze_dataset.py  # Maze dataset builder
├── models/                     # Model implementations
│   ├── hrm/                   # HRM model variants
│   ├── layers.py              # Custom layers
│   └── losses.py              # Loss functions
├── config/                     # Configuration files
│   ├── cfg_pretrain.yaml      # Main training config
│   └── arch/hrm_v1.yaml       # Model architecture config
├── data/                       # Generated datasets
├── pretrain.py                 # Main training script
├── evaluate.py                 # Evaluation script
├── puzzle_dataset.py           # Dataset loading utilities
└── puzzle_visualizer.html      # Dataset visualization tool
```

## 🧪 Experimentation Workflow

1. **Start Small**: Use the small Sudoku dataset for quick iterations
2. **Visualize**: Use the puzzle visualizer to understand your data
3. **Modify Configs**: Experiment with different hyperparameters in `config/`
4. **Track Experiments**: The code uses Weights & Biases for experiment tracking
5. **Analyze Results**: Use the evaluation scripts and notebooks

## 🚀 Next Steps for GPU Training

When you have access to a GPU environment:

1. Install CUDA and flash-attention as described in README.md
2. Use the full training commands from the README
3. Experiment with larger datasets and longer training runs

## 💡 Tips for Development

1. **Use the test script**: Run `python3 test_setup.py` to verify your setup
2. **Start with visualization**: Always visualize your data before training
3. **Monitor memory usage**: The datasets can be large, use memory mapping
4. **Experiment incrementally**: Start with small changes and build up

## 🤝 Contributing

Feel free to:
- Add new puzzle types
- Improve the model architecture
- Create better visualization tools
- Add analysis and evaluation metrics
- Optimize training procedures

Happy experimenting! 🎉