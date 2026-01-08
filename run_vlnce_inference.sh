#!/bin/bash
# Run VLN-CE R2R Inference
# This script activates the environment and runs inference

set -e  # Exit on error

echo "=========================================="
echo "Running VLN-CE R2R Inference"
echo "=========================================="

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate vlnce

# Set LD_LIBRARY_PATH to use conda's libstdc++ (fixes GLIBCXX issues)
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# Navigate to VLN-CE directory
cd /fs/nexus-scratch/dtdat/vla/VLN-CE

# Run inference
echo ""
echo "Running inference with test_set_inference.yaml config..."
echo ""

python run.py \
  --exp-config vlnce_baselines/config/r2r_baselines/test_set_inference.yaml \
  --run-type inference

echo ""
echo "=========================================="
echo "Inference Complete!"
echo "=========================================="
echo "Results should be in: predictions.json"
echo ""
