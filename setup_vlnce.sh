#!/bin/bash
# Setup script for VLN-CE R2R Inference
# This script sets up the environment, installs dependencies, and prepares for inference

# Don't exit on error - we want to handle errors gracefully
set +e

echo "=========================================="
echo "VLN-CE R2R Inference Setup"
echo "=========================================="

# Step 1: Clone/Update Repository
echo ""
echo "Step 1: Cloning/Updating VLN-CE repository..."
cd /fs/nexus-scratch/dtdat/vla
if [ -d "VLN-CE/.git" ]; then
    echo "Repository exists, updating..."
    cd VLN-CE
    git pull
    cd ..
else
    echo "Cloning repository..."
    git clone https://github.com/jacobkrantz/VLN-CE.git
fi

# Step 2: Create Conda Environment
echo ""
echo "Step 2: Creating conda environment (Python 3.8)..."
eval "$(conda shell.bash hook)"

if conda env list | grep -q "^vlnce "; then
    echo "Environment 'vlnce' already exists. Checking Python version..."
    conda activate vlnce
    PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)
    
    # Check if Python version is compatible (3.6, 3.7, or 3.8)
    if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 6 ] && [ "$PYTHON_MINOR" -le 8 ]; then
        echo "Python version $PYTHON_VERSION is compatible. Using existing environment."
    else
        echo "Python version $PYTHON_VERSION is not compatible (needs 3.6-3.8)."
        echo "Removing old environment and creating new one with Python 3.8..."
        conda deactivate 2>/dev/null || true
        conda env remove -n vlnce -y
        conda create -n vlnce python=3.8 -y
        conda activate vlnce
    fi
else
    echo "Creating new conda environment with Python 3.8..."
    conda create -n vlnce python=3.8 -y
    conda activate vlnce
fi

# Step 3: Install Habitat-Sim
echo ""
echo "Step 3: Installing Habitat-Sim 0.1.7..."
echo "Verifying Python version first..."
python --version
conda install -c aihabitat -c conda-forge habitat-sim=0.1.7 headless -y
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install habitat-sim. This usually means Python version is incompatible."
    echo "Current Python version:"
    python --version
    echo "habitat-sim 0.1.7 requires Python 3.6, 3.7, or 3.8"
    echo "Please recreate the environment with: conda create -n vlnce python=3.8 -y"
    exit 1
fi

# Step 4: Install Habitat-Lab
echo ""
echo "Step 4: Installing Habitat-Lab v0.1.7..."
cd /fs/nexus-scratch/dtdat/vla
if [ ! -d "habitat-lab" ]; then
    echo "Cloning Habitat-Lab..."
    git clone --branch v0.1.7 https://github.com/facebookresearch/habitat-lab.git
fi
cd habitat-lab
echo "Installing Habitat-Lab requirements..."
python -m pip install -r requirements.txt
python -m pip install -r habitat_baselines/rl/requirements.txt
python -m pip install -r habitat_baselines/rl/ddppo/requirements.txt
python setup.py develop --all
cd ..

# Step 5: Install VLN-CE Requirements
echo ""
echo "Step 5: Installing VLN-CE requirements..."
echo "Note: TensorFlow 1.13.1 is not compatible with Python 3.8, will install compatible version..."
cd VLN-CE

# Install requirements, handling TensorFlow separately
pip install attrs>=19.1.0 dtw==1.4.0 fastdtw==0.3.4 gdown gym>=0.17.3 jsonlines lmdb msgpack_numpy networkx numpy>=1.16.1 tqdm>=4.0.0 yacs>=0.1.5 opencv-python>=3.3.0

# Install PyTorch if not already installed
if ! python -c "import torch" 2>/dev/null; then
    echo "Installing PyTorch..."
    pip install torch==1.7.1 torchvision==0.2.2.post3
fi

# Install TensorBoard (tb-nightly)
pip install tb-nightly || pip install tensorboard

# Try to install compatible TensorFlow (optional)
pip install tensorflow==2.2.0 2>/dev/null || echo "Note: TensorFlow installation skipped (may not be critical for inference)"

# Install missing habitat dependencies
pip install lmdb>=0.98 moviepy>=1.0.1 2>/dev/null || true

cd ..

# Step 6: Download Checkpoint (if needed)
echo ""
echo "Step 6: Checking for checkpoint file..."
CHECKPOINT_DIR="VLN-CE/data/checkpoints"
CHECKPOINT_FILE="$CHECKPOINT_DIR/CMA_PM_DA_Aug.pth"
mkdir -p "$CHECKPOINT_DIR"

if [ ! -f "$CHECKPOINT_FILE" ]; then
    echo "Checkpoint not found. Downloading..."
    
    # Make sure gdown is installed
    if ! command -v gdown &> /dev/null; then
        echo "Installing gdown for checkpoint download..."
        python -m pip install gdown
    fi
    
    cd "$CHECKPOINT_DIR"
    if gdown https://drive.google.com/uc?id=1o9PgBT38BH9pw_7V1QB3XUkY8auJqGKw -O CMA_PM_DA_Aug.pth; then
        cd /fs/nexus-scratch/dtdat/vla
        if [ -f "$CHECKPOINT_FILE" ]; then
            echo "Checkpoint downloaded successfully!"
        else
            echo "Warning: Download completed but file not found at expected location."
            echo "You can download manually:"
            echo "  cd $CHECKPOINT_DIR"
            echo "  gdown https://drive.google.com/uc?id=1o9PgBT38BH9pw_7V1QB3XUkY8auJqGKw -O CMA_PM_DA_Aug.pth"
        fi
    else
        cd /fs/nexus-scratch/dtdat/vla
        echo "Warning: Checkpoint download failed. You can download manually:"
        echo "  cd $CHECKPOINT_DIR"
        echo "  pip install gdown"
        echo "  gdown https://drive.google.com/uc?id=1o9PgBT38BH9pw_7V1QB3XUkY8auJqGKw -O CMA_PM_DA_Aug.pth"
        echo ""
        echo "Or use wget/curl alternative:"
        echo "  cd $CHECKPOINT_DIR"
        echo "  wget --no-check-certificate 'https://drive.google.com/uc?export=download&id=1o9PgBT38BH9pw_7V1QB3XUkY8auJqGKw' -O CMA_PM_DA_Aug.pth"
    fi
else
    echo "Checkpoint found at: $CHECKPOINT_FILE"
fi

# Step 7: Check for R2R Dataset
echo ""
echo "Step 7: Checking for R2R dataset..."
R2R_DIR="data/datasets/R2R_VLNCE_v1-3"
if [ ! -d "$R2R_DIR" ]; then
    echo "R2R dataset not found at: $R2R_DIR"
    echo "You may need to download it. Check the VLN-CE README for instructions."
    echo "Quick download command:"
    echo "  cd $R2R_DIR/.. && gdown https://drive.google.com/uc?id=1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm"
else
    echo "R2R dataset found at: $R2R_DIR"
fi

# Step 8: Check for MP3D Scenes
echo ""
echo "Step 8: Checking for MP3D scene dataset..."
MP3D_DIR="data/scene_datasets/mp3d"
if [ ! -d "$MP3D_DIR" ] || [ -z "$(ls -A $MP3D_DIR 2>/dev/null)" ]; then
    echo "MP3D scenes not found at: $MP3D_DIR"
    echo "You'll need to download Matterport3D scenes."
    echo "See: https://niessner.github.io/Matterport/"
else
    echo "MP3D scenes found at: $MP3D_DIR"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "To run inference, use:"
echo "  conda activate vlnce"
echo "  cd /fs/nexus-scratch/dtdat/vla/VLN-CE"
echo "  python run.py --exp-config vlnce_baselines/config/r2r_baselines/test_set_inference.yaml --run-type inference"
echo ""
echo "Note: Make sure you have:"
echo "  1. Downloaded the checkpoint: CMA_PM_DA_Aug.pth"
echo "  2. Downloaded the R2R dataset"
echo "  3. Downloaded the MP3D scene dataset"
echo ""

