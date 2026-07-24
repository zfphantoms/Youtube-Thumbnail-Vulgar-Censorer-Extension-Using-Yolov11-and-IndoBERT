#!/bin/bash

# ============================================================================
# YOUTUBE CONTENT CENSORER - AUTOMATED SETUP SCRIPT
# For Mac/Linux machines
# ============================================================================

echo ""
echo "============================================================================"
echo "      YOUTUBE CONTENT CENSORER - AUTOMATED SETUP"
echo "============================================================================"
echo ""

# Check Python installed
echo "[1/5] Checking Python..."
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not found!"
    echo "Please install Python 3.9+ from https://www.python.org/downloads/"
    echo "Or use your package manager:"
    echo "  macOS: brew install python3"
    echo "  Ubuntu/Debian: sudo apt-get install python3 python3-venv"
    echo "  Fedora: sudo dnf install python3"
    exit 1
fi
echo "✓ Python found:"
python3 --version
echo ""

# Create virtual environment
echo "[2/5] Creating virtual environment..."
if [ -d "venv" ]; then
    echo "✓ Virtual environment already exists, skipping..."
else
    if python3 -m venv venv; then
        echo "✓ Virtual environment created"
    else
        echo "ERROR: Failed to create virtual environment"
        exit 1
    fi
fi
echo ""

# Activate virtual environment
echo "[3/5] Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Install dependencies
echo "[4/5] Installing Python dependencies..."
echo "This may take a few minutes..."

cd backend
if pip install -r requirements.txt; then
    echo "✓ All dependencies installed successfully"
else
    echo "ERROR: Failed to install dependencies"
    echo "Try running manually: pip install -r requirements.txt"
    exit 1
fi
cd ..
echo ""

# Verify installations
echo "[5/5] Verifying installations..."

check_package() {
    local name=$1
    local import_cmd=$2
    
    if python -c "$import_cmd" 2>/dev/null; then
        echo "  ✓ $name"
    else
        echo "  ✗ $name - FAILED"
        exit 1
    fi
}

check_package "Flask" "import flask"
check_package "PyTorch" "import torch"
check_package "Transformers" "import transformers"
check_package "Pillow" "from PIL import Image"
check_package "Ultralytics" "from ultralytics import YOLO"
check_package "NumPy" "import numpy"
echo ""

echo "============================================================================"
echo "      ✓ SETUP COMPLETE!"
echo "============================================================================"
echo ""

echo "Next steps:"
echo "  1. Make sure model files are in:"
echo "     - models/Model Gambar (YoloV11)/best.pt"
echo "     - models/Model Text (IndoBERT)/ [config.json, model.safetensors, etc]"
echo ""
echo "  2. Start backend server:"
echo "     cd backend"
echo "     python app.py"
echo ""
echo "  3. Load extension in Chrome:"
echo "     chrome://extensions/ → Load unpacked → select extension/ folder"
echo ""
echo "  4. Open YouTube and test!"
echo ""
echo "For more info, read: 00_READ_ME_FIRST.md or START_HERE.md"
echo ""
