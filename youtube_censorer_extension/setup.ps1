# ============================================================================
# YOUTUBE CONTENT CENSORER - AUTOMATED SETUP SCRIPT
# For Windows machines (PowerShell version)
# ============================================================================

Write-Host ""
Write-Host "============================================================================" -ForegroundColor Cyan
Write-Host "      YOUTUBE CONTENT CENSORER - AUTOMATED SETUP" -ForegroundColor Cyan
Write-Host "============================================================================" -ForegroundColor Cyan
Write-Host ""

# Check Python installed
Write-Host "[1/5] Checking Python..." -ForegroundColor Yellow
$pythonCheck = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python not found!" -ForegroundColor Red
    Write-Host "Please install Python 3.9+ from https://www.python.org/downloads/" -ForegroundColor Red
    Write-Host "Make sure to check 'Add Python to PATH' during installation" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host "✓ Python found: $pythonCheck" -ForegroundColor Green
Write-Host ""

# Create virtual environment
Write-Host "[2/5] Creating virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "✓ Virtual environment already exists, skipping..." -ForegroundColor Green
} else {
    try {
        python -m venv venv
        Write-Host "✓ Virtual environment created" -ForegroundColor Green
    }
    catch {
        Write-Host "ERROR: Failed to create virtual environment" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
}
Write-Host ""

# Activate virtual environment
Write-Host "[3/5] Activating virtual environment..." -ForegroundColor Yellow
try {
    & ".\venv\Scripts\Activate.ps1"
    Write-Host "✓ Virtual environment activated" -ForegroundColor Green
}
catch {
    Write-Host "ERROR: Failed to activate virtual environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host ""

# Install dependencies
Write-Host "[4/5] Installing Python dependencies..." -ForegroundColor Yellow
Write-Host "This may take a few minutes..." -ForegroundColor Gray

Push-Location "backend"
try {
    pip install -r requirements.txt | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Failed to install dependencies" -ForegroundColor Red
        Write-Host "Try running manually: pip install -r requirements.txt" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Host "✓ All dependencies installed successfully" -ForegroundColor Green
}
finally {
    Pop-Location
}
Write-Host ""

# Verify installations
Write-Host "[5/5] Verifying installations..." -ForegroundColor Yellow

$checks = @(
    ("Flask", "import flask"),
    ("PyTorch", "import torch"),
    ("Transformers", "import transformers"),
    ("Pillow", "from PIL import Image"),
    ("Ultralytics", "from ultralytics import YOLO"),
    ("NumPy", "import numpy")
)

foreach ($check in $checks) {
    $name = $check[0]
    $code = $check[1]
    
    try {
        python -c $code 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "  ✓ $name" -ForegroundColor Green
        } else {
            Write-Host "  ✗ $name - FAILED" -ForegroundColor Red
            Read-Host "Press Enter to exit"
            exit 1
        }
    }
    catch {
        Write-Host "  ✗ $name - FAILED" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
}
Write-Host ""

Write-Host "============================================================================" -ForegroundColor Green
Write-Host "      ✓ SETUP COMPLETE!" -ForegroundColor Green
Write-Host "============================================================================" -ForegroundColor Green
Write-Host ""

Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Make sure model files are in:" -ForegroundColor White
Write-Host "     - models/Model Gambar (YoloV11)/best.pt" -ForegroundColor Gray
Write-Host "     - models/Model Text (IndoBERT)/ [config.json, model.safetensors, etc]" -ForegroundColor Gray
Write-Host ""
Write-Host "  2. Start backend server:" -ForegroundColor White
Write-Host "     cd backend" -ForegroundColor Gray
Write-Host "     python app.py" -ForegroundColor Gray
Write-Host ""
Write-Host "  3. Load extension in Chrome:" -ForegroundColor White
Write-Host "     chrome://extensions/ → Load unpacked → select extension/ folder" -ForegroundColor Gray
Write-Host ""
Write-Host "  4. Open YouTube and test!" -ForegroundColor White
Write-Host ""
Write-Host "For more info, read: 00_READ_ME_FIRST.md or START_HERE.md" -ForegroundColor Cyan
Write-Host ""

Read-Host "Press Enter to exit"
