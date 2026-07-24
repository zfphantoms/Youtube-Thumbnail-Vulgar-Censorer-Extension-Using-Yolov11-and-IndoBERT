@echo off
REM ============================================================================
REM YOUTUBE CONTENT CENSORER - AUTOMATED SETUP SCRIPT
REM For Windows machines
REM ============================================================================

setlocal enabledelayedexpansion

echo.
echo ============================================================================
echo      YOUTUBE CONTENT CENSORER - AUTOMATED SETUP
echo ============================================================================
echo.

REM Check Python installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    echo Please install Python 3.9+ from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation
    pause
    exit /b 1
)

echo [1/5] Python found:
python --version
echo.

REM Create virtual environment
echo [2/5] Creating virtual environment...
if exist "venv" (
    echo Virtual environment already exists, skipping...
) else (
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
    echo Virtual environment created
)
echo.

REM Activate virtual environment
echo [3/5] Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)
echo Virtual environment activated
echo.

REM Install dependencies
echo [4/5] Installing Python dependencies...
echo This may take a few minutes...
cd backend
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    echo Try running manually: pip install -r requirements.txt
    pause
    exit /b 1
)
echo All dependencies installed successfully
cd ..
echo.

REM Verify installations
echo [5/5] Verifying installations...
python -c "import flask; print('  ✓ Flask')" 2>nul || (echo  ✗ Flask - FAILED & pause & exit /b 1)
python -c "import torch; print('  ✓ PyTorch')" 2>nul || (echo  ✗ PyTorch - FAILED & pause & exit /b 1)
python -c "import transformers; print('  ✓ Transformers')" 2>nul || (echo  ✗ Transformers - FAILED & pause & exit /b 1)
python -c "from PIL import Image; print('  ✓ Pillow')" 2>nul || (echo  ✗ Pillow - FAILED & pause & exit /b 1)
python -c "from ultralytics import YOLO; print('  ✓ Ultralytics')" 2>nul || (echo  ✗ Ultralytics - FAILED & pause & exit /b 1)
echo.

echo ============================================================================
echo      ✓ SETUP COMPLETE!
echo ============================================================================
echo.
echo Next steps:
echo   1. Make sure model files are in:
echo      - models/Model Gambar (YoloV11)/best.pt
echo      - models/Model Text (IndoBERT)/ [config.json, model.safetensors, etc]
echo.
echo   2. Start backend server:
echo      cd backend
echo      python app.py
echo.
echo   3. Load extension in Chrome:
echo      chrome://extensions/ → Load unpacked → select extension/ folder
echo.
echo   4. Open YouTube and test!
echo.
echo For more info, read: 00_READ_ME_FIRST.md or START_HERE.md
echo.
pause
