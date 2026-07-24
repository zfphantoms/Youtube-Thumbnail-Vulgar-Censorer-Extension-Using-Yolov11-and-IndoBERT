@echo off
REM Start YouTube Censorer Backend
REM Make sure you're in the correct directory

cd /d "%~dp0backend"

echo ============================================
echo YouTube Content Censorer Backend
echo ============================================
echo.
echo Activating virtual environment...
cd /d "%~dp0.."
if exist "yolo_env\Scripts\activate.bat" (
    call yolo_env\Scripts\activate.bat
) else (
    echo WARNING: Virtual environment not found!
    echo Please make sure yolo_env is activated before running this.
)

echo.
echo Starting Flask server...
cd /d "%~dp0backend"
python app.py

pause
