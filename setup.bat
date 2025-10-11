@echo off
REM Setup script for PCR Interactive App (Windows)

echo ==========================================
echo PCR Interactive App Setup
echo ==========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed.
    echo Please install Python 3.8 or higher from https://www.python.org/
    pause
    exit /b 1
)

REM Display Python version
echo Found Python:
python --version
echo.

REM Create virtual environment
echo Creating virtual environment...
python -m venv venv

if not exist "venv" (
    echo Error: Failed to create virtual environment
    pause
    exit /b 1
)

echo Virtual environment created
echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

if errorlevel 1 (
    echo Error: Failed to activate virtual environment
    pause
    exit /b 1
)

echo Virtual environment activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip --quiet

echo pip upgraded
echo.

REM Install requirements
echo Installing dependencies (this may take a few minutes)...
pip install -r requirements.txt

if errorlevel 1 (
    echo Error: Failed to install dependencies
    pause
    exit /b 1
)

echo All dependencies installed
echo.

echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo To run the interactive app:
echo 1. Activate the virtual environment: venv\Scripts\activate
echo 2. Run the app: python pca_interactive_app.py
echo 3. Open your browser to: http://localhost:8050
echo.
echo To deactivate the virtual environment when done: deactivate
echo.
pause

