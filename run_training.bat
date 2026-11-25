@echo off
title TerraVision AI - Pix2Pix Model Training
color 0A
cls
echo ======================================================================
echo           TerraVision AI - Start Pix2Pix Model Training
echo ======================================================================
echo.
echo Checking virtual environment...
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment (.venv) not found!
    echo Please ensure Phase 1 setup is intact before training.
    pause
    exit /b 1
)

echo.
echo Launching model training pipeline on NVIDIA GPU (RTX 3050)...
echo Hyperparameters:
echo   - Epochs     : 100
echo   - Batch Size : 4
echo   - Mixed Prec : Enabled (AMP)
echo   - Device     : CUDA
echo.
echo Training progress, sample images, and checkpoints will be saved to:
echo   - Checkpoints : checkpoints\experiments\baseline\
echo   - Visuals     : outputs\experiments\baseline\
echo   - Loss Log    : logs\training_history.csv
echo.
echo Press Ctrl+C at any time to safely halt training and save an
echo emergency checkpoint (interrupted_checkpoint.pth).
echo.
pause

.venv\Scripts\python.exe training\train.py --epochs 100 --batch-size 4

echo.
echo ======================================================================
echo Training session finished!
echo Generating final loss visualization curve...
.venv\Scripts\python.exe evaluation\plot_training_history.py
echo Curves saved to: outputs\training_plots\training_curves.png
echo ======================================================================
pause
