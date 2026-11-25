@echo off
title TerraVision AI - Resume Pix2Pix Model Training
color 0B
cls
echo ======================================================================
echo           TerraVision AI - Resume Pix2Pix Model Training
echo ======================================================================
echo.
echo Checking for previous checkpoints...

set CHECKPOINT_PATH=checkpoints\experiments\baseline\latest_checkpoint.pth

if not exist "%CHECKPOINT_PATH%" (
    if exist "checkpoints\experiments\baseline\interrupted_checkpoint.pth" (
        set CHECKPOINT_PATH=checkpoints\experiments\baseline\interrupted_checkpoint.pth
    ) else (
        echo [ERROR] No existing checkpoint found in checkpoints\experiments\baseline\ directory!
        echo Please run 'run_training.bat' first to begin training.
        pause
        exit /b 1
    )
)

echo Found checkpoint: %CHECKPOINT_PATH%
echo Resuming training on NVIDIA GPU (RTX 3050)...
echo.
pause

.venv\Scripts\python.exe training\train.py --resume "%CHECKPOINT_PATH%" --epochs 100 --batch-size 4

echo.
echo ======================================================================
echo Resumed training session finished!
echo Generating updated loss visualization curve...
.venv\Scripts\python.exe evaluation\plot_training_history.py
echo Curves saved to: outputs\training_plots\training_curves.png
echo ======================================================================
pause
