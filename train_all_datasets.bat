@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo   TerraVision AI - Multi-Dataset Pix2Pix Training Launcher
echo   Dataset : dataset\combined (YandexMaps + Google Maps + LandCover.ai
echo             + Mass Roads + DeepGlobe + Inria + SpaceNet)
echo   Model   : U-Net Generator + 70x70 PatchGAN (lambda_L1=200.0)
echo ======================================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist "dataset\combined\train\maps" (
    echo [INFO] Combined dataset not found yet. Running downloader first...
    ".venv\Scripts\python.exe" scripts\download_all_datasets.py
    if errorlevel 1 (
        echo [ERROR] Dataset preparation failed.
        pause
        exit /b 1
    )
)

set "TERRAVISION_DATASET_ROOT=%~dp0dataset\combined"

echo [START] Launching Pix2Pix multi-dataset training in live terminal...
echo [INFO] Experiment: multi_dataset_v1 ^| Epochs: 100 ^| Batch Size: 4 ^| lambda_L1: 200.0
echo.

".venv\Scripts\python.exe" training\train.py ^
    --experiment multi_dataset_v1 ^
    --epochs 100 ^
    --batch-size 4 ^
    --lambda-l1 200.0 ^
    --sample-interval 5 ^
    --checkpoint-interval 10

if errorlevel 1 (
    echo.
    echo [ERROR] Training exited with an error. Check the terminal output above.
    pause
    exit /b 1
)

echo.
echo [DONE] Multi-dataset training complete!
echo [INFO] Best checkpoint saved to: checkpoints\experiments\multi_dataset_v1\best_model.pth
pause
