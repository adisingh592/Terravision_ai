@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo   TerraVision AI - Training Launcher
echo   Datasets : YandexMaps + Google Maps + DeepGlobe Land Cover
echo   Model    : Pix2Pix (U-Net Generator + 70x70 PatchGAN, lambda_L1=200)
echo ======================================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist "dataset\combined\train\maps" (
    echo [INFO] Combined dataset not found. Downloading Google Maps + DeepGlobe...
    ".venv\Scripts\python.exe" scripts\download_all_datasets.py
    if errorlevel 1 (
        echo [ERROR] Dataset download failed.
        pause
        exit /b 1
    )
)

set "TERRAVISION_DATASET_ROOT=%~dp0dataset\combined"

echo [START] Launching Pix2Pix training on YandexMaps + Google Maps + DeepGlobe...
echo [INFO] Experiment: gmaps_deepglobe_v1 ^| Epochs: 175 ^| Batch Size: 4 ^| lambda_L1: 200.0
echo.

".venv\Scripts\python.exe" training\train.py ^
    --experiment gmaps_deepglobe_v1 ^
    --epochs 175 ^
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
echo [DONE] Training complete!
echo [INFO] Best checkpoint saved to: checkpoints\experiments\gmaps_deepglobe_v1\best_model.pth
pause
