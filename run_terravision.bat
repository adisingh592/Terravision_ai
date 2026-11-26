@echo off
title TerraVision AI - All-in-One Launcher
color 09
cls
echo ======================================================================
echo           TerraVision AI - Schematic-to-Satellite Renderer
echo           Backend API + PyTorch Pix2Pix Model + React Frontend
echo ======================================================================
echo.
cd /d "%~dp0"

echo [1/5] Checking Python virtual environment...
if not exist ".venv\Scripts\python.exe" goto no_venv

echo [2/5] Checking trained Pix2Pix Generator checkpoint...
if exist "checkpoints\experiments\baseline\best_model.pth" goto model_ok
echo [WARNING] Trained checkpoint not found at checkpoints\experiments\baseline\best_model.pth.
echo [INFO] Running training pipeline first...
".venv\Scripts\python.exe" training\train.py --experiment baseline --epochs 100 --batch-size 4
if errorlevel 1 goto train_fail

:model_ok
echo [OK] Trained model checkpoint ready.

echo [3/5] Checking React frontend dependencies and build...
if exist "frontend\node_modules" goto check_dist
echo [INFO] Installing frontend npm dependencies...
call npm --prefix frontend install
if errorlevel 1 goto npm_fail

:check_dist
if exist "frontend\dist\index.html" goto dist_ok
echo [INFO] Building React frontend...
call npm --prefix frontend run build
if errorlevel 1 goto build_fail

:dist_ok
echo [OK] Production React frontend ready.

echo [4/5] Checking port 8000...
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if not errorlevel 1 goto already_running

echo [5/5] Starting Backend API, loading Pix2Pix Model, and opening Frontend...
echo.
echo   App URL : http://127.0.0.1:8000
echo   Stop    : Press Ctrl+C in this window
echo ======================================================================
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto server_fail
goto end

:already_running
echo [INFO] TerraVision AI is already running on http://127.0.0.1:8000
start "" http://127.0.0.1:8000
goto end

:no_venv
echo [ERROR] Virtual environment .venv not found in %cd%!
echo Please create .venv and install dependencies from requirements.txt.
pause
exit /b 1

:train_fail
echo [ERROR] Training failed.
pause
exit /b 1

:npm_fail
echo [ERROR] npm install failed.
pause
exit /b 1

:build_fail
echo [ERROR] Frontend build failed.
pause
exit /b 1

:server_fail
echo.
echo [ERROR] TerraVision AI server exited with an error.
pause
exit /b 1

:end
pause
