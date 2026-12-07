@echo off
setlocal enabledelayedexpansion
echo ============================================
echo   NeuroHome Backend Launcher (FastAPI)
echo ============================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not found in PATH.
    pause
    exit /b 1
)

python -c "import fastapi, uvicorn, scipy, sklearn, pandas, h5py, numpy" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Missing required Python packages. Install with:
    echo   pip install -r backend\requirements.txt
    pause
    exit /b 1
)

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [WARNING] Port 8000 is already in use! Close the conflicting process or change PORT.
    pause
    exit /b 1
)

echo Starting NeuroHome Backend at http://localhost:8000 (Docs: http://localhost:8000/docs)
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
