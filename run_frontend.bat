@echo off
setlocal enabledelayedexpansion
echo ============================================
echo   NeuroHome Frontend Launcher (Vite React)
echo ============================================

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not found in PATH.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo Installing frontend dependencies...
    pushd frontend
    call npm install
    if errorlevel 1 (
        popd
        echo [ERROR] npm install failed.
        pause
        exit /b 1
    )
    popd
)

netstat -ano | findstr ":5173 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [WARNING] Port 5173 is already in use! Close the conflicting process.
    pause
    exit /b 1
)

echo Starting NeuroHome Frontend at http://localhost:5173
pushd frontend
call npm run dev
popd
