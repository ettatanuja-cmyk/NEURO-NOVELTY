@echo off
setlocal enabledelayedexpansion
echo ============================================
echo   NeuroHome Full-Stack Launcher
echo ============================================

where python >nul 2>&1 || (echo [ERROR] Python not found & pause & exit /b 1)
where node >nul 2>&1 || (echo [ERROR] Node.js not found & pause & exit /b 1)

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [ERROR] Port 8000 is already in use. Stop existing backend first.
    pause
    exit /b 1
)

netstat -ano | findstr ":5173 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [ERROR] Port 5173 is already in use. Stop existing frontend first.
    pause
    exit /b 1
)

echo Starting Backend (http://localhost:8000) and Frontend (http://localhost:5173)...
start "NeuroHome Backend" cmd /k "call run_backend.bat"
timeout /t 3 /nobreak >nul
start "NeuroHome Frontend" cmd /k "call run_frontend.bat"

echo.
echo Frontend: http://localhost:5173
echo Backend:  http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo.
echo Both windows launched. Close those windows to stop the servers.
