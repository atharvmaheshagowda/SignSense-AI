@echo off
setlocal

REM Resolve project root directory (folder containing this batch file)
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

echo ==================================================
echo   SignSense AI - One-Click Launcher
echo ==================================================
echo Project Root: %PROJECT_ROOT%
echo.

REM Verify Python virtual environment exists
if not exist "%PROJECT_ROOT%.venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at:
    echo         "%PROJECT_ROOT%.venv\Scripts\python.exe"
    echo.
    echo Ensure the existing .venv directory is present, then retry.
    pause
    exit /b 1
)

REM Verify frontend directory exists
if not exist "%PROJECT_ROOT%frontend\package.json" (
    echo [ERROR] Frontend package.json not found at:
    echo         "%PROJECT_ROOT%frontend\package.json"
    pause
    exit /b 1
)

REM Verify Node/npm availability
where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] npm was not found on PATH. Install Node.js and retry.
    pause
    exit /b 1
)

REM Install frontend dependencies automatically only if node_modules is missing
if not exist "%PROJECT_ROOT%frontend\node_modules" (
    echo [INFO] Installing frontend dependencies...
    pushd "%PROJECT_ROOT%frontend"
    call npm install
    if errorlevel 1 (
        popd
        echo [ERROR] npm install failed.
        pause
        exit /b 1
    )
    popd
)

netstat -ano | findstr /R /C:"127\.0\.0\.1:8000 .*LISTENING" >nul
if errorlevel 1 (
    echo [1/3] Starting FastAPI Backend on http://127.0.0.1:8000 ...
    start "SignSense AI - Backend (FastAPI)" cmd /k "cd /d "%PROJECT_ROOT%" && "%PROJECT_ROOT%.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
) else (
    echo [1/3] FastAPI Backend is already listening on http://127.0.0.1:8000.
)

netstat -ano | findstr /R /C:"127\.0\.0\.1:5173 .*LISTENING" >nul
if errorlevel 1 (
    echo [2/3] Starting React + Vite Frontend on http://127.0.0.1:5173 ...
    start "SignSense AI - Frontend (Vite)" cmd /k "cd /d "%PROJECT_ROOT%frontend" && npm run dev -- --host 127.0.0.1 --port 5173"
) else (
    echo [2/3] React + Vite Frontend is already listening on http://127.0.0.1:5173.
)

echo [3/3] Opening SignSense AI in your browser...
timeout /t 3 /nobreak >nul
start "" "http://127.0.0.1:5173"

echo.
echo SignSense AI is launching cleanly in two terminal windows.
echo Close those two terminal windows when you want to stop the servers.
endlocal
