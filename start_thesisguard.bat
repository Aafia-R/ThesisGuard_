@echo off
REM One-click start for ThesisGuard: backend (with its worker) + website, then opens the browser.
REM Stop it with stop_thesisguard.bat, or close the two black windows.
setlocal
cd /d "%~dp0"
title ThesisGuard launcher

if not exist ".venv\Scripts\python.exe" (
  echo [!] The Python environment .venv is missing. See Setup in the README.
  pause & exit /b 1
)
if not exist ".env" (
  echo [!] The .env file is missing. Copy .env.example to .env and add your keys.
  pause & exit /b 1
)

REM If ThesisGuard is already running, just open the browser.
curl.exe -s -o nul http://127.0.0.1:8000/api/v1/health && (
  echo ThesisGuard is already running. Opening the browser...
  start "" http://localhost:5173
  exit /b 0
)

echo [1/4] Preparing the database...
".venv\Scripts\python.exe" -m backend.database.init_db
if errorlevel 1 (
  echo [!] Database update failed. See the message above.
  pause & exit /b 1
)

echo [2/4] Starting the backend (AI, voice and background worker)...
start "ThesisGuard backend" /min cmd /c ".venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 || pause"

echo [3/4] Waiting for the backend to be ready...
set /a tries=0
:wait_backend
timeout /t 2 /nobreak >nul
curl.exe -s -o nul http://127.0.0.1:8000/api/v1/health && goto backend_ready
set /a tries+=1
if %tries% geq 60 (
  echo [!] The backend did not start within 2 minutes. Check the "ThesisGuard backend" window.
  pause & exit /b 1
)
goto wait_backend
:backend_ready

echo [4/4] Starting the website...
if not exist "frontend\node_modules" (
  echo First run: installing website packages, this takes a minute...
  pushd frontend & call npm install & popd
)
start "ThesisGuard website" /min cmd /c "cd /d frontend && npm run dev || pause"

set /a tries=0
:wait_frontend
timeout /t 2 /nobreak >nul
curl.exe -s -o nul http://localhost:5173 && goto frontend_ready
set /a tries+=1
if %tries% geq 30 (
  echo [!] The website did not start. Check the "ThesisGuard website" window.
  pause & exit /b 1
)
goto wait_frontend
:frontend_ready

start "" http://localhost:5173
echo.
echo ThesisGuard is running at http://localhost:5173
echo To stop it, run stop_thesisguard.bat
timeout /t 5 >nul
exit /b 0
