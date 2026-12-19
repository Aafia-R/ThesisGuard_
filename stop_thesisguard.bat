@echo off
REM Stops ThesisGuard: whatever is listening on port 8000 (backend) and 5173 (website).
setlocal
REM Close the two launcher windows by their command line first: npm renames the website
REM window, so its title no longer matches, and killing only vite would leave it at "pause".
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'cmd.exe' -and ($_.CommandLine -like '*npm run dev || pause*' -or $_.CommandLine -like '*uvicorn backend.main:app*|| pause*') } | ForEach-Object { taskkill /PID $_.ProcessId /T /F }" >nul 2>&1
taskkill /FI "WINDOWTITLE eq ThesisGuard backend*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq ThesisGuard website*" /T /F >nul 2>&1
for %%P in (8000 5173) do (
  for /f "tokens=5" %%I in ('netstat -ano ^| findstr /r /c:"127.0.0.1:%%P .*LISTENING" /c:"\[::1\]:%%P .*LISTENING" /c:"0.0.0.0:%%P .*LISTENING"') do (
    taskkill /PID %%I /T /F >nul 2>&1
  )
)
echo ThesisGuard stopped.
timeout /t 3 >nul
