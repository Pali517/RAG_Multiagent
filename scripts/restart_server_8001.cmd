@echo off
cd /d "%~dp0.."

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":8001 .*LISTENING"') do (
  echo Stopping process %%P on port 8001...
  taskkill /PID %%P /F >nul 2>&1
)

.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
