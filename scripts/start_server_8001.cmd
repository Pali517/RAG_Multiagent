@echo off
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8001/healthz' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %ERRORLEVEL% EQU 0 (
  echo Service is already running: http://127.0.0.1:8001
  echo Use scripts\restart_server_8001.cmd if you need to restart it.
  exit /b 0
)

.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
