@echo off
setlocal

cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u uci.py %*
) else (
    py -3.14 -u uci.py %*
)

exit /b %errorlevel%