@echo off
setlocal
cd /d "%~dp0"
set "DMS_VENV_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%DMS_VENV_PYTHON%" (
    echo [ERROR] Project .venv is missing. Run setup_env.ps1 first.
    exit /b 1
)

"%DMS_VENV_PYTHON%" -E -s "%~dp0run.py" %*
exit /b %ERRORLEVEL%
