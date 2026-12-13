@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=..\term_project\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Run this launcher from the INSUREMIND checkout with its Python environment installed.
    pause
    exit /b 1
)
"%PYTHON%" "%~dp0start_ollama_backup.py" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
exit /b %RESULT%
