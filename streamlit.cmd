@echo off
if not exist "%~dp0.venv\Scripts\python.exe" (
    >&2 echo The project virtual environment is missing. Follow the setup steps in README.md.
    exit /b 1
)

"%~dp0.venv\Scripts\python.exe" -m streamlit %*
exit /b %ERRORLEVEL%
