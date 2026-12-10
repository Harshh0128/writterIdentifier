@echo off
setlocal
cd /d "%~dp0"

set "MONGODB_URI=mongodb://127.0.0.1:27017/writer_identifier"
set "MONGODB_DATABASE=writer_identifier"
set "HANDWRITING_STORAGE_BACKEND=mongodb"

if not exist ".venv\Scripts\python.exe" (
  echo The project virtual environment is missing.
  echo Install Python 3.11 x64 and its launcher from https://www.python.org/downloads/windows/
  echo Then create it with: py -3.11 -m venv .venv
  echo Then install dependencies with: .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)

sc query MongoDB | findstr /I "RUNNING" >nul
if errorlevel 1 (
  echo Starting the MongoDB Windows service...
  net start MongoDB
  if errorlevel 1 (
    echo MongoDB could not be started. Open an administrator terminal and run: net start MongoDB
    pause
    exit /b 1
  )
)

".venv\Scripts\python.exe" -c "from pymongo import MongoClient; MongoClient('mongodb://127.0.0.1:27017/', serverSelectionTimeoutMS=3000).admin.command('ping')" >nul 2>&1
if errorlevel 1 (
  echo MongoDB is not reachable at 127.0.0.1:27017.
  echo Check that the MongoDB service is running.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
exit /b %ERRORLEVEL%
