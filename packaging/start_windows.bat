@echo off
REM Author: Pranjal Singh Sesodia
rem Starts the website at http://localhost:8800 (close this window to stop it).
cd /d "%~dp0"
start "" http://localhost:8800
".venv\Scripts\python.exe" figure_service\app.py --port 8800
