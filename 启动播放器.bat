@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
start "" "%~dp0.venv\Scripts\pythonw.exe" -m local_language_reactor %*
