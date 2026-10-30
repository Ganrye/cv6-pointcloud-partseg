@echo off
cd /d "%~dp0"
python start_p3_viewer.py
if errorlevel 1 pause
