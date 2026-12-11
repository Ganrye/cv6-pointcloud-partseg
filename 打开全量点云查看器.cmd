@echo off
cd /d "%~dp0"
python -m tools.viewer.start_p3_viewer
if errorlevel 1 pause
