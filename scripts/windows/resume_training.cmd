@echo off
cd /d "%~dp0..\.."
python tools\control_p2.py resume %*
pause
