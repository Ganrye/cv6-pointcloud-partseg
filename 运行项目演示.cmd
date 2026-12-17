@echo off
setlocal
cd /d "%~dp0"
if not exist "assets\demo.html" goto missing
if not exist "assets\part_names.js" goto missing
if not exist "assets\demo_samples.js" goto missing
start "" "%~dp0assets\demo.html"
if errorlevel 1 goto failed
exit /b 0
:missing
echo Missing demo files. Keep this launcher beside the assets folder.
pause
exit /b 1
:failed
echo Open assets\demo.html in a web browser.
pause
exit /b 1
