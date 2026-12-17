@echo off
setlocal
set "root=%~dp0"
if not exist "%root%docs\index.html" (
    echo Missing docs\index.html. See README.md for the gallery export command.
    pause
    exit /b 1
)
if exist "%root%log\p3_viewer\index.html" (
    start "" "file:///%root:\=/%docs/index.html#samples"
) else (
    start "" "%root%docs\index.html"
)
if errorlevel 1 pause
