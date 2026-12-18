@echo off
setlocal
set "root=%~dp0"
if exist "%root%log\p3_viewer\index.html" (
    start "" "file:///%root:\=/%log/p3_viewer/index.html#full"
) else if exist "%root%docs\index.html" (
    start "" "%root%docs\index.html"
) else (
    echo Missing gallery. See README.md for the gallery export command.
    pause
    exit /b 1
)
if errorlevel 1 pause
