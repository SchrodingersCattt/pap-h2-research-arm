@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

if /I "%~1"=="diff" (
    echo Starting zwx diff DOCX build...
    set "reviewArg=%~2"
    if /I "!reviewArg!"=="--review" set "reviewArg=%~3"
    if defined reviewArg (
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-main-gmy.ps1" -ReviewPath "!reviewArg!"
    ) else (
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-main-gmy.ps1"
    )
    if errorlevel 1 (
        echo.
        echo zwx diff DOCX build FAILED.
        pause
        exit /b 1
    )
    echo.
    echo zwx diff DOCX build completed successfully.
    pause
    exit /b 0
)

echo Starting DOCX release build...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0docx-release.ps1" %*
if errorlevel 1 (
    echo.
    echo DOCX release build FAILED.
    pause
    exit /b 1
)

echo.
echo DOCX release build completed successfully.
echo Output: %~dp0manuscripts\docx_output
pause
