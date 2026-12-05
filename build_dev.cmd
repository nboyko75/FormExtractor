@echo off
setlocal EnableExtensions DisableDelayedExpansion
set ver=1.0.2.16
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0store\build_dev_msix.ps1" -ProjectRoot "%~dp0." -Version "%ver%"
exit /b %errorlevel%
