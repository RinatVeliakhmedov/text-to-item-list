@echo off
rem Double-click to open the web UI. Needs uv (https://docs.astral.sh/uv/); it installs everything else.
cd /d "%~dp0"
uv run t2l %*
if errorlevel 1 pause
