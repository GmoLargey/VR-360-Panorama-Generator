@echo off
cd /d "%~dp0"
where uv >nul 2>nul || (
  echo This setup uses uv. Install it first: https://docs.astral.sh/uv/getting-started/installation/
  pause & exit /b 1
)
echo.
echo  1 = Replicate only (small install, paid cloud generation)
echo  2 = Replicate + local NVIDIA GPU (free generation and upscaling, ~5 GB install + ~15 GB models)
choice /c 12 /m "Choose"
set REQ=requirements.txt
if errorlevel 2 set REQ=requirements-gpu.txt
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --index-strategy unsafe-best-match -r %REQ%
echo.
echo Done. Run start.bat to launch.
pause
