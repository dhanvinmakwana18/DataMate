@echo off
setlocal
set "PYTHONPATH=%~dp0;%~dp0backend"
python -m backend.cli.main %*
endlocal

