@echo off
setlocal
set "PYTHONPATH=%~dp0;%~dp0backend"
if exist "C:\Users\TONY\miniconda3\envs\streamlitenv\python.exe" (
    "C:\Users\TONY\miniconda3\envs\streamlitenv\python.exe" "%~dp0test_nvidia_call.py"
) else if exist "C:\Users\TONY\miniconda3\python.exe" (
    "C:\Users\TONY\miniconda3\python.exe" "%~dp0test_nvidia_call.py"
) else (
    python "%~dp0test_nvidia_call.py"
)
endlocal
