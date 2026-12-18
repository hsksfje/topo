@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" run.py smoke || goto fail
".venv\Scripts\python.exe" run.py full || goto fail
echo Completed. Please return the results_full folder.
pause
exit /b 0
:fail
echo Failed. Check Python 3.11 and the error above.
pause
exit /b 1
