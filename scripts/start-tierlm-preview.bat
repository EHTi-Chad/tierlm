@echo off
rem tierlm PREVIEW: the new ggml-free engine for the models listed in README-FIRST.txt. Other models run as in tierlm today.
rem Runs on port 8041 unless you change it below, so it can't clash with your normal tierlm on 8040. Close this window to stop it.
setlocal
cd /d "%~dp0"
rem The port: change 8041 here, or give it when starting:  start-tierlm-preview.bat 1234
set "PORT=8041"
if not "%~1"=="" set "PORT=%~1"
rem (the log says how the card's spare memory is lent to experts)
set "TIERLM_LEND_LOG=1"
rem Prompts are read by the new engine, models that spill to RAM and the SSD included. To go back for those to reading 16 tokens at
rem a time, take away "rem" on the next line.
rem set "TIERLM_POOL_PREFILL=0"
echo.
echo  tierlm PREVIEW with the new engine. Your browser opens http://127.0.0.1:%PORT% in a few seconds.
echo  README-FIRST.txt lists the models the new engine runs. The window shows "engine: replies run the ggml-free ... step" when it's on.
echo.
start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:%PORT%"
if not exist logs mkdir logs
tierlm-server.exe --web web --port %PORT% --detailed-log --log-file "logs\preview.txt"
pause
